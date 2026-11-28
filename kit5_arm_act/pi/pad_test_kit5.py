#!/usr/bin/env python3
"""Pi arm-only pad test: continuous XYZ or optional vendor-style joint control.

The KIT5 boot pad uses this for its joint mode (mode 3) and 04_pad_xyz.sh for the old standalone XYZ test. The boot
pad's XYZ mode (mode 1) does NOT use the XYZ loop here: it runs the recording control path (kit5_pad_service.xyz_mode).

Sticks/D-pad move XYZ; L1 optionally slows, R1/R2 grip, START homes, B stops.
SELECT/X episode controls become active only when a recorder is attached. Current feedback
initialises targets, saved temporary HOME is retained. No automatic home, legs,
torque release, camera or dataset recording. This is not task calibration.
"""
import argparse
import json
import importlib.util
import logging
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
for candidate in (HERE / 'lerobot_robot_spiderpi', HERE.parents[1] / 'plugins/lerobot_robot_spiderpi'):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break
from lerobot_robot_spiderpi.gamepad import PiGamepad, PadCommandGate, button_profile, cartesian_rates
from lerobot_robot_spiderpi.hardware import ArmBus, JOINTS, SERVO_IDS
from lerobot_robot_spiderpi.control_runtime import AsyncStatus, TimingStats, FixedRate, VelocityRamp


def vendor_rates(axes, pressed, buttons):
    lx, ly, rx, ry = axes[:4]
    return {
        'base': int(lx < -.5) - int(lx > .5),
        'shoulder': int(ly > .5) - int(ly < -.5),
        'elbow': int(ry < -.5) - int(rx < -.5),
        'wrist': int(rx > .5) - int(ry > .5),
        'gripper': int(bool(pressed[buttons['close']])) - int(bool(pressed[buttons['open']])),
    }


def load_kinematics():
    path = HERE / 'arm_ik.py'
    if not path.exists():
        path = HERE.parents[1] / 'plugins/lerobot_teleoperator_spiderpi/lerobot_teleoperator_spiderpi/arm_ik.py'
    spec = importlib.util.spec_from_file_location('kit5_cartesian_kinematics', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cartesian_from_pose(ik, pose, speed=6.):
    """Retain the actual joint branch and pitch: the first stick move must not tilt the wrist."""
    x, y, z, pitch = ik.forward(pose)
    solved = ik.inverse(x, y, z, pitch=pitch, pitch_range=(pitch, pitch))
    if solved is None or max(abs(solved[j] - pose[j]) for j in ik.ARM_JOINTS) > 2.:
        raise ValueError('Current pose does not round-trip through IK; no XYZ targets sent')
    workspace = {'x': [-20., 20.], 'y': [4., 38.], 'z': [-10., 40.]}
    if any(not workspace[a][0] <= v <= workspace[a][1] for a, v in zip('xyz', (x, y, z))):
        raise ValueError(f'Current XYZ {(x,y,z)} is outside the test workspace; no targets sent')
    limits = {'base': (0, 1000), 'shoulder': (125, 875), 'elbow': (0, 1000),
              'wrist': (60, 1000), 'gripper': (200, 700)}
    return ik.CartesianIntegrator((x,y,z), pose['gripper'], limits, workspace,
        pitch=pitch, pitch_range=(pitch,pitch), linear_speed=speed,
        gripper_speed=125., start_pulses=pose)


def joint_limits(calibration_file=''):
    """Measured calibration ranges when available (a HOME gripper of 111 is inside a calibrated 99..655 range),
    otherwise the vendor bounds with the gripper kept at 200..700."""
    if calibration_file:
        try:
            from lerobot_robot_spiderpi.hardware import load_limits
            return load_limits(Path(calibration_file).expanduser())
        except (OSError, ValueError, KeyError) as error:
            logging.warning('No calibration (%s): vendor pulse bounds', error)
    limits = {j: (0, 1000) for j in JOINTS}
    limits['gripper'] = (200, 700)
    return limits


def bounded_cartesian_step(ik, controller, rates, dt, max_step=8.):
    """Continuous IK line search; preserve coordinated XYZ and independent gripper speed."""
    dt = min(max(dt, 0.), .05)
    previous_xyz, previous_joints = controller.xyz, dict(controller.joints)
    delta = [max(-1.,min(1.,rates.get(a,0.))) * controller.linear_speed * dt for a in 'xyz']
    scale, accepted = 1., not any(delta)
    controller.blocked_reason = None
    for _ in range(12 if any(delta) else 0):
        candidate = tuple(min(max(v + d*scale, controller.workspace[a][0]), controller.workspace[a][1])
                          for a,v,d in zip('xyz',previous_xyz,delta))
        joints = controller._joints_for(candidate)
        if joints is not None:
            biggest = max(abs(joints[j]-previous_joints[j]) for j in ik.ARM_JOINTS)
            if biggest <= max_step + 1e-9:
                controller.xyz, controller.joints = candidate, joints
                accepted = True
                break
            scale *= max(.1,min(.95,max_step/biggest*.98))
        else:
            scale *= .5
    controller.last_step_scale = scale if accepted else 0.
    if not accepted: controller.blocked_reason = 'IK or joint-rate limit'
    lo,hi = controller.limits['gripper']
    controller.gripper = min(max(controller.gripper + max(-1.,min(1.,rates.get('gripper',0.)))
                                *controller.gripper_speed*dt,lo),hi)
    return {j+'.pos': round(controller.joints[j],1) for j in ik.ARM_JOINTS} | {
        'gripper.pos':round(controller.gripper,1)}


def main(argv=None, *, pad_factory=None, bus_factory=None, vendor_check=True, exit_button=None, thermal_check=None):
    """Returns the stop reason. exit_button: index of the pad's MODE button; a press ends this run with
    'mode switch' (kit5_pad_service). SELECT/X stay reserved for the recorder. thermal_check(): a reason string
    ('cooling: <servo>', 'pc claim') ends the run with that reason; the boot pad then cools down or hands over."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk-path', default='/home/pi/spiderpi/spiderpi_sdk/common_sdk')
    parser.add_argument('--port', default='/dev/ttyAMA0')
    parser.add_argument('--duration-s', type=float, default=1800)
    parser.add_argument('--control', choices=('joint', 'xyz'), default='joint')
    parser.add_argument('--linear-speed', type=float, default=6., help='XYZ tip speed in model cm/s')
    parser.add_argument('--control-hz', type=float, default=50.)
    parser.add_argument('--slow-factor', type=float, default=.25)
    parser.add_argument('--acceleration', type=float, default=180., help='XYZ velocity ramp, model cm/s^2')
    parser.add_argument('--joint-speed-limit', type=float, default=200., help='pulse/s, enforced by scaling XYZ')
    parser.add_argument('--runtime-dir', type=Path, default=HERE)
    parser.add_argument('--calibration-file', default='',
                        help='measured joint ranges (same file as the host); empty = vendor bounds, gripper 200..700')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True)
    if vendor_check:
        subprocess.run([sys.executable, str(HERE / 'vendor_mode.py'), 'check'], check=True)
    def stop(*_): raise KeyboardInterrupt
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if not 10 <= args.control_hz <= 100 or not 0 < args.slow_factor <= 1 or args.linear_speed <= 0:
        parser.error('Invalid control frequency, speed or slow factor')
    pad = (pad_factory or PiGamepad)()
    bus = (bus_factory or ArmBus)(args.port, args.sdk_path, read_retries=1, sdk_read_retries=1)
    metrics = TimingStats()
    finish, feedback_lock = threading.Event(), threading.Lock()
    reader, changed_at = None, None
    args.runtime_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.runtime_dir / 'pad_test_state.json'
    status = dict(phase='starting', recording=False, legs_commanded=False,
                  control='cartesian_xyz' if args.control == 'xyz' else 'vendor_timing',
                  l1_slow_enabled=True, l2_enabled=False, episode_controls_active=False)
    writer = AsyncStatus(status_path, metrics)
    def save():
        writer.submit(status)
    save()
    try:
        pad.start()
        snapshot = pad.snapshot()
        buttons = button_profile(snapshot['name'])
        if len(snapshot['axes']) < 4 or len(snapshot['buttons']) <= max(buttons.values()):
            raise ConnectionError('Unsupported pad layout; no servo targets sent')
        bus.connect()
        target = {j: int(round(bus.last[j])) for j in JOINTS}
        if not all(0 <= x <= 1000 for x in target.values()):
            raise ConnectionError('Invalid real servo feedback; no targets sent')
        home_path = args.runtime_dir / 'task_home.json'
        if not home_path.exists(): home_path = args.runtime_dir / 'temporary_home.json'
        if home_path.exists():
            home = json.loads(home_path.read_text())['home']
        else:
            home = dict(target)
            home_path.write_text(json.dumps(dict(home=home, temporary=True,
                source='current_real_feedback', task_calibration_verified=False,
                captured_at_unix=time.time()), indent=2) + '\n')
        limits = joint_limits(args.calibration_file)
        if any(not limits[j][0] <= home[j] <= limits[j][1] for j in JOINTS):
            raise ValueError(f'Saved HOME outside the joint bounds {limits}')
        ik = xyz = None
        if args.control == 'xyz':
            ik = load_kinematics()
            xyz = cartesian_from_pose(ik, target, args.linear_speed)
            cartesian_from_pose(ik, home, args.linear_speed)  # validate saved HOME before sending anything
            status.update(initial_xyz_cm=list(xyz.xyz), home_xyz_cm=list(ik.forward(home)[:3]),
                          target_xyz_cm=list(xyz.xyz), fixed_pitch_deg=xyz.pitch,
                          workspace_cm=xyz.workspace, linear_speed_cm_s=args.linear_speed,
                          model_geometry_cm=[13.,13.,13.,15.])
        # Serial packets from input and feedback threads must never interleave.
        original_write, write_lock = bus.board.buf_write, threading.Lock()
        def locked_write(*a, **kw):
            start = time.perf_counter()
            with write_lock:
                acquired = time.perf_counter()
                result = original_write(*a, **kw)
            end = time.perf_counter()
            kind = 'motion' if len(a)>1 and a[1] and a[1][0] == 1 else 'other'
            metrics.add(kind+'_serial_lock_ms', (acquired-start)*1000)
            metrics.add(kind+'_serial_write_ms', (end-acquired)*1000)
            metrics.count(kind+'_packets')
            return result
        if not getattr(bus.board, 'kit5_locked_write', False):  # wrap once when the bus is reused across runs
            bus.board.buf_write = locked_write
            bus.board.kit5_locked_write = True
        if hasattr(bus.board, 'port'): bus.board.port.write_timeout = .05
        feedback = dict(positions=dict(bus.last), received=time.monotonic(), read_ms=0., error=None)
        def read_feedback():
            while not finish.is_set():
                start = time.monotonic()
                try:
                    positions = bus.read()
                    metrics.add('feedback_scan_ms',(time.monotonic()-start)*1000)
                    if bus.failures: metrics.count('incomplete_feedback_scans')
                    if not bus.failures:
                        with feedback_lock:
                            feedback.update(positions=positions, received=time.monotonic(),
                                            read_ms=(time.monotonic() - start) * 1000, error=None)
                except Exception as error:
                    with feedback_lock: feedback['error'] = str(error)
                    break
                finish.wait(.15)
        reader = threading.Thread(target=read_feedback, name='servo-feedback', daemon=True)
        reader.start()
        status.update(home=home, limits=limits, pad=snapshot['name'], button_map=buttons,
                      initial_positions=dict(target), control_hz=args.control_hz,
                      slow_factor=args.slow_factor, acceleration_cm_s2=args.acceleration)
        gate, ready = PadCommandGate(), False
        gate.stop_count = snapshot['presses'][buttons['stop']]  # only B presses from now on stop this run
        last_send = {j: 0. for j in JOINTS}
        home_count, homing_until = snapshot['presses'][buttons['home']], 0.
        select_count, redo_count = snapshot['presses'][buttons['done']], snapshot['presses'][buttons['redo']]
        exit_count = snapshot['presses'][exit_button] if exit_button is not None else 0
        started, last_report = time.monotonic(), 0.
        last_xyz = started
        last_tick, last_motion_send = started, None
        last_command_at, command_sequence = None, 0
        last_sent_input_sequence, changed_at = None, None
        pacer = FixedRate(args.control_hz, started)
        ramp = VelocityRamp(args.linear_speed,125.,acceleration=args.acceleration,slow_factor=args.slow_factor)
        logging.info('READY AFTER NEUTRAL: %s; D-pad/sticks/R1/R2/START/B, optional L1 slow. HOME %s',
                     'Cartesian XYZ, coordinated IK' if xyz else 'Joint control, vendor timing', home)
        while time.monotonic() - started < args.duration_s:
            tick = time.monotonic()
            dt = min(max(tick-last_tick,0.),.04)
            metrics.add('control_period_ms',(tick-last_tick)*1000)
            last_tick = tick
            snapshot = pad.snapshot()
            sampled_at = time.monotonic()-snapshot['sample_age_s']
            changed_at = time.monotonic()-snapshot.get('change_age_s',snapshot['sample_age_s'])
            if not gate.allow(snapshot):
                status['reason'] = gate.fault
                break
            with feedback_lock: measured = dict(feedback)
            if measured['error'] or tick - measured['received'] > 2.:
                raise ConnectionError(measured['error'] or 'Real servo feedback silent for 2 seconds')
            pressed, axes = snapshot['buttons'], snapshot['axes']
            hats = snapshot.get('hats',[])
            hat = tuple(hats[0]) if hats else (0,0)
            slow = bool(pressed[buttons['slow']])
            if not ready:
                ready = not any(pressed) and not any(hat) and all(abs(v) < .15 for v in axes)
                home_count = snapshot['presses'][buttons['home']]
                select_count,redo_count = snapshot['presses'][buttons['done']],snapshot['presses'][buttons['redo']]
                if exit_button is not None: exit_count = snapshot['presses'][exit_button]
                if ready: logging.info('READY: push sticks directly. R1=open R2=close START=temporary HOME B=stop.')
            changed = {}
            if thermal_check is not None:
                hot = thermal_check()
                if hot:
                    status['reason'] = hot
                    break
            if ready and snapshot['presses'][buttons['home']] > home_count:
                home_count = snapshot['presses'][buttons['home']]
                home_duration = 1./args.slow_factor if slow else 1.
                bus.board.bus_servo_set_position(home_duration, [[SERVO_IDS[j], int(home[j])] for j in JOINTS])
                last_command_at = time.monotonic()
                command_sequence += 1
                metrics.add('home_command_delay_ms',(time.monotonic()-changed_at)*1000)
                metrics.count('home_requests')
                target = dict(home)
                homing_until = tick + home_duration
                status['sent'] = dict(target)
                if xyz:
                    xyz = cartesian_from_pose(ik, home, args.linear_speed)
                    status.update(target_xyz_cm=list(xyz.xyz), fixed_pitch_deg=xyz.pitch)
                last_xyz = homing_until
                ramp.reset()
            if ready and tick >= homing_until and xyz:
                rates = cartesian_rates({'x':axes[0], 'y':-axes[1], 'z':-axes[3]},hat)
                rates['gripper'] = int(bool(pressed[buttons['close']]))-int(bool(pressed[buttons['open']]))
                rates = ramp.step(rates,dt,slow)
                solve_start = time.perf_counter()
                action = bounded_cartesian_step(ik,xyz,rates,dt,
                                               max_step=max(.1,args.joint_speed_limit*dt))
                metrics.add('ik_ms',(time.perf_counter()-solve_start)*1000)
                metrics.add('xyz_step_scale',xyz.last_step_scale)
                last_xyz = tick
                goals = {j: int(round(action[j+'.pos'])) for j in JOINTS}
                if any(goals[j] != target[j] for j in JOINTS):
                    bus.board.bus_servo_set_position(max(.03,1.5/args.control_hz),
                                                    [[SERVO_IDS[j], goals[j]] for j in JOINTS])
                    sent_at = time.monotonic()
                    if last_motion_send is not None: metrics.add('motion_send_period_ms',(sent_at-last_motion_send)*1000)
                    last_motion_send = sent_at
                    last_command_at = sent_at
                    command_sequence += 1
                    metrics.add('pad_sample_age_at_send_ms',(sent_at-sampled_at)*1000)
                    sequence = snapshot.get('input_sequence',snapshot['sequence'])
                    if sequence != last_sent_input_sequence:
                        metrics.add('pad_change_to_first_command_ms',(sent_at-changed_at)*1000)
                        last_sent_input_sequence = sequence
                    metrics.count('motion_frames')
                    target = goals
                    changed = dict(goals)
                    status['sent'] = dict(target)
                status.update(target_xyz_cm=list(xyz.xyz), fixed_pitch_deg=xyz.pitch,
                              xyz_step_scale=xyz.last_step_scale, blocked_reason=xyz.blocked_reason)
            elif ready and tick >= homing_until and not xyz:
                for j, rate in vendor_rates(axes, pressed, buttons).items():
                    duration = .09 if j in ('elbow', 'wrist') else .03
                    if rate and tick - last_send[j] >= duration + .01:
                        goal = int(min(max(target[j] + (1 if slow else 5) * rate, limits[j][0]), limits[j][1]))
                        if goal != target[j]:
                            bus.board.bus_servo_set_position(duration, [[SERVO_IDS[j], goal]])
                            last_command_at = time.monotonic()
                            command_sequence += 1
                            target[j], last_send[j], changed[j] = goal, tick, goal
                if changed: status['sent'] = dict(target)
            status_tick = time.monotonic()
            status.update(phase='waiting_neutral' if not ready else ('homing' if tick < homing_until
                          else ('jogging' if changed else 'ready')), current=measured['positions'],
                          feedback_age_ms=round((status_tick - measured['received']) * 1000, 1),
                          feedback_read_ms=round(measured['read_ms'], 1), input_axes=axes,
                          pressed=[i for i, v in enumerate(pressed) if v], dpad=hat, slow=slow,
                          command_sequence=command_sequence,
                          command_age_ms=None if last_command_at is None else round((status_tick-last_command_at)*1000,2),
                          updated_at_unix=time.time())
            if ready and exit_button is not None and snapshot['presses'][exit_button] > exit_count:
                status['reason'] = 'mode switch'
                break
            if ready:
                if snapshot['presses'][buttons['redo']] > redo_count:
                    status['last_episode_button']='X: recorder not attached; no recording or homing started'
                elif snapshot['presses'][buttons['done']] > select_count:
                    status['last_episode_button']='SELECT: recorder not attached; no recording or homing started'
                select_count,redo_count=snapshot['presses'][buttons['done']],snapshot['presses'][buttons['redo']]
            if xyz:
                status['measured_xyz_cm'] = list(ik.forward(measured['positions'])[:3])
            metrics.add('control_work_ms',(time.monotonic()-tick)*1000)
            if tick - last_report >= .2:
                save()
                last_report = tick
            pacer.wait(finish,metrics)
    except KeyboardInterrupt:
        status['reason'] = 'Stopped by signal'
    except Exception as error:
        status['reason'] = str(error)
        logging.exception('Pad test stopped')
    finally:
        finish.set()
        try:
            if bus.connected:
                bus.stop()
                if changed_at is not None and status.get('reason') == 'B pressed: stop session':
                    metrics.add('pad_change_to_stop_packet_ms',(time.monotonic()-changed_at)*1000)
            if reader: reader.join(timeout=3)
        finally:
            bus.close()
            pad.close()
            status.update(phase='stopped', stopped_at_unix=time.time())
            writer.close(status)
            logging.info('Stopped. %s', status.get('reason', 'time limit'))
    return status.get('reason', 'time limit')


if __name__ == '__main__':
    main()
