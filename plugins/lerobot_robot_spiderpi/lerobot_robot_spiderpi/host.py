"""Robot-side server for `--robot.type=spiderpi_arm_client` (same split as LeRobot's lekiwi_host).

Runs on the SpiderPi Pro's Raspberry Pi with only numpy, opencv, pyzmq and the Hiwonder SDK (no LeRobot,
no PyTorch). Stop Hiwonder's own app/gamepad service first so only one process drives the servo bus.

    python -m lerobot_robot_spiderpi.host --calibrate            # once: measure joint ranges
    python -m lerobot_robot_spiderpi.host --cameras arm=0        # then serve the PC

The host keeps the current leg posture and moves only the arm to the measured task start pose
(--home 'base,shoulder,elbow,wrist,gripper', --no-home to skip). --stand explicitly requests a leg stand-up.
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import time
from pathlib import Path

import numpy as np

from .hardware import (JOINTS, LOOK_DOWN_HOME, MOCK_LIMITS, ArmBus, ArmController, CoolingFlow, CvCamera, GripSqueeze,
                       LegPosture, MockLegs, SyntheticCamera, ThermalGuard, calibrate_ranges, feature, load_limits,
                       heat_beeper, parse_pose, parse_rest, stand_up, unload_legs)
from .gamepad import PadCommandGate, PiGamepad
from .gait import ZERO as GAIT_ZERO, GaitSteps, GaitWorker, LockedBoard, MockIK, load_ik

DEFAULT_CALIBRATION = "~/.cache/huggingface/lerobot/calibration/robots/spiderpi_arm/spiderpi_kit5.json"


def parse_cameras(text: str) -> dict[str, int | str]:
    cameras = {}
    for item in filter(None, text.split(",")):
        name, _, source = item.partition("=")
        cameras[name.strip()] = int(source) if source.strip().isdigit() else source.strip()
    return cameras


def parse_action(message: str) -> dict[str, float]:
    data = json.loads(message)
    missing = [feature(j) for j in JOINTS if feature(j) not in data]
    if missing:
        raise ValueError(f"Action misses {missing}")
    return {j: float(data[feature(j)]) for j in JOINTS}


class LoopStats:
    def __init__(self, period_s=5.0):
        self.period_s, self.samples, self.since = period_s, [], time.monotonic()
        self.extra = lambda: "-"

    def add(self, seconds):
        self.samples.append(seconds * 1000)
        if time.monotonic() - self.since >= self.period_s and self.samples:
            values = np.array(self.samples)
            logging.info("loop %.1f Hz | p50 %.1f ms | p95 %.1f ms | max %.1f ms | temp C %s", len(values) / self.period_s,
                         np.percentile(values, 50), np.percentile(values, 95), values.max(), self.extra())
            self.samples, self.since = [], time.monotonic()


def pad_summary(state) -> str:
    """One line of pad state for the log: pressed buttons, axes, hat, B presses, sample age (KIT5 15/11: two
    unexplained "B pressed" stops; this tells a real press from a digital-mode stick or a radio glitch)."""
    if not state:
        return "-"
    pressed = [i for i, v in enumerate(state.get("buttons", [])) if v]
    axes = [round(a, 2) for a in state.get("axes", [])]
    presses = state.get("presses", [])
    return (f"name={state.get('name')!r} buttons_down={pressed} axes={axes} ({len(axes)} axes) "
            f"hat={state.get('hats')} B_presses={presses[1] if len(presses) > 1 else '-'} "
            f"age={state.get('sample_age_s', 0):.3f}s connected={state.get('connected')}")


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def _stop_cleanly_on_signals():
    """Ctrl+C, `pkill -INT` and `pkill -TERM` all run the normal shutdown (servos stopped, camera closed).

    A host started in the background (nohup ... &, as 04_start_host.sh --bg does) inherits SIGINT as ignored,
    so without this it could only be killed without cleanup.
    """
    signal.signal(signal.SIGINT, _raise_interrupt)
    signal.signal(signal.SIGTERM, _raise_interrupt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="/dev/ttyAMA0")
    parser.add_argument("--sdk-path", default=None, help="folder containing common/ros_robot_controller_sdk.py")
    parser.add_argument("--calibration-file", default=DEFAULT_CALIBRATION)
    parser.add_argument("--calibrate", action="store_true", help="measure joint ranges by hand and exit")
    parser.add_argument("--no-table", action="store_true",
                        help="with --calibrate: no live min/pos/max table (plain prompts only)")
    parser.add_argument("--mock", action="store_true", help="software board + synthetic camera")
    parser.add_argument("--cameras", default="arm=0", help="name=index_or_path list, e.g. arm=0,front=2")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--move-time-s", type=float, default=0.1)
    parser.add_argument("--max-relative-target", type=float, default=40.0)
    parser.add_argument("--write-changed-joints", action="store_true",
                        help="policy rollout: write only servos whose goal changed (recording keeps full writes)")
    parser.add_argument("--port-zmq-cmd", type=int, default=5555)
    parser.add_argument("--port-zmq-observations", type=int, default=5556)
    parser.add_argument("--gamepad", action="store_true", help="read USB pad on Pi and publish input for PC teleop")
    parser.add_argument("--gamepad-index", type=int, default=0)
    parser.add_argument("--port-zmq-gamepad", type=int, default=5557)
    parser.add_argument("--max-loop-hz", type=float, default=30.0)
    parser.add_argument("--watchdog-ms", type=int, default=500)
    parser.add_argument("--max-incomplete-scans", type=int, default=10,
                        help="consecutive servo scans with a missing reply before the host stops (skipped until then); "
                             "3 stopped a KIT5 recording on 15/11 (base servo, one short dropout), 10 = ~0.33 s")
    parser.add_argument("--duration-s", type=float, default=3600.0)
    parser.add_argument("--idle-exit-s", type=float, default=120.0,
                        help="exit when no PC command arrived for this long (PC closed, cable pulled), so the KIT5 boot "
                             "pad takes the robot back; never during COOLING. 0 = never")
    parser.add_argument("--fault-exit-s", type=float, default=3.0,
                        help="exit this long after a latched stop (B, pad lost, 82 C) so the PC sees the reason first "
                             "and the boot pad then takes the robot back. 0 = stay latched until stopped")
    parser.add_argument("--thermal-mode", choices=("off", "monitor", "guard"), default="off",
                        help="off: no KIT5 thermal thresholds/reads (default); monitor: read only; guard: opt-in legacy cooling")
    parser.add_argument("--temp-warn-c", type=float, default=65.0, help="guard mode only: warning temperature")
    parser.add_argument("--temp-rest-c", type=float, default=75.0,
                        help="COOLING at this temperature (any arm or leg servo): an episode in progress is discarded, "
                             "arm to the rest pose, robot sits, then stands up and goes HOME when cool. 0 = off")
    parser.add_argument("--resume-arm-c", type=float, default=50.0, help="leave COOLING when all arm servos are <= this")
    parser.add_argument("--resume-leg-c", type=float, default=55.0, help="... and all leg servos are <= this")
    parser.add_argument("--temp-stop-c", type=float, default=82.0,
                        help="guard mode only: hold the arm and stop accepting targets (restart needed)")
    parser.add_argument("--rest-pose", default="home",
                        help="COOLING arm pose: home (default, KIT5 15/11), vendor (joystick.py 500,705,90,330) or "
                             "'base,shoulder,elbow,wrist' pulses; the gripper keeps the HOME opening")
    parser.add_argument("--cool-arm", choices=("hold", "unload"), default="hold",
                        help="during COOLING hold the arm in the rest pose (default) or torque it off; check on the "
                             "kit that the arm stays put unloaded before choosing unload")
    parser.add_argument("--sit-lift-mm", type=float, default=70.0,
                        help="COOLING sit: foot tips move up this much relative to the body (body lowered)")
    parser.add_argument("--no-sit", action="store_true", help="COOLING without sitting down (legs stay standing)")
    parser.add_argument("--legs", choices=("stand", "box"), default="stand",
                        help="box: the robot body rests on a fixed stand (KIT5 15/11): leg torque off at start, legs never "
                             "commanded, leg temperatures not watched, COOLING is for the arm only")
    parser.add_argument("--cooling-log", type=Path, default=Path("~/kit5/cooling_log.csv"),
                        help="CSV with one row per rest: trigger, total, arm and leg cooling times")
    parser.add_argument("--grip-squeeze", type=float, default=25.0,
                        help="pulses past the stalled gripper position the servo is asked to press (0 = no limit); "
                             "the acknowledged/recorded action keeps the commanded value")
    parser.add_argument("--no-leg-temps", action="store_true",
                        help="do not read leg servo 1-18 temperatures (they are only read, never commanded)")
    parser.add_argument("--trace", type=Path, default=None,
                        help="CSV per loop: time, read ms, present, received target, goal sent to servos")
    parser.add_argument("--no-home", action="store_true")
    parser.add_argument("--home", default=None,
                        help="start pose 'base,shoulder,elbow,wrist,gripper' pulses (default: look-down pose)")
    parser.add_argument('--home-file',type=Path,default=None,help='measured task_home.json; must match --home if provided')
    parser.add_argument("--no-stand", action="store_true",
                        help="do not put the legs in Hiwonder's standing posture at start-up")
    parser.add_argument("--stand", dest="no_stand", action="store_false",
                        help="explicitly put the legs in Hiwonder's standing posture (default: keep current legs)")
    parser.set_defaults(no_stand=True)
    # KIT5 walk task (opt-in): leg gait channels gait.vx/vy/wz in each command, run by a worker thread.
    parser.add_argument("--gait", action="store_true",
                        help="accept gait.vx/gait.vy/gait.wz in commands and walk with Hiwonder's IK gait (walk task)")
    parser.add_argument("--gait-stride-mm", type=float, default=GaitSteps.stride_mm)
    parser.add_argument("--gait-side-mm", type=float, default=GaitSteps.side_mm)
    parser.add_argument("--gait-turn-deg", type=float, default=GaitSteps.turn_deg)
    parser.add_argument("--gait-fine-fraction", type=float, default=GaitSteps.fine_fraction,
                        help="L1 fine step = normal step x this (default 1/4)")
    parser.add_argument("--gait-speed", type=float, default=GaitSteps.speed_mm_s)
    parser.add_argument("--gait-turn-speed", type=float, default=GaitSteps.turn_speed)
    parser.add_argument("--gait-forward-trim-deg", type=float, default=GaitSteps.forward_trim_deg,
                        help="turn this much (+ left, - right) after every --gait-forward-trim-every forward steps")
    parser.add_argument("--gait-forward-trim-every", type=int, default=GaitSteps.forward_trim_every)
    parser.add_argument("--gait-forward-trim-first", type=int, default=GaitSteps.forward_trim_first)
    args = parser.parse_args(argv)
    # force=True: importing LeRobot (when installed) already configured the root logger.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    _stop_cleanly_on_signals()

    bus = ArmBus(args.port, args.sdk_path, args.mock)
    if args.calibrate:
        bus.connect()
        try:
            calibrate_ranges(bus, args.calibration_file, display=not args.no_table)
        finally:
            bus.close()
        return

    calibration = Path(args.calibration_file).expanduser()
    if calibration.is_file():
        limits = load_limits(calibration)
    elif args.mock:
        limits = dict(MOCK_LIMITS)
    else:
        raise SystemExit(f"No calibration at {calibration}; run with --calibrate first")

    import zmq

    names = parse_cameras(args.cameras)
    home = parse_pose(args.home) if args.home else dict(LOOK_DOWN_HOME)
    if args.home_file and not args.no_home:
        from .home import validate_home
        measured_home = validate_home(json.loads(args.home_file.expanduser().read_text())['home'], limits)
        if args.home and home != measured_home:
            raise ValueError('Pi task_home.json differs from PC HOME; sync with 03_home.sh before running')
        home = measured_home
    squeeze = GripSqueeze(args.grip_squeeze) if args.grip_squeeze > 0 else None
    arm = ArmController(bus, limits, home=home, max_relative=args.max_relative_target, move_time_s=args.move_time_s,
                        squeeze=squeeze, write_changed_only=args.write_changed_joints)
    logging.info("Servo writes: %s", "changed joints only" if args.write_changed_joints else "all joints")
    rest = parse_rest(args.rest_pose, home)
    cameras = {}
    from .setup_contract import runtime_setup, digest
    steps = GaitSteps(args.gait_stride_mm, args.gait_side_mm, args.gait_turn_deg, args.gait_fine_fraction,
                      args.gait_speed, args.gait_turn_speed, args.gait_forward_trim_deg, args.gait_forward_trim_every,
                      args.gait_forward_trim_first)
    setup = runtime_setup(home, limits, args.legs, names, width=args.width,height=args.height,camera_fps=args.fps,
                          grip_squeeze=args.grip_squeeze,move_time_s=args.move_time_s,
                          max_relative_target=args.max_relative_target,thermal_mode=args.thermal_mode,
                          startup_home=not args.no_home,mock=args.mock,
                          calibration_fingerprint=digest(json.loads(calibration.read_text())) if calibration.is_file() else None,
                          gait=steps.describe() if args.gait else None)
    logging.info('SETUP_SIGNATURE %s', digest(setup))
    context = zmq.Context()
    pad = None
    gait = None
    try:
        if args.gamepad:
            pad = PiGamepad(args.gamepad_index)
            pad.start()  # fail before opening UART/moving when no pad is attached
        gate = PadCommandGate() if pad else None
        bus.connect()
        if not args.no_stand:
            stand_up(bus.board)
        if args.gait:
            # Arm loop and gait thread share the UART: every board call goes through one lock.
            bus.board = LockedBoard(bus.board)
            ik = MockIK(step_s=0.3) if args.mock else load_ik(bus.board)
            gait = GaitWorker(ik, steps, watchdog_s=args.watchdog_ms / 1000).start()
            logging.info("Gait channels on: %s", steps.describe())
        if args.mock:
            cameras = {name: SyntheticCamera(args.width, args.height) for name in names}
        else:
            cameras = {name: CvCamera(src, args.width, args.height, args.fps) for name, src in names.items()}
            for cam in cameras.values():
                cam.connect()
        if not args.no_home:
            arm.go_home(should_stop=(lambda: not gate.allow(pad.snapshot())) if pad else None)
        camera_settings={name:cam.settings() if hasattr(cam,'settings') else {'mock':args.mock}
                         for name,cam in cameras.items()}
        logging.info('Camera startup telemetry (not a lock): %s',json.dumps(camera_settings))
        commands = context.socket(zmq.PULL)
        commands.setsockopt(zmq.CONFLATE, 1)
        commands.bind(f"tcp://*:{args.port_zmq_cmd}")
        observations = context.socket(zmq.PUSH)
        observations.setsockopt(zmq.SNDHWM, 2)
        observations.bind(f"tcp://*:{args.port_zmq_observations}")
        pad_socket = None
        if pad:
            pad_socket = context.socket(zmq.PUB)
            pad_socket.setsockopt(zmq.SNDHWM, 1)
            pad_socket.bind(f"tcp://*:{args.port_zmq_gamepad}")
            logging.info("Pi gamepad %s on port %d", pad.snapshot()["name"], args.port_zmq_gamepad)
        logging.info("SpiderPi arm host ready on ports %d/%d, limits %s",
                     args.port_zmq_cmd, args.port_zmq_observations, limits)

        stats, last_cmd, holding = LoopStats(), time.monotonic(), True
        box = args.legs == "box"
        watch_legs = not args.no_leg_temps and not args.mock and not box
        if box:
            if not args.mock:
                unload_legs(bus.board)
            logging.info("Legs mode box: robot on a stand, leg torque off")
        logging.info("Temperature policy: %s (firmware settings unchanged)", args.thermal_mode)
        beeps = heat_beeper(bus.board)
        thermal = ThermalGuard(args.temp_warn_c, args.temp_stop_c, watch_legs=watch_legs,
                               rest_c=args.temp_rest_c or None, resume_arm_c=args.resume_arm_c,
                               resume_leg_c=args.resume_leg_c, on_warn=beeps["warn"], mode=args.thermal_mode)
        legs = None
        if args.thermal_mode == "guard" and not args.no_sit and not box:
            try:
                legs = MockLegs() if args.mock else LegPosture(bus.board, args.sit_lift_mm)
            except Exception:
                logging.exception("Hiwonder leg kinematics unavailable: COOLING keeps the legs standing")
        cooling = CoolingFlow(thermal, arm, legs, rest, home, arm_unload=args.cool_arm == "unload",
                              log_path=args.cooling_log, beep_start=beeps["cooling"], beep_done=beeps["done"])
        stats.extra = lambda: thermal.summary() + (f" | {cooling.state}" if cooling.active else "")
        trace = None
        if args.trace:
            args.trace.expanduser().parent.mkdir(parents=True, exist_ok=True)
            trace = args.trace.expanduser().open("w", buffering=1 << 16)
            trace.write("t,read_ms,failures,holding,allowed,cmd," + ",".join(
                [f"present_{j}" for j in JOINTS] + [f"target_{j}" for j in JOINTS] + [f"goal_{j}" for j in JOINTS]) + "\n")
            logging.info("Tracing every loop to %s (move_time_s=%.3f)", args.trace, args.move_time_s)
        ack, sent = None, None
        fault_logged, fault_at = False, None
        start = time.monotonic()
        while time.monotonic() - start < args.duration_s:
            tick = time.monotonic()
            present = arm.observe()
            read_ms = (time.monotonic() - tick) * 1000
            target = None
            allowed = True
            if pad:
                state = pad.snapshot()
                allowed = gate.allow(state)
                pad_socket.send_json(state)
                if not allowed and not fault_logged:
                    # 04_start_host.sh / ensure_host look for this line to restart a latched host.
                    logging.error("%s; restart the KIT5 host before resuming", gate.fault)
                    logging.error("Pad at the stop: %s | arm pose %s", pad_summary(gate.fault_state or state),
                                  {j: round(present[j]) for j in JOINTS})
                    fault_logged = True
                if not allowed and not holding:
                    arm.hold()
                    holding = True
            was_cooling = cooling.active
            cooling.update(bus)
            if cooling.active:
                allowed, holding = False, True  # the cooling flow owns the arm; PC targets are acknowledged, not applied
            elif was_cooling:
                last_cmd = time.monotonic()
            if thermal.fault:
                if not fault_logged:
                    logging.error("%s; restart the KIT5 host before resuming", thermal.fault)
                    fault_logged = True
                allowed = False
                if not holding:
                    arm.hold()
                    holding = True
            latched = (gate.fault if gate else None) or thermal.fault or (gait.fault if gait else None)
            if gait:
                if latched:
                    gait.halt()  # B, pad lost, 82 C or a gait failure: the legs stop and stand
                elif not allowed:
                    gait.set(None)
            if latched and fault_at is None:
                fault_at = time.monotonic()
            if fault_at is not None and args.fault_exit_s > 0 and time.monotonic() - fault_at > args.fault_exit_s:
                logging.info("Host exits after '%s'; the KIT5 boot pad (if installed) takes the robot back", latched)
                break
            if (args.idle_exit_s > 0 and not cooling.active
                    and time.monotonic() - last_cmd > args.idle_exit_s):
                logging.info("No PC command for %.0f s: host exits; the KIT5 boot pad (if installed) takes the robot "
                             "back", args.idle_exit_s)
                break
            if bus.failures:
                # One serial scan can miss a servo (seen on the kit). Skip the cycle: no command is applied against a
                # reused position and no observation with a reused value is published. Stop if it persists.
                if bus.failures >= args.max_incomplete_scans:
                    raise ConnectionError(f"Position feedback incomplete for {bus.failures} scans; stopping")
                time.sleep(max(1.0 / args.max_loop_hz - (time.monotonic() - tick), 0))
                continue
            try:
                message = commands.recv_string(zmq.NOBLOCK)
                command = json.loads(message)
                sent = None
                if not isinstance(command, dict):
                    raise ValueError("Expected an action object")
                ack = command.get("_command_id")
                if command.get("_beep") and hasattr(bus.board, "set_buzzer"):
                    bus.board.set_buzzer(2400, 0.08, 0.1, int(command["_beep"]))
                if allowed:
                    if command.get("_hold") is True:
                        arm.hold()
                        goals = {j: int(round(present[j])) for j in JOINTS}
                    elif command.get("_move_s"):  # recorder: coordinated rest <-> HOME transit
                        target = parse_action(message)
                        goals = arm.move_to(target, float(command["_move_s"]))
                    else:
                        target = parse_action(message)
                        goals = arm.send(target)
                    sent = {feature(j): goals[j] for j in JOINTS}
                    if gait:  # hold/timed moves never walk
                        plain = not (command.get("_hold") is True or command.get("_move_s"))
                        sent.update(gait.set(command if plain else None))
                    last_cmd, holding = time.monotonic(), command.get('_hold') is True
                elif cooling.active:
                    # Acknowledge with the present pose so the PC loop keeps running and shows COOLING.
                    goals, sent = None, {feature(j): present[j] for j in JOINTS}
                    if gait:
                        sent.update(GAIT_ZERO)
                else:
                    goals, sent = None, None
            except zmq.Again:
                goals = None
            except (ValueError, json.JSONDecodeError) as error:
                logging.error("Rejected command: %s", error)
                goals = None
            if not holding and time.monotonic() - last_cmd > args.watchdog_ms / 1000:
                logging.warning("No command for %d ms: holding the arm in place", args.watchdog_ms)
                arm.hold()
                holding = True

            if trace:
                row = [f"{tick - start:.4f}", f"{read_ms:.1f}", str(bus.failures), str(int(holding)), str(int(allowed)),
                       str(int(goals is not None))]
                row += [f"{present[j]:.0f}" for j in JOINTS]
                row += [f"{target[j]:.1f}" if target else "" for j in JOINTS]
                row += [str(goals[j]) if goals else "" for j in JOINTS]
                trace.write(",".join(row) + "\n")
            header = {"_cams": list(cameras), "_host_time": time.time(), "_holding": holding, "_setup": setup,
                      '_camera_settings':camera_settings,
                      **{feature(j): present[j] for j in JOINTS}}
            if gait:
                header.update(gait.state())
            header["_command_id"], header["_sent"] = ack, sent
            header["_state"] = cooling.state
            hottest = thermal.hottest()
            header["_hottest"] = f"{hottest[0]}={hottest[1]:.0f}C" if hottest else None
            if cooling.active:
                header["_cooling"] = cooling.detail()
            if gate and gate.fault:
                header["_fault"] = gate.fault
            elif thermal.fault:
                header["_fault"] = thermal.fault
            elif gait and gait.fault:
                header["_fault"] = gait.fault
            frames = []
            import cv2

            for cam in cameras.values():
                rgb = cam.render(present) if args.mock else cam.read()
                ok, jpeg = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
                frames.append(jpeg.tobytes() if ok else b"")
            try:
                observations.send_multipart([json.dumps(header).encode()] + frames, flags=zmq.NOBLOCK)
            except zmq.Again:
                pass
            stats.add(time.monotonic() - tick)
            time.sleep(max(1.0 / args.max_loop_hz - (time.monotonic() - tick), 0))
    except KeyboardInterrupt:
        logging.info("Interrupted")
    finally:
        if "trace" in locals() and trace:
            trace.close()
        if gait is not None:
            gait.close()  # legs back to the standing posture before the port closes
        try:
            if bus.connected:
                bus.stop()
        finally:
            bus.close()
            for cam in cameras.values():
                if isinstance(cam, CvCamera):
                    cam.close()
            if pad:
                pad.close()
            context.destroy(linger=0)


if __name__ == "__main__":
    main()
