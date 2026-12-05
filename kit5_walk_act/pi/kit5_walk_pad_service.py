#!/usr/bin/env python3
"""KIT5 walk boot pad (kit5-walk-pad.service): the SpiderPi Pro's boot program for the combined walk + grasp task.

Copy of kit5_arm_act/pi/kit5_pad_service.py (arm task, kit5-pad.service, unchanged) with a walk mode first and the
PC hand-over fixed in every mode. MODE cycles four modes; the buzzer tells which one was entered:

  1 beep, WALK (default at boot): seven buttons only. D-pad up / down = forward / back, left / right = side step,
            L2 / R2 = turn left / right, hold L1 = fine steps (normal step x --gait-fine-fraction, default 1/4).
            The arm goes to HOME, so the camera sees what the recorded policy sees. Sticks and other buttons do nothing.
  2 beeps, XYZ: the arm-task recording control (unchanged): sticks move the gripper tip, R1/R2 open/close, etc.
  3 beeps, legs (vendor style, unchanged): arm to the rest pose; left stick/D-pad walk, L2/R2 turn, START stands.
  4 beeps, joint (unchanged): one arm joint per stick direction.

The step sizes are the walk recorder's (lerobot_robot_spiderpi.gait.GaitSteps), so walking by hand and walking in a
recording feel the same. A PC program that claims the servo bus (host, HOME setup, recorder) gets it in any mode:
the arm-task boot pad's legs mode turned that claim into "cooling: pc claim" and looped forever (19/11/2026).

Carry task (20/11, --carry; default off): boot opens in XYZ (2 beeps) to grasp; START in XYZ = arm to HOME KEEPING the
gripper value, then WALK (1 beep); in WALK, R1 = open the gripper at HOME (release into the basket), turns with the
right stick pushed left / right (L2/R2 unused, so R2 is never confused with R1). WALK entered by
MODE keeps the gripper too (no drop). Without --carry every mode behaves as described above.

Deployed to ~/kit5walk by kit5_walk_act/scripts/01_deploy_pi.sh; installed as kit5-walk-pad.service by
kit5_walk_act/scripts/02_boot_pad.sh --walk (kit5-pad.service disabled, not deleted; --arm switches back).
No camera, no recording, no network ports.
"""
import argparse
import json
import logging
from pathlib import Path
import signal
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
for candidate in (HERE / 'lerobot_robot_spiderpi', HERE.parents[1] / 'plugins/lerobot_robot_spiderpi'):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break
from lerobot_robot_spiderpi.gamepad import PiGamepad, button_profile, pad_rates
from lerobot_robot_spiderpi.hardware import (ArmBus, ArmController, BusClaim, CoolingFlow, GripSqueeze, JOINTS,
                                            LOOK_DOWN_HOME, LegPosture, SERVO_IDS, ThermalGuard, load_limits,
                                            heat_beeper, parse_rest, unload_legs)

DEFAULT_CALIBRATION = str(HERE / 'calibration/spiderpi_kit5.json')  # = host
from lerobot_robot_spiderpi.home import validate_home
from lerobot_robot_spiderpi.gait import GaitSteps

# Copied from Hiwonder joystick.py (button numbers of the two pads it supports).
VENDOR_SHANWAN = {"CROSS": 0, "CIRCLE": 1, "SQUARE": 3, "TRIANGLE": 4, "L1": 6, "R1": 7, "L2": 8, "R2": 9,
                  "SELECT": 10, "START": 11}
VENDOR_DEFAULT = {"TRIANGLE": 0, "CIRCLE": 1, "CROSS": 2, "SQUARE": 3, "L1": 4, "R1": 5, "L2": 6, "R2": 7,
                  "SELECT": 8, "START": 9}
BOOT_FLAG = Path('/dev/shm/kit5_pad_stood')  # tmpfs: cleared at every boot, so a service restart never re-stands
HOME_SECONDS = 1.0
MODES = ('walk', 'xyz', 'legs', 'joint')             # order of the MODE button
BEEPS = {'walk': 1, 'xyz': 2, 'legs': 3, 'joint': 4}  # beeps when a mode is entered (also at boot)
LEG_MODES = ('walk', 'legs')                         # skipped with --legs box (body on a stand)
KNOWN_MODE_BUTTONS = {'USB WIRELESSGAMEPAD': 12}  # pad name (upper case) -> MODE index from --probe
PAD_LIMITS = {'base': (0, 1000), 'shoulder': (125, 875), 'elbow': (0, 1000), 'wrist': (60, 1000),
              'gripper': (200, 700)}  # same bounds as pad_test_kit5


def vendor_map(name):
    return dict(VENDOR_SHANWAN if 'SHANWAN' in name.upper() else VENDOR_DEFAULT)


def load_home(directory, limits=None, first='task_home.json'):
    """Saved HOME checked against the measured calibration ranges (gripper HOME 111 is valid when the calibrated
    gripper range starts at 99; the 200..700 vendor default only applies without calibration). `first`: the carry
    task's own HOME (--home-name carry_home.json) is tried before the arm task's."""
    for name in dict.fromkeys((first, 'task_home.json', 'temporary_home.json')):
        path = Path(directory) / name
        if path.exists():
            try:
                return validate_home(json.loads(path.read_text())['home'], limits), name
            except (ValueError, KeyError, json.JSONDecodeError) as error:
                logging.warning('Ignoring %s: %s', path, error)
    return dict(LOOK_DOWN_HOME), 'built-in look-down pose (run 03_home.sh --default)'


def mode_hint(mode, carry=False):
    """One terminal line per mode entry, so the operator sees what the beeps meant and what to press next."""
    n = BEEPS[mode]
    if carry and mode == 'xyz':
        return (f'XYZ mode ({n} beeps): left stick / D-pad move the gripper, right stick up/down = Z, '
                'R2 close, R1 open. START = arm HOME (grip kept) -> WALK.')
    if carry and mode == 'walk':
        return (f'WALK mode ({n} beep): D-pad up = forward, right stick left/right = turn, R1 = open the gripper. '
                'MODE = back to XYZ.')
    return f'{mode.upper()} mode ({n} beep{"s" if n > 1 else ""})'


def find_mode_button(snapshot, setting='auto'):
    """Index of the MODE button, or None when the pad does not report one."""
    count = len(snapshot['buttons'])
    if setting != 'auto':
        index = int(setting)
        return index if 0 <= index < count else None
    known = KNOWN_MODE_BUTTONS.get(snapshot['name'].strip().upper())
    if known is not None:
        return known if known < count else None
    used = set(vendor_map(snapshot['name']).values()) | set(button_profile(snapshot['name']).values())
    guess = max(used) + 1
    if guess < count:
        logging.warning('MODE button for pad %r guessed as %d; probe it (05_teleop.sh --probe) and set MODE_BUTTON',
                        snapshot['name'], guess)
        return guess
    return None


def beep(board, times):
    buzzer = getattr(board, 'set_buzzer', None)
    if buzzer:
        try:
            buzzer(2400, 0.1, 0.4, times)
        except Exception:
            logging.exception('Buzzer failed')


def arm_to_home(bus, home, seconds=HOME_SECONDS):
    bus.board.bus_servo_set_position(seconds, [[SERVO_IDS[j], home[j]] for j in JOINTS])
    time.sleep(seconds + 0.2)


def cool_down(bus, cooling, should_stop, beep_board=None):
    """Run the overheat flow to the end (arm rest pose, sit, unload, wait cool, stand, HOME). Blocking: no PC here."""
    logging.warning('Cooling: %s', cooling.thermal.hot)
    while not should_stop():
        if cooling.update(bus) == 'ok' and not cooling.active:
            break
        time.sleep(.05)
    if beep_board is not None:
        beep(beep_board, 1)


def pad_motion(snapshot, buttons, deadzone=.15, tilt_buttons=(0, 2)):
    """A real pad motion: stick past the deadzone, D-pad, R1/R2 or Y/A (same rule as the KIT5 recorder)."""
    if any(abs(v) > deadzone for v in snapshot['axes'][:4]):
        return True
    hats = snapshot.get('hats', [])
    if hats and any(hats[0]):
        return True
    pressed = snapshot['buttons']
    return any(0 <= b < len(pressed) and pressed[b] for b in (buttons['open'], buttons['close'], *tilt_buttons))


def carry_gripper(arm, cart=None):
    """The gripper value to keep on the way HOME: what last went to the servo (squeeze-limited), else the command."""
    written = getattr(arm, 'last_written', None) or {}
    if 'gripper' in written:
        return float(written['gripper'])
    return float(cart.gripper) if cart is not None else None


def xyz_mode(pad, arm, kin, home, rest, args, mode_button=None, interrupt=None, beep_fn=None,
             clock=time.monotonic, sleep=time.sleep, carry=False):
    """Mode 1 = the recording control path, run on the Pi without a PC.

    Same code as 05_teleop/06_record: arm_ik.CartesianIntegrator with arm_ik.TELEOP_DEFAULTS (speed, slow factor,
    workspace, pitch schedule + Y/A offset, auto-relax at limits), gamepad.pad_rates (stick/D-pad/Y/A/R1/R2 mapping),
    and the host's ArmController (calibrated limits, 40-pulse step limit, 0.1 s move time, gripper squeeze limit),
    at the recording FPS. Away from HOME (boot/idle rest pose) the first motion moves the arm HOME (pad ignored for
    the transit + settle, beep); idle -> rest pose; START = HOME; B holds the arm. Returns the reason it ended.
    carry=True: START = HOME keeping the gripper value (the block stays gripped) and returns 'carry home' (-> WALK).
    Carry has no manual wrist tilt: the right stick moves Z only (its left/right does nothing) and Y/A are unused;
    the pitch still follows the reach schedule, as in carry recording (_common.sh teleop_flags).
    """
    d = kin.TELEOP_DEFAULTS
    pitch_speed = 0. if carry else d['pitch_speed']
    speed = args.linear_speed or d['linear_speed']
    home_pitch = kin.forward(home)[3]

    def integrator():
        return kin.CartesianIntegrator(
            None, None, arm.limits, d['workspace'], geo=kin.ArmGeometry(*d['link_lengths']), pitch=home_pitch,
            pitch_range=(home_pitch, home_pitch), linear_speed=speed, gripper_speed=d['gripper_speed'],
            slow_factor=d['slow_factor'], start_pulses=home, tilt_range=d['tilt_range'], pitch_speed=pitch_speed,
            pitch_schedule=d['pitch_schedule'], pitch_tau=d['pitch_tau_s'])
    cart = integrator()
    snapshot = pad.snapshot()
    buttons = button_profile(snapshot['name'])
    count = lambda b: snapshot['presses'][b] if b is not None and b < len(snapshot['presses']) else 0  # noqa: E731
    mode_count, stop_count, home_count = count(mode_button), count(buttons['stop']), count(buttons['home'])
    present = arm.observe()
    away = max(abs(present[j] - home[j]) for j in JOINTS) > 20
    period, ready = 1. / args.fps, False
    last = last_motion = clock()
    busy_until = 0.
    tilt_buttons = (-1, -1) if carry else (d['tilt_up_button'], d['tilt_down_button'])
    while True:
        tick = clock()
        snapshot = pad.snapshot()
        if not snapshot['connected']:
            arm.hold()
            return 'pad disconnected'
        if mode_button is not None and count(mode_button) > mode_count:
            arm.hold()
            return 'mode switch'
        reason = interrupt() if interrupt else None
        if reason:
            arm.hold()
            return reason
        pressed, axes = snapshot['buttons'], snapshot['axes']
        if count(buttons['stop']) > stop_count or pressed[buttons['stop']]:
            arm.hold()
            return 'B pressed: arm held'
        hat = tuple(snapshot['hats'][0]) if snapshot.get('hats') else (0, 0)
        dt, last = tick - last, tick
        if not ready:  # release buttons / centre sticks once
            ready = not any(pressed) and not any(hat) and all(abs(v) < d['deadzone'] for v in axes)
            home_count = count(buttons['home'])
        elif tick >= busy_until:
            present = arm.observe()
            moving = pad_motion(snapshot, buttons, d['deadzone'], tilt_buttons)
            if away and carry and count(buttons['home']) > home_count:
                # Carry, START with the arm away from HOME (boot, power-up): HOME keeping the present grip -> WALK.
                # Without this START waited, silent, for a first stick motion (fresh clone run 04/12).
                gripper = float(present['gripper'])
                arm.move_to({**home, 'gripper': gripper}, args.transit_s)
                sleep(args.transit_s + .2)
                logging.info('Carry: START -> arm HOME keeping gripper %.0f -> WALK', gripper)
                return 'carry home'
            if away and moving:
                arm.move_to(home, args.transit_s)
                cart.reset()
                away, busy_until = False, tick + args.transit_s + 1.
                last_motion = busy_until
                if beep_fn: beep_fn(1)
                logging.info('First motion: arm to HOME (pad ignored %.1f s)', args.transit_s + 1.)
            elif count(buttons['home']) > home_count and carry and not away:
                gripper = carry_gripper(arm, cart)
                arm.move_to({**home, 'gripper': gripper}, 1.)
                sleep(1.2)
                logging.info('Carry: START -> arm HOME keeping gripper %.0f -> WALK', gripper)
                return 'carry home'
            elif count(buttons['home']) > home_count:
                home_count = count(buttons['home'])
                arm.move_to(home, 1.)
                cart.reset()
                away, busy_until = False, tick + 1.2
            elif (not away and args.idle_rest_s > 0 and tick - last_motion > args.idle_rest_s
                  and dict(rest) != {j: int(home[j]) for j in JOINTS}):  # REST_POSE=home: nothing to move
                arm.move_to(rest, args.transit_s)
                away, busy_until = True, tick + args.transit_s
                logging.info('Idle %.0f s: arm to the rest pose; move a stick to go back HOME', args.idle_rest_s)
            elif not away:
                if moving:
                    last_motion = tick
                rates = pad_rates(lambda i: axes[i] if i < len(axes) else 0., hat, lambda b: pressed[b], buttons,
                                  axes_map=d['axes'], pitch_axis=d['pitch_axis'], tilt_up=tilt_buttons[0],
                                  tilt_down=tilt_buttons[1], deadzone=d['deadzone'])
                action = cart.step(rates, dt, slow=bool(pressed[buttons['slow']]))
                arm.send({j: action[j + '.pos'] for j in JOINTS})
        sleep(max(0., period - (clock() - tick)))


class Shared:
    """Hands the service's open pad/bus to pad_test_kit5.main without letting it reopen or close them."""

    def __init__(self, target, refresh=None):
        self._target, self._refresh = target, refresh

    def __getattr__(self, name):
        return getattr(self._target, name)

    def start(self):
        pass

    def connect(self):
        if self._refresh:
            self._refresh()

    def close(self):
        pass


def legs_mode(pad, ik, agc, should_stop, mode_button, thermal_check=None):
    """Minimal walking: vendor joystick.py 'move' mode without action groups (MODE replaces the vendor SELECT)."""
    snapshot = pad.snapshot()
    keys = vendor_map(snapshot['name'])
    mode_count = snapshot['presses'][mode_button]
    stand_due = None
    while not should_stop():
        snapshot = pad.snapshot()
        if not snapshot['connected']:
            return 'pad disconnected'
        if snapshot['presses'][mode_button] > mode_count:
            return 'mode switch'
        if thermal_check is not None:
            hot = thermal_check()
            if hot:
                return hot if hot == 'pc claim' else f'cooling: {hot}'  # a PC claim is a hand-over, not heat
        button = lambda key: bool(snapshot['buttons'][keys[key]])
        lx, ly, rx, ry = (snapshot['axes'] + [0.] * 4)[:4]
        hat = tuple(snapshot['hats'][0]) if snapshot['hats'] else (0, 0)
        moved = False
        if button('R2'):
            ik.turn_right(ik.initial_pos, 2, 20, 100, 1); moved = True
        if button('L2'):
            ik.turn_left(ik.initial_pos, 2, 20, 100, 1); moved = True
        if button('START'):
            ik.stand(ik.initial_pos)
        if lx < -.5 or hat == (-1, 0):
            ik.left_move(ik.initial_pos, 2, 50, 80, 1); moved = True
        elif lx > .5 or hat == (1, 0):
            ik.right_move(ik.initial_pos, 2, 50, 80, 1); moved = True
        if ly < -.5 or hat == (0, 1):
            ik.go_forward(ik.initial_pos, 2, 50, 80, 1); moved = True
        elif ly > .5 or hat == (0, -1):
            ik.back(ik.initial_pos, 2, 50, 80, 1); moved = True
        if moved:
            stand_due = time.monotonic() + .1
        elif stand_due is not None and time.monotonic() >= stand_due:
            ik.stand(ik.initial_pos, 500)
            stand_due = None
        time.sleep(.01)
    return 'stopped'


def walk_mode(pad, ik, steps, should_stop, mode_button, thermal_check=None, stand_delay_s=.1, sleep=time.sleep,
              clock=time.monotonic, on_release=None, stick_turn=False, stick_threshold=.5):
    """Mode 1: seven buttons (D-pad, L2, R2, L1). One vendor gait step per loop while held, one axis at a time
    (turn > forward/back > side, as the walk recorder's host); released -> ik.stand(initial_pos). Returns the reason
    it ended ('mode switch', 'pc claim', 'pad disconnected', 'cooling: ...', 'stopped'). on_release (carry task): called
    once per R1 press (open the gripper where it is). stick_turn (carry task): right stick pushed left / right = turn
    left / right (axis 2, as the recorder's turn_axis); L2/R2 and the other stick axes do nothing (R2 sat next to R1).
    Normal forward steps use the host's drift-trim schedule; an idle pause resets the count after
    steps.forward_trim_reset_s, while short pauses keep counting."""
    snapshot = pad.snapshot()
    keys = vendor_map(snapshot['name'])
    mode_count = snapshot['presses'][mode_button] if mode_button is not None else 0
    release_count = snapshot['presses'][keys['R1']]
    stand_due = None
    forward_steps, idle_since = 0, None
    pos = ik.initial_pos
    while not should_stop():
        snapshot = pad.snapshot()
        if not snapshot['connected']:
            return 'pad disconnected'
        if mode_button is not None and snapshot['presses'][mode_button] > mode_count:
            return 'mode switch'
        if thermal_check is not None:
            hot = thermal_check()
            if hot:
                return hot if hot == 'pc claim' else f'cooling: {hot}'
        pressed = snapshot['buttons']
        button = lambda key: bool(pressed[keys[key]])  # noqa: E731
        hx, hy = tuple(snapshot['hats'][0]) if snapshot['hats'] else (0, 0)
        fine = button('L1')
        if stick_turn:
            rx = (list(snapshot['axes']) + [0.] * 4)[2]
            turn_l, turn_r = rx < -stick_threshold, rx > stick_threshold
        else:
            turn_l, turn_r = button('L2'), button('R2')
        if on_release is not None and snapshot['presses'][keys['R1']] > release_count:
            release_count = snapshot['presses'][keys['R1']]
            on_release()
        if turn_l or turn_r or hy or hx:
            if idle_since is not None and clock() - idle_since >= steps.forward_trim_reset_s:
                forward_steps = 0
            idle_since = None
        moved = True
        if turn_l:
            ik.turn_left(pos, 2, steps.size('gait.wz', fine), steps.turn_speed, 1)
        elif turn_r:
            ik.turn_right(pos, 2, steps.size('gait.wz', fine), steps.turn_speed, 1)
        elif hy:
            (ik.go_forward if hy > 0 else ik.back)(pos, 2, steps.size('gait.vx', fine), steps.speed_mm_s, 1)
            if hy > 0 and not fine and steps.forward_trim_deg:
                forward_steps += 1
                if steps.trims_after(forward_steps):
                    trim = steps.forward_trim_deg
                    (ik.turn_left if trim > 0 else ik.turn_right)(pos, 2, abs(trim), steps.turn_speed, 1)
                    logging.info('Forward drift trim: step %d, %s %.2f deg', forward_steps,
                                 'left' if trim > 0 else 'right', abs(trim))
        elif hx:
            (ik.left_move if hx < 0 else ik.right_move)(pos, 2, steps.size('gait.vy', fine), steps.speed_mm_s, 1)
        else:
            moved = False
            if idle_since is None:
                idle_since = clock()
        if moved:
            stand_due = clock() + stand_delay_s
        elif stand_due is not None and clock() >= stand_due:
            ik.stand(pos, 500)
            stand_due = None
        sleep(.01)
    return 'stopped'


def arm_mode(pad, bus, args, run_xyz, control='xyz', mode_button=None, thermal_check=None, limits=None):
    """Arm XYZ or joint control until MODE. In XYZ, a pose the model cannot start from (e.g. after an action
    group) goes HOME first."""
    home, _ = load_home(args.runtime_dir, limits, getattr(args, 'home_name', 'task_home.json'))
    argv = ['--control', control, '--runtime-dir', str(args.runtime_dir), '--duration-s', '1e9',
            '--linear-speed', str(getattr(args, 'linear_speed', None) or 6.), '--sdk-path', args.sdk_path,
            '--port', args.port, '--calibration-file', str(getattr(args, 'calibration_file', '') or '')]
    for attempt in range(2):
        reason = run_xyz(argv, pad_factory=lambda: Shared(pad), bus_factory=lambda *a, **k: Shared(bus, bus.read),
                         vendor_check=False, exit_button=mode_button, thermal_check=thermal_check)
        if control == 'xyz' and attempt == 0 and ('round-trip' in reason or 'outside the test workspace' in reason):
            logging.info('Arm pose not usable for XYZ (%s); moving to HOME', reason)
            arm_to_home(bus, home)
            continue
        return reason
    return reason


def main(argv=None, *, pad_factory=None, bus=None, ik=None, agc=None, run_xyz=None, flag=BOOT_FLAG,
         should_stop=None, claim=None, kin=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sdk-path', default='/home/pi/spiderpi/spiderpi_sdk/common_sdk')
    parser.add_argument('--port', default='/dev/ttyAMA0')
    parser.add_argument('--runtime-dir', type=Path, default=HERE)
    parser.add_argument('--calibration-file', default=DEFAULT_CALIBRATION, help='same file as the recording host')
    parser.add_argument('--start-mode', choices=MODES, default=None, help='default walk; xyz with --carry')
    parser.add_argument('--home-name', default='task_home.json',
                        help='HOME record in --runtime-dir (carry: carry_home.json); falls back to task_home.json')
    parser.add_argument('--carry', action='store_true',
                        help='carry task: start in XYZ, START = HOME keeping the gripper -> WALK, R1 in WALK = open')
    parser.add_argument('--linear-speed', type=float, default=None, help='XYZ cm/s (default arm_ik.TELEOP_DEFAULTS)')
    parser.add_argument('--fps', type=float, default=15., help='XYZ control rate (= recording FPS)')
    parser.add_argument('--grip-squeeze', type=float, default=25., help='as the host: 0 = off')
    parser.add_argument('--transit-s', type=float, default=1.5, help='rest <-> HOME move time')
    parser.add_argument('--mode-button', default='auto', help="pad index of MODE, or 'auto'")
    parser.add_argument('--no-stand', action='store_true', help='do not stand up / move the arm at boot')
    parser.add_argument('--rest-pose', default='home', help='home (default), vendor, or base,shoulder,elbow,wrist')
    parser.add_argument('--idle-rest-s', type=float, default=15., help='XYZ idle -> rest pose (0 = off)')
    parser.add_argument('--thermal-mode', choices=('off', 'monitor', 'guard'), default='off',
                        help='off (default): no KIT5 thermal thresholds/reads; monitor: read only; guard: legacy cooling')
    parser.add_argument('--temp-warn-c', type=float, default=65., help='guard mode only')
    parser.add_argument('--temp-rest-c', type=float, default=75., help='COOLING at this servo temperature (0 = off)')
    parser.add_argument('--resume-arm-c', type=float, default=50.)
    parser.add_argument('--resume-leg-c', type=float, default=55.)
    parser.add_argument('--temp-stop-c', type=float, default=90.,
                        help='guard mode only: latched thermal fault temperature')
    parser.add_argument('--sit-lift-mm', type=float, default=70.)
    parser.add_argument('--cool-arm', choices=('hold', 'unload'), default='hold')
    parser.add_argument('--legs', choices=('stand', 'box'), default='stand',
                        help='box: body on a fixed stand: no stand-up, leg torque off, no legs mode, arm-only cooling')
    defaults = GaitSteps()  # walk mode = the walk recorder's steps (kit5_walk_act/walk.env)
    parser.add_argument('--gait-stride-mm', type=float, default=defaults.stride_mm)
    parser.add_argument('--gait-side-mm', type=float, default=defaults.side_mm)
    parser.add_argument('--gait-turn-deg', type=float, default=defaults.turn_deg)
    parser.add_argument('--gait-fine-fraction', type=float, default=defaults.fine_fraction)
    parser.add_argument('--gait-speed', type=float, default=defaults.speed_mm_s)
    parser.add_argument('--gait-turn-speed', type=float, default=defaults.turn_speed)
    parser.add_argument('--gait-forward-trim-deg', type=float, default=defaults.forward_trim_deg)
    parser.add_argument('--gait-forward-trim-every', type=int, default=defaults.forward_trim_every)
    parser.add_argument('--gait-forward-trim-first', type=int, default=defaults.forward_trim_first)
    args = parser.parse_args(argv)
    if args.start_mode is None:
        args.start_mode = 'xyz' if args.carry else 'walk'
    steps = GaitSteps(args.gait_stride_mm, args.gait_side_mm, args.gait_turn_deg, args.gait_fine_fraction,
                      args.gait_speed, args.gait_turn_speed, args.gait_forward_trim_deg, args.gait_forward_trim_every,
                      args.gait_forward_trim_first)
    box = args.legs == 'box'
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
    logging.info('Temperature policy: %s; legs=%s (firmware settings unchanged)', args.thermal_mode, args.legs)
    if args.thermal_mode == 'guard':
        logging.info('Cooling configuration: arm=%s rest>=%.0fC resume arm<=%.0fC legs<=%.0fC',
                     args.cool_arm, args.temp_rest_c, args.resume_arm_c, args.resume_leg_c)
    stop = threading.Event()
    if should_stop is None:
        def handle(*_): stop.set(); raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, handle)
        signal.signal(signal.SIGINT, handle)
        should_stop = stop.is_set
    if run_xyz is None:
        import pad_test_kit5
        run_xyz = pad_test_kit5.main
    if kin is None:
        import pad_test_kit5
        kin = pad_test_kit5.load_kinematics()  # the teleop's arm_ik.py, deployed beside this file
    claim = claim or BusClaim()
    if bus is None:
        bus = ArmBus(args.port, args.sdk_path, read_retries=3, sdk_read_retries=1, claim=False)  # the bus owner
    while claim.claimed_by() and not should_stop():  # a PC session already holds the bus (service restarted)
        claim.announce('released')
        time.sleep(.5)
    if not bus.connected:
        bus.connect()  # also puts the Hiwonder SDK on sys.path
    claim.announce('starting')
    inject_ik, inject_agc = ik, agc
    try:
        limits = load_limits(Path(args.calibration_file).expanduser())
    except (OSError, ValueError, KeyError) as error:
        logging.warning('No calibration (%s): vendor pulse bounds, not the measured ranges', error)
        limits = dict(PAD_LIMITS)
    hw = argparse.Namespace()

    def build():
        """Objects bound to the open Board; rebuilt after a PC session gave the bus back. HOME is read again too:
        03_home.sh --set runs as such a PC session (KIT5 15/11: the pad kept driving to the old HOME)."""
        hw.home, hw.source = load_home(args.runtime_dir, limits, args.home_name)
        hw.rest = parse_rest(args.rest_pose, hw.home)
        home, rest = hw.home, hw.rest
        if inject_ik is None or inject_agc is None:
            try:
                from common import kinematics
                from common.action_group_controller import ActionGroupController
            except ImportError:
                import kinematics
                from action_group_controller import ActionGroupController
        hw.ik = inject_ik or kinematics.IK(bus.board)
        hw.agc = inject_agc or ActionGroupController(bus.board, action_path='/home/pi/spiderpi/')
        hw.thermal = ThermalGuard(args.temp_warn_c, args.temp_stop_c, watch_legs=not box, rest_c=args.temp_rest_c or None,
                                  resume_arm_c=args.resume_arm_c, resume_leg_c=args.resume_leg_c,
                                  on_warn=heat_beeper(bus.board)["warn"], mode=args.thermal_mode)
        hw.arm = ArmController(bus, limits, home=home, max_relative=40., move_time_s=.1,
                               squeeze=GripSqueeze(args.grip_squeeze) if args.grip_squeeze > 0 else None)
        legs = None
        if box:
            unload_legs(bus.board)
        elif args.thermal_mode == 'guard':
            try:
                legs = LegPosture(bus.board, args.sit_lift_mm, ik=hw.ik)
            except Exception:
                logging.exception('No leg kinematics: COOLING keeps the legs standing')
        hw.cooling = CoolingFlow(hw.thermal, hw.arm, legs, rest, home, arm_unload=args.cool_arm == 'unload',
                                 log_path=args.runtime_dir / 'cooling_log.csv',
                                 beep_start=heat_beeper(bus.board)["cooling"])  # cool_down beeps 1 when done
    build()
    if box:
        logging.info('Legs mode box: robot on a stand, leg torque off; modes XYZ and joints only')
    elif not args.no_stand and not flag.exists():
        logging.info('Boot: legs stand up, arm to the rest pose %s (HOME %s from %s on the first move)',
                     hw.rest, hw.home, hw.source)
        hw.ik.stand(hw.ik.initial_pos, 800)
        time.sleep(1.1)
        arm_to_home(bus, hw.rest, 1.5)
        flag.write_text(str(time.time()))
    claim.announce('driving')

    def interrupt():
        if claim.claimed_by():
            return 'pc claim'
        if hw.thermal.poll(bus):
            raise ConnectionError(hw.thermal.fault)  # systemd restarts the service
        return hw.thermal.hot and f'cooling: {hw.thermal.hot[0]}'

    def hand_over():
        """A PC-started program wants the bus: hold the arm where it is, legs keep standing, close the port, wait
        until it exits (or dies), then take the bus back. No re-stand: the boot flag stays."""
        pid = claim.claimed_by()
        if bus.connected:
            bus.stop()
            bus.close()
        claim.announce('released')
        claim.answer(pid)
        logging.info('Servo bus handed to PC program %s; waiting for it to finish', pid)
        while claim.claimed_by() and not should_stop():
            time.sleep(.5)
        claim.released.unlink(missing_ok=True)
        if should_stop():
            return
        bus.connect()
        build()
        claim.announce('driving')
        logging.info('Servo bus back from the PC program; pad control resumes (HOME %s)', hw.home)
    mode = args.start_mode
    at_home = False  # carry: START in XYZ just put the arm HOME with the block (WALK must not move it)

    def release():
        """Carry, WALK + R1: open the gripper to HOME's value where it is; the arm does not move."""
        logging.info('Carry: R1 -> gripper open (%d)', hw.home['gripper'])
        bus.board.bus_servo_set_position(.5, [[SERVO_IDS['gripper'], int(hw.home['gripper'])]])

    def present_gripper():
        try:
            return bus.read()['gripper']
        except Exception:
            logging.exception('Gripper read failed: WALK entry opens it to HOME')
            return hw.home['gripper']
    if box and mode in LEG_MODES:
        mode = 'xyz'
    entered = False
    try:
        while not should_stop():
            if claim.claimed_by():
                hand_over()
                entered = False
                continue
            try:
                pad = (pad_factory or PiGamepad)()
                pad.start()
            except ConnectionError as error:
                logging.info('Waiting for the pad: %s', error)
                for _ in range(20):  # 2 s, still answering a PC claim at once
                    if should_stop() or claim.claimed_by():
                        break
                    if hw.thermal.poll(bus) is None and hw.thermal.hot:
                        claim.announce('cooling')
                        cool_down(bus, hw.cooling, should_stop, bus.board)
                        claim.announce('driving')
                    time.sleep(.1)
                continue
            handover = False
            try:
                snapshot = pad.snapshot()
                mode_button = find_mode_button(snapshot, args.mode_button)
                if mode_button is None:
                    mode = 'xyz'
                    logging.warning('Pad %s reports no MODE button (%d buttons): XYZ only. Run 05_teleop.sh --probe, '
                                    'press MODE and set MODE_BUTTON.', snapshot['name'], len(snapshot['buttons']))
                else:
                    logging.info('Pad %s: %s mode, MODE = button %d', snapshot['name'], mode, mode_button)
                while not should_stop():
                    if not entered:
                        beep(bus.board, BEEPS[mode])
                        logging.info('%s', mode_hint(mode, args.carry))
                        entered = True
                    if mode == 'walk':
                        if not args.carry:
                            arm_to_home(bus, hw.home, 1.5)  # walk with the camera at HOME, as in the walk recordings
                        elif not at_home:  # carry, WALK by MODE/boot: HOME without opening the gripper
                            arm_to_home(bus, {**hw.home, 'gripper': int(round(present_gripper()))}, 1.5)
                        at_home = False  # after 'carry home' the arm is already HOME with the block
                        reason = walk_mode(pad, hw.ik, steps, should_stop, mode_button, thermal_check=interrupt,
                                           on_release=release if args.carry else None, stick_turn=args.carry)
                    elif mode == 'legs':
                        arm_to_home(bus, hw.rest, 1.5)  # walking with the arm folded: less arm heat, COM back
                        reason = legs_mode(pad, hw.ik, hw.agc, should_stop, mode_button, thermal_check=interrupt)
                    elif mode == 'xyz':
                        reason = xyz_mode(pad, hw.arm, kin, hw.home, hw.rest, args, mode_button, interrupt,
                                          lambda n: beep(bus.board, n), **({'carry': True} if args.carry else {}))
                    else:
                        reason = arm_mode(pad, bus, args, run_xyz, control=mode, mode_button=mode_button,
                                          thermal_check=interrupt, limits=limits)
                    logging.info('%s mode ended: %s', mode, reason)
                    if reason == 'Stopped by signal':  # pad_test_kit5 caught SIGTERM/SIGINT (systemctl stop)
                        raise KeyboardInterrupt
                    if reason == 'pc claim':
                        handover = True
                        break
                    if reason.startswith('cooling'):
                        claim.announce('cooling')  # a PC program asking now waits until the robot stood up again
                        cool_down(bus, hw.cooling, should_stop, bus.board)
                        claim.announce('driving')
                    elif reason == 'carry home':
                        at_home = True
                        mode, entered = 'walk', False
                    elif reason == 'mode switch':
                        mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
                        while box and mode in LEG_MODES:  # on the stand: no walking
                            mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
                        entered = False
                    elif reason.startswith('B pressed'):
                        while pad.snapshot()['buttons'][1] and not should_stop():  # B (index 1 on both pads)
                            time.sleep(.05)
                    elif 'feedback' in reason.lower() or 'servo' in reason.lower():
                        raise ConnectionError(reason)  # systemd restarts the service; no stand-up after a restart
                    else:
                        time.sleep(1)
                        break  # pad lost or stale: reopen it
            finally:
                pad.close()
            if handover:
                hand_over()
                entered = False
    except KeyboardInterrupt:
        pass
    finally:
        if bus.connected:
            bus.stop()
        claim.withdraw()
        logging.info('KIT5 pad service stopped')


if __name__ == '__main__':
    main()
