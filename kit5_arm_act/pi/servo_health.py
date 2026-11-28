#!/usr/bin/env python3
"""Arm health on the Pi: battery, and voltage/temperature/position/torque of servos 21-25, plus legs 1-18.

Legs: temperature, position and the position Hiwonder's standing posture (IK.stand(initial_pos)) asks for, so a leg
servo that carries more of the body (it sags further from its target) shows up. The stand targets are computed by
running the vendor IK against a capture object: nothing is sent to the legs.
Read-only (no motion or torque command) unless --relax is given. Temperature never gates off/monitor.
Exit code 0 = ready, 2 = guard-only start temperature limit, 1 = error (missing temperatures gates guard only).
"""
import argparse
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
for candidate in (HERE / 'lerobot_robot_spiderpi', HERE.parents[1] / 'plugins/lerobot_robot_spiderpi'):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break

IDS = {21: 'base', 22: 'shoulder', 23: 'elbow', 24: 'wrist', 25: 'gripper'}


def first(reply):
    return reply[0] if reply else None


class _Capture:
    """Stands in for the Board: records the leg goals IK.stand would send, sends nothing."""

    def __init__(self):
        self.goals = {}

    def bus_servo_set_position(self, duration, positions):
        for sid, value in positions:
            self.goals[int(sid)] = int(value)

    def __getattr__(self, name):  # any other Board call the IK might make: do nothing
        return lambda *a, **k: None


def stand_targets(ik_factory=None):
    """Leg servo pulses of Hiwonder's standing posture, or {} if the vendor kinematics is not available."""
    capture = _Capture()
    try:
        if ik_factory is None:
            try:
                from common import kinematics
            except ImportError:
                import kinematics
            ik_factory = kinematics.IK
        ik = ik_factory(capture)
        ik.stand(ik.initial_pos, t=1)
    except Exception as error:
        print(f'legs: stand targets unavailable ({error})')
        return {}
    return {sid: v for sid, v in capture.goals.items() if 1 <= sid <= 18}


def leg_report(positions, targets, sag_warn=15):
    """Lines 'leg servo: pos / stand target / difference', marking servos sagging more than sag_warn pulses."""
    lines = []
    for sid in range(1, 19):
        pos, goal = positions.get(sid), targets.get(sid)
        if pos is None:
            lines.append(f'  {sid:2d} pos -')
            continue
        if goal is None:
            lines.append(f'  {sid:2d} pos {pos}')
            continue
        diff = pos - goal
        lines.append(f'  {sid:2d} pos {pos:4d} | stand {goal:4d} | diff {diff:+4d}'
                     + ('  <- carries load?' if abs(diff) > sag_warn else ''))
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk-path', default='/home/pi/spiderpi/spiderpi_sdk/common_sdk')
    parser.add_argument('--port', default='/dev/ttyAMA0')
    parser.add_argument('--thermal-mode', choices=('off','monitor','guard'), default='off',
                        help='off/monitor: telemetry only; guard: opt into the historical start-temperature gate')
    parser.add_argument('--start-max-c', type=float, default=50.0, help='guard only: warmest servo allowed to start a session')
    parser.add_argument('--no-leg-positions', action='store_true', help='skip the leg position/target table')
    parser.add_argument('--sag-warn', type=int, default=15, help='mark leg servos this many pulses off the stand target')
    parser.add_argument('--relax', action='store_true',
                        help='after the readings, torque OFF servos 21-25 so they cool (arm must be supported)')
    args = parser.parse_args(argv)
    sys.path.insert(0, args.sdk_path)
    from common.ros_robot_controller_sdk import Board
    from lerobot_robot_spiderpi.hardware import BusClaim
    claim = BusClaim()
    claim.acquire()  # the KIT5 boot pad holds the arm, closes the port, and takes it back when this exits
    board = Board(device=args.port)
    board.enable_reception()
    time.sleep(0.3)
    try:
        battery = board.get_battery()
        print(f'battery {battery} mV' if battery else 'battery: no reply')
        hottest = None
        for sid, name in IDS.items():
            temp = first(board.bus_servo_read_temp(sid))
            vin = first(board.bus_servo_read_vin(sid))
            pos = first(board.bus_servo_read_position(sid))
            torque = first(board.bus_servo_read_torque_state(sid))
            print(f'{sid} {name:8s} temp {temp} C | vin {vin} mV | pos {pos} | torque {"on" if torque else "off"}')
            if temp is not None and (hottest is None or temp > hottest[0]):
                hottest = (temp, sid, name)
        legs = {sid: first(board.bus_servo_read_temp(sid)) for sid in range(1, 19)}  # read only
        known = {sid: t for sid, t in legs.items() if t is not None}
        if known:
            hot = max(known, key=known.get)
            print('legs 1-18 temp C:', ' '.join(f'{sid}={t}' for sid, t in known.items()))
            if hottest is None or known[hot] > hottest[0]:
                hottest = (known[hot], hot, f'leg{hot}')
        if not args.no_leg_positions:
            positions = {sid: first(board.bus_servo_read_position(sid)) for sid in range(1, 19)}
            print('legs 1-18 position vs standing target (read only; leg k = servos 3k-2..3k):')
            print('\n'.join(leg_report({s: p for s, p in positions.items() if p is not None}, stand_targets(),
                                       args.sag_warn)))
        if args.relax:
            # Hiwonder SDK flag is inverted: bus_servo_enable_torque(id, True) turns torque OFF (KIT5, 2026-11-15).
            for sid in IDS:
                board.bus_servo_enable_torque(sid, True)
            time.sleep(0.2)
            states = {sid: first(board.bus_servo_read_torque_state(sid)) for sid in IDS}
            print('Arm torque released (servo: torque state):', states,
                  '| holding at 66-68 C cools to ~45 C in about 1 min once released')
        if hottest is None and args.thermal_mode=='guard':
            print('No temperature reply from servos 21-25'); return 1
        if args.thermal_mode=='guard' and hottest[0] > args.start_max_c:
            rest = 'sit the robot down or switch it off' if str(hottest[2]).startswith('leg') else 'rest the arm (--rest)'
            print(f'WAIT: servo {hottest[1]} ({hottest[2]}) at {hottest[0]} C > {args.start_max_c:.0f} C: {rest}.')
            return 2
        if battery and battery < 11300:
            print(f'WARNING: battery {battery} mV is low; charge before recording.')
        if hottest:
            print(f'READY: warmest servo {hottest[1]} ({hottest[2]}) at {hottest[0]} C; thermal policy {args.thermal_mode}.')
        else:
            print(f'READY: temperature telemetry unavailable; thermal policy {args.thermal_mode}, no thermal gate.')
        return 0
    finally:
        board.enable_reception(False)
        cancel = getattr(board.port, 'cancel_read', None)
        if cancel:
            cancel()
            time.sleep(0.05)
        board.port.close()
        claim.release()


if __name__ == '__main__':
    sys.exit(main())
