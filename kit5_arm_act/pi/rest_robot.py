#!/usr/bin/env python3
"""Explicit all-servo rest/wake. Run through scripts/00_rest_robot.sh, never beside a controller.

No temperature policy, HOME edit, calibration write or autonomous sit trajectory.
The operator supports the body and arm before unloading or restoring the factory stance.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
for candidate in (HERE/'lerobot_robot_spiderpi', HERE.parents[1]/'plugins/lerobot_robot_spiderpi'):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break

from lerobot_robot_spiderpi.hardware import (
    BusClaim, LegPosture, ROBOT_REST_STATE, _import_board, close_board_port, pid_alive,
)
from lerobot_robot_spiderpi.home import atomic_json

ALL_IDS = tuple(range(1, 19)) + tuple(range(21, 26))
STOOD = Path('/dev/shm/kit5_pad_stood')
PAD_PAUSE = Path('/dev/shm/kit5_rest_pad_pause.json')
if HERE.name.endswith('_clone'):
    PAD_PAUSE = Path('/dev/shm/kit5_clone_rest_pad_pause.json')


def read_all(board, method):
    result = {}
    for sid in ALL_IDS:
        try:
            reply = getattr(board, method)(sid)
            value = float(reply[0]) if reply else None
            result[sid] = value if value is not None and math.isfinite(value) else None
        except Exception:
            result[sid] = None
    return result


def save_state(path, phase, **details):
    value = dict(phase=phase, servo_ids=list(ALL_IDS), at_unix=time.time(), **details)
    atomic_json(path, value)
    return value


def rest_all(board, state_path=ROBOT_REST_STATE, *, supported=False, sleep=time.sleep):
    if not supported:
        raise ValueError('Support the body AND arm before releasing all 23 servos.')
    # Written BEFORE any actuator write. A failed/interrupted operation still
    # blocks ArmBus and service restoration until an explicit supported wake.
    save_state(state_path, 'releasing')
    errors = []
    try:
        board.bus_servo_stop(list(ALL_IDS))
    except Exception as error:
        errors.append(f'stop: {error}')
    for sid in ALL_IDS:
        try:
            board.bus_servo_enable_torque(sid, True)  # inverted SDK: True = OFF
        except Exception as error:
            errors.append(f'{sid}: {error}')
    sleep(.3)
    states = read_all(board, 'bus_servo_read_torque_state')
    bad = [sid for sid, value in states.items() if value != 0]
    result = save_state(state_path, 'release_failed' if bad or errors else 'resting',
                        torque_raw=states, unverified_ids=bad, errors=errors)
    if bad or errors:
        raise RuntimeError('All-servo release not verified; controllers stay paused. '+json.dumps(result))
    return result


def wake_all(board, state_path=ROBOT_REST_STATE, *, supported=False,
             stand=None, stood_path=STOOD, sleep=time.sleep):
    if not supported:
        raise ValueError('Support the body AND arm; clear the leg area before waking.')
    state_path = Path(state_path)
    if not state_path.exists():
        raise ValueError('No all-servo rest state; refusing an unrequested stand-up.')
    current = read_all(board, 'bus_servo_read_position')
    if any(value is None or not 0 <= value <= 1000 for value in current.values()):
        raise RuntimeError('Missing/invalid position feedback; no torque was enabled. '+json.dumps(current))
    # Resolve the vendor IK before any actuation so a missing SDK cannot leave
    # torque enabled merely because importing the stance implementation failed.
    if stand is None:
        stand = LegPosture(board).stand
    save_state(state_path, 'waking', initial_positions=current)
    try:
        # Replace stale goals with the measured pose before loading torque.
        # All motion commands here use that pose, then factory legs only.
        board.bus_servo_set_position(.3, [[sid, int(round(current[sid]))] for sid in ALL_IDS])
        for sid in ALL_IDS:
            board.bus_servo_enable_torque(sid, False)  # inverted SDK: False = ON
        sleep(.4)
        sleep(stand(move_ms=2000))
        states = read_all(board, 'bus_servo_read_torque_state')
        final = read_all(board, 'bus_servo_read_position')
        if any(value != 1 for value in states.values()) or any(
                value is None or not 0 <= value <= 1000 for value in final.values()):
            raise RuntimeError('Wake feedback incomplete: '+json.dumps(dict(torque_raw=states, positions=final)))
        stood_path = Path(stood_path)
        stood_path.write_text('factory stance restored by supported wake\n')
        result = dict(phase='awake', servo_ids=list(ALL_IDS), torque_raw=states, positions=final,
                      home_changed=False, note='Place feet at their marks; START/recorder uses the saved HOME.')
        state_path.unlink()
        return result
    except Exception as error:
        # Do not cut leg torque automatically after a partially successful
        # stand-up. Keep both controller guards; operator still supports it.
        save_state(state_path, 'wake_failed', error=str(error))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('rest', 'wake', 'status'))
    parser.add_argument('--supported', action='store_true')
    parser.add_argument('--sdk-path', default='/home/pi/spiderpi/spiderpi_sdk/common_sdk')
    parser.add_argument('--port', default='/dev/ttyAMA0')
    args = parser.parse_args(argv)
    if args.mode == 'status':
        # File-only: safe even if another process owns the UART.
        print(ROBOT_REST_STATE.read_text() if ROBOT_REST_STATE.exists() else
              json.dumps(dict(phase='no_rest_marker', note='Torque state was not read.')))
        return
    if not args.supported or not PAD_PAUSE.exists():
        raise RuntimeError('Use 00_start_session.sh --rest-all/--wake: pause KitPad and support the robot first.')
    import vendor_mode
    for name in vendor_mode.SERVICES:
        if vendor_mode.status(name).get('ActiveState') not in ('inactive', 'failed'):
            raise RuntimeError('Controller still active: '+name)
    claim = BusClaim()
    board = None
    try:
        owner = claim._read(claim.claim)
        if owner and pid_alive(owner.get('pid')):
            raise RuntimeError('A servo-bus owner is still alive; stop it before rest/wake.')
        claim.acquire()
        board = _import_board(args.sdk_path)(device=args.port)
        board.retry_times = 1
        board.enable_reception(True)
        time.sleep(.3)
        operation = rest_all if args.mode == 'rest' else wake_all
        print(json.dumps(operation(board, supported=True), indent=2))
    finally:
        try:
            if board is not None:
                close_board_port(board)
        except BaseException as error:
            if args.mode == 'wake':
                save_state(ROBOT_REST_STATE, 'wake_close_failed', error=str(error))
            raise
        finally:
            claim.release()


if __name__ == '__main__':
    main()
