"""Offline preparation report for the PC recorder. Does not open pad, UART or camera."""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--home-verified', choices=('true', 'false'), required=True)
    parser.add_argument('--home-file',type=Path)
    parser.add_argument('--pad-location', choices=('pi', 'pc'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    imports = {}
    for module in ('lerobot', 'lerobot_robot_spiderpi', 'lerobot_teleoperator_spiderpi', 'zmq', 'cv2', 'av',
                   'lerobot_teleoperator_spiderpi.record', 'lerobot_teleoperator_spiderpi.record_session',
                   'lerobot_robot_spiderpi.home'):
        try:
            value = importlib.import_module(module)
            imports[module] = {'ok': True, 'path': value.__file__}
        except Exception as error:
            imports[module] = {'ok': False, 'error': str(error)}
    calibration = {'exists': args.calibration.is_file(), 'valid': False}
    if calibration['exists']:
        try:
            from lerobot_robot_spiderpi.hardware import load_limits
            calibration['limits'] = load_limits(args.calibration)
            calibration['valid'] = True
        except Exception as error:
            calibration['error'] = str(error)
    pc_ready = all(item['ok'] for item in imports.values())
    home={'valid':False,'path':str(args.home_file)}
    try:
        from lerobot_robot_spiderpi.home import validate_home
        record=json.loads(args.home_file.read_text())
        if not record.get('operator_selected') or record.get('source')!='real_servo_feedback_operator_selected':
            raise ValueError('HOME has not been selected from real feedback')
        home['positions']=validate_home(record['home'],calibration.get('limits'))
        home['valid']=args.home_verified=='true'
    except (OSError,ValueError,TypeError,AttributeError) as error:home['error']=str(error)
    report = {'python': sys.executable, 'lerobot_version': importlib.metadata.version('lerobot'),
              'imports': imports, 'pc_recorder_ready': pc_ready,
              'pad_location': args.pad_location, 'calibration': calibration,
              'home_measured': home['valid'], 'home':home,
              'hardware_checked_by_this_tool': False,
              'ready_for_hardware_teleop': pc_ready and calibration['valid'] and home['valid'],
              'collection_gate': 'Before pilot: verify camera/5 real servo readings and 4/5 successful teleop trials.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('Saved:', args.output)
    if not pc_ready:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
