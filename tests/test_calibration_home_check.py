import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('kit5_check_calibration_home', ROOT/'kit5_arm_act/tools/check_calibration_home.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

HOME = '499,470,60,240,111'
IDS = {'base': 21, 'shoulder': 22, 'elbow': 23, 'wrist': 24, 'gripper': 25}


def write_calibration(path, ranges):
    path.write_text(json.dumps({joint: {'id': IDS[joint], 'drive_mode': 0, 'homing_offset': 0,
                                        'range_min': low, 'range_max': high}
                                for joint, (low, high) in ranges.items()}))
    return path


def test_reference_ranges_accept_fixed_home(tmp_path, capsys):
    calibration = write_calibration(tmp_path/'cal.json', {'base': (8, 987), 'shoulder': (34, 902), 'elbow': (10, 990),
                                                          'wrist': (49, 877), 'gripper': (99, 655)})
    assert check.main([str(calibration), HOME]) == 0
    assert '[PASS]' in capsys.readouterr().out


def test_gripper_not_fully_opened_is_reported_at_calibration(tmp_path, capsys):
    # Fresh clone 04/12/2026: the gripper MIN stopped at 114, so HOME gripper 111 was refused only at 03_home.sh.
    calibration = write_calibration(tmp_path/'cal.json', {'base': (10, 990), 'shoulder': (40, 904), 'elbow': (10, 735),
                                                          'wrist': (66, 861), 'gripper': (114, 578)})
    assert check.main([str(calibration), HOME]) == 1
    error = capsys.readouterr().err
    assert 'gripper: measured 114..578, HOME needs 111' in error
    assert 'open the gripper fully' in error
    assert 'elbow' not in error and 'wrist' not in error


def test_other_joint_outside_range_names_the_end(tmp_path):
    limits = {'base': (10, 990), 'shoulder': (500, 900), 'elbow': (10, 50), 'wrist': (0, 1000), 'gripper': (99, 655)}
    lines = check.problems(limits, check.parse_home(HOME))
    assert len(lines) == 2
    assert lines[0].startswith('shoulder:') and 'low end' in lines[0]
    assert lines[1].startswith('elbow:') and 'high end' in lines[1]


def test_bad_home_or_missing_file_fails_cleanly(tmp_path, capsys):
    assert check.main([str(tmp_path/'missing.json'), HOME]) == 1
    calibration = write_calibration(tmp_path/'cal.json', {j: (0, 1000) for j in IDS})
    assert check.main([str(calibration), '499,470,60']) == 1
    assert capsys.readouterr().err.count('[FAIL]') == 2
