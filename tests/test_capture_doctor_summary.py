import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('capture_doctor_summary', ROOT / 'kit5_arm_act/tools/capture_doctor.py')
doctor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(doctor)


def report():
    return {'imports': {'lerobot': {'ok': True}}, 'pc_recorder_ready': True,
            'calibration': {'exists': False, 'valid': False},
            'home': {'exists': False, 'valid': False}, 'ready_for_hardware_teleop': False}


def test_fresh_install_shows_expected_steps_without_calling_them_failures():
    text = doctor.summary(report())
    assert '[PASS] Python/plugins' in text and text.count('[TODO]') == 2
    assert '[FAIL]' not in text and '[NOT CHECKED]' in text


def test_ready_pc_never_claims_to_have_checked_the_robot():
    item = report()
    item['calibration'].update(exists=True, valid=True)
    item['home'].update(exists=True, valid=True)
    item['ready_for_hardware_teleop'] = True
    text = doctor.summary(item)
    assert text.count('[PASS]') == 3 and '[NOT CHECKED]' in text
    assert 'manual pad/gait check' in text


def test_broken_existing_setup_and_failed_import_are_visible():
    item = report()
    item['imports']['lerobot'] = {'ok': False, 'error': 'missing package'}
    item['pc_recorder_ready'] = False
    item['calibration'].update(exists=True)
    item['home'].update(exists=True, error='invalid HOME')
    text = doctor.summary(item)
    assert text.count('[FAIL]') == 3 and 'missing package' in text
