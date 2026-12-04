"""Operator-facing screens and hints found on a fresh clone run (04/12/2026)."""
import csv
import importlib.util
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WALK = ROOT/'kit5_walk_act'


def test_demo_banner_counts_trials():
    # 11_carry_eval.sh demo runs 09_eval_walk.sh, whose screen (_video_ui.sh) numbers trials with KIT5_VIDEO_*.
    script = (WALK/'scripts/11_carry_eval.sh').read_text()
    assert 'KIT5_VIDEO_TOTAL="$trials"' in script and 'KIT5_VIDEO_INDEX="$i"' in script
    out = subprocess.run(['bash', '-c', f'source "{WALK}/scripts/_video_ui.sh"; vu_banner any'],
                         env={'KIT5_VIDEO_INDEX': '2', 'KIT5_VIDEO_TOTAL': '5', 'KIT5_VIDEO_GROUP': 'demo',
                              'PATH': '/usr/bin:/bin'}, capture_output=True, text=True, check=True).stdout
    assert 'TRIAL 02 / 05   DEMO' in out


def test_recorder_turns_viewer_off_without_display():
    script = (WALK/'scripts/06_record.sh').read_text()
    assert '--display_data="$DISPLAY_DATA"' in script and '--display_data=true' not in script
    assert '-z "${DISPLAY:-}${WAYLAND_DISPLAY:-}"' in script


def test_recording_plan_is_english_and_unchanged_in_content():
    rows = list(csv.DictReader((WALK/'eval/recording_plan_carry.csv').open(encoding='utf-8')))
    assert len(rows) == 50
    assert {r['color'] for r in rows} == {'red', 'green'} and {r['block_offset'] for r in rows} == {'centre'}
    for row in rows:
        assert row['prompt'].startswith(row['color'].upper()+' block · straight · centre of 5×5 cell · '), row
        assert not re.search(r'[ĂăÂâĐđÊêÔôƠơƯưạ-ỹ]|Khối|v4|Luot', row['prompt']), row
    plan = (WALK/'scripts/plan.sh').read_text()
    assert 'Episode {int' in plan and 'Luot' not in plan


def test_failed_session_points_at_its_own_cause():
    script = (WALK/'scripts/06_record.sh').read_text()
    assert "-newer \"$SESSION_MARK\"" in script  # never an older session's host log
    assert 'arm servos stopped answering' in script and 'The Pi could not be reached' in script
    assert 'KIT5_CAPTURE_ERROR.json' in script and 'rm -rf \\"$DATASET_ROOT\\"' in script
    readme = (ROOT/'README.md').read_text()
    for text in ('arm servos stopped answering', 'The last session into <dataset> stopped with an error',
                 'The Pi could not be reached', 'Driver/library version mismatch'):
        assert text in readme


def doctor_summary(cal_exists, cal_valid, home_valid):
    spec = importlib.util.spec_from_file_location('capture_doctor', ROOT/'kit5_arm_act/tools/capture_doctor.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.summary({'imports': {'lerobot': {'ok': True}}, 'pc_recorder_ready': True,
                           'calibration': {'exists': cal_exists, 'valid': cal_valid},
                           'home': {'valid': home_valid, 'exists': False},
                           'ready_for_hardware_teleop': cal_valid and home_valid})


def test_doctor_next_line_on_fresh_install_and_failure():
    fresh = doctor_summary(False, False, False)
    assert '[TODO] Calibration' in fresh and 'TODO is normal before the robot steps' in fresh
    broken = doctor_summary(True, False, False)
    assert '[FAIL] Calibration' in broken and 'fix the FAIL items above' in broken
    assert 'pilot recording' in doctor_summary(True, True, True)


def test_setup_hints_point_at_the_next_readme_step():
    assert 'Next: bash kit5_arm_act/scripts/03_home.sh --default' in (ROOT/'kit5_arm_act/scripts/03_calibrate.sh').read_text()
    find_pi = (ROOT/'kit5_arm_act/scripts/00_find_pi.sh').read_text()
    assert 'IP="${GIVEN:-192.168.149.1}"' in find_pi and 'PI_MAC' not in find_pi and 'kit5-pi-direct' not in find_pi


def test_rest_and_wake_prompts_are_english():
    vietnamese = re.compile(r'[ĂăÂâĐđÊêÔôƠơƯưạ-ỹáàảãéèẻẽíìỉĩóòỏõúùủũýỳỷỹ]|\b(Ke/do|Tiep tuc|Da TAT|Da bat|Enter khi)\b')
    for name in ('kit5_walk_act/scripts/00_rest.sh', 'kit5_arm_act/scripts/00_rest_robot.sh'):
        text = (ROOT/name).read_text()
        assert 'Support the BODY and the ARM' in text, name
        operator_lines = [l for l in text.splitlines() if re.search(r"\b(echo|read)\b", l)]
        assert not [l for l in operator_lines if vietnamese.search(l)], name


def test_readme_shows_expected_results_for_every_step():
    for name, label in (('README.md', '> Expected result:'), ('README.vi.md', '> Kết quả mong đợi:')):
        text = (ROOT/name).read_text()
        assert text.count(label) >= 21, name
        # every quoted final line must exist in the scripts that print it
    sources = '\n'.join(p.read_text(errors='ignore') for p in ROOT.rglob('*') if p.suffix in ('.sh', '.py') and p.is_file())
    for line in ('Clone Pi environment OK', 'lies inside every measured joint range', 'Measured HOME saved on Pi and PC',
                 'Previous boot-pad activity restored after clone setup', 'Boot pad resumed after clone session',
                 'Clone pad test: keep this terminal open', 'Integrity: OK', 'Training snapshot verified',
                 'now the default of 11_carry_eval.sh', 'Torque is OFF on all 23 servos', 'All 23 servos have torque again',
                 'TODO is normal before the robot steps', 'Up to date: PI_HOST=', 'SSH key OK'):
        assert line in sources or line in (ROOT/'README.md').read_text().split('```bash')[1], line
