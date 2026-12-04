"""03_home.sh --default must reach a Pi mode that setup_home.py really accepts (fresh clone 04/12/2026:
`--mode goto` was refused because the rebuilt setup_home.py had lost the fixed-HOME mode)."""
import json
import re
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP_HOME = ROOT/'kit5_arm_act/pi/setup_home.py'
HOME = '499,470,60,240,111'


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def test_every_pi_mode_of_03_home_is_accepted_by_setup_home():
    script = (ROOT/'kit5_arm_act/scripts/03_home.sh').read_text()
    choices = re.search(r"'--mode',choices=\(([^)]*)\)", SETUP_HOME.read_text()).group(1)
    accepted = set(re.findall(r"'([a-z]+)'", choices))
    used = {'set', 'capture', 'camera'} | set(re.findall(r'PI_MODE=([a-z]+)', script))
    assert 'goto' in used
    assert used <= accepted, used - accepted


def test_default_home_goto_saves_home_on_mock_arm(tmp_path):
    calibration = tmp_path/'cal.json'
    ids = dict(base=21, shoulder=22, elbow=23, wrist=24, gripper=25)
    calibration.write_text(json.dumps({j: dict(id=i, drive_mode=0, homing_offset=0,
                                               range_min=90 if j == 'gripper' else 10, range_max=990)
                                       for j, i in ids.items()}))
    result = subprocess.run([sys.executable, str(SETUP_HOME), '--mode', 'goto', '--mock', '--goal', HOME,
                             '--calibration-file', str(calibration), '--directory', str(tmp_path),
                             '--web-port', str(free_port()), '--camera', 'none'],
                            input='\n\n', capture_output=True, text=True, timeout=60, cwd=SETUP_HOME.parent)
    assert result.returncode == 0, result.stdout+result.stderr
    assert '[SAVED HOME]' in result.stdout
    saved = json.loads((tmp_path/'task_home.json').read_text())
    assert ','.join(str(saved['home'][j]) for j in ids) == HOME
