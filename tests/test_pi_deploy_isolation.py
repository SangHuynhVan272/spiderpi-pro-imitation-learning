"""Deployment boundaries without SSH, UART, motors or a running systemd."""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('target,python,robot', [
    ('kit5', '/home/pi/kit5/.venv/bin/python', 'spiderpi_kit5'),
    ('kit5walk', '/home/pi/kit5/.venv/bin/python', 'spiderpi_kit5'),
    ('../kit5walk', '/home/pi/kit5walk_clone/.venv/bin/python', 'spiderpi_kit5'),
    ('kit5walk_clone', '/home/pi/kit5/.venv/bin/python', 'spiderpi_kit5'),
    ('kit5walk_clone', '/home/pi/kit5walk_clone/.venv/bin/python', '../spiderpi_kit5'),
])
def test_guard_rejects_original_paths_before_remote_work(target, python, robot):
    script = f'source {shlex.quote(str(ROOT / "tools/pi_test_target.sh"))}\n'
    script += f'PI_DIR={shlex.quote(target)}\nPI_PYTHON={shlex.quote(python)}\nROBOT_ID={shlex.quote(robot)}\n'
    result = subprocess.run(['bash', '-c', script + 'require_pi_test_target kit5walk_clone'], capture_output=True)
    assert result.returncode == 2


@pytest.mark.parametrize('kit,target', [('kit5_arm_act', 'kit5_clone'), ('kit5_walk_act', 'kit5walk_clone')])
def test_code_only_deploy_never_installs_or_restarts_original_services(tmp_path, kit, target):
    folder = tmp_path / 'scripts'
    folder.mkdir()
    script = folder / '01_deploy_pi.sh'
    script.write_text((ROOT / kit / 'scripts/01_deploy_pi.sh').read_text())
    common = f'''set -euo pipefail
source {shlex.quote(str(ROOT / 'tools/pi_test_target.sh'))}
PI_DIR={target}
PI_PYTHON=/home/pi/{target}/.venv/bin/python
ROBOT_ID=spiderpi_kit5
PI_HOST=pi@test-host
KIT_DIR={shlex.quote(str(tmp_path / 'kit'))}
REPO_DIR={shlex.quote(str(ROOT))}
PLUGINS_DIR={shlex.quote(str(ROOT / 'plugins'))}
MAIN_KIT_DIR={shlex.quote(str(tmp_path / 'arm'))}
CALIB_FILE={shlex.quote(str(tmp_path / 'missing_calibration.json'))}
require_pi() {{ return 0; }}
'''
    (folder / '_common.sh').write_text(common)
    binary = tmp_path / 'bin'
    binary.mkdir()
    trace = tmp_path / 'remote_calls'
    for command in ('ssh', 'rsync'):
        p = binary / command
        p.write_text('#!/bin/sh\nprintf "%s\\0" "$*" >> "$TRACE"\n')
        p.chmod(0o755)
    env = dict(os.environ, PATH=str(binary) + ':' + os.environ['PATH'], TRACE=str(trace))
    result = subprocess.run(['bash', str(script), '--code-only'], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = trace.read_text().split('\0')[:-1]
    assert calls and all(target in call for call in calls)
    assert not any(word in '\n'.join(calls) for word in ('systemctl', '.cache/huggingface', 'pip install', 'kit5-pad.service'))


def helper():
    spec = importlib.util.spec_from_file_location('clone_handoff', ROOT / 'kit5_walk_act/pi/clone_walk_boot.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clone_handoff_cannot_install_or_switch_boot_units(monkeypatch):
    module = helper()
    monkeypatch.setattr(sys, 'argv', ['walk_boot.py', 'install'])
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: pytest.fail('installer contacted systemd'))
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2


def test_handoff_only_restores_units_it_paused(tmp_path, monkeypatch):
    module = helper()
    monkeypatch.setattr(module, 'HERE', tmp_path / 'kit5walk_clone')
    monkeypatch.setattr(module, 'PAUSE', tmp_path / 'pause.json')
    monkeypatch.setattr(module, 'state', lambda unit: {'ActiveState': 'active' if unit == module.PADS[0] else 'inactive'})
    calls = []
    def run(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(stdout='', returncode=1 if args[0] == 'pgrep' else 0)
    monkeypatch.setattr(module.subprocess, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['walk_boot.py', 'pause'])
    module.main()
    assert json.loads(module.PAUSE.read_text()) == [module.PADS[0]]
    monkeypatch.setattr(sys, 'argv', ['walk_boot.py', 'resume'])
    module.main()
    assert ['sudo', '-n', 'systemctl', 'stop', module.PADS[0]] in calls
    assert ['sudo', '-n', 'systemctl', 'start', module.PADS[0]] in calls
    assert not module.PAUSE.exists()
    assert all('enable' not in call and 'daemon-reload' not in call for call in calls)


def test_tampered_handoff_marker_cannot_start_other_services(tmp_path, monkeypatch):
    module = helper()
    monkeypatch.setattr(module, 'HERE', tmp_path / 'kit5walk_clone')
    monkeypatch.setattr(module, 'PAUSE', tmp_path / 'pause.json')
    module.PAUSE.write_text(json.dumps(['unrelated.service']))
    monkeypatch.setattr(sys, 'argv', ['walk_boot.py', 'resume'])
    def run(args, **kwargs):
        assert args[0] == 'pgrep'
        return SimpleNamespace(stdout='', returncode=1)
    monkeypatch.setattr(module.subprocess, 'run', run)
    with pytest.raises(SystemExit, match='Invalid'):
        module.main()


@pytest.mark.parametrize('mode', ['boot-kit5', 'boot-vendor'])
def test_deployed_vendor_helper_cannot_replace_boot_from_clone(tmp_path, monkeypatch, mode):
    spec = importlib.util.spec_from_file_location('clone_vendor', ROOT / 'kit5_arm_act/pi/vendor_mode.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'HERE', tmp_path / 'kit5_clone')
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', mode])
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: pytest.fail('contacted original services'))
    with pytest.raises(SystemExit, match='Clone runtime cannot'):
        module.main()


@pytest.mark.parametrize('mode', ['install', 'arm'])
def test_legacy_walk_installer_refuses_clone_runtime(tmp_path, monkeypatch, mode):
    spec = importlib.util.spec_from_file_location('clone_legacy_boot', ROOT / 'kit5_walk_act/pi/walk_boot.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'HERE', tmp_path / 'kit5walk_clone')
    monkeypatch.setattr(sys, 'argv', ['walk_boot.py', mode])
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: pytest.fail('contacted original services'))
    with pytest.raises(SystemExit, match='Clone runtime cannot'):
        module.main()


def test_arm_setup_restores_the_walk_pad_without_enabling_or_installing_units(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('clone_setup_vendor', ROOT / 'kit5_arm_act/pi/vendor_mode.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'HERE', tmp_path / 'kit5_clone')
    for name in ('PAD_PAUSE', 'REST_PAD_PAUSE', 'REST_STATE', 'STATE'):
        monkeypatch.setattr(module, name, tmp_path / name)
    active = 'kit5-walk-pad.service'
    calls = []
    monkeypatch.setattr(module, 'status', lambda unit: {'ActiveState': 'active' if unit == active else 'inactive'})
    monkeypatch.setattr(module, 'change', lambda *args: calls.append(args))
    monkeypatch.setattr(module, 'kit5_running', lambda: False)
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', 'pause-kitpad'])
    module.main()
    assert json.loads(module.PAD_PAUSE.read_text()) == {'active_units': [active]}
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', 'resume-kitpad'])
    module.main()
    assert calls == [('stop', active), ('start', active)]
    assert not module.PAD_PAUSE.exists()


def test_clone_vendor_restore_refuses_to_guess_service_state(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('clone_restore_vendor', ROOT / 'kit5_arm_act/pi/vendor_mode.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'HERE', tmp_path / 'kit5_clone')
    monkeypatch.setattr(module, 'STATE', tmp_path / 'missing.json')
    monkeypatch.setattr(module, 'REST_STATE', tmp_path / 'not_resting.json')
    monkeypatch.setattr(module, 'status', lambda unit: {'ActiveState': 'inactive'})
    monkeypatch.setattr(module, 'kit5_running', lambda: False)
    monkeypatch.setattr(module, 'change', lambda *args: pytest.fail('started a controller without saved state'))
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', 'restore'])
    with pytest.raises(SystemExit, match='No saved service state'):
        module.main()


def test_resting_robot_cannot_be_resumed_by_recording_cleanup(tmp_path, monkeypatch):
    module = helper()
    monkeypatch.setattr(module, 'HERE', tmp_path / 'kit5walk_clone')
    monkeypatch.setattr(module, 'REST_STATE', tmp_path / 'rest.json')
    module.REST_STATE.write_text('{}')
    monkeypatch.setattr(module, 'PAUSE', tmp_path / 'paused.json')
    module.PAUSE.write_text(json.dumps([module.PADS[0]]))
    monkeypatch.setattr(sys, 'argv', ['walk_boot.py', 'resume'])
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: pytest.fail('contacted controller while resting'))
    with pytest.raises(SystemExit, match='Robot is resting'):
        module.main()
    assert module.PAUSE.exists()


@pytest.mark.parametrize('entry', ['kit5walk_clone', 'kit5walk_clone/.venv', 'kit5walk_clone/calibration'])
def test_deploy_rejects_aliases_into_original_runtime(tmp_path, entry):
    original = tmp_path / 'original'
    original.mkdir()
    alias = tmp_path / entry
    alias.parent.mkdir(parents=True, exist_ok=True)
    alias.symlink_to(original, target_is_directory=True)
    command = f'''source {shlex.quote(str(ROOT / 'tools/pi_test_target.sh'))}
PI_DIR=kit5walk_clone
PI_HOST=ignored
ssh() {{ HOME="$TEST_HOME" bash -c "$2"; }}
verify_remote_test_target
'''
    result = subprocess.run(['bash', '-c', command], env=dict(os.environ, TEST_HOME=str(tmp_path)), capture_output=True, text=True)
    assert result.returncode == 2
    assert 'symlink' in result.stderr
