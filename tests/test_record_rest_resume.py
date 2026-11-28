"""23-servo rest/wake and controller handoff; no SSH, UART or robot is used."""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
from lerobot_robot_spiderpi import hardware as hw

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rest = load('rest_review', 'kit5_arm_act/pi/rest_robot.py')


class Board:
    def __init__(self):
        self.calls = []
        self.torque = {sid: 1 for sid in rest.ALL_IDS}
        self.positions = {sid: 500 for sid in rest.ALL_IDS}
        self.fail_sid = None

    def bus_servo_stop(self, ids):
        self.calls.append(('stop', ids))

    def bus_servo_enable_torque(self, sid, inverted):
        self.calls.append(('torque', sid, inverted))
        if sid == self.fail_sid:
            raise OSError('UART fixture failure')
        self.torque[sid] = int(not inverted)

    def bus_servo_read_torque_state(self, sid):
        return [self.torque[sid]] if self.torque[sid] is not None else None

    def bus_servo_read_position(self, sid):
        return [self.positions[sid]] if self.positions[sid] is not None else None

    def bus_servo_set_position(self, duration, positions):
        self.calls.append(('position', duration, positions))


def test_rest_releases_exactly_all_23_and_never_enables_or_changes_a_goal(tmp_path):
    board = Board(); marker = tmp_path/'rest.json'
    result = rest.rest_all(board, marker, supported=True, sleep=lambda _: None)
    assert rest.ALL_IDS == (*range(1, 19), *range(21, 26))
    assert board.calls == [('stop', list(rest.ALL_IDS))] + [('torque', sid, True) for sid in rest.ALL_IDS]
    assert result['phase'] == 'resting' and all(v == 0 for v in result['torque_raw'].values())
    assert marker.exists()


def test_rest_support_precondition_precedes_every_write(tmp_path):
    board = Board(); marker = tmp_path/'rest.json'
    with pytest.raises(ValueError, match='Support'):
        rest.rest_all(board, marker)
    assert not marker.exists() and not board.calls


@pytest.mark.parametrize('failure', ['write', 'read'])
def test_partial_rest_failure_attempts_every_servo_and_keeps_the_guard(tmp_path, failure):
    board = Board(); marker = tmp_path/'rest.json'
    if failure == 'write':
        board.fail_sid = 4
    else:
        board.bus_servo_read_torque_state = lambda sid: None if sid == 4 else [0]
    with pytest.raises(RuntimeError, match='not verified'):
        rest.rest_all(board, marker, supported=True, sleep=lambda _: None)
    assert json.loads(marker.read_text())['phase'] == 'release_failed'
    assert [c[1] for c in board.calls if c[0] == 'torque'] == list(rest.ALL_IDS)


def test_wake_holds_measured_pose_before_loading_torque_and_only_uses_factory_legs(tmp_path):
    board = Board(); marker = tmp_path/'rest.json'; stood = tmp_path/'stood'
    marker.write_text('{}')
    for sid in rest.ALL_IDS:board.torque[sid] = 0
    def stand(**kw):
        assert kw == dict(move_ms=2000)
        assert all(v == 1 for v in board.torque.values())
        assert marker.exists()
        board.calls.append(('factory_stand',))
        return 2.3
    result = rest.wake_all(board, marker, supported=True, stand=stand, stood_path=stood, sleep=lambda _: None)
    assert board.calls[0] == ('position', .3, [[sid, 500] for sid in rest.ALL_IDS])
    assert board.calls[1:-1] == [('torque', sid, False) for sid in rest.ALL_IDS]
    assert board.calls[-1] == ('factory_stand',)
    assert result['home_changed'] is False and stood.exists() and not marker.exists()


@pytest.mark.parametrize('failure', ['no_marker', 'missing_position', 'bad_position', 'unsupported'])
def test_wake_refuses_before_motion_or_torque_if_not_ready(tmp_path, failure):
    board = Board(); marker = tmp_path/'rest.json'
    if failure != 'no_marker':marker.write_text('{}')
    if failure == 'missing_position':board.positions[7] = None
    if failure == 'bad_position':board.positions[7] = float('nan')
    with pytest.raises((ValueError, RuntimeError)):
        rest.wake_all(board, marker, supported=failure != 'unsupported', stand=lambda **_: 0,
                      stood_path=tmp_path/'stood', sleep=lambda _: None)
    assert not board.calls


def test_failed_wake_keeps_guard_and_does_not_cut_loaded_legs(tmp_path):
    board = Board(); marker = tmp_path/'rest.json'; marker.write_text('{}')
    def fail(**kw):raise OSError('factory IK failure')
    with pytest.raises(OSError):
        rest.wake_all(board, marker, supported=True, stand=fail, sleep=lambda _: None)
    assert json.loads(marker.read_text())['phase'] == 'wake_failed'
    assert all(c[2] is False for c in board.calls if c[0] == 'torque')


def test_real_armbus_refuses_rest_before_claim_or_import_but_mock_still_works(tmp_path, monkeypatch):
    marker = tmp_path/'rest.json'; marker.write_text('{}')
    monkeypatch.setattr(hw, 'ROBOT_REST_STATE', marker)
    monkeypatch.setattr(hw, '_import_board', lambda *_: pytest.fail('SDK must not open'))
    bus = hw.ArmBus()
    monkeypatch.setattr(bus.bus_claim, 'acquire', lambda: pytest.fail('Must not claim'))
    with pytest.raises(RuntimeError, match='--wake'):bus.connect()
    mock = hw.ArmBus(mock=True); mock.connect(); mock.close()


def test_rest_cli_refuses_an_existing_live_bus_owner_before_opening_uart(tmp_path, monkeypatch):
    pause = tmp_path/'pause'; pause.write_text('{}')
    monkeypatch.setattr(rest, 'PAD_PAUSE', pause)
    monkeypatch.setitem(sys.modules, 'vendor_mode', NS(SERVICES=['kit5-pad.service'], status=lambda _:dict(ActiveState='inactive')))
    claim = NS(claim=tmp_path/'claim', _read=lambda _:dict(pid=os.getpid()), release=lambda:None,
               acquire=lambda:pytest.fail('Must not replace another live claim'))
    monkeypatch.setattr(rest, 'BusClaim', lambda:claim)
    monkeypatch.setattr(rest, '_import_board', lambda *_:pytest.fail('Must not open UART'))
    with pytest.raises(RuntimeError, match='still alive'):rest.main(['rest', '--supported'])


@pytest.mark.parametrize('seconds',[-1,float('nan'),float('inf')])
def test_invalid_episode_limit_is_rejected_before_robot_or_dataset_open(tmp_path, seconds):
    import inspect
    from lerobot_teleoperator_spiderpi import record_session
    cfg=NS(dataset=NS(video_encoding_batch_size=1,num_episodes=1,root=tmp_path,push_to_hub=False,
                      episode_time_s=seconds),home_timeout_s=25,home_tolerance_pulses=20)
    with pytest.raises(ValueError,match='episode_time_s'):
        inspect.unwrap(record_session.record)(cfg)


def vendor_fixture(tmp_path, monkeypatch):
    vendor = load('rest_vendor_review', 'kit5_arm_act/pi/vendor_mode.py')
    for name in ('PAD_PAUSE', 'REST_PAD_PAUSE', 'REST_STATE', 'STATE', 'STOOD'):
        monkeypatch.setattr(vendor, name, tmp_path/name)
    calls = []
    monkeypatch.setattr(vendor, 'change', lambda *args: calls.append(args))
    monkeypatch.setattr(vendor, 'status', lambda _: dict(ActiveState='inactive'))
    monkeypatch.setattr(vendor, 'kit5_running', lambda: False)
    return vendor, calls


@pytest.mark.parametrize('mode', ['check', 'resume-kitpad', 'restore', 'boot-kit5', 'boot-vendor'])
def test_rest_blocks_controller_enable_and_start(tmp_path, monkeypatch, mode):
    vendor, calls = vendor_fixture(tmp_path, monkeypatch)
    vendor.REST_STATE.write_text('{}')
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', mode])
    with pytest.raises(SystemExit, match='--wake'):vendor.main()
    assert not calls


def test_nested_home_and_rest_pauses_do_not_resume_each_other_early(tmp_path, monkeypatch):
    vendor, calls = vendor_fixture(tmp_path, monkeypatch)
    vendor.PAD_PAUSE.write_text(json.dumps(dict(was_active=True)))
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', 'pause-kitpad', '--pause-reason', 'rest']);vendor.main()
    assert json.loads(vendor.REST_PAD_PAUSE.read_text())['was_active'] is False
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', 'resume-kitpad', '--pause-reason', 'rest']);vendor.main()
    assert not calls and vendor.PAD_PAUSE.exists() and not vendor.REST_PAD_PAUSE.exists()
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', 'resume-kitpad']);vendor.main()
    assert calls == [('start', vendor.KIT5)]


@pytest.mark.parametrize('mode,failure', [('rest','none'), ('wake','none'), ('rest','recorder'), ('wake','command')])
def test_pc_rest_command_order_and_failure_never_resume(tmp_path, mode, failure):
    kit = tmp_path/'kit'; scripts = kit/'scripts'; scripts.mkdir(parents=True)
    events = tmp_path/'events'
    for name in ('00_rest_robot.sh', '01_vendor_mode.sh'):
        shutil.copy(ROOT/'kit5_arm_act/scripts'/name, scripts/name)
    (scripts/'_common.sh').write_text('set -euo pipefail\nKIT_DIR='+shlex.quote(str(kit))+'\n'+
        'PI_HOST=unused\nPI_DIR=kit5\nPI_PYTHON=python3\nSDK_PATH=/unused\nSERIAL_PORT=/unused\n'+
        'host_running() { return 0; }\n')
    (scripts/'04_start_host.sh').write_text('echo STOP_HOST >> "$EVENT_LOG"\n')
    binaries = tmp_path/'bin'; binaries.mkdir()
    for name, source in {
        'pgrep': '#!/usr/bin/env bash\n[[ "$FAILURE" == recorder ]]\n',
        'ssh': '#!/usr/bin/env bash\necho "$*" >> "$EVENT_LOG"\n'+
               '[[ "$*" != *"pgrep -u"* ]] || exit 1\n'+
               '[[ "$FAILURE" != command || "$*" != *"rest_robot.py wake"* ]]\n',
    }.items():
        p = binaries/name; p.write_text(source); p.chmod(0o755)
    env = dict(os.environ, PATH=str(binaries)+os.pathsep+os.environ['PATH'], EVENT_LOG=str(events), FAILURE=failure)
    result = subprocess.run(['bash', str(scripts/'00_rest_robot.sh'), mode], input='\n',
                            capture_output=True, text=True, env=env, timeout=10)
    log = events.read_text() if events.exists() else ''
    if failure == 'recorder':
        assert result.returncode != 0 and not log
    else:
        assert log.index('pause-kitpad --pause-reason rest') < log.index('STOP_HOST') < log.index('rest_robot.py '+mode)
        if failure == 'command':assert result.returncode != 0 and 'resume-kitpad' not in log
        elif mode == 'rest':assert result.returncode == 0 and 'resume-kitpad' not in log
        else:assert result.returncode == 0 and log.index('rest_robot.py wake') < log.index('resume-kitpad')
