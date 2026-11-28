"""Pi USB pad -> PC teleop, stop handling, and dataset action provenance."""
import json
import threading
import time
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugins/lerobot_robot_spiderpi'))
from lerobot_robot_spiderpi.gamepad import PadCommandGate, PadState, RemoteGamepad, button_profile


def neutral(state):
    state.update(name='SHANWAN wireless', axes=[0.] * 4, buttons=[0] * 12)
    return state.snapshot()


def test_profiles_match_real_pi_joystick():
    assert button_profile('SHANWAN')['redo'] == 3
    assert button_profile('Generic USB Joystick')['redo'] == 3
    assert button_profile('Generic USB Joystick')['done'] == 8
    assert button_profile('SHANWAN')['done'] == 10
    assert button_profile('SHANWAN')['stop'] == button_profile('other')['stop'] == 1


def test_short_tap_is_preserved_when_button_is_already_released():
    state = PadState()
    neutral(state)
    state.update(name='SHANWAN', axes=[0.] * 4, buttons=[0] * 12, event_presses=[10])
    assert state.snapshot()['buttons'][10] == 0
    assert state.snapshot()['presses'][10] == 1
    neutral(state)
    assert state.snapshot()['presses'][10] == 1


@pytest.mark.parametrize('fault', ['disconnected', 'stale', 'stop'])
def test_host_fault_latches_until_restart(fault):
    state = PadState()
    good = neutral(state)
    bad = json.loads(json.dumps(good))
    if fault == 'disconnected': bad['connected'] = False
    if fault == 'stale': bad['sample_age_s'] = 1.
    if fault == 'stop': bad['buttons'][1] = 1
    if fault == 'short_stop': bad['presses'][1] = 1
    gate = PadCommandGate(hold_s=0.)  # B held long enough (hold rule tested below)
    assert gate.allow(good)
    assert not gate.allow(bad)
    assert not gate.allow(good)  # reconnect/release must never resume movement by itself
    assert gate.fault_state is bad  # logged by the host with the arm pose


def test_b_must_be_held_half_a_second_to_stop_a_brush_is_ignored():
    """KIT5 15/11: two recordings stopped on an unintended B (between the Y/A tilt buttons)."""
    now = [0.]
    gate = PadCommandGate(clock=lambda: now[0])
    good = neutral(PadState())
    brush = json.loads(json.dumps(good))
    brush['buttons'][1] = 1
    brush['presses'][1] = 1  # also a press shorter than one host loop: presses alone no longer stop
    assert gate.allow(brush)
    now[0] += .2
    assert gate.allow(good)  # released after 0.2 s: nothing happens
    now[0] += 1.
    assert gate.allow(brush)
    now[0] += .3
    assert gate.allow(brush)  # held 0.3 s
    now[0] += .25
    assert not gate.allow(brush) and 'B pressed' in gate.fault  # held 0.55 s: stop


@pytest.fixture
def pad_publisher():
    zmq = pytest.importorskip('zmq')
    state, ready, done = PadState(), threading.Event(), threading.Event()
    neutral(state)
    shared = {}

    def worker():
        with zmq.Context() as ctx:
            with ctx.socket(zmq.PUB) as pub:
                pub.linger = 0
                shared['port'] = pub.bind_to_random_port('tcp://127.0.0.1')
                ready.set()
                while not done.wait(.01): pub.send_json(state.snapshot())

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    assert ready.wait(3)
    remote = RemoteGamepad('127.0.0.1', shared['port'], timeout_s=.12)
    remote.connect()
    try:
        yield state, remote
    finally:
        done.set()
        remote.close()
        thread.join(2)


def test_remote_preserves_press_and_does_not_retrigger_held_select(pad_publisher):
    state, remote = pad_publisher
    pressed = [0] * 12
    pressed[10] = 1
    state.update(name='SHANWAN', axes=[0.] * 4, buttons=pressed)
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        remote.poll(20)
        if 10 in remote.new_presses: break
    assert remote.new_presses == {10}
    state.update(name='SHANWAN', axes=[0.] * 4, buttons=pressed)
    time.sleep(.03)
    remote.poll(30)
    assert not remote.new_presses


def test_remote_rejects_stalled_sample_even_if_network_is_alive(pad_publisher):
    _, remote = pad_publisher
    time.sleep(.15)
    with pytest.raises(ConnectionError, match='timed out'):
        remote.poll(20)


def test_remote_rejects_a_restarted_pad_session(pad_publisher):
    state, remote = pad_publisher
    with state.lock: state.value['session'] = 'restarted'
    time.sleep(.03)
    with pytest.raises(ConnectionError, match='restarted'): remote.poll(30)


def test_record_uses_acknowledged_targets_and_restores_wrappers(monkeypatch):
    pytest.importorskip('lerobot')
    from lerobot_teleoperator_spiderpi import record

    requested = {'base.pos': 999.}
    actual = {'base.pos': 540.}
    robot = type('Robot', (), {'send_action': lambda self, action: dict(actual)})()
    original_send = robot.send_action
    original_builder = record.lerobot_record.build_dataset_frame
    rows = []
    monkeypatch.setattr(record.lerobot_record, 'build_dataset_frame',
                        lambda features, values, prefix: rows.append((prefix, dict(values))))
    builder = record.lerobot_record.build_dataset_frame

    def loop(**kwargs):
        kwargs['robot'].send_action(requested)
        record.lerobot_record.build_dataset_frame({}, requested, prefix='action')
        raise KeyboardInterrupt('stop')

    monkeypatch.setattr(record, '_record_loop', loop)
    with pytest.raises(KeyboardInterrupt):
        record._record_loop_with_sent_targets(robot=robot, dataset=object())
    assert rows == [('action', actual)]
    assert robot.send_action == original_send
    assert record.lerobot_record.build_dataset_frame is builder


def test_b_stops_session_without_a_home_target():
    pytest.importorskip('lerobot')
    from lerobot_teleoperator_spiderpi import SpiderPiGamepad, SpiderPiGamepadConfig, episode_events

    class Pad:
        event = type('Event', (), {'pump': staticmethod(lambda: None)})
        def get_axis(self, _): return 0.
        def get_button(self, n): return int(n == 1)

    teleop = SpiderPiGamepad(SpiderPiGamepadConfig())
    teleop.pygame = teleop.joystick = Pad()
    events = {}
    episode_events.attach(events)
    try:
        teleop.get_action()  # B just pressed: a brush must not stop the session (KIT5 15/11)
        assert not events.get('stop_recording')
        teleop.stop_since -= teleop.config.stop_hold_s  # held for 0.5 s
        with pytest.raises(KeyboardInterrupt): teleop.get_action()
        assert events['stop_recording'] and events['rerecord_episode']
        assert not teleop.home_next
    finally:
        episode_events.attach(None)


def test_homing_can_be_cancelled_by_pad_stop():
    from lerobot_robot_spiderpi.hardware import ArmBus, ArmController, MOCK_LIMITS
    bus = ArmBus(mock=True)
    bus.connect()
    try:
        arm = ArmController(bus, MOCK_LIMITS)
        with pytest.raises(ConnectionError, match='cancelled'):
            arm.go_home(seconds=10, should_stop=lambda: True)
        assert bus.board.goals == bus.board.positions
    finally:
        bus.close()


def test_client_returns_the_host_clipped_target(tmp_path):
    pytest.importorskip('lerobot')
    import socket
    import subprocess
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot_robot_spiderpi import SpiderPiArmClient, SpiderPiArmClientConfig

    holders = [socket.socket(), socket.socket()]
    for sock in holders: sock.bind(('127.0.0.1', 0))
    cmd, obs = [sock.getsockname()[1] for sock in holders]
    for sock in holders: sock.close()
    log = (tmp_path / 'host.log').open('w')
    process = subprocess.Popen([sys.executable, '-m', 'lerobot_robot_spiderpi.host', '--mock', '--no-home',
                                '--duration-s=15', '--width=64', '--height=48',
                                f'--port-zmq-cmd={cmd}', f'--port-zmq-observations={obs}'],
                               stdout=log, stderr=subprocess.STDOUT)
    robot = SpiderPiArmClient(SpiderPiArmClientConfig(
        remote_ip='127.0.0.1', port_zmq_cmd=cmd, port_zmq_observations=obs,
        cameras={'arm': OpenCVCameraConfig(index_or_path=0, width=64, height=48, fps=30)},
        calibration_dir=tmp_path / 'calibration'))
    try:
        robot.connect()
        present = robot.get_observation()
        request = {key: value for key, value in present.items() if key.endswith('.pos')}
        request['base.pos'] = 5000.
        acknowledged = robot.send_action(request)
        assert acknowledged['base.pos'] == present['base.pos'] + 40
        assert acknowledged['base.pos'] != request['base.pos']
    finally:
        if robot.is_connected: robot.disconnect()
        process.terminate()
        process.wait(timeout=8)
        log.close()


def test_vendor_restore_preserves_original_state_across_repeated_pause(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location('kit5_vendor_mode', ROOT / 'kit5_arm_act/pi/vendor_mode.py')
    mode = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mode)
    monkeypatch.setattr(mode, 'STATE', tmp_path / 'services.json')
    states = {'joystick.service': 'active', 'spiderpi.service': 'inactive', 'kit5-pad.service': 'inactive'}
    changes = []
    monkeypatch.setattr(mode, 'status', lambda name: {'ActiveState': states[name], 'UnitFileState': 'enabled'})
    def change(verb, name):
        changes.append((verb, name))
        states[name] = 'active' if verb == 'start' else 'inactive'
    monkeypatch.setattr(mode, 'change', change)
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', 'pause'])
    mode.main()
    original = mode.STATE.read_text()
    mode.main()
    assert mode.STATE.read_text() == original
    monkeypatch.setattr(mode.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=1))
    monkeypatch.setattr(sys, 'argv', ['vendor_mode.py', 'restore'])
    mode.main()
    assert states == {'joystick.service': 'active', 'spiderpi.service': 'inactive', 'kit5-pad.service': 'inactive'}
    assert changes[-1] == ('start', 'joystick.service')
    assert ('stop', 'kit5-pad.service') not in changes  # not installed / not running: never stopped
    assert not any(name == 'wifi.service' or verb in ('enable', 'disable') for verb, name in changes)


def _free_ports(n):
    import socket
    holders = [socket.socket() for _ in range(n)]
    for sock in holders: sock.bind(('127.0.0.1', 0))
    ports = [sock.getsockname()[1] for sock in holders]
    for sock in holders: sock.close()
    return ports


@pytest.mark.parametrize('pattern, stops', [([0, 1, 2, 0, 1, 0], False), ([0, 1, 2, 3], True)])
def test_host_skips_brief_incomplete_feedback_and_stops_when_it_persists(tmp_path, monkeypatch, pattern, stops):
    """A missed servo reply was seen on the kit: skip that scan, stop only after --max-incomplete-scans in a row."""
    pytest.importorskip('zmq')
    pytest.importorskip('cv2')
    from lerobot_robot_spiderpi import host
    from lerobot_robot_spiderpi.hardware import ArmBus

    class FlakyBus(ArmBus):
        scans = 0

        def read(self):
            values = super().read()
            if self.last is not None and FlakyBus.scans < len(pattern):
                self.failures = pattern[FlakyBus.scans]
            FlakyBus.scans += 1
            return values

    monkeypatch.setattr(host, 'ArmBus', FlakyBus)
    cmd, obs = _free_ports(2)
    argv = ['--mock', '--no-home', '--duration-s=0.6', '--width=32', '--height=24',
            f'--calibration-file={tmp_path / "none.json"}', f'--port-zmq-cmd={cmd}', f'--port-zmq-observations={obs}',
            '--max-incomplete-scans=3']  # default is 10 since KIT5 15/11; the rule is the same
    if stops:
        with pytest.raises(ConnectionError, match='incomplete for 3 scans'):
            host.main(argv)
    else:
        host.main(argv)
        assert FlakyBus.scans > len(pattern)
