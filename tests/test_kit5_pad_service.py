"""KIT5 boot pad (kit5_pad_service.py): stand once per boot, rest pose, MODE switches xyz/legs/joint, cooling."""
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'plugins/lerobot_robot_spiderpi'))
sys.path.insert(0, str(ROOT / 'kit5_arm_act/pi'))
from lerobot_robot_spiderpi.gamepad import PadState
from lerobot_robot_spiderpi.hardware import ArmBus, BusClaim, JOINTS
from lerobot_robot_spiderpi.home import save_home

spec = importlib.util.spec_from_file_location('kit5_pad_service', ROOT / 'kit5_arm_act/pi/kit5_pad_service.py')
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)
HOME = dict(zip(JOINTS, (492, 429, 186, 190, 666)))
SELECT, START, B, MODE = 8, 9, 1, 12  # USB WirelessGamepad (vendor DEFAULT map); MODE = 12 (KIT5 probe 15/11)
REST = dict(base=500, shoulder=705, elbow=90, wrist=330, gripper=HOME['gripper'])


class Pad:
    """Scripted pad: `script` is a list of (seconds, axes, buttons, hat); the last entry holds."""

    def __init__(self, script, buttons=13):
        self.script, self.state, self.buttons = script, PadState(), buttons
        self.stop = threading.Event()

    def start(self):
        self.t0 = time.monotonic()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        while not self.state.snapshot()['connected']: time.sleep(.001)

    def _loop(self):
        while not self.stop.is_set():
            elapsed, total = time.monotonic() - self.t0, 0.
            entry = self.script[-1]
            for item in self.script:
                total += item[0]
                if elapsed < total:
                    entry = item
                    break
            _, axes, pressed, hat = entry
            buttons = [0] * self.buttons
            for b in pressed: buttons[b] = 1
            self.state.update(name='USB WirelessGamepad', axes=axes, buttons=buttons, hats=[hat])
            self.stop.wait(.005)

    def snapshot(self): return self.state.snapshot()

    def close(self): self.stop.set(); self.thread.join(1)


class IK:
    initial_pos = 'initial'

    def __init__(self): self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append(name)


class Agc:
    def __init__(self): self.actions, self.stops = [], 0
    def run_action(self, name): self.actions.append(name)
    def stop_action_group(self): self.stops += 1


def mock_bus(home=HOME):
    bus = ArmBus(mock=True)
    bus.connect()
    bus.board.positions.update({21 + i: float(home[j]) for i, j in enumerate(JOINTS)})
    bus.board.goals = dict(bus.board.positions)
    bus.board.buf_write = lambda *a, **k: None
    sent = []
    original = bus.board.bus_servo_set_position
    bus.board.bus_servo_set_position = lambda d, p: (sent.append((d, p)), original(d, p))
    return bus, sent


NEUTRAL = [0.] * 4


def test_boot_stands_once_and_sends_the_arm_to_the_rest_pose(tmp_path, monkeypatch):
    monkeypatch.setattr(service.time, 'sleep', lambda s: None)
    save_home(tmp_path, HOME)
    bus, sent = mock_bus(dict(HOME, shoulder=700))
    ik, flag = IK(), tmp_path / 'stood'
    stops = iter([True])
    kwargs = dict(bus=bus, ik=ik, agc=Agc(), run_xyz=None, flag=flag, should_stop=lambda: next(stops, True),
                  claim=BusClaim(tmp_path))
    service.main(['--runtime-dir', str(tmp_path), '--rest-pose', 'vendor'], **kwargs)
    assert ik.calls == ['stand'] and flag.exists()
    assert sent == [(1.5, [[21 + i, REST[j]] for i, j in enumerate(JOINTS)])]  # gripper 666 (HOME), never 700
    service.main(['--runtime-dir', str(tmp_path)], **dict(kwargs, should_stop=lambda: True))
    assert ik.calls == ['stand'] and len(sent) == 1  # restart in the same boot: no motion
    # default since 15/11 afternoon: REST_POSE=home (the vendor fold heated the elbow with the new low HOME)
    flag.unlink()
    sent.clear()
    service.main(['--runtime-dir', str(tmp_path)], **dict(kwargs, should_stop=lambda: True))
    assert sent == [(1.5, [[21 + i, HOME[j]] for i, j in enumerate(JOINTS)])]


def test_home_falls_back_to_look_down_pose_when_none_was_measured(tmp_path):
    home, source = service.load_home(tmp_path)
    assert home == service.LOOK_DOWN_HOME and '03_home.sh' in source
    (tmp_path / 'task_home.json').write_text(json.dumps({'home': dict(HOME, gripper=900)}))
    assert service.load_home(tmp_path)[0] == service.LOOK_DOWN_HOME  # invalid file is ignored


def test_legs_mode_is_minimal_vendor_gait_then_stands_and_mode_switches():
    pad = Pad([(.05, NEUTRAL, [], (0, 0)), (.05, [0., -1., 0., 0.], [], (0, 0)), (.2, NEUTRAL, [], (0, 0)),
               (.03, NEUTRAL, [3], (0, 0)), (.1, NEUTRAL, [SELECT], (0, 0)), (.1, NEUTRAL, [], (0, 0)),
               (.05, NEUTRAL, [MODE], (0, 0))])
    pad.start()
    ik, agc = IK(), Agc()
    try:
        reason = service.legs_mode(pad, ik, agc, lambda: time.monotonic() - pad.t0 > 3, MODE)
    finally:
        pad.close()
    assert reason == 'mode switch' and time.monotonic() - pad.t0 >= .52  # SELECT (.43 s) ignored, MODE (.53 s) switches
    assert 'go_forward' in ik.calls and ik.calls[-1] == 'stand'
    assert agc.actions == [] and agc.stops == 0  # minimal: no vendor action groups (SQUARE does nothing)


def test_select_cycles_xyz_legs_joint_xyz_with_1_2_3_beeps_and_systemctl_stop_ends(tmp_path, monkeypatch):
    save_home(tmp_path, HOME)
    bus, _ = mock_bus()
    beeps = []
    bus.board.set_buzzer = lambda freq, on, off, times: beeps.append(times)
    reasons, modes = iter(['mode switch', 'mode switch', 'Stopped by signal']), []
    def run_xyz(argv, **kw):
        assert kw['exit_button'] == MODE and not kw['vendor_check']
        modes.append(argv[argv.index('--control') + 1])
        return next(reasons)
    real_legs = service.legs_mode
    def legs(*a, **k):
        modes.append('legs')
        return 'mode switch'
    def xyz(*a, **k):  # mode 1 = the recording control path (xyz_mode), not pad_test
        modes.append('xyz')
        return next(reasons)
    monkeypatch.setattr(service, 'legs_mode', legs)
    monkeypatch.setattr(service, 'xyz_mode', xyz)
    folds = []
    monkeypatch.setattr(service, 'arm_to_home', lambda bus, pose, seconds=1.: folds.append(pose))
    pad = Pad([(1., NEUTRAL, [], (0, 0))])
    service.main(['--runtime-dir', str(tmp_path), '--no-stand'], pad_factory=lambda: pad, bus=bus, ik=IK(),
                 agc=Agc(), run_xyz=run_xyz, flag=tmp_path / 'stood', should_stop=lambda: False,
                 claim=BusClaim(tmp_path))
    assert modes == ['xyz', 'legs', 'joint', 'xyz']  # XYZ by default at boot
    assert beeps == [1, 2, 3, 1]  # beep count = mode entered: XYZ 1 (also at boot), legs 2, joint 3
    assert folds == [HOME]  # legs mode: arm at the rest pose (REST_POSE=home by default)
    monkeypatch.setattr(service, 'legs_mode', real_legs)


def test_arm_mode_goes_home_first_when_pose_does_not_fit_the_xyz_model(tmp_path, monkeypatch):
    monkeypatch.setattr(service.time, 'sleep', lambda s: None)
    save_home(tmp_path, HOME)
    bus, sent = mock_bus()
    reasons = iter(['Current pose does not round-trip through IK; no XYZ targets sent', 'mode switch'])
    args = service.argparse.Namespace(runtime_dir=tmp_path, linear_speed=6., sdk_path='x', port='y',
                                      idle_rest_s=15., rest_pose='500,705,90,330')
    assert service.arm_mode(Pad([(1., NEUTRAL, [], (0, 0))]), bus, args, lambda argv, **kw: next(reasons),
                            mode_button=MODE) == 'mode switch'
    assert sent[-1][0] == 1.0 and dict((s, p) for s, p in sent[-1][1]) == {21 + i: HOME[j] for i, j in enumerate(JOINTS)}


def test_real_xyz_loop_returns_on_select_keeps_bus_open_and_ignores_an_earlier_b(tmp_path):
    """pad_test_kit5.main with the service's shared pad/bus: earlier B presses must not stop the new run."""
    import pad_test_kit5
    save_home(tmp_path, HOME)
    bus, sent = mock_bus()
    pad = Pad([(.1, NEUTRAL, [B], (0, 0)), (.3, NEUTRAL, [], (0, 0)), (.25, NEUTRAL, [], (0, 1)),
               (.1, NEUTRAL, [SELECT], (0, 0)), (.1, NEUTRAL, [], (0, 0)), (.1, NEUTRAL, [MODE], (0, 0)),
               (1., NEUTRAL, [], (0, 0))])
    pad.start()
    time.sleep(.15)  # B already counted before the arm run starts
    args = service.argparse.Namespace(runtime_dir=tmp_path, linear_speed=6., sdk_path='x', port='y',
                                      idle_rest_s=15., rest_pose='500,705,90,330')
    try:
        reason = service.arm_mode(pad, bus, args, pad_test_kit5.main, mode_button=MODE)
    finally:
        pad.close()
    assert reason == 'mode switch' and time.monotonic() - pad.t0 >= .84  # SELECT (.65 s) ignored, MODE (.85 s) ends it
    assert bus.connected and bus.board is not None  # the service keeps owning the bus
    assert any(d < .5 for d, _ in sent)  # D-pad up produced XYZ targets before SELECT


def test_joint_mode_moves_one_joint_and_returns_on_select(tmp_path):
    import pad_test_kit5
    save_home(tmp_path, HOME)
    bus, sent = mock_bus()
    pad = Pad([(.3, NEUTRAL, [], (0, 0)), (.25, [-1., 0., 0., 0.], [], (0, 0)), (.1, NEUTRAL, [], (0, 0)),
               (.1, NEUTRAL, [MODE], (0, 0)), (1., NEUTRAL, [], (0, 0))])
    pad.start()
    args = service.argparse.Namespace(runtime_dir=tmp_path, linear_speed=6., sdk_path='x', port='y',
                                      idle_rest_s=15., rest_pose='500,705,90,330')
    try:
        assert service.arm_mode(pad, bus, args, pad_test_kit5.main, control='joint', mode_button=MODE) == 'mode switch'
    finally:
        pad.close()
    assert sent and all(len(p) == 1 and p[0][0] == 21 for _, p in sent)  # left stick left = base only (vendor)


def test_mode_button_auto_detection_and_pads_without_mode_stay_in_xyz(tmp_path, monkeypatch):
    state = PadState()
    state.update(name='USB WirelessGamepad', axes=NEUTRAL, buttons=[0] * 12)
    assert service.find_mode_button(state.snapshot()) is None  # this pad's MODE (12) is not among 12 buttons
    state.update(name='USB WirelessGamepad', axes=NEUTRAL, buttons=[0] * 13)
    assert service.find_mode_button(state.snapshot()) == 12  # probed index, not the old guess 10
    assert service.find_mode_button(state.snapshot(), '11') == 11
    state.update(name='Other Pad', axes=NEUTRAL, buttons=[0] * 13)
    assert service.find_mode_button(state.snapshot()) == 10  # unknown pad: first index above the vendor map
    state.update(name='USB WirelessGamepad', axes=NEUTRAL, buttons=[0] * 10)
    assert service.find_mode_button(state.snapshot()) is None  # MODE not reported (analog toggle inside the pad)
    bus, _ = mock_bus()
    calls = []
    def xyz(pad, arm, kin, home, rest, args, mode_button, *a, **k):
        calls.append(('xyz', mode_button))
        return 'Stopped by signal'
    monkeypatch.setattr(service, 'xyz_mode', xyz)
    service.main(['--runtime-dir', str(tmp_path), '--no-stand', '--start-mode', 'legs'],
                 pad_factory=lambda: Pad([(1., NEUTRAL, [], (0, 0))], buttons=10), bus=bus, ik=IK(), agc=Agc(),
                 run_xyz=None, flag=tmp_path / 'stood', should_stop=lambda: False, claim=BusClaim(tmp_path))
    assert calls == [('xyz', None)]


def test_boot_unit_gets_this_checkout_and_mode_button(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location('kit5_vendor_mode2', ROOT / 'kit5_arm_act/pi/vendor_mode.py')
    mode = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mode)
    written = {}
    def run(cmd, **kw):
        if cmd[:2] == ['sudo', 'tee']: written['text'] = kw['input']
        return None
    monkeypatch.setattr(mode.subprocess, 'run', run)
    mode.install_unit('12')
    assert 'kit5_pad_service.py --mode-button 12 --legs stand --cool-arm hold --thermal-mode off\n' in written['text']
    mode.install_unit('12', 'box', 'unload')
    assert 'kit5_pad_service.py --mode-button 12 --legs box --cool-arm unload --thermal-mode off\n' in written['text']
    assert str(mode.HERE) in written['text'] and sys.executable in written['text']
    with pytest.raises(SystemExit):
        mode.install_unit('12; rm -rf /')
    with pytest.raises(SystemExit):
        mode.install_unit('12', 'box', 'unload; reboot')


def test_box_mode_never_stands_unloads_the_legs_and_skips_legs_mode(tmp_path, monkeypatch):
    """Robot body on a fixed stand (KIT5 15/11 afternoon): legs carry nothing; only the arm is driven."""
    save_home(tmp_path, HOME)
    bus, sent = mock_bus()
    torque = []
    bus.board.bus_servo_enable_torque = lambda sid, flag: torque.append((sid, flag))
    ik, modes = IK(), []
    reasons = iter(['mode switch', 'mode switch', 'Stopped by signal'])

    def xyz(*a, **k):
        modes.append('xyz')
        return next(reasons)
    def legs(*a, **k):
        modes.append('legs')
        return 'mode switch'
    def run_xyz(argv, **kw):
        modes.append(argv[argv.index('--control') + 1])
        return next(reasons)
    monkeypatch.setattr(service, 'xyz_mode', xyz)
    monkeypatch.setattr(service, 'legs_mode', legs)
    service.main(['--runtime-dir', str(tmp_path), '--legs', 'box'], pad_factory=lambda: Pad([(1., NEUTRAL, [], (0, 0))]),
                 bus=bus, ik=ik, agc=Agc(), run_xyz=run_xyz, flag=tmp_path / 'stood', should_stop=lambda: False,
                 claim=BusClaim(tmp_path))
    assert ik.calls == [] and not (tmp_path / 'stood').exists()  # no stand-up on the stand
    assert sorted(sid for sid, flag in torque if flag) == list(range(1, 19))  # leg torque off (inverted SDK flag)
    assert modes == ['xyz', 'joint', 'xyz'] and sent == []  # MODE skips legs; nothing sent to any servo


LOW_GRIP_HOME = dict(zip(JOINTS, (499, 470, 60, 240, 111)))  # standing HOME of 17/11, gripper below 200


def calibration(tmp_path):
    ranges = dict(base=(0, 1000), shoulder=(125, 875), elbow=(0, 1000), wrist=(60, 1000), gripper=(99, 655))
    path = tmp_path / 'spiderpi_kit5.json'
    path.write_text(json.dumps({j: dict(id=21 + i, range_min=ranges[j][0], range_max=ranges[j][1])
                                for i, j in enumerate(JOINTS)}))
    return path


def test_saved_home_inside_the_calibrated_gripper_range_is_used_not_the_look_down_fallback(tmp_path):
    (tmp_path / 'task_home.json').write_text(json.dumps({'home': LOW_GRIP_HOME}))
    limits = service.load_limits(calibration(tmp_path))
    assert service.load_home(tmp_path, limits) == (LOW_GRIP_HOME, 'task_home.json')
    assert service.load_home(tmp_path)[0] == service.LOOK_DOWN_HOME  # no calibration: vendor 200..700 still applies
    assert service.load_home(tmp_path, dict(limits, gripper=(120, 655)))[0] == service.LOOK_DOWN_HOME


def test_boot_and_start_target_the_saved_home_when_the_calibration_allows_its_gripper(tmp_path, monkeypatch):
    monkeypatch.setattr(service.time, 'sleep', lambda s: None)
    (tmp_path / 'task_home.json').write_text(json.dumps({'home': LOW_GRIP_HOME}))
    bus, sent = mock_bus(dict(LOW_GRIP_HOME, shoulder=700))
    kwargs = dict(bus=bus, ik=IK(), agc=Agc(), run_xyz=None, flag=tmp_path / 'stood', should_stop=lambda: True,
                  claim=BusClaim(tmp_path))
    service.main(['--runtime-dir', str(tmp_path), '--calibration-file', str(calibration(tmp_path))], **kwargs)
    assert sent == [(1.5, [[21 + i, LOW_GRIP_HOME[j]] for i, j in enumerate(JOINTS)])]  # REST_POSE=home = saved HOME


def test_joint_mode_gets_the_calibration_and_goes_to_the_saved_home(tmp_path, monkeypatch):
    monkeypatch.setattr(service.time, 'sleep', lambda s: None)
    (tmp_path / 'task_home.json').write_text(json.dumps({'home': LOW_GRIP_HOME}))
    cal = calibration(tmp_path)
    bus, sent = mock_bus(dict(LOW_GRIP_HOME, base=300))
    seen = []
    reasons = iter(['Current pose does not round-trip through IK; no XYZ targets sent', 'mode switch'])
    args = service.argparse.Namespace(runtime_dir=tmp_path, linear_speed=6., sdk_path='x', port='y',
                                      calibration_file=str(cal), idle_rest_s=15., rest_pose='home')
    run = lambda argv, **kw: (seen.append(argv), next(reasons))[1]
    assert service.arm_mode(Pad([(1., NEUTRAL, [], (0, 0))]), bus, args, run, mode_button=MODE,
                            limits=service.load_limits(cal)) == 'mode switch'
    assert seen[0][seen[0].index('--calibration-file') + 1] == str(cal)
    assert dict(sent[-1][1]) == {21 + i: LOW_GRIP_HOME[j] for i, j in enumerate(JOINTS)}


def test_pad_test_joint_bounds_follow_the_calibration(tmp_path):
    spec = importlib.util.spec_from_file_location('pad_test_bounds', ROOT / 'kit5_arm_act/pi/pad_test_kit5.py')
    pad_test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pad_test)
    assert pad_test.joint_limits(str(calibration(tmp_path)))['gripper'] == (99, 655)
    assert pad_test.joint_limits('')['gripper'] == (200, 700)
    assert pad_test.joint_limits(str(tmp_path / 'missing.json'))['gripper'] == (200, 700)
