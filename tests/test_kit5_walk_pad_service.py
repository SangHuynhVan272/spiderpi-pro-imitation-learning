"""KIT5 walk boot pad (kit5_walk_act/pi/kit5_walk_pad_service.py): walk mode first (7 buttons), XYZ / vendor legs /
joints after it with 1-4 beeps, and the PC hand-over in every mode. Mock board, scripted pad, no robot."""
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from test_kit5_pad_service import HOME, MODE, NEUTRAL, START, Agc, Pad, mock_bus  # noqa: E402
from lerobot_robot_spiderpi.gait import GaitSteps, GaitWorker, MockIK, decode  # noqa: E402
from lerobot_robot_spiderpi.hardware import BusClaim  # noqa: E402
from lerobot_robot_spiderpi.home import save_home  # noqa: E402

spec = importlib.util.spec_from_file_location('kit5_walk_pad_service',
                                              ROOT / 'kit5_walk_act/pi/kit5_walk_pad_service.py')
walk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(walk)
L1, L2, R1, R2, Y, A = 4, 6, 5, 7, 0, 2  # USB WirelessGamepad (vendor DEFAULT map)


class IK:
    initial_pos = 'initial'

    def __init__(self): self.calls = []

    def __getattr__(self, name):
        def call(*a, **k):
            self.calls.append((name, a[2] if len(a) > 2 else None))
        return call


def run_walk(script, seconds=1.5, thermal_check=None, steps=GaitSteps()):
    pad = Pad(script)
    pad.start()
    ik = IK()
    try:
        reason = walk.walk_mode(pad, ik, steps, lambda: time.monotonic() - pad.t0 > seconds, MODE,
                                thermal_check=thermal_check)
    finally:
        pad.close()
    return reason, ik.calls


def test_walk_mode_seven_buttons_normal_and_fine_steps_then_stands():
    reason, calls = run_walk([(.05, NEUTRAL, [], (0, 0)),
                              (.04, NEUTRAL, [], (0, 1)),            # D-pad up: forward 50 mm
                              (.04, NEUTRAL, [L1], (-1, 0)),         # L1 + left: side step left 12.5 mm
                              (.04, NEUTRAL, [R2], (0, 0)),          # R2: turn right 10 deg
                              (.04, NEUTRAL, [L1, L2], (0, 0)),      # L1 + L2: turn left 2.5 deg
                              (.04, NEUTRAL, [], (0, -1)),           # D-pad down: back
                              (.3, NEUTRAL, [], (0, 0)),             # released: stand
                              (.05, NEUTRAL, [MODE], (0, 0))])
    names = [c[0] for c in calls]
    assert reason == 'mode switch'
    assert ('go_forward', 50.0) in calls and ('left_move', 12.5) in calls and ('turn_right', 10.0) in calls
    assert ('turn_left', 2.5) in calls and 'back' in names and names[-1] == 'stand'


def test_walk_mode_ignores_sticks_and_other_buttons():
    reason, calls = run_walk([(.3, [-1., -1., 1., 1.], [R1, Y, A, START], (0, 0)), (.05, NEUTRAL, [MODE], (0, 0))])
    assert reason == 'mode switch' and calls == []


def test_walk_mode_hands_over_on_a_pc_claim_not_cooling():
    reason, calls = run_walk([(1., NEUTRAL, [], (0, 1))], thermal_check=lambda: 'pc claim')
    assert reason == 'pc claim' and calls == []


def gait_traces(frames, steps):
    """Feed the same timed pad intent to the boot pad and recorder host, without threads or hardware."""
    class ScriptedPad:
        index, now = 0, 0.

        def snapshot(self):
            command, _ = frames[self.index]
            step = decode(command)
            buttons = [False] * 13
            buttons[L1] = bool(step and step[2])
            return dict(name='USB WirelessGamepad', connected=True, buttons=buttons, presses=[0] * 13,
                        axes=[0., 0., -command.get('gait.wz', 0.), 0.],
                        hats=[(-command.get('gait.vy', 0.), command.get('gait.vx', 0.))])

        def advance(self, _):
            self.now += frames[self.index][1]
            self.index += 1

    pad, boot_ik = ScriptedPad(), MockIK()
    walk.walk_mode(pad, boot_ik, steps, lambda: pad.index == len(frames), MODE, stick_turn=True,
                   sleep=pad.advance, clock=lambda: pad.now)
    now = 0.
    host_ik = MockIK()
    host = GaitWorker(host_ik, steps, clock=lambda: now, sleep=lambda _: None)
    moved = None
    for command, duration in frames:
        host.set(command)
        moved = host.step_once(moved)
        now += duration
    return ([call for call in boot_ik.calls if call[0] != 'stand'],
            [call for call in host_ik.calls if call[0] != 'stand'])


@pytest.mark.parametrize('trim', [-2.5, 2.5, 0.])
@pytest.mark.parametrize('first', [0, 2])
def test_boot_drift_trim_matches_host_for_nine_forward_steps(trim, first):
    steps = GaitSteps(stride_mm=51, forward_trim_deg=trim, forward_trim_every=3, forward_trim_first=first)
    boot, host = gait_traces([({'gait.vx': 1.}, .01)] * 9, steps)
    assert boot == host
    if trim == -2.5 and first == 2:
        forward = 0
        after = []
        for name, _ in boot:
            if name == 'go_forward': forward += 1
            if name == 'turn_right': after.append(forward)
        assert after == [2, 5, 8]


def test_boot_drift_trim_matches_host_across_pauses_and_other_moves():
    steps = GaitSteps(stride_mm=51, forward_trim_deg=-2.5, forward_trim_every=3, forward_trim_first=2)
    forward = ({'gait.vx': 1.}, .01)
    frames = ([forward] * 2 + [({'gait.vx': .5}, .01), ({'gait.vx': -1.}, .01),
                              ({'gait.vy': 1.}, .01), ({'gait.wz': 1.}, .01), ({}, .5)]
              + [forward] * 3 + [({}, 2.)] + [forward] * 9)
    boot, host = gait_traces(frames, steps)
    assert boot == host
    assert sum(name == 'turn_right' for name, _ in boot) == 5


def test_legs_mode_pc_claim_is_a_hand_over_not_cooling():
    pad = Pad([(1., NEUTRAL, [], (0, 0))])
    pad.start()
    try:
        reason = walk.legs_mode(pad, IK(), Agc(), lambda: time.monotonic() - pad.t0 > 1, MODE,
                                thermal_check=lambda: 'pc claim')
        heat = walk.legs_mode(pad, IK(), Agc(), lambda: time.monotonic() - pad.t0 > 1, MODE,
                              thermal_check=lambda: 'shoulder=78C')
    finally:
        pad.close()
    assert reason == 'pc claim' and heat == 'cooling: shoulder=78C'


def test_mode_cycles_walk_xyz_legs_joint_walk_with_1_2_3_4_beeps(tmp_path, monkeypatch):
    save_home(tmp_path, HOME)
    bus, _ = mock_bus()
    beeps, modes = [], []
    bus.board.set_buzzer = lambda freq, on, off, times: beeps.append(times)
    reasons = iter(['mode switch', 'mode switch', 'mode switch', 'mode switch', 'Stopped by signal'])

    def mode(name):
        def run(*a, **k):
            modes.append(name if name != 'arm' else a[3] if len(a) > 3 else k.get('control'))
            return next(reasons)
        return run
    monkeypatch.setattr(walk, 'walk_mode', mode('walk'))
    monkeypatch.setattr(walk, 'xyz_mode', mode('xyz'))
    monkeypatch.setattr(walk, 'legs_mode', mode('legs'))
    monkeypatch.setattr(walk, 'arm_mode', lambda *a, control='xyz', **k: (modes.append(control), next(reasons))[1])
    arm_moves = []
    monkeypatch.setattr(walk, 'arm_to_home', lambda bus, pose, seconds=1.: arm_moves.append(pose))
    pad = Pad([(1., NEUTRAL, [], (0, 0))])
    walk.main(['--runtime-dir', str(tmp_path), '--no-stand'], pad_factory=lambda: pad, bus=bus, ik=IK(), agc=Agc(),
              run_xyz=lambda *a, **k: 'x', flag=tmp_path / 'stood', should_stop=lambda: False,
              claim=BusClaim(tmp_path))
    assert modes == ['walk', 'xyz', 'legs', 'joint', 'walk']  # WALK at boot, MODE cycles four modes
    assert beeps == [1, 2, 3, 4, 1]
    assert arm_moves == [HOME, HOME, HOME]  # walk: arm to HOME (camera view); legs: rest pose (= HOME by default)


def test_a_pc_claim_in_legs_mode_releases_the_bus_without_cooling(tmp_path, monkeypatch):
    """The 19/11 freeze: legs mode + PC host claim looped 'cooling: pc claim' forever. Now the bus is handed over."""
    save_home(tmp_path, HOME)
    bus, _ = mock_bus()
    claim = BusClaim(tmp_path)
    pc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])  # stands in for the PC host
    cooled, stop_at = [], [None]
    monkeypatch.setattr(walk, 'cool_down', lambda *a, **k: cooled.append(1))
    monkeypatch.setattr(walk, 'arm_to_home', lambda *a, **k: None)
    claimed = []

    def legs(pad, ik, agc, should_stop, mode_button, thermal_check=None):
        if not claimed:  # the PC host asks for the bus while the pad is in legs mode
            (tmp_path / 'kit5_bus_claim').write_text(json.dumps(dict(pid=pc.pid, at=time.time())))
            claimed.append(1)
        return walk.__dict__['_real_legs'](pad, ik, agc, should_stop, mode_button, thermal_check)
    walk._real_legs = walk.legs_mode
    monkeypatch.setattr(walk, 'legs_mode', legs)

    answered = []

    def should_stop():
        path = tmp_path / 'kit5_bus_released'
        if path.exists() and stop_at[0] is None:
            answered.append(json.loads(path.read_text())['pid'])
            stop_at[0] = time.monotonic()
        return stop_at[0] is not None or time.monotonic() - start > 5
    pad = Pad([(5., NEUTRAL, [], (0, 0))])
    start = time.monotonic()
    try:
        walk.main(['--runtime-dir', str(tmp_path), '--no-stand', '--start-mode', 'legs'], pad_factory=lambda: pad,
                  bus=bus, ik=IK(), agc=Agc(), run_xyz=lambda *a, **k: 'x', flag=tmp_path / 'stood',
                  should_stop=should_stop, claim=claim)
    finally:
        pc.kill()
    assert answered == [pc.pid]  # the pad answered the PC claim
    assert cooled == [] and stop_at[0] - start < 3


def test_box_mode_skips_both_leg_modes(tmp_path, monkeypatch):
    save_home(tmp_path, HOME)
    bus, _ = mock_bus()
    modes, reasons = [], iter(['mode switch', 'mode switch', 'Stopped by signal'])
    monkeypatch.setattr(walk, 'walk_mode', lambda *a, **k: (modes.append('walk'), next(reasons))[1])
    monkeypatch.setattr(walk, 'legs_mode', lambda *a, **k: (modes.append('legs'), next(reasons))[1])
    monkeypatch.setattr(walk, 'xyz_mode', lambda *a, **k: (modes.append('xyz'), next(reasons))[1])
    monkeypatch.setattr(walk, 'arm_mode', lambda *a, control='xyz', **k: (modes.append(control), next(reasons))[1])
    monkeypatch.setattr(walk, 'unload_legs', lambda board: None)
    pad = Pad([(1., NEUTRAL, [], (0, 0))])
    walk.main(['--runtime-dir', str(tmp_path), '--no-stand', '--legs', 'box'], pad_factory=lambda: pad, bus=bus,
              ik=IK(), agc=Agc(), run_xyz=lambda *a, **k: 'x', flag=tmp_path / 'stood', should_stop=lambda: False,
              claim=BusClaim(tmp_path))
    assert modes == ['xyz', 'joint', 'xyz']


def test_walk_boot_install_renders_the_unit_and_switches_services(tmp_path, monkeypatch):
    spec2 = importlib.util.spec_from_file_location('walk_boot', ROOT / 'kit5_walk_act/pi/walk_boot.py')
    boot = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(boot)
    (tmp_path / boot.WALK).write_text((ROOT / 'kit5_walk_act/pi' / boot.WALK).read_text())
    monkeypatch.setattr(boot, 'HERE', tmp_path)
    monkeypatch.setattr(boot, 'host_running', lambda: False)
    commands = []
    monkeypatch.setattr(boot.subprocess, 'run', lambda cmd, **k: commands.append(cmd) or
                        subprocess.CompletedProcess(cmd, 0, stdout=''))
    monkeypatch.setattr(sys, 'argv', ['walk_boot.py', 'install', '--args', '--mode-button 12 --gait-fine-fraction 0.5'])
    boot.main()
    rendered = (tmp_path / (boot.WALK + '.rendered')).read_text()
    assert 'kit5_walk_pad_service.py --mode-button 12 --gait-fine-fraction 0.5' in rendered and '@ARGS@' not in rendered
    assert ['sudo', 'systemctl', 'disable', '--now', boot.ARM] in commands
    assert ['sudo', 'systemctl', 'enable', boot.WALK] in commands and ['sudo', 'systemctl', 'restart', boot.WALK] in commands
    assert not any('rm' in c for c in commands)  # the arm task's unit file is kept


CLAIMANT = r'''
import sys, time
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from lerobot_robot_spiderpi.hardware import BusClaim
claim = BusClaim(sys.argv[2], timeout_s=8)
print('acquired' if claim.acquire() else 'no pad', flush=True)
time.sleep(0.5)
claim.release()
'''


@pytest.mark.parametrize('start_mode', ['walk', 'xyz', 'legs', 'joint'])
def test_arm_task_programs_get_the_bus_in_every_mode(tmp_path, monkeypatch, start_mode):
    """Host / F evaluation / kit_check / servo_health / rest_robot take the bus with BusClaim.acquire(): it must
    return in every mode of the walk boot pad, and the pad must take the bus back after the program exits."""
    import threading
    save_home(tmp_path, HOME)
    bus, _ = mock_bus()
    monkeypatch.setattr(walk, 'arm_to_home', lambda *a, **k: None)
    monkeypatch.setattr(walk, 'cool_down', lambda *a, **k: pytest.fail('cooling instead of a hand-over'))
    stop = threading.Event()
    pad = Pad([(30., NEUTRAL, [], (0, 0))])

    def run_xyz(argv, thermal_check=None, **k):  # joint mode = pad_test_kit5: returns on thermal_check like it
        while not stop.is_set():
            reason = thermal_check() if thermal_check else None
            if reason:
                return reason
            time.sleep(.01)
        return 'Stopped by signal'

    def xyz(pad, arm, kin, home, rest, args, mode_button=None, interrupt=None, beep_fn=None):
        while not stop.is_set():
            reason = interrupt() if interrupt else None
            if reason:
                return reason
            time.sleep(.01)
        return 'stopped'
    monkeypatch.setattr(walk, 'xyz_mode', xyz)
    service = threading.Thread(target=walk.main, args=(['--runtime-dir', str(tmp_path), '--no-stand',
                                                        '--start-mode', start_mode],),
                               kwargs=dict(pad_factory=lambda: pad, bus=bus, ik=IK(), agc=Agc(), run_xyz=run_xyz,
                                           flag=tmp_path / 'stood', should_stop=stop.is_set,
                                           claim=BusClaim(tmp_path)), daemon=True)
    service.start()
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / 'kit5_pad_alive').exists() and time.monotonic() < deadline:
            time.sleep(.01)
        out = subprocess.run([sys.executable, '-c', CLAIMANT, str(ROOT / 'plugins/lerobot_robot_spiderpi'),
                              str(tmp_path)], capture_output=True, text=True, timeout=15)
        assert out.stdout.strip() == 'acquired', out.stderr
        deadline = time.monotonic() + 5  # program gone: the pad takes the bus back and drives again
        while time.monotonic() < deadline:
            if json.loads((tmp_path / 'kit5_pad_alive').read_text()).get('state') == 'driving' and bus.connected:
                break
            time.sleep(.02)
        assert bus.connected
    finally:
        stop.set()
        service.join(5)
