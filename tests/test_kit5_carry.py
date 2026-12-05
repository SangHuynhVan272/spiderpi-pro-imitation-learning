"""KIT5 carry task (20/11): grasp standing -> START (HOME keeping the gripper, then legs) -> walk -> R1 release.

Opt-in (teleop task_flow="carry", boot pad --carry); the walk v1 and arm-task flows stay the default. Mocks only.
  PYTHONPATH=plugins/lerobot_robot_spiderpi:plugins/lerobot_teleoperator_spiderpi python -m pytest tests/test_kit5_carry.py
"""
import pytest

from lerobot_robot_spiderpi import gait as g

pytest.importorskip("lerobot")

ARM = ("base", "shoulder", "elbow", "wrist")
OPEN, CLOSE, START, MODE, L1 = 5, 7, 9, 12, 4  # "default" profile of the USB WirelessGamepad; R2 = 7 = turn right too


def carry_gamepad(**kw):
    from test_kit5_walk_gait import walk_gamepad
    return walk_gamepad(task_flow="carry", **kw)


@pytest.fixture
def capturing():
    from lerobot_teleoperator_spiderpi import episode_events
    events = dict(exit_early=False, rerecord_episode=False, stop_recording=False)
    episode_events.attach(events, managed=True)
    episode_events.set_phase("recording")
    yield events
    episode_events.attach(None)


def tick(teleop, dt=0.1):
    teleop.last_time -= dt
    return teleop.get_action()


def grasp(teleop, pad, ticks=5):
    """Arm mode: stick forward + R2 held (close), then release everything."""
    teleop.get_action()
    pad.axes[1], pad.buttons = -1.0, {CLOSE}
    for _ in range(ticks):
        a = tick(teleop)
    pad.axes[1], pad.buttons = 0.0, set()
    return tick(teleop)


def test_config_checks_and_defaults_unchanged():
    from test_kit5_walk_gait import walk_gamepad
    walk, _ = walk_gamepad()
    assert walk.mode == "legs" and walk.episode_start_mode == "legs" and not walk.carry  # walk v1 default
    carry, _ = carry_gamepad()
    assert carry.mode == "arm" and carry.episode_start_mode == "arm" and carry.carry
    carry, _ = carry_gamepad(start_mode="legs")  # carry always opens in arm mode
    assert carry.mode == "arm"
    from test_spiderpi_teleop_plugin import connected_gamepad
    with pytest.raises(ValueError):
        connected_gamepad(task_flow="carry")  # needs gait
    with pytest.raises(ValueError):
        connected_gamepad(gait=True, task_flow="fly")


def test_carry_start_ramps_home_keeping_the_gripper_then_legs(capturing):
    teleop, pad = carry_gamepad()
    seen = []
    teleop.on_mode_change = seen.append
    home = teleop.get_action()
    held = grasp(teleop, pad)
    assert held["shoulder.pos"] != home["shoulder.pos"] and held["gripper.pos"] > home["gripper.pos"] + 100
    pad.buttons = {START}
    path = [tick(teleop)]
    pad.buttons = set()
    for _ in range(40):
        if teleop.mode == "legs":
            break
        path.append(tick(teleop))
    assert teleop.mode == "legs" and seen == ["legs"] and not capturing["exit_early"]  # 1 beep, nothing discarded
    assert len(path) >= 2, "the way HOME is a recorded ramp, not a one-frame jump"
    assert all(a["gripper.pos"] == held["gripper.pos"] for a in path)  # the block stays gripped
    assert all({k: a[k] for k in g.GAIT_KEYS} == g.ZERO for a in path)  # legs still while the arm moves
    steps = [max(abs(b[f"{j}.pos"] - a[f"{j}.pos"]) for j in ARM) for a, b in zip([held] + path, path)]
    assert max(steps) <= 300 * 0.1 + 1  # carry_home_speed x dt
    assert all(path[-1][f"{j}.pos"] == home[f"{j}.pos"] for j in ARM)
    after = tick(teleop)  # legs mode holds HOME + the kept gripper
    assert all(after[f"{j}.pos"] == home[f"{j}.pos"] for j in ARM) and after["gripper.pos"] == held["gripper.pos"]
    pad.hat = (0, 1)
    walk = tick(teleop)
    assert walk["gait.vx"] == 1.0 and walk["gripper.pos"] == held["gripper.pos"]


def test_carry_start_held_from_ready_does_not_trigger_the_ramp():
    from lerobot_teleoperator_spiderpi import episode_events
    teleop, pad = carry_gamepad()
    events = dict(exit_early=False, rerecord_episode=False, stop_recording=False)
    episode_events.attach(events, managed=True)
    try:
        episode_events.set_phase("ready")
        pad.buttons = {START}  # START in READY starts the episode (recorder) ...
        teleop.get_action()
        episode_events.set_phase("recording")
        for _ in range(5):  # ... and is still held in the first recorded frames
            tick(teleop)
        assert teleop.mode == "arm" and teleop.carry_ramp is None
        pad.buttons = set()
        tick(teleop)
        pad.buttons = {START}  # a new press while recording does
        tick(teleop)
        assert teleop.carry_ramp is not None or teleop.mode == "legs"
    finally:
        episode_events.attach(None)


def test_carry_r1_in_legs_mode_opens_the_gripper_latched_r2_still_turns(capturing):
    teleop, pad = carry_gamepad()
    teleop.get_action()
    held = grasp(teleop, pad)
    teleop.set_mode("legs")
    pad.buttons = {CLOSE, 6}  # carry legs mode: R2 / L2 do nothing (turns are on the sticks), never close/open
    a = tick(teleop)
    assert a["gait.wz"] == 0.0 and a["gripper.pos"] == held["gripper.pos"]
    pad.buttons = set()
    pad.buttons = {OPEN, L1}  # one R1 press (L1 = fine steps must not slow the release)
    first = tick(teleop)
    pad.buttons = set()
    values = [first["gripper.pos"]] + [tick(teleop)["gripper.pos"] for _ in range(20)]
    assert values[0] < held["gripper.pos"]
    assert values == sorted(values, reverse=True) and values[-1] == 200  # keeps opening to the limit after release
    assert first["gripper.pos"] == pytest.approx(held["gripper.pos"] - 500 * 0.1, abs=1)  # full gripper_speed
    a = tick(teleop)
    assert all(a[k] == 0 for k in g.GAIT_KEYS)


def test_carry_start_in_legs_mode_leaves_the_gripper(capturing):
    teleop, pad = carry_gamepad()
    teleop.get_action()
    held = grasp(teleop, pad)
    pad.buttons = {START}
    for _ in range(40):
        tick(teleop)
        pad.buttons = set()
    assert teleop.mode == "legs"
    pad.buttons = {START}  # START again while walking: the arm is already HOME, gripper kept, still legs
    a = tick(teleop)
    pad.buttons = set()
    a = tick(teleop)
    assert teleop.mode == "legs" and a["gripper.pos"] == held["gripper.pos"] and not capturing["exit_early"]


def test_mode_is_ignored_during_the_ramp_and_reset_episode_state(capturing):
    teleop, pad = carry_gamepad()
    teleop.get_action()
    grasp(teleop, pad)
    pad.buttons = {START}
    tick(teleop)
    pad.buttons = {MODE}
    tick(teleop)
    assert teleop.carry_ramp is not None and teleop.mode == "arm"
    teleop.release = True
    teleop.reset_episode_state()
    assert teleop.mode == "arm" and teleop.carry_ramp is None and not teleop.release


def test_walk_flow_start_still_resets_the_gripper(capturing):
    """Walk v1 (default): START while recording = arm target HOME including the gripper (unchanged)."""
    from test_kit5_walk_gait import walk_gamepad
    teleop, pad = walk_gamepad()
    home = teleop.get_action()
    teleop.set_mode("arm")
    held = grasp(teleop, pad)
    assert held["gripper.pos"] > home["gripper.pos"]
    pad.buttons = {START}
    assert tick(teleop)["gripper.pos"] == home["gripper.pos"]


# ---------- recorder: carry episodes open in ARM mode, READY START flow and ensure_home unchanged ----------

from test_kit5_phase2 import HOME as PHASE2_HOME, Robot, recorder  # noqa: E402,F401


def carry_teleop(hook=None):
    from test_kit5_walk_gait import walk_teleop
    teleop = walk_teleop(hook)
    teleop.carry, teleop.episode_start_mode, teleop.mode = True, "arm", "legs"

    def reset_episode_state():
        teleop.mode = teleop.episode_start_mode
    teleop.reset_episode_state = reset_episode_state
    return teleop


def test_carry_ready_start_checks_home_and_opens_in_arm_mode(recorder):
    statuses, robot, polls = [], Robot(), [0]

    def hook(teleop):
        if statuses[-1:] == ['READY']:
            polls[0] += 1
            if polls[0] == 5:
                sag = [True]

                def sagged():  # the next feedback read shows the arm 60 pulses off HOME (once)
                    if sag.pop() if sag else False:
                        robot.pos = dict(robot.pos, shoulder=PHASE2_HOME['shoulder'] + 60)
                robot.obs_hook = sagged
                teleop.joystick.buttons = {9}  # START
            assert polls[0] < 500, 'READY never ended'
    teleop = carry_teleop(hook)
    run = recorder.make(teleop, robot, statuses, auto_start=False)
    run.home_and_ready(0)
    assert polls[0] == 5 and robot.beeps == 1
    assert robot.moves == [PHASE2_HOME, PHASE2_HOME]  # HOMING, then ensure_home put the arm back HOME
    assert teleop.mode == "arm"  # carry: grasp first


# ---------- boot pad (kit5_walk_pad_service.py --carry): XYZ first, START = HOME keeping the gripper -> WALK, R1 ----------

import time  # noqa: E402
from types import SimpleNamespace as NS  # noqa: E402

from test_kit5_walk_pad_service import IK, walk  # noqa: E402
from test_kit5_pad_service import HOME as PAD_HOME, MODE as PAD_MODE, NEUTRAL, Agc, Pad, mock_bus  # noqa: E402
from lerobot_robot_spiderpi.gait import GaitSteps  # noqa: E402
from lerobot_robot_spiderpi.hardware import BusClaim  # noqa: E402
from lerobot_robot_spiderpi.home import save_home  # noqa: E402

PAD_R1, PAD_START = 5, 9  # USB WirelessGamepad, vendor DEFAULT map


def test_boot_walk_mode_r1_releases_once_per_press_only_with_carry():
    def run(on_release):
        pad = Pad([(.05, NEUTRAL, [], (0, 0)), (.1, NEUTRAL, [PAD_R1], (0, 0)), (.05, NEUTRAL, [], (0, 0)),
                   (.1, NEUTRAL, [PAD_R1], (0, 1)), (.1, NEUTRAL, [], (0, 0)), (.05, NEUTRAL, [PAD_MODE], (0, 0))])
        pad.start()
        ik = IK()
        try:
            reason = walk.walk_mode(pad, ik, GaitSteps(), lambda: time.monotonic() - pad.t0 > 2, PAD_MODE,
                                    on_release=on_release)
        finally:
            pad.close()
        return reason, ik.calls
    released = []
    reason, calls = run(lambda: released.append(1))
    assert reason == 'mode switch' and released == [1, 1]  # two presses, held for many loops
    assert ('go_forward', 50.0) in calls  # D-pad still walks while R1 is held
    reason, calls = run(None)  # walk v1: R1 does nothing
    assert reason == 'mode switch'


def test_boot_xyz_carry_start_goes_home_keeping_the_gripper():
    from test_kit5_phase2 import HOME as P_HOME, REST, LIMITS, SnapPad, FakeArm, Clock
    import pad_test_kit5
    gripped = dict(P_HOME, gripper=520)  # grasped near HOME; the servo got 520 (squeeze-limited)
    frames = [([0.] * 4, [], {})] * 3 + [([0.] * 4, [PAD_START], {PAD_START: 1})] * 3

    def run(carry):
        arm = FakeArm(P_HOME, LIMITS)  # entered at HOME (not away), then closed on the block
        arm.last_written = dict(gripped)
        clock = Clock()
        reason = walk.xyz_mode(SnapPad(frames + [([0.] * 4, [], {12: 1, PAD_START: 1})]), arm,
                               pad_test_kit5.load_kinematics(), P_HOME, REST,
                               NS(linear_speed=None, fps=15., transit_s=1.5, idle_rest_s=0.), mode_button=12,
                               clock=clock, sleep=lambda s: setattr(clock, 't', clock.t + s), carry=carry)
        return reason, arm
    reason, arm = run(True)
    assert reason == 'carry home' and arm.moves == [(dict(P_HOME, gripper=520.), 1.)]
    reason, arm = run(False)  # walk v1 / arm task: START = HOME with HOME's gripper, stays in XYZ
    assert reason == 'mode switch' and arm.moves[0] == (P_HOME, 1.)


def test_boot_carry_starts_in_xyz_then_walk_without_reopening_the_gripper(tmp_path, monkeypatch):
    save_home(tmp_path, PAD_HOME)
    bus, sent = mock_bus(dict(PAD_HOME, gripper=500))
    beeps, modes, releases = [], [], []
    bus.board.set_buzzer = lambda freq, on, off, times: beeps.append(times)
    reasons = iter(['carry home'] + ['mode switch'] * 5 + ['Stopped by signal'])

    def walk_mode(*a, on_release=None, **k):
        modes.append('walk')
        releases.append(on_release)
        return next(reasons)
    monkeypatch.setattr(walk, 'walk_mode', walk_mode)
    monkeypatch.setattr(walk, 'xyz_mode', lambda *a, carry=False, **k: (modes.append(('xyz', carry)), next(reasons))[1])
    monkeypatch.setattr(walk, 'legs_mode', lambda *a, **k: (modes.append('legs'), next(reasons))[1])
    monkeypatch.setattr(walk, 'arm_mode', lambda *a, control='xyz', **k: (modes.append(control), next(reasons))[1])
    arm_moves = []
    monkeypatch.setattr(walk, 'arm_to_home', lambda bus, pose, seconds=1.: arm_moves.append(dict(pose)))
    pad = Pad([(1., NEUTRAL, [], (0, 0))])
    walk.main(['--runtime-dir', str(tmp_path), '--no-stand', '--carry'], pad_factory=lambda: pad, bus=bus, ik=IK(),
              agc=Agc(), run_xyz=lambda *a, **k: 'x', flag=tmp_path / 'stood', should_stop=lambda: False,
              claim=BusClaim(tmp_path))
    assert modes == [('xyz', True), 'walk', ('xyz', True), 'legs', 'joint', 'walk', ('xyz', True)]  # START -> WALK
    assert beeps == [2, 1, 2, 3, 4, 1, 2]
    assert releases[0] is not None and releases[1] is not None  # R1 opens in WALK
    # WALK after 'carry home': no arm move (already HOME with the block); legs: rest pose; WALK after MODE: HOME with
    # the present gripper (500), never HOME's open value
    assert arm_moves[0] == PAD_HOME and arm_moves[1]['gripper'] == 500
    assert {j: arm_moves[1][j] for j in ('base', 'shoulder', 'elbow', 'wrist')} == \
        {j: PAD_HOME[j] for j in ('base', 'shoulder', 'elbow', 'wrist')}
    sent.clear()
    releases[0]()
    assert sent and sent[-1][1] == [[25, PAD_HOME['gripper']]]  # gripper (id 25) to HOME = open


def test_boot_default_unchanged_without_carry(tmp_path, monkeypatch):
    save_home(tmp_path, PAD_HOME)
    bus, _ = mock_bus()
    modes, releases = [], []
    reasons = iter(['mode switch', 'Stopped by signal'])
    monkeypatch.setattr(walk, 'walk_mode', lambda *a, on_release=None, **k: (modes.append('walk'),
                                                                             releases.append(on_release), next(reasons))[2])
    monkeypatch.setattr(walk, 'xyz_mode', lambda *a, carry=False, **k: (modes.append(('xyz', carry)), next(reasons))[1])
    arm_moves = []
    monkeypatch.setattr(walk, 'arm_to_home', lambda bus, pose, seconds=1.: arm_moves.append(dict(pose)))
    pad = Pad([(1., NEUTRAL, [], (0, 0))])
    walk.main(['--runtime-dir', str(tmp_path), '--no-stand'], pad_factory=lambda: pad, bus=bus, ik=IK(), agc=Agc(),
              run_xyz=lambda *a, **k: 'x', flag=tmp_path / 'stood', should_stop=lambda: False, claim=BusClaim(tmp_path))
    assert modes == ['walk', ('xyz', False)] and releases == [None] and arm_moves == [PAD_HOME]


def test_ready_shows_the_plan_row_of_the_next_episode(recorder, tmp_path):
    from lerobot_teleoperator_spiderpi.record_session import plan_prompt
    plan = tmp_path / 'plan.csv'
    plan.write_text('episode,color,prompt\n0,do,Khoi DO thang\n1,xanh la,Khoi XANH LA xoay 15\n')
    assert plan_prompt(str(plan), 1) == 'Khoi XANH LA xoay 15'
    assert plan_prompt(str(plan), 5) is None and plan_prompt(None, 0) is None
    assert plan_prompt(str(tmp_path / 'missing.csv'), 0) is None  # never blocks recording
    statuses, robot, polls, messages = [], Robot(), [0], []

    def hook(teleop):
        if statuses[-1:] == ['READY']:
            polls[0] += 1
            if polls[0] == 3:
                teleop.joystick.buttons = {9}
    teleop = carry_teleop(hook)
    run = recorder.make(teleop, robot, statuses, auto_start=False)
    run.cfg.plan_file = str(plan)
    emit = run.status.emit
    run.status.emit = lambda phase, index, message, **kw: (messages.append((phase, message)), emit(phase, index, message, **kw))
    run.home_and_ready(1)
    ready = [m for p, m in messages if p == 'READY']
    assert ready and ready[0].startswith('LUOT 2: Khoi XANH LA xoay 15 ||')


def test_carry_legs_mode_turns_with_the_right_stick_sideways(capturing):
    teleop, pad = carry_gamepad()
    teleop.get_action()
    held = grasp(teleop, pad)
    teleop.set_mode("legs")
    pad.axes = [0.0, 0.0, -0.8, 0.0]  # right stick pushed left = turn left
    a = tick(teleop)
    assert a["gait.wz"] == 1.0 and a["gripper.pos"] == held["gripper.pos"]
    pad.axes = [0.0, 0.0, 0.9, 0.0]  # pushed right = turn right
    assert tick(teleop)["gait.wz"] == -1.0
    pad.axes, pad.buttons = [0.0, 0.0, 0.7, 0.0], {L1}  # L1: fine turn
    assert tick(teleop)["gait.wz"] == -0.5
    pad.axes, pad.buttons = [-1.0, -1.0, 0.0, -1.0], set()  # left stick and right stick up/down (Z): nothing
    a = tick(teleop)
    assert a["gait.wz"] == 0.0 and all(a[k] == 0 for k in g.GAIT_KEYS)
    pad.axes, pad.hat = [0.0, 0.0, 0.3, 0.0], (0, 1)  # below the threshold: no turn; D-pad still walks
    a = tick(teleop)
    assert a["gait.wz"] == 0.0 and a["gait.vx"] == 1.0


def test_walk_flow_still_turns_with_l2_r2():
    from test_kit5_walk_gait import walk_gamepad
    teleop, pad = walk_gamepad()
    teleop.get_action()
    pad.axes = [-1.0, 0.0, 0.0, 0.0]
    assert teleop.get_action()["gait.wz"] == 0.0  # walk v1: sticks do nothing in legs mode
    pad.axes, pad.buttons = [0.0] * 4, {6}
    assert teleop.get_action()["gait.wz"] == 1.0


def test_boot_walk_mode_carry_turns_with_the_right_stick_not_l2_r2():
    from test_kit5_walk_pad_service import L2, R2

    def run(**kw):
        pad = Pad([(.05, NEUTRAL, [], (0, 0)), (.1, [0., 0., -.9, 0.], [], (0, 0)), (.05, NEUTRAL, [], (0, 0)),
                   (.1, [0., 0., .8, 0.], [], (0, 0)), (.05, NEUTRAL, [], (0, 0)),
                   (.1, [-1., -1., 0., -1.], [L2, R2], (0, 0)),  # left stick, right stick up, L2 + R2
                   (.3, NEUTRAL, [], (0, 0)), (.05, NEUTRAL, [PAD_MODE], (0, 0))])
        pad.start()
        ik = IK()
        try:
            reason = walk.walk_mode(pad, ik, GaitSteps(), lambda: time.monotonic() - pad.t0 > 2, PAD_MODE, **kw)
        finally:
            pad.close()
        return reason, ik.calls
    reason, calls = run(stick_turn=True)
    names = [c[0] for c in calls]
    assert reason == 'mode switch' and 'turn_left' in names and 'turn_right' in names
    last_right = max(i for i, n in enumerate(names) if n == 'turn_right')
    assert not any(n.startswith('turn') for n in names[last_right + 1:])  # nothing from L2/R2 / other axes
    reason, calls = run()  # walk v1: sticks ignored, L2 wins over R2
    names = [c[0] for c in calls]
    assert 'turn_right' not in names and 'turn_left' in names


def test_boot_pad_home_name_prefers_the_carry_home(tmp_path):
    import json
    save_home(tmp_path, PAD_HOME)  # task_home.json = the arm task's HOME
    carry = dict(PAD_HOME, shoulder=PAD_HOME['shoulder'] + 100)
    (tmp_path / 'carry_home.json').write_text(json.dumps(dict(home=carry)))
    assert walk.load_home(tmp_path, None, 'carry_home.json') == (carry, 'carry_home.json')
    assert walk.load_home(tmp_path)[0] == PAD_HOME  # default unchanged
    (tmp_path / 'carry_home.json').unlink()
    assert walk.load_home(tmp_path, None, 'carry_home.json')[0] == PAD_HOME  # falls back


def test_boot_xyz_carry_ignores_right_stick_sideways_and_y_a():
    """Carry pad: the right stick moves Z only; its left/right and Y/A no longer tilt the wrist (walk v1 keeps them)."""
    from test_kit5_phase2 import HOME as P_HOME, REST, LIMITS, SnapPad, FakeArm, Clock
    import pad_test_kit5
    tilt = [([0.] * 4, [], {})] * 3 + [([0., 0., 1., 0.], [0], {})] * 12  # neutral, then right stick sideways + Y

    def run(carry):
        arm, clock = FakeArm(P_HOME, LIMITS), Clock()
        walk.xyz_mode(SnapPad(tilt + [([0.] * 4, [], {12: 1})]), arm, pad_test_kit5.load_kinematics(), P_HOME, REST,
                      NS(linear_speed=None, fps=15., transit_s=1.5, idle_rest_s=0.), mode_button=12,
                      clock=clock, sleep=lambda s: setattr(clock, 't', clock.t + 1 / 15), carry=carry)
        return [s['wrist'] for s in arm.sends]
    walk_v1 = run(False)
    assert walk_v1 and max(walk_v1) - min(walk_v1) > 5  # walk v1: the wrist tilts
    carry = run(True)
    assert carry and max(carry) - min(carry) < 1  # carry: wrist stays where the reach schedule puts it


def test_carry_recording_turns_manual_tilt_off():
    from pathlib import Path
    script = (Path(__file__).resolve().parents[1] / 'kit5_walk_act/scripts/_common.sh').read_text()
    assert '--teleop.pitch_speed=0 --teleop.tilt_up_button=-1 --teleop.tilt_down_button=-1' in script


def test_boot_xyz_carry_start_away_from_home_goes_home_then_walk():
    """Fresh clone run 04/12: START with the arm away from HOME (boot / power-up pose) waited, silent, for a stick."""
    from test_kit5_phase2 import HOME as P_HOME, REST, LIMITS, SnapPad, FakeArm, Clock
    import pad_test_kit5
    away = dict(REST, gripper=430)  # not at HOME, gripper closed on something
    frames = [([0.] * 4, [], {})] * 3 + [([0.] * 4, [PAD_START], {PAD_START: 1})] * 3
    arm, clock = FakeArm(away, LIMITS), Clock()
    reason = walk.xyz_mode(SnapPad(frames + [([0.] * 4, [], {12: 1, PAD_START: 1})]), arm,
                           pad_test_kit5.load_kinematics(), P_HOME, REST,
                           NS(linear_speed=None, fps=15., transit_s=1.5, idle_rest_s=0.), mode_button=12,
                           clock=clock, sleep=lambda s: setattr(clock, 't', clock.t + s), carry=True)
    assert reason == 'carry home' and arm.moves == [(dict(P_HOME, gripper=430.), 1.5)]


def test_boot_mode_hints_name_the_next_step():
    assert walk.mode_hint('xyz', carry=True).startswith('XYZ mode (2 beeps)') and 'START' in walk.mode_hint('xyz', True)
    assert 'R1 = open' in walk.mode_hint('walk', carry=True) and walk.mode_hint('legs') == 'LEGS mode (3 beeps)'


def test_boot_pad_walk_prints_the_carry_checklist():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / 'kit5_walk_act/scripts/02_boot_pad.sh').read_text()
    for line in ('Gamepad check before recording', 'Carry: START -> arm HOME', 'Forward drift trim: step 2',
                 'Carry: R1 -> gripper open'):
        assert line in text
