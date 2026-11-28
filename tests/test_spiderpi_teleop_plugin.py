"""Teleop plugin tests; need LeRobot installed (run in the LeRobot env with the plugins installed)."""
import time

import pytest

pytest.importorskip("lerobot")
from lerobot_teleoperator_spiderpi import JointIntegrator, SpiderPiScripted, SpiderPiScriptedConfig  # noqa: E402
from lerobot_teleoperator_spiderpi.config_spiderpi_teleop import DEFAULT_HOME, DEFAULT_LIMITS  # noqa: E402


def test_integrator_moves_at_bounded_speed_and_clamps():
    integrator = JointIntegrator(DEFAULT_HOME, DEFAULT_LIMITS, speed=100, gripper_speed=500)
    action = integrator.step({"base": 1.0}, dt=0.1)
    assert action["base.pos"] == pytest.approx(510)
    action = integrator.step({"base": 1.0}, dt=5.0)  # stalled loop: capped at 0.2 s
    assert action["base.pos"] == pytest.approx(530)
    action = integrator.step({"gripper": 1.0}, dt=0.2)  # already at the 700 "closed" limit
    assert action["gripper.pos"] == 700
    integrator.reset()
    assert integrator.step({}, 0.1)["base.pos"] == DEFAULT_HOME["base"]


def test_scripted_teleop_interpolates_waypoints():
    teleop = SpiderPiScripted(SpiderPiScriptedConfig(segment_s=10.0))
    teleop.connect()
    first = teleop.get_action()
    assert set(first) == {f"{j}.pos" for j in DEFAULT_HOME}
    assert first["base.pos"] == pytest.approx(500, abs=1)
    teleop.start -= 5.0  # halfway to the second waypoint
    assert teleop.get_action()["base.pos"] == pytest.approx(550, abs=1)
    teleop.disconnect()


class FakePad:
    """Stands in for pygame + one joystick: axes/buttons set by the test."""

    def __init__(self):
        self.axes, self.buttons = [0.0] * 4, set()
        self.hat = (0, 0)
        self.event = type("E", (), {"pump": staticmethod(lambda: None)})

    def get_axis(self, i):
        return self.axes[i]

    def get_button(self, i):
        return int(i in self.buttons)

    def get_numhats(self): return 1

    def get_hat(self, i): return self.hat


def connected_gamepad(**kw):
    from lerobot_teleoperator_spiderpi import SpiderPiGamepad, SpiderPiGamepadConfig

    teleop = SpiderPiGamepad(SpiderPiGamepadConfig(**kw))
    pad = FakePad()
    teleop.pygame = teleop.joystick = pad
    return teleop, pad


def test_gamepad_cartesian_moves_gripper_tip_forward():
    from lerobot_teleoperator_spiderpi.arm_ik import forward

    teleop, pad = connected_gamepad(linear_speed=10.0)
    start = teleop.get_action()
    assert forward({j: start[f"{j}.pos"] for j in ("base", "shoulder", "elbow", "wrist")})[:3] == pytest.approx(
        (0, 15, 10), abs=0.1)
    assert start["gripper.pos"] == 200  # starts open
    pad.axes[1] = -1.0  # left stick pushed up = forward
    pad.buttons = {9}  # R2 = close gripper
    teleop.last_time -= 0.1
    moved = teleop.get_action()
    x, y, z, pitch = forward({j: moved[f"{j}.pos"] for j in ("base", "shoulder", "elbow", "wrist")})
    assert y == pytest.approx(16, abs=0.1) and z == pytest.approx(10, abs=0.1)
    assert pitch == pytest.approx(-90, abs=1)
    assert moved["gripper.pos"] == pytest.approx(250, abs=5)
    pad.axes[1], pad.buttons = 0.0, {11}  # START = back to the start pose
    assert teleop.get_action()["shoulder.pos"] == pytest.approx(start["shoulder.pos"])


def test_gamepad_starts_at_host_home_pulses():
    home = {"base": 520, "shoulder": 470, "elbow": 150, "wrist": 150, "gripper": 210}
    teleop, _ = connected_gamepad(start_pulses=home)
    assert teleop.get_action() == {f"{j}.pos": float(v) for j, v in home.items()}


def test_measured_home_pitch_preserved_when_moving_and_start_returns_same_five_positions():
    from lerobot_teleoperator_spiderpi.arm_ik import forward
    home=dict(zip(('base','shoulder','elbow','wrist','gripper'),(492,429,186,190,666)))
    teleop,pad=connected_gamepad(start_pulses=home,home=home)
    teleop.get_action();pitch=forward(home)[3]
    pad.axes[0]=.5;teleop.last_time-=.1
    moved=teleop.get_action()
    assert forward({j:moved[j+'.pos'] for j in home})[3]==pytest.approx(pitch,abs=.1)
    pad.axes[0]=0;pad.buttons={11}
    assert teleop.get_action()=={j+'.pos':float(v) for j,v in home.items()}


def test_gamepad_select_ends_episode_once_and_homes_on_next_tick():
    from lerobot_teleoperator_spiderpi import episode_events

    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    episode_events.attach(events)
    try:
        teleop, pad = connected_gamepad(linear_speed=10.0)
        home = teleop.get_action()
        pad.axes[1] = -1.0
        teleop.last_time -= 0.5
        moved = teleop.get_action()
        pad.axes[1], pad.buttons = 0.0, {10}  # SELECT pressed: last recorded tick, must not jump home yet
        assert teleop.get_action()["shoulder.pos"] == pytest.approx(moved["shoulder.pos"])
        assert events["exit_early"] and not events["rerecord_episode"]
        events["exit_early"] = False  # lerobot-record clears it when it leaves the episode loop
        assert teleop.get_action()["shoulder.pos"] == pytest.approx(home["shoulder.pos"])  # next tick: home
        assert not events["exit_early"]  # still held: no second trigger
        pad.buttons = set()
        teleop.get_action()
        pad.buttons = {3}  # X = redo
        teleop.get_action()
        assert events["rerecord_episode"] and events["exit_early"]
    finally:
        episode_events.attach(None)


def test_gamepad_episode_buttons_without_recorder_do_not_home():
    teleop, pad = connected_gamepad(linear_speed=10.0)
    home = teleop.get_action()
    pad.axes[1] = -1.0
    teleop.last_time -= 0.5
    teleop.get_action()
    pad.axes[1], pad.buttons = 0.0, {10}
    before = teleop.get_action()
    assert teleop.get_action()["shoulder.pos"] == pytest.approx(before["shoulder.pos"])
    assert before["shoulder.pos"] != pytest.approx(home["shoulder.pos"])


def test_dpad_moves_tip_and_l1_is_optional_slow_modifier():
    teleop,pad = connected_gamepad(linear_speed=6.)
    teleop.get_action()
    initial = tuple(teleop.cartesian.xyz)
    pad.hat = (0,1)
    teleop.last_time -= .1
    teleop.get_action()
    normal = teleop.cartesian.xyz[1]-initial[1]
    initial = tuple(teleop.cartesian.xyz)
    pad.buttons = {6}
    teleop.last_time -= .1
    teleop.get_action()
    slow = teleop.cartesian.xyz[1]-initial[1]
    assert normal == pytest.approx(.6,abs=.02)
    assert slow/normal == pytest.approx(.25,abs=.02)


def test_x_redo_edges_and_l2_unused_in_recording():
    from lerobot_teleoperator_spiderpi import episode_events
    events={'exit_early':False,'rerecord_episode':False}
    episode_events.attach(events)
    try:
        teleop,pad=connected_gamepad()
        teleop.get_action()
        pad.buttons={8}  # L2 no longer owns episode controls
        teleop.get_action()
        assert not events['exit_early']
        pad.buttons={3}
        teleop.get_action()
        assert events['rerecord_episode'] and events['exit_early']
        events.update(exit_early=False,rerecord_episode=False)
        teleop.get_action()
        assert not events['exit_early']
    finally: episode_events.attach(None)


def test_x_during_initial_preparation_does_not_discard_first_future_episode():
    from lerobot_teleoperator_spiderpi import episode_events
    events={'exit_early':False,'rerecord_episode':False}
    episode_events.attach(events)
    try:
        episode_events.set_phase('initial_reset')
        assert not episode_events.redo_episode()
        assert not events['rerecord_episode']
        assert episode_events.end_phase()  # SELECT still starts the first episode
    finally: episode_events.attach(None)


def test_gamepad_joint_mode_still_available():
    teleop, pad = connected_gamepad(mode="joint", speed=100.0)
    first = teleop.get_action()
    pad.axes[0] = 1.0
    teleop.last_time -= 0.1
    assert teleop.get_action()["base.pos"] == pytest.approx(first["base.pos"] + 10, abs=0.5)


def test_robot_plugin_registers_with_lerobot():
    from lerobot.robots.utils import make_robot_from_config
    from lerobot_robot_spiderpi import SpiderPiArmConfig

    robot = make_robot_from_config(SpiderPiArmConfig(mock=True, id="pytest", go_home_on_connect=False))
    robot.connect()
    obs = robot.get_observation()
    assert obs["arm"].shape == (480, 640, 3)
    sent = robot.send_action({f"{j}.pos": 5000.0 for j in DEFAULT_HOME})
    assert sent["base.pos"] == obs["base.pos"] + 40  # max_relative_target clip
    robot.disconnect()
    time.sleep(0)


def test_gamepad_tilt_buttons_and_right_stick_rotate_the_gripper_start_restores_home_pitch():
    from lerobot_teleoperator_spiderpi.arm_ik import forward, inverse

    home = {**inverse(0, 20, 12, pitch=-80, pitch_range=(-80, -80)), "gripper": 307}
    teleop, pad = connected_gamepad(start_pulses=home, preserve_home_pitch=True, pitch_schedule_enabled=False)
    teleop.get_action()
    pad.buttons = {0}  # Y: tilt toward horizontal
    teleop.last_time -= 0.5
    tilted = teleop.get_action()
    pitch_up = forward({j: tilted[f"{j}.pos"] for j in ("base", "shoulder", "elbow", "wrist")})[3]
    assert pitch_up > -80 + 4  # 30 deg/s, one step capped at 0.2 s
    pad.buttons = {2}  # A: back toward pointing down
    teleop.last_time -= 0.2
    teleop.get_action()
    assert teleop.cartesian.pitch < pitch_up
    pad.buttons, pad.axes[2] = set(), 1.0  # right stick right = tilt up too
    before = teleop.cartesian.pitch
    teleop.last_time -= 0.2
    teleop.get_action()
    assert teleop.cartesian.pitch > before
    pad.axes[2], pad.buttons = 0.0, {11}  # START (config default without connect) = HOME, HOME pitch
    teleop.get_action()
    assert teleop.cartesian.pitch == pytest.approx(-80, abs=0.5)
