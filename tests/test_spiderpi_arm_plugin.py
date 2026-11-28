"""Hardware-layer tests for the SpiderPi arm LeRobot plugin (no LeRobot needed)."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins" / "lerobot_robot_spiderpi"))

from lerobot_robot_spiderpi import hardware as hw  # noqa: E402
from lerobot_robot_spiderpi import host  # noqa: E402


def test_clip_respects_limits_and_max_step():
    limits = {j: (100, 900) for j in hw.JOINTS}
    present = {j: 500.0 for j in hw.JOINTS}
    targets = {"base": 2000, "shoulder": -50, "elbow": 520, "wrist": 480, "gripper": 510}
    goals = hw.clip_targets(targets, present, limits, max_relative=40)
    assert goals == {"base": 540, "shoulder": 460, "elbow": 520, "wrist": 480, "gripper": 510}
    assert hw.clip_targets(targets, None, limits, None)["base"] == 900


def test_clip_rejects_nan():
    with pytest.raises(ValueError):
        hw.clip_targets({j: float("nan") for j in hw.JOINTS}, None, hw.MOCK_LIMITS, None)


def test_controller_refuses_to_move_without_calibration():
    bus = hw.ArmBus(mock=True)
    bus.connect()
    arm = hw.ArmController(bus, limits=None)
    with pytest.raises(RuntimeError):
        arm.send(dict(hw.DEFAULT_HOME))
    with pytest.raises(RuntimeError):
        arm.go_home(0.0)


def test_mock_arm_follows_commands():
    bus = hw.ArmBus(mock=True)
    bus.connect()
    arm = hw.ArmController(bus, hw.MOCK_LIMITS, max_relative=None, move_time_s=0.05)
    arm.observe()
    arm.send({**hw.DEFAULT_HOME, "base": 600})
    time.sleep(0.08)
    assert arm.observe()["base"] == pytest.approx(600, abs=1)


def test_read_reuses_last_value_then_fails():
    bus = hw.ArmBus(mock=True, read_retries=1)
    bus.connect()
    bus.board.bus_servo_read_position = lambda servo, fake=False: None
    for _ in range(hw.ArmBus.MAX_STALE_READS):
        assert bus.read()["base"] == hw.DEFAULT_HOME["base"]
    with pytest.raises(ConnectionError):
        bus.read()


def test_calibration_roundtrip_matches_lerobot_motor_calibration(tmp_path):
    bus = hw.ArmBus(mock=True)
    bus.connect()
    stop = threading.Event()
    answers = iter(["", ""])

    def fake_input(prompt):
        answer = next(answers)
        if "finished" in prompt:  # operator "moves" joints while sampling runs
            for servo in bus.board.positions:
                bus.board.positions[servo] = 150.0
            time.sleep(0.1)
            for servo in bus.board.positions:
                bus.board.positions[servo] = 850.0
            time.sleep(0.1)
        return answer

    path = tmp_path / "cal.json"
    limits = hw.calibrate_ranges(bus, path, input_fn=fake_input, stop_event=stop)
    data = json.loads(path.read_text())
    assert set(data["base"]) == {"id", "drive_mode", "homing_offset", "range_min", "range_max"}
    assert limits["base"] == (160, 840)
    assert hw.load_limits(path) == limits
    assert all(bus.board.torque.values())  # torque restored after calibration


def test_load_limits_rejects_wrong_servo_id(tmp_path):
    path = hw.save_limits(tmp_path / "cal.json", hw.MOCK_LIMITS)
    data = json.loads(path.read_text())
    data["elbow"]["id"] = 22
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        hw.load_limits(path)


def test_synthetic_camera_shape():
    image = hw.SyntheticCamera(320, 240).render(hw.DEFAULT_HOME)
    assert image.shape == (240, 320, 3) and image.dtype.name == "uint8"


def test_host_parsers():
    assert host.parse_cameras("arm=0,front=/dev/video2") == {"arm": 0, "front": "/dev/video2"}
    action = host.parse_action(json.dumps({f"{j}.pos": 500 for j in hw.JOINTS}))
    assert action["gripper"] == 500.0
    with pytest.raises(ValueError):
        host.parse_action(json.dumps({"base.pos": 1}))


def test_parse_pose():
    assert hw.parse_pose("500,463,147,140,200") == hw.LOOK_DOWN_HOME
    with pytest.raises(ValueError):
        hw.parse_pose("500,463")


def test_stand_up_uses_hiwonder_kinematics(monkeypatch):
    import types

    calls = []

    class FakeIK:
        initial_pos = [[1, 2, 3]] * 6

        def __init__(self, board):
            calls.append(("init", board))

        def stand(self, pos, t):
            calls.append(("stand", pos, t))

    common = types.ModuleType("common")
    common.kinematics = types.SimpleNamespace(IK=FakeIK)
    monkeypatch.setitem(sys.modules, "common", common)
    monkeypatch.setitem(sys.modules, "common.kinematics", common.kinematics)
    monkeypatch.setattr(hw.time, "sleep", lambda s: None)
    board = object()
    assert hw.stand_up(board, move_ms=500) is True
    assert calls == [("init", board), ("stand", FakeIK.initial_pos, 500)]
    assert hw.stand_up(hw.MockBoard()) is False


def test_unchanged_goal_is_not_resent_and_step_limit_follows_last_goal_not_sagging_feedback():
    # KIT5 2026-11-15: re-sending the same goal at 15 Hz made the loaded arm twitch, and a sagging shoulder
    # made goal = present + max_relative follow the noisy feedback.
    bus = hw.ArmBus(mock=True)
    bus.connect()
    writes = []
    write = bus.write
    bus.write = lambda goals, t: (writes.append(dict(goals)), write(goals, t))
    arm = hw.ArmController(bus, hw.MOCK_LIMITS, max_relative=40)
    arm.observe()
    start = dict(arm.present)
    far = {**start, "shoulder": start["shoulder"] + 200}
    first = arm.send(far)
    assert first["shoulder"] == start["shoulder"] + 40
    arm.present = {**arm.present, "shoulder": start["shoulder"] + 3}  # the joint sags and barely moves
    second = arm.send(far)
    assert second["shoulder"] == start["shoulder"] + 80  # from the last goal, not from present + 40
    held = {**start, "shoulder": second["shoulder"]}
    arm.send(held)
    n = len(writes)
    arm.send(held)
    arm.send(held)
    assert len(writes) == n  # unchanged goal: no write
    arm.hold()
    assert arm.last_goal is None


def test_thermal_guard_reads_round_robin_warns_and_latches_stop():
    bus = hw.ArmBus(mock=True)
    bus.connect()
    temps = {21: 40, 22: 70, 23: 50, 24: 35, 25: 33}
    bus.board.bus_servo_read_temp = lambda sid: [temps[sid]]
    now = [0.0]
    guard = hw.ThermalGuard(warn_c=65, stop_c=75, period_s=1.0, clock=lambda: now[0])
    for _ in range(5):
        assert guard.poll(bus) is None
        now[0] += 0.2
    assert guard.temps == {"base": 40, "shoulder": 70, "elbow": 50, "wrist": 35, "gripper": 33}
    temps[22] = 80  # KIT5 shoulder after ~9 min of teleop
    for _ in range(5):
        guard.poll(bus)
        now[0] += 0.2
    assert guard.fault and "22" in guard.fault
    temps[22] = 40
    now[0] += 5
    assert guard.poll(bus) == guard.fault  # latched until the host restarts


def test_thermal_guard_ignores_missed_replies():
    bus = hw.ArmBus(mock=True)
    bus.connect()
    bus.board.bus_servo_read_temp = lambda sid: None
    guard = hw.ThermalGuard(clock=lambda: 0.0)
    assert guard.poll(bus) is None and guard.temps == {}


def test_thermal_guard_watches_leg_servos_read_only_and_stops_on_a_hot_leg():
    # KIT5 2026-11-15: leg servo 6 reached 74 C while the arm was the only thing monitored.
    bus = hw.ArmBus(mock=True)
    bus.connect()
    temps = {sid: 35 for sid in list(range(1, 19)) + [21, 22, 23, 24, 25]}
    reads = []
    bus.board.bus_servo_read_temp = lambda sid: (reads.append(sid), [temps[sid]])[1]
    commands = []
    bus.board.bus_servo_set_position = lambda *a: commands.append(a)
    now = [0.0]
    guard = hw.ThermalGuard(stop_c=80, clock=lambda: now[0], watch_legs=True)
    for _ in range(23):
        guard.poll(bus)
        now[0] += 0.2
    assert set(reads) == set(temps) and guard.fault is None  # every arm and leg servo read once per cycle
    temps[6] = 81
    for _ in range(23):
        guard.poll(bus)
        now[0] += 0.2
    assert guard.fault and "leg6" in guard.fault and "sit the robot down" in guard.fault
    assert "legs max leg6=81" in guard.summary()
    assert commands == []


def test_calibration_table_lists_five_arm_servos_with_min_pos_max():
    lows = {j: 100 + i for i, j in enumerate(hw.JOINTS)}
    highs = {j: 900 - i for i, j in enumerate(hw.JOINTS)}
    values = {j: 500 for j in hw.JOINTS}
    lines = hw.format_calibration_table(lows, values, highs, elapsed_s=3.2, samples=60)
    assert "MIN" in lines[2] and "POS" in lines[2] and "MAX" in lines[2]
    rows = lines[3:]
    assert [row.split()[0] for row in rows] == list(hw.JOINTS)
    assert [int(row.split()[1]) for row in rows] == [21, 22, 23, 24, 25]
    numbers, bar = rows[0].split("[", 1)
    assert [int(v) for v in numbers.split("|")[1:5]] == [100, 500, 900, 800]
    bar = "[" + bar
    assert len(bar) == 32 and bar.count("|") == 1 and "=" in bar


def test_calibration_with_live_table_redraws_and_saves(tmp_path):
    import io

    bus = hw.ArmBus(mock=True)
    bus.connect()
    answers = iter(["", ""])

    def fake_input(prompt):
        answer = next(answers)
        if prompt == "":  # the table mode waits for Enter without a prompt
            for value in (150.0, 850.0):
                for servo in bus.board.positions:
                    bus.board.positions[servo] = value
                time.sleep(0.15)
        return answer

    out = io.StringIO()
    limits = hw.calibrate_ranges(bus, tmp_path / "cal.json", input_fn=fake_input, display=True, out=out)
    text = out.getvalue()
    assert limits["base"] == (160, 840)
    assert "\x1b[" in text and "F" in text  # cursor-up redraw happened
    assert "torque OFF" in text and "saved  160.. 840" in text
    assert all(bus.board.torque.values())


def test_calibration_end_clamps_back_driven_reading_before_re_enabling_torque(tmp_path):
    """2026-11-18: elbow read -63 when Enter was pressed; the held-pose write crashed in the SDK (struct.error)
    and torque stayed off. The write must be clamped to 0..1000."""
    import io

    bus = hw.ArmBus(mock=True)
    bus.connect()
    answers = iter(["", ""])

    def fake_input(prompt):
        answer = next(answers)
        if prompt == "":
            for value in (150.0, 850.0):
                for servo in bus.board.positions:
                    bus.board.positions[servo] = value
                time.sleep(0.15)
            bus.board.positions[hw.SERVO_IDS["elbow"]] = -63.0
            time.sleep(0.15)
        return answer

    limits = hw.calibrate_ranges(bus, tmp_path / "cal.json", input_fn=fake_input, display=True, out=io.StringIO())
    assert limits["elbow"] == (10, 840)
    assert bus.board.goals[hw.SERVO_IDS["elbow"]] == 0.0
    assert all(bus.board.torque.values())


def test_mock_board_rejects_negative_goal_like_the_sdk():
    import struct

    board = hw.MockBoard()
    with pytest.raises(struct.error):
        board.bus_servo_set_position(0.5, [[23, -63]])
