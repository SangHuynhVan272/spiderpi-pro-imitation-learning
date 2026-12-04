"""KIT5 walk task: opt-in gait channels (host --gait, client/teleop gait=True). Mocks only, no robot.

Run with the worktree plugins first on the path:
  PYTHONPATH=plugins/lerobot_robot_spiderpi:plugins/lerobot_teleoperator_spiderpi python -m pytest tests/test_kit5_walk_gait.py
"""
import json
import threading
import time
from pathlib import Path

import pytest

from lerobot_robot_spiderpi import gait as g


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


def worker(**kw):
    clock = Clock()
    ik = g.MockIK()
    return g.GaitWorker(ik, clock=clock, sleep=clock.sleep, **kw), ik, clock


def test_decode_priority_thresholds_and_quantize():
    assert g.decode(g.ZERO) is None
    assert g.decode({"gait.vx": 0.2}) is None  # below the stop threshold
    assert g.decode({"gait.vx": 0.5}) == ("gait.vx", 1, True)  # fine (L1)
    assert g.decode({"gait.vx": -1.0}) == ("gait.vx", -1, False)
    assert g.decode({"gait.vx": 1, "gait.vy": 1, "gait.wz": -1}) == ("gait.wz", -1, False)  # turn wins
    assert g.decode({"gait.vx": 1, "gait.vy": 1}) == ("gait.vx", 1, False)
    assert g.quantize({"gait.vy": -0.6, "gait.vx": 0.1}) == {"gait.vx": 0.0, "gait.vy": -0.5, "gait.wz": 0.0}
    assert g.clip_command({"gait.vx": 3, "other": 1}) == {"gait.vx": 1.0, "gait.vy": 0.0, "gait.wz": 0.0}
    with pytest.raises(ValueError):
        g.clip_command({"gait.wz": float("nan")})


def test_worker_steps_normal_and_fine_then_stands_once_released():
    w, ik, clock = worker()
    w.set({"gait.vx": 1.0})
    moved = w.step_once(None)
    assert ik.calls[-1] == ("go_forward", (50.0, 80.0)) and w.state()["gait.vx"] == 1.0
    w.set({"gait.vx": -0.5})  # L1 held: fine step back
    moved = w.step_once(moved)
    assert ik.calls[-1] == ("back", (12.5, 80.0)) and w.state()["gait.vx"] == -0.5  # 50 mm x 1/4
    w.set({"gait.wz": 0.5})
    moved = w.step_once(moved)
    assert ik.calls[-1] == ("turn_left", (2.5, 100.0))  # 10 deg x 1/4
    w.set({"gait.vy": -1})
    moved = w.step_once(moved)
    assert ik.calls[-1] == ("right_move", (50.0, 80.0))
    w.set(None)  # released
    moved = w.step_once(moved)  # stand_delay_s passes inside
    while moved is not None:
        moved = w.step_once(moved)
    assert ik.calls[-1] == ("stand", (500,)) and w.state() == g.ZERO
    n = len(ik.calls)
    w.step_once(None)  # idle: no repeated stand
    assert len(ik.calls) == n and w.steps_done == 4


def test_forward_drift_trim_turns_after_every_n_normal_forward_steps():
    # 24/11 step test: ~1.1 deg left yaw per forward step; -2.5 deg after every 2 steps.
    w, ik, clock = worker(steps=g.GaitSteps(forward_trim_deg=-2.5, forward_trim_every=2))
    moved = None
    for _ in range(4):
        w.set({"gait.vx": 1.0})
        moved = w.step_once(moved)
        assert w.state()["gait.vx"] == 1.0  # the trim is part of the forward motion
    names = [c for c in ik.calls if c[0] != "stand"]
    assert names == [("go_forward", (50.0, 80.0)), ("go_forward", (50.0, 80.0)), ("turn_right", (2.5, 100.0)),
                     ("go_forward", (50.0, 80.0)), ("go_forward", (50.0, 80.0)), ("turn_right", (2.5, 100.0))]
    assert w.trims_done == 2 and w.steps_done == 4
    for command in ({"gait.vx": 0.5}, {"gait.vx": -1.0}, {"gait.vy": -1.0}, {"gait.wz": 1.0}):
        w.set(command)  # fine forward, back, side and turn steps never trim
        moved = w.step_once(moved)
    assert w.trims_done == 2


def test_drift_trim_off_by_default_keeps_the_contract_and_validates():
    assert g.GaitSteps().describe() == g.GaitSteps(forward_trim_every=3).describe()
    assert "forward_trim_deg" not in g.GaitSteps().describe()
    on = g.GaitSteps(forward_trim_deg=-2.5).describe()
    assert on["forward_trim_deg"] == -2.5 and on["forward_trim_every"] == 2
    w, ik, clock = worker()
    for _ in range(3):
        w.set({"gait.vx": 1.0})
        w.step_once(None)
    assert [c[0] for c in ik.calls] == ["go_forward"] * 3
    with pytest.raises(ValueError):
        g.GaitSteps(forward_trim_deg=-2.5, forward_trim_every=0)
    with pytest.raises(ValueError):
        g.GaitSteps(forward_trim_deg=-20)


def test_drift_trim_count_restarts_each_walk_and_first_trim_offset():
    # 24/11: the count ran on across episodes (trims after steps 3, 6 in one walk, 1, 4, 7 in the next); now every
    # walk counts from 0 after the legs stood still 2 s. EVERY=3, FIRST=2: trims after steps 2, 5, 8.
    w, ik, clock = worker(steps=g.GaitSteps(forward_trim_deg=-2.5, forward_trim_every=3, forward_trim_first=2))

    def walk(n, moved=None):
        before = len([c for c in ik.calls if c[0] == "turn_right"])
        for _ in range(n):
            w.set({"gait.vx": 1.0})
            moved = w.step_once(moved)
        return len([c for c in ik.calls if c[0] == "turn_right"]) - before, moved

    trims, moved = walk(8)
    assert trims == 3 and [i for i, c in enumerate([c for c in ik.calls if c[0] != "stand"])
                           if c[0] == "turn_right"] == [2, 6, 10]
    w.set(None)
    moved = w.step_once(moved)
    clock.t += 0.5  # a short pause keeps counting: step 9, no trim; step 10, none; step 11 trims
    trims, moved = walk(3, moved)
    assert trims == 1
    w.set(None)
    w.step_once(moved)
    clock.t += 2.0  # a new walk
    trims, _ = walk(9)
    assert trims == 3
    assert g.GaitSteps(forward_trim_deg=-2.5, forward_trim_every=3).trims_after(3)
    assert not g.GaitSteps(forward_trim_deg=-2.5, forward_trim_every=3, forward_trim_first=2).trims_after(3)
    on = g.GaitSteps(forward_trim_deg=-2.5, forward_trim_every=3, forward_trim_first=2).describe()
    assert on["forward_trim_first"] == 2 and on["forward_trim_reset_s"] == 2.0
    assert "forward_trim_first" not in g.GaitSteps(forward_trim_deg=-2.5).describe()


def test_worker_watchdog_and_halt_stop_the_legs():
    w, ik, clock = worker(watchdog_s=0.5)
    w.set({"gait.vx": 1})
    moved = w.step_once(None)
    clock.t += 1.0  # PC silent: the command is stale
    moved = w.step_once(moved)
    assert ik.calls[-1][0] == "stand" and moved is None
    w.halt()
    w.set({"gait.vx": 1})  # ignored after a latched stop (B)
    w.step_once(None)
    assert ik.calls[-1][0] == "stand" and w.steps_done == 1


def test_worker_thread_runs_steps_without_blocking_the_caller():
    ik = g.MockIK(step_s=0.2)
    w = g.GaitWorker(ik, watchdog_s=1.0).start()
    try:
        start = time.monotonic()
        for _ in range(10):  # a 15 Hz loop keeps sending while a 0.2 s step runs in the worker
            w.set({"gait.vx": 1})
            time.sleep(1 / 15)
        assert time.monotonic() - start < 1.0
        assert sum(c[0] == "go_forward" for c in ik.calls) >= 2
    finally:
        w.close()
    assert ik.calls[-1][0] == "stand"


def test_worker_failure_is_reported_as_fault():
    class Broken(g.MockIK):
        def go_forward(self, *a): raise OSError("servo 7 no reply")
    w = g.GaitWorker(Broken(), watchdog_s=1.0).start()
    w.set({"gait.vx": 1})
    for _ in range(100):
        if w.fault: break
        time.sleep(0.01)
    w.close()
    assert "servo 7 no reply" in w.fault


def test_locked_board_serialises_calls_from_two_threads():
    inside, overlaps = [0], []

    class Board:
        port = "uart"
        def bus_servo_set_position(self, *a):
            inside[0] += 1
            overlaps.append(inside[0])
            time.sleep(0.001)
            inside[0] -= 1
    board = g.LockedBoard(Board())
    threads = [threading.Thread(target=lambda: [board.bus_servo_set_position(0.1, []) for _ in range(50)])
               for _ in range(3)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert max(overlaps) == 1 and board.port == "uart"


def test_runtime_setup_has_no_gait_key_unless_requested():
    from lerobot_robot_spiderpi.setup_contract import runtime_setup
    limits = {j: (0, 1000) for j in ("base", "shoulder", "elbow", "wrist", "gripper")}
    home = dict(base=499, shoulder=470, elbow=60, wrist=240, gripper=111)
    arm = runtime_setup(home, limits, "stand", {"arm": 0})
    assert "gait" not in arm  # arm-task signature unchanged
    walk = runtime_setup(home, limits, "stand", {"arm": 0}, gait=g.GaitSteps().describe())
    assert walk["gait"]["channels"] == list(g.GAIT_KEYS) and walk["gait"]["fine_fraction"] == 0.25
    assert g.GaitSteps().size("gait.wz", True) == 2.5 and g.GaitSteps(fine_fraction=0.5).size("gait.vy", True) == 25.0
    with pytest.raises(ValueError):
        g.GaitSteps(fine_fraction=0)


# ---------- client and teleop (need LeRobot) ----------

def test_client_features_only_grow_with_gait():
    pytest.importorskip("lerobot")
    from lerobot_robot_spiderpi.config_spiderpi_arm import SpiderPiArmClientConfig
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    arm = SpiderPiArmClient(SpiderPiArmClientConfig())
    walk = SpiderPiArmClient(SpiderPiArmClientConfig(gait=True))
    assert list(arm.action_features) == [f"{j}.pos" for j in ("base", "shoulder", "elbow", "wrist", "gripper")]
    assert list(walk.action_features) == list(arm.action_features) + list(g.GAIT_KEYS)
    assert [k for k in walk.observation_features if k.startswith("gait.")] == list(g.GAIT_KEYS)


def walk_gamepad(**kw):
    from test_spiderpi_teleop_plugin import connected_gamepad
    # button numbers of the "default" profile the USB WirelessGamepad gets (L1 4, R1 5, R2 7, SELECT 8, START 9)
    buttons = dict(slow_button=4, gripper_open_button=5, gripper_close_button=7, done_button=8, home_button=9)
    teleop, pad = connected_gamepad(gait=True, **{**buttons, **kw})
    teleop.turn_buttons = (6, 7)  # L2 / R2 of the USB WirelessGamepad (default profile)
    return teleop, pad


def test_gamepad_legs_mode_maps_like_the_boot_pad_and_holds_the_arm():
    pytest.importorskip("lerobot")
    teleop, pad = walk_gamepad()
    start = teleop.get_action()
    assert teleop.mode == "legs" and {k: start[k] for k in g.GAIT_KEYS} == g.ZERO
    pad.hat = (0, 1)  # D-pad up = forward, arm must not move
    teleop.last_time -= 0.1
    a = teleop.get_action()
    assert a["gait.vx"] == 1.0 and all(a[f"{j}.pos"] == start[f"{j}.pos"] for j in ("base", "shoulder", "elbow"))
    pad.hat, pad.buttons = (0, 0), {4, 7}  # L1 + R2 = fine turn right (R2 is not the gripper here)
    a = teleop.get_action()
    assert a["gait.wz"] == -0.5 and a["gripper.pos"] == start["gripper.pos"]
    pad.buttons, pad.hat = set(), (-1, 0)  # D-pad left = side step left
    assert teleop.get_action()["gait.vy"] == 1.0
    pad.hat, pad.buttons, pad.axes = (0, 0), {0, 2, 5}, [-1.0, -1.0, 1.0, -1.0]  # Y, A, R1, sticks: nothing
    teleop.last_time -= 0.1
    a = teleop.get_action()
    assert all(a[k] == 0 for k in g.GAIT_KEYS) and all(a[f"{j}.pos"] == start[f"{j}.pos"]
                                                       for j in ("base", "shoulder", "elbow", "wrist", "gripper"))


def test_gamepad_start_is_arm_home_in_both_modes_and_never_discards_while_recording():
    pytest.importorskip("lerobot")
    from lerobot_teleoperator_spiderpi import episode_events
    events = dict(exit_early=False, rerecord_episode=False, stop_recording=False)
    episode_events.attach(events, managed=True)
    episode_events.set_phase("recording")
    try:
        teleop, pad = walk_gamepad()
        home = teleop.get_action()
        teleop.set_mode("arm")
        pad.axes[1] = -1.0  # move the tip away from HOME
        for _ in range(5):
            teleop.last_time -= 0.1
            moved = teleop.get_action()
        assert moved["shoulder.pos"] != home["shoulder.pos"]
        pad.axes[1], pad.buttons = 0.0, {9}  # START while recording, arm mode
        back = teleop.get_action()
        assert not events["exit_early"] and back["shoulder.pos"] == home["shoulder.pos"]
        teleop.set_mode("legs")
        assert teleop.get_action()["shoulder.pos"] == home["shoulder.pos"] and not events["exit_early"]
    finally:
        episode_events.attach(None)


def test_gamepad_mode_button_toggles_arm_and_gait_goes_to_zero():
    pytest.importorskip("lerobot")
    teleop, pad = walk_gamepad()
    seen = []
    teleop.on_mode_change = seen.append
    teleop.get_action()
    pad.buttons = {12}  # MODE press
    teleop.get_action()
    pad.buttons = set()
    assert teleop.mode == "arm" and seen == ["arm"]
    pad.axes[1] = -1.0  # now the stick moves the gripper tip, legs stand still
    teleop.last_time -= 0.1
    a = teleop.get_action()
    assert {k: a[k] for k in g.GAIT_KEYS} == g.ZERO
    pad.axes[1], pad.buttons = 0.0, {12}
    teleop.get_action()
    assert teleop.mode == "legs" and seen == ["arm", "legs"]


def test_gamepad_without_gait_is_unchanged():
    pytest.importorskip("lerobot")
    from test_spiderpi_teleop_plugin import connected_gamepad
    teleop, pad = connected_gamepad()
    assert not any(k.startswith("gait.") for k in teleop.action_features)
    pad.buttons = {12}
    assert not any(k.startswith("gait.") for k in teleop.get_action()) and teleop.mode == "arm"


def test_mock_host_with_gait_walks_acknowledges_and_reports_state(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot_robot_spiderpi.config_spiderpi_arm import SpiderPiArmClientConfig
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    from test_kit5_phase2 import start_mock_host, wait_for
    proc, cmd, obs = start_mock_host(tmp_path, "--idle-exit-s=0", "--gait")
    client = SpiderPiArmClient(SpiderPiArmClientConfig(
        remote_ip="127.0.0.1", port_zmq_cmd=cmd, port_zmq_observations=obs, gait=True,
        cameras={"arm": OpenCVCameraConfig(index_or_path=0, width=160, height=120, fps=15)}))
    try:
        client.connect()
        state = client.get_observation()
        hold = {k: state[k] for k in state if k.endswith(".pos")}
        ack = client.send_action({**hold, "gait.vx": 0.5})
        assert ack["gait.vx"] == 0.5
        assert wait_for(lambda: (client.send_action({**hold, "gait.vx": 0.5}),
                                 client.get_observation()["gait.vx"] == 0.5)[1], 5)
        ack = client.send_action(hold)  # recorder hold without gait keys: stand still
        assert ack["gait.vx"] == 0.0
        assert wait_for(lambda: (client.send_action(hold), client.get_observation()["gait.vx"] == 0.0)[1], 5)
        assert "gait" in client.last_header["_setup"]
    finally:
        if client.is_connected: client.disconnect()
        proc.terminate(); proc.wait(10)
    assert "Gait channels on" in (tmp_path / "host.log").read_text()


def test_setup_contract_current_with_gait_extends_orders(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot_robot_spiderpi import setup_contract as sc
    from lerobot_robot_spiderpi.home import JOINTS
    calibration = {j: {"id": 21 + i, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 1000}
                   for i, j in enumerate(JOINTS)}
    (tmp_path / "cal.json").write_text(json.dumps(calibration))
    context = dict(legs_mode="stand", setup_id="factory_stand_v1", camera_source="0",
                   calibration_sha256=sc.digest(calibration))
    (tmp_path / "home.json").write_text(json.dumps(dict(
        home=dict(base=499, shoulder=470, elbow=60, wrist=240, gripper=111), operator_selected=True,
        source="real_servo_feedback_operator_selected", setup_context=context)))
    common = ["current", "--home-file", str(tmp_path / "home.json"), "--calibration-file", str(tmp_path / "cal.json"),
              "--home", "499,470,60,240,111", "--setup-id", "factory_stand_v1", "--legs", "stand", "--camera", "0",
              "--fps", "15", "--task", "t", "--verified", "true"]
    sc.main(common + ["--output", str(tmp_path / "arm.json")])
    sc.main(common + ["--output", str(tmp_path / "walk.json"), "--gait"])
    arm, walk = (json.loads((tmp_path / f).read_text())["contract"] for f in ("arm.json", "walk.json"))
    assert "gait" not in arm["runtime"] and arm["action_order"] == [j + ".pos" for j in JOINTS]
    assert walk["action_order"] == walk["state_order"] == [j + ".pos" for j in JOINTS] + list(g.GAIT_KEYS)
    assert walk["runtime"]["gait"] == g.GaitSteps().describe()
    sc.main(common + ["--output", str(tmp_path / "trim.json"), "--gait", "--gait-forward-trim-deg", "-2.5"])
    trim = json.loads((tmp_path / "trim.json").read_text())["contract"]
    assert trim["runtime"]["gait"] == g.GaitSteps(forward_trim_deg=-2.5).describe() != walk["runtime"]["gait"]


# ---------- walk recorder: START in READY = arm checked at HOME, then record; each episode starts in legs ----------

from test_kit5_phase2 import HOME as PHASE2_HOME, Robot, Teleop, recorder  # noqa: E402,F401


def walk_teleop(hook=None):
    from types import SimpleNamespace as NS
    teleop = Teleop(hook)
    teleop.config = NS(**vars(teleop.config), gait=True, start_mode="legs")
    teleop.turn_buttons, teleop.mode = (6, 7), "arm"
    return teleop


def test_walk_ready_waits_for_start_not_a_dpad_touch_and_checks_home(recorder):
    statuses, robot, polls = [], Robot(), [0]

    def hook(teleop):
        if statuses[-1:] == ['READY']:
            polls[0] += 1
            if polls[0] == 5:
                teleop.joystick.hat = (0, 1)  # D-pad while carrying the robot: must not start
            if polls[0] == 20:
                sag = [True]

                def sagged():  # the next feedback read shows the arm 60 pulses off HOME (once)
                    if sag.pop() if sag else False:
                        robot.pos = dict(robot.pos, shoulder=PHASE2_HOME['shoulder'] + 60)
                robot.obs_hook = sagged
                teleop.joystick.hat, teleop.joystick.buttons = (0, 0), {9}  # START
            assert polls[0] < 500, 'READY never ended'
    teleop = walk_teleop(hook)
    run = recorder.make(teleop, robot, statuses, auto_start=False)
    run.home_and_ready(0)
    assert polls[0] == 20 and statuses[-2:] == ['READY', 'HOMING'] and robot.beeps == 1
    assert robot.moves == [PHASE2_HOME, PHASE2_HOME]  # HOMING after SELECT, then START put the arm back HOME
    assert teleop.mode == "legs"  # every episode starts walking (mode 1)


def test_walk_start_held_from_before_ready_does_not_start(recorder):
    statuses, robot, polls = [], Robot(), [0]

    def hook(teleop):
        if statuses[-1:] == ['READY']:
            polls[0] += 1
            if polls[0] == 30:
                recorder.episode_events.end_phase()  # SELECT still starts by hand
    teleop = walk_teleop(hook)
    teleop.joystick.buttons = set()
    run = recorder.make(teleop, robot, statuses, auto_start=False)
    run.home_and_ready(0)
    assert polls[0] == 30 and robot.moves == [PHASE2_HOME]  # arm already at HOME: no extra move
