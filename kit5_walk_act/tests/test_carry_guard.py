import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "tools"))
sys.path.insert(0, str(KIT.parent / "plugins/lerobot_robot_spiderpi"))

from carry_guard import (ALIGN_MAX, ALIGN_TOP, ARM_KEYS, GRIP, CarryGuard, CommandDeadband, TagStopReference,
                         block_top, start_block)
from lerobot_robot_spiderpi.gait import ZERO


HOME = dict(zip(ARM_KEYS, (500, 615, 80, 200), strict=True))
CONTRACT = {
    "fps": 15,
    "runtime": {
        "home": {**{k.removesuffix(".pos"): v for k, v in HOME.items()}, "gripper": 111},
        "joint_limits": {"gripper": [99, 655]},
        "cameras": {"arm": {"width": 640, "height": 480}},
    },
}
WALK = {**ZERO, "gait.vx": 1.0}


def feedback(grip, gait=ZERO, **arm):
    return HOME | arm | {GRIP: grip} | gait


def block(x=285):
    image = np.full((480, 640, 3), 255, dtype=np.uint8)
    image[285:355, x:x + 70] = (0, 0, 245)
    return image


class Trial:
    def __init__(self, reference=None):
        self.guard = CarryGuard(CONTRACT, reference)
        self.t = 0

    def ticks(self, requested, state, n=1, frame=None):
        results = []
        for _ in range(n):
            results.append(self.guard.command(requested, state, frame, self.t / 15))
            self.t += 1
        return results

    def walk(self):
        request = feedback(655, WALK)
        self.ticks(request, feedback(109))
        assert all(r["gait.vx"] == 0 for r in self.ticks(request, feedback(425, **{"wrist.pos": 280}), 10))
        assert self.guard.phase == "home"
        assert self.ticks(request, feedback(425), 5)[-1]["gait.vx"] == 1
        self.ticks(request, feedback(425, WALK))


def test_missed_grasp_blocks_gait_and_retries_once_from_home():
    trial = Trial()
    request = feedback(655, WALK)
    trial.ticks(request, feedback(108), frame=block())
    results = trial.ticks(request, feedback(643, **{"shoulder.pos": 240}), 5)
    assert all(r["gait.vx"] == 0 for r in results)
    assert trial.guard.phase == "retry_home"
    assert results[-1][GRIP] == 111
    trial.ticks(request, feedback(110), 5, frame=block(x=300))
    assert trial.guard.phase == "grasp" and trial.guard.attempt == 2 and trial.guard.reset_requested
    results = trial.ticks(request, feedback(647), 6)
    assert trial.guard.finished and trial.guard.phase == "failed"
    assert all(r["gait.vx"] == 0 for r in results)


def test_retry_stops_when_the_block_moved_away():
    trial = Trial()
    request = feedback(655, WALK)
    trial.ticks(request, feedback(108), frame=block())
    trial.ticks(request, feedback(647), 5)
    trial.ticks(request, feedback(110), 5, frame=block(x=390))
    assert trial.guard.phase == "failed" and trial.guard.attempt == 1


def test_retry_finds_block_high_in_the_shortline_camera_view():
    region = (0.26, 0, 0.71, 0.47)
    frame = np.roll(block(), -205, axis=0)
    assert start_block(frame) is None
    assert start_block(frame, region) is not None

    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, start_region=region)
    request = feedback(655, WALK)
    trial.ticks(request, feedback(108), frame=frame)
    trial.ticks(request, feedback(647), 5)
    results = trial.ticks(request, feedback(110), 5, frame=np.roll(frame, 12, axis=1))
    assert trial.guard.phase == "grasp" and trial.guard.attempt == 2
    assert all(result["gait.vx"] == 0 for result in results)


def test_policy_release_waits_for_the_legs_to_settle():
    trial = Trial()
    trial.walk()
    assert trial.ticks(feedback(110, WALK), feedback(425, WALK), 5)[-1][GRIP] == 655
    results = trial.ticks(feedback(110), feedback(425, WALK), 20)
    assert trial.guard.phase == "stop"
    assert all(r[GRIP] == 655 for r in results)
    results = trial.ticks(feedback(110), feedback(425), 15)
    assert results[0][GRIP] == 655 and results[-1][GRIP] == 111
    trial.ticks(feedback(110), feedback(116), 32)
    assert trial.guard.phase == "done"


def test_release_fallback_after_the_policy_stands_still_at_the_basket():
    # 24/11: a policy walked, stopped and held the grip closed for 100 s; the fallback releases after 4 s still.
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, release_fallback_s=4)
    trial.walk()
    hold = feedback(655)
    trial.ticks(hold, feedback(425, WALK), 30)  # legs still finishing the last step: no countdown yet
    trial.ticks(hold, feedback(425), 59)
    assert trial.guard.phase == "walk"
    trial.ticks(hold, feedback(425), 2)
    assert trial.guard.phase == "stop" and trial.guard.release_trigger == "fallback"
    results = trial.ticks(hold, feedback(425), 15)
    assert trial.guard.phase == "release" and results[-1][GRIP] == 111
    trial.ticks(hold, feedback(116), 32)
    assert trial.guard.phase == "done" and trial.guard.report()["release_trigger"] == "fallback"


def test_release_fallback_off_by_default_and_reset_by_walking():
    trial = Trial()
    trial.walk()
    trial.ticks(feedback(655), feedback(425), 150)
    assert trial.guard.phase == "walk"

    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, release_fallback_s=4)
    trial.walk()
    trial.ticks(feedback(655), feedback(425), 45)
    trial.ticks(feedback(655, WALK), feedback(425, WALK), 3)  # walks again: countdown restarts
    trial.ticks(feedback(655), feedback(425), 45)
    assert trial.guard.phase == "walk"


def check_turn_survives_the_busy_forward_step_and_blocks_release(final_turn_fine, sent):
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, retain_final_turn=True, final_turn_fine=final_turn_fine)
    trial.walk()
    right = ZERO | {"gait.wz": -1.0}
    executed = ZERO | {"gait.wz": sent}
    assert trial.ticks(feedback(655, right), feedback(425, WALK), 10)[-1]["gait.wz"] == 0
    # The policy ends its turn request before the forward step finishes, then requests release.
    assert trial.ticks(feedback(110), feedback(425, WALK), 8)[-1][GRIP] == 655
    assert trial.guard.phase == "walk"
    requests = trial.ticks(feedback(110), feedback(425), 8)
    assert all(r["gait.wz"] == sent and r[GRIP] == 655 for r in requests)
    requests = trial.ticks(feedback(110, right), feedback(425, executed), 15)
    assert all(r["gait.wz"] == 0 and r[GRIP] == 655 for r in requests)
    assert trial.guard.phase == "walk"
    requests = trial.ticks(feedback(110), feedback(425), 20)
    assert all(r["gait.wz"] == 0 for r in requests) and requests[-1][GRIP] == 111
    assert trial.guard.turn_done and trial.guard.release_trigger == "policy"


def test_policy_turn_survives_the_busy_forward_step_with_the_requested_size():
    # 26/11: every recorded final turn is a normal 10 deg step and the policy asks wz ~ -1: send a normal turn.
    check_turn_survives_the_busy_forward_step_and_blocks_release(final_turn_fine=False, sent=-1.0)


def test_final_turn_fine_keeps_the_25_11_fine_step():
    check_turn_survives_the_busy_forward_step_and_blocks_release(final_turn_fine=True, sent=-.5)


def test_retained_turn_is_fine_only_if_every_request_was_fine():
    for requests, sent in (([-.5, -.5], -.5), ([-.45, -1.05], -1.0), ([-1.05, -.4], -1.0)):
        trial = Trial()
        trial.guard = CarryGuard(CONTRACT, retain_final_turn=True)
        trial.walk()
        for wz in requests:  # requested while the forward step is still executing
            assert trial.ticks(feedback(655, ZERO | {"gait.wz": wz}), feedback(425, WALK))[-1]["gait.wz"] == 0
        assert trial.ticks(feedback(655), feedback(425))[-1]["gait.wz"] == sent
        trial.ticks(feedback(655), feedback(425, ZERO | {"gait.wz": sent}))
        assert trial.guard.turn_seen  # gait feedback of the same size confirms it


def test_policy_can_cancel_a_retained_turn_and_a_stop_needs_no_turn():
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, retain_final_turn=True)
    trial.walk()
    trial.ticks(feedback(655, ZERO | {"gait.wz": -.5}), feedback(425, WALK))
    assert trial.ticks(feedback(655, WALK), feedback(425, WALK))[-1]["gait.vx"] == 1
    requests = trial.ticks(feedback(110), feedback(425), 20)
    assert all(r["gait.wz"] == 0 for r in requests) and requests[-1][GRIP] == 111


def test_turn_uses_the_learned_direction_and_stops_holding_if_unconfirmed():
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, retain_final_turn=True, release_fallback_s=1)
    trial.walk()
    # A request received at the forward-step boundary is also turned once, with the requested size.
    left = ZERO | {"gait.wz": 1.0}
    assert trial.ticks(feedback(655, left), feedback(425))[-1]["gait.wz"] == 1.0
    requests = trial.ticks(feedback(110), feedback(425), 48)
    assert all(r[GRIP] == 655 for r in requests)
    assert trial.guard.phase == "failed" and trial.guard.release_trigger is None
    assert requests[-1]["gait.wz"] == 0


def test_grasp_latch_holds_the_arm_and_closes_fully_until_the_hold_is_confirmed():
    # 24/11 run 3: the policy ramped the close over 1.8 s and lifted before the gripper had closed.
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, grasp_latch=True)
    low = {"shoulder.pos": 200, "elbow.pos": 170, "wrist.pos": 440}
    trial.ticks(feedback(111, **low), feedback(111, **low), 3)
    assert trial.guard.latched is None
    result = trial.ticks(feedback(320, **low), feedback(140, **low))[-1]
    assert result[GRIP] == 655 and result["shoulder.pos"] == 200
    lifting = feedback(450, WALK, **{"shoulder.pos": 300, "elbow.pos": 140, "wrist.pos": 380})
    results = trial.ticks(lifting, feedback(470, **low), 3)
    assert all(r["shoulder.pos"] == 200 and r[GRIP] == 655 and r["gait.vx"] == 0 for r in results)
    trial.ticks(lifting, feedback(425, **low), 5)
    assert trial.guard.phase == "home" and trial.guard.latched is None
    assert any(e["reason"].startswith("latch") for e in trial.guard.events)


def test_grasp_latch_off_by_default_and_reset_for_the_retry():
    trial = Trial()
    low = {"shoulder.pos": 200}
    result = trial.ticks(feedback(320, **low), feedback(140, **low))[-1]
    assert result[GRIP] == 320 and trial.guard.latched is None

    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, grasp_latch=True)
    request = feedback(655, WALK)
    trial.ticks(request, feedback(108), frame=block())
    assert trial.guard.latched is not None
    trial.ticks(request, feedback(647), 5)
    assert trial.guard.phase == "retry_home" and trial.guard.latched is None


def near_block(top):
    """Arm view at the grasp: the block reaches the bottom of the image, its top edge at `top` px."""
    image = np.full((480, 640, 3), 255, dtype=np.uint8)
    image[top:, 180:460] = (0, 0, 245)
    return image


def test_block_top_reads_the_grasp_view():
    assert block_top(near_block(200)) == 200
    assert block_top(np.full((480, 640, 3), 255, dtype=np.uint8)) is None


class LoadedShoulder:
    """Shoulder that settles 21 pulses below its target, trailing and moving in bursts (25/11 evening runs)."""

    def __init__(self, target, px_per_pulse=6.5, top_at_212=170):
        self.state, self.k, self.top_at_212 = target - 30.0, px_per_pulse, top_at_212

    def step(self, target):
        error = target - 21 - self.state
        if abs(error) >= 3:  # stiction, then a burst
            self.state += max(-18, min(18, error * .6))
        return self.state

    def frame(self):
        top = int(self.top_at_212 + self.k * (self.state - 212))
        return None if top >= 470 else near_block(max(0, top))


def run_align(trial, plant, low, ticks=120):
    command = low["shoulder.pos"]
    request = feedback(320, **low)
    trace = []
    for _ in range(ticks):
        shoulder = plant.step(command)
        image = plant.frame()
        result = trial.ticks(request, feedback(190, **{"shoulder.pos": shoulder}),
                             frame=image if image is not None else np.full((480, 640, 3), 255, np.uint8))[-1]
        command = result["shoulder.pos"]
        trace.append((shoulder, result[GRIP]))
        if result[GRIP] == 655:
            break
        assert result[GRIP] <= 190 and result["gait.vx"] == 0
    return result, trace


def test_grasp_align_steps_to_the_recorded_view_with_a_trailing_shoulder():
    # 25/11: a ramp overshot (+40 sent while the arm trailed 30-40, then jumped) and closed above the block.
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, grasp_align=True)
    low = {"shoulder.pos": 233, "elbow.pos": 172, "wrist.pos": 443}
    trial.ticks(feedback(250, **low), feedback(190, **{"shoulder.pos": 203}), frame=near_block(100))
    plant = LoadedShoulder(233)
    result, _ = run_align(trial, plant, low)
    assert result[GRIP] == 655
    top = plant.top_at_212 + 6.5 * (plant.state - 212)
    assert ALIGN_TOP - 30 <= top <= 400, top
    assert 0 < result["shoulder.pos"] - 233 <= ALIGN_MAX
    reasons = [e["reason"] for e in trial.guard.events]
    assert reasons[0].startswith("align") and reasons[1].startswith("latch after align")
    held = trial.ticks(feedback(450, **{"shoulder.pos": 300}), feedback(470, **{"shoulder.pos": plant.state}), 3)
    assert all(r["shoulder.pos"] == result["shoulder.pos"] and r[GRIP] == 655 for r in held)


def test_grasp_align_steps_back_after_an_overshoot():
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, grasp_align=True)
    low = {"shoulder.pos": 233}
    trial.ticks(feedback(250, **low), feedback(190, **{"shoulder.pos": 203}), frame=near_block(100))
    plant = LoadedShoulder(233, px_per_pulse=14)  # far steeper than assumed: the first raise loses the block
    result, _ = run_align(trial, plant, low)
    assert result[GRIP] == 655
    assert trial.guard.events[-1]["reason"].count("->") >= 1
    assert plant.frame() is not None  # closed with the block back in view


def test_grasp_align_caps_the_raise_and_skips_without_a_block():
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, grasp_align=True)
    low = {"shoulder.pos": 220}
    trial.ticks(feedback(200, **low), feedback(190, **{"shoulder.pos": 200}), frame=near_block(10))
    results = trial.ticks(feedback(320, **low), feedback(190, **{"shoulder.pos": 200}), 60, frame=near_block(10))
    closing = [r for r in results if r[GRIP] == 655]
    assert closing and closing[0]["shoulder.pos"] == 220 + ALIGN_MAX

    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, grasp_align=True)
    results = trial.ticks(feedback(320, **low), feedback(190, **{"shoulder.pos": 200}), 8)
    assert results[-1][GRIP] == 655 and results[-1]["shoulder.pos"] == 220


def test_grasp_align_ignores_a_close_requested_at_home_and_allows_three_attempts():
    # 25/11 runs 2 and 3: after the reset to HOME the policy asked to close at once and the latch closed there.
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, grasp_align=True, max_attempts=3)
    request = feedback(655, WALK)
    trial.ticks(request, feedback(108), frame=block())
    assert trial.guard.align is None and trial.guard.latched is None
    low = {"shoulder.pos": 240}
    for attempt in (1, 2, 3):
        assert trial.guard.attempt == attempt
        trial.ticks(feedback(655, **low), feedback(150, **low), 6)  # no block in view: close once the arm is still
        assert trial.guard.latched is not None
        trial.ticks(request, feedback(647, **low), 5)
        if attempt < 3:
            assert trial.guard.phase == "retry_home"
            trial.ticks(request, feedback(110), 5, frame=block(x=300))
            assert trial.guard.phase == "grasp"
    assert trial.guard.phase == "failed" and trial.guard.report()["max_attempts"] == 3


def test_grasp_align_retry_refuses_a_turned_block():
    trial = Trial()
    trial.guard = CarryGuard(CONTRACT, grasp_align=True)
    request = feedback(655, WALK)
    trial.ticks(request, feedback(108), frame=block())
    low = {"shoulder.pos": 240}
    trial.ticks(feedback(655, **low), feedback(150, **low), 6)
    trial.ticks(request, feedback(647, **low), 5)
    assert trial.guard.phase == "retry_home"
    turned = np.full((480, 640, 3), 255, dtype=np.uint8)
    corners = cv2.boxPoints(((320, 320), (66, 66), 30)).astype(np.int32)
    cv2.fillPoly(turned, [corners], (0, 0, 245))
    trial.ticks(request, feedback(110), 5, frame=turned)
    assert trial.guard.phase == "failed"


def test_tag_release_requires_pose_match_after_stopping(tmp_path):
    image = np.full((480, 640, 3), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(dictionary, 2, 80)
    image[100:180, 270:350] = marker[:, :, None]
    path = tmp_path / "stop.png"
    assert cv2.imwrite(str(path), image)
    trial = Trial(TagStopReference(path, CONTRACT))
    trial.walk()
    assert trial.ticks(feedback(110), feedback(425), 25)[-1][GRIP] == 655
    assert trial.guard.phase == "walk"
    trial.ticks(feedback(655, WALK), feedback(425, WALK), 3, frame=image)
    assert trial.guard.phase == "stop"
    shifted_view = np.roll(image, 25, axis=1)
    assert trial.ticks(feedback(110), feedback(425), 15, frame=shifted_view)[-1][GRIP] == 655
    results = trial.ticks(feedback(110), feedback(425), 15, frame=image)
    assert results[0][GRIP] == 655 and results[-1][GRIP] == 111


def test_offline_gate_checks_grasp_and_the_complete_gait_sequence():
    from offline_carry_probe import gate

    home = np.array([500, 615, 80, 200, 111])
    correct = np.tile(np.r_[home, 0, 0, 0].astype(float), (200, 1))
    correct[10:41, 1] = 240
    correct[30:165, 4] = 655
    correct[50:142, 5] = 1
    assert gate(correct, correct, home)["gate_pass"]

    late_walk = correct.copy()
    late_walk[166:, 5] = 1
    result = gate(correct, late_walk, home)
    assert not result["gate_pass"] and result["released_while_walking"]

    no_reach = correct.copy()
    no_reach[10:41, :4] = home[:4]
    assert not gate(correct, no_reach, home)["gate_pass"]

    backwards = correct.copy()
    backwards[50:142, 5] = -1
    assert gate(correct, backwards, home)["direction_frac"] == 0
    assert not gate(correct, backwards, home)["gate_pass"]


def test_rollout_hook_filters_commands_and_preserves_holding_on_teardown(monkeypatch):
    from lerobot.rollout.strategies.base import BaseStrategy
    from lerobot_robot_spiderpi import setup_contract
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    from walk_rollout import install_carry_guard

    robot = SimpleNamespace(last_state=feedback(109), last_frames={"arm": block()})
    sent = []
    record = {}
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(cfg=SimpleNamespace(return_to_initial_position=True), shutdown_event=Event())
    )

    def send(_, action, **extra):
        sent.append((action, extra))
        return action

    def run(_, context):
        assert not context.runtime.cfg.return_to_initial_position
        SpiderPiArmClient.send_action(robot, feedback(655, WALK), _move_s=1)
        SpiderPiArmClient.send_action(robot, feedback(655, WALK))

    monkeypatch.setattr(setup_contract, "read_manifest", lambda _: {"contract": CONTRACT})
    monkeypatch.setattr(SpiderPiArmClient, "send_action", send)
    monkeypatch.setattr(BaseStrategy, "run", run)
    install_carry_guard("fixture", None, record)
    BaseStrategy.run(None, ctx)
    assert sent[0][1] == {"_move_s": 1}
    assert sent[1][0]["gait.vx"] == 0
    assert record["carry_guard"]["blocked_gait_ticks"] == 1


def test_grasp_first_switches_to_ensembling_on_measured_home(monkeypatch):
    from lerobot.rollout.strategies.base import BaseStrategy
    from lerobot_robot_spiderpi import setup_contract
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    from walk_rollout import install_carry_guard

    robot = SimpleNamespace(last_state=feedback(109), last_frames={"arm": block()})
    policy = SimpleNamespace(
        config=SimpleNamespace(type="act", temporal_ensemble_coeff=.01),
        predict_action_chunk=lambda _: np.array([[1, 2]]),
        select_action=lambda _: np.array([3]),
    )
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(cfg=SimpleNamespace(return_to_initial_position=True), shutdown_event=Event()),
        policy=SimpleNamespace(policy=policy),
    )

    def run(_, context):
        assert policy.select_action({}).item() == 1
        request = feedback(655, WALK)
        SpiderPiArmClient.send_action(robot, request)
        robot.last_state = feedback(425, **{"wrist.pos": 280})
        for _ in range(5):
            SpiderPiArmClient.send_action(robot, request)
        assert policy.select_action({}).item() == 1
        robot.last_state = feedback(425)
        for _ in range(5):
            SpiderPiArmClient.send_action(robot, request)
        assert policy.select_action({}).item() == 3

    monkeypatch.setattr(setup_contract, "read_manifest", lambda _: {"contract": CONTRACT})
    monkeypatch.setattr(SpiderPiArmClient, "send_action", lambda _, action: action)
    monkeypatch.setattr(BaseStrategy, "run", run)
    original = policy.select_action
    record = {}
    install_carry_guard("fixture", None, record, grasp_first=True)
    BaseStrategy.run(None, ctx)
    assert policy.select_action is original
    assert record["carry_guard"]["grasp_first"]


def test_te_grasp_ensembles_until_measured_home_then_queues_fresh_chunks(monkeypatch):
    from lerobot.rollout.strategies.base import BaseStrategy
    from lerobot_robot_spiderpi import setup_contract
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    from walk_rollout import install_carry_guard

    robot = SimpleNamespace(last_state=feedback(109), last_frames={"arm": block()})
    calls = []
    def chunk(_):
        calls.append(1)
        return np.array([[10 * len(calls) + 1, 10 * len(calls) + 2, 10 * len(calls) + 3]])
    policy = SimpleNamespace(config=SimpleNamespace(type="act", temporal_ensemble_coeff=.01),
                             predict_action_chunk=chunk, select_action=lambda _: np.array([3]))
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(cfg=SimpleNamespace(return_to_initial_position=True), shutdown_event=Event()),
        policy=SimpleNamespace(policy=policy))

    def run(_, context):
        assert policy.select_action({}).item() == 3  # grasp: temporal ensembling
        request = feedback(655, WALK)
        SpiderPiArmClient.send_action(robot, request)
        robot.last_state = feedback(425, **{"wrist.pos": 280})
        for _ in range(5):
            SpiderPiArmClient.send_action(robot, request)
        assert policy.select_action({}).item() == 3 and not calls  # holding, HOME not reached yet
        robot.last_state = feedback(425)
        for _ in range(5):
            SpiderPiArmClient.send_action(robot, request)
        assert [policy.select_action({}).item() for _ in range(3)] == [11, 12, 21]  # queue of 2, fresh chunk

    monkeypatch.setattr(setup_contract, "read_manifest", lambda _: {"contract": CONTRACT})
    monkeypatch.setattr(SpiderPiArmClient, "send_action", lambda _, action: action)
    monkeypatch.setattr(BaseStrategy, "run", run)
    original = policy.select_action
    record = {}
    install_carry_guard("fixture", None, record, te_grasp=2)
    BaseStrategy.run(None, ctx)
    assert policy.select_action is original and record["carry_guard"]["te_grasp"] == 2


def test_home_ramp_reaches_home_when_the_loaded_shoulder_sags():
    """Holding the block, the shoulder sat 20+ pulses below its goal. A ramp stepped from feedback stalled
    halfway (shoulder ~250 of 470) for 100 s; the ramp must step from the last target sent, like the START ramp."""
    trial = Trial()
    grasp = {"shoulder.pos": 155.0, "elbow.pos": 115.0, "wrist.pos": 772.0}
    request = feedback(655, WALK, **grasp)  # the policy keeps asking for the grasp pose and to walk
    trial.ticks(request, feedback(109, **grasp))
    trial.ticks(request, feedback(425, **grasp), 5)
    assert trial.guard.phase == "home"
    state = feedback(425, **grasp)
    for _ in range(80):
        sent = trial.ticks(request, state)[-1]
        sag = 40 if HOME["shoulder.pos"] - sent["shoulder.pos"] > 30 else 8
        state = state | {k: sent[k] for k in ARM_KEYS} | {"shoulder.pos": sent["shoulder.pos"] - sag}
        if trial.guard.phase == "walk":
            break
    assert trial.guard.phase == "walk"
    assert all(abs(sent[k] - HOME[k]) < 1e-6 for k in ARM_KEYS)
    assert sent["gait.vx"] == 1 and sent[GRIP] == 655


def test_deadband_holds_sub_threshold_jitter_and_passes_real_moves():
    band = CommandDeadband(2)
    first = band(feedback(185.04, WALK, **{"shoulder.pos": 228.4}))
    assert first["shoulder.pos"] == 228 and first[GRIP] == 185 and first["gait.vx"] == 1.0
    jitter = [band(feedback(185 + d, **{"shoulder.pos": 228 + d, "base.pos": 500.6 - d})) for d in (0.6, -0.4, 1.2)]
    assert all(cmd["shoulder.pos"] == 228 and cmd[GRIP] == 185 and cmd["base.pos"] == 500 for cmd in jitter)
    moved = band(feedback(185, **{"shoulder.pos": 231.2}))
    assert moved["shoulder.pos"] == 231 and moved["base.pos"] == 500  # only the moved joint changes
    closing = band(feedback(420, **{"shoulder.pos": 231}))
    assert closing[GRIP] == 420
    assert band.report() == dict(pulses=2.0, ticks=6, changed_ticks=3)


def test_deadband_cuts_writes_while_the_policy_holds_still():
    # ACT-like 1-pulse jitter while the arm should be still (robot 25/11: 3.5 changed goals per 6 still ticks)
    ticks = [(228.6, 446.4, 184.2), (227.8, 446.9, 185.1), (228.6, 446.6, 184.6), (227.8, 447.3, 184.8),
             (228.6, 446.8, 185.3), (227.8, 446.2, 184.6)]
    band = CommandDeadband(2)
    goals = [tuple(band(feedback(g, **{"shoulder.pos": s, "wrist.pos": w}))[k] for k in CommandDeadband.KEYS)
             for s, w, g in ticks]
    raw = [tuple(round(v) for v in (500, s, 80, w, g)) for s, w, g in ticks]
    assert sum(a != b for a, b in zip(raw, raw[1:])) >= 4
    assert len(set(goals)) == 1


def test_rollout_hook_applies_the_deadband_after_the_guard(monkeypatch):
    from lerobot.rollout.strategies.base import BaseStrategy
    from lerobot_robot_spiderpi import setup_contract
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    from walk_rollout import install_carry_guard

    robot = SimpleNamespace(last_state=feedback(109), last_frames={"arm": block()})
    sent, record = [], {}
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(cfg=SimpleNamespace(return_to_initial_position=True), shutdown_event=Event())
    )

    def send(_, action, **extra):
        sent.append(action)
        return action

    def run(_, context):
        for shoulder in (400.2, 400.9, 399.4, 396.0):
            SpiderPiArmClient.send_action(robot, feedback(150, **{"shoulder.pos": shoulder}))

    monkeypatch.setattr(setup_contract, "read_manifest", lambda _: {"contract": CONTRACT})
    monkeypatch.setattr(SpiderPiArmClient, "send_action", send)
    monkeypatch.setattr(BaseStrategy, "run", run)
    install_carry_guard("fixture", None, record, write_deadband=2)
    BaseStrategy.run(None, ctx)
    assert [a["shoulder.pos"] for a in sent] == [400, 400, 400, 396]
    assert record["carry_guard"]["write_deadband"]["changed_ticks"] == 2
