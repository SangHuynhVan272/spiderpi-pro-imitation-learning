"""Rollout host writes only the servos whose goal changed (25/11/2026); the default (recording) writes all five."""
from types import SimpleNamespace

from lerobot_robot_spiderpi.hardware import JOINTS, SERVO_IDS, ArmBus, ArmController

LIMITS = {j: (0, 1000) for j in JOINTS}
START = {"base": 500, "shoulder": 228, "elbow": 180, "wrist": 446, "gripper": 185}


class Board:
    def __init__(self):
        self.packets = []

    def bus_servo_set_position(self, duration, positions):
        self.packets.append((duration, positions))


def controller(**kw):
    bus = ArmBus.__new__(ArmBus)  # no UART: only write() is used
    bus.board, bus.last = Board(), dict(START)
    arm = ArmController(bus, LIMITS, home=START, max_relative=40.0, move_time_s=0.1, **kw)
    arm.present = dict(START)
    return arm, bus.board.packets


def gripper_ramp(arm):
    for grip in (185, 194, 203, 212):  # carry ACT before a close: only the gripper moves
        arm.send(START | {"gripper": grip})


def test_default_writes_every_servo_whenever_a_goal_changes():
    arm, packets = controller()
    gripper_ramp(arm)
    assert len(packets) == 4 and all(len(p[1]) == 5 for p in packets)  # the shoulder is re-sent each tick


def test_changed_joints_mode_leaves_the_still_shoulder_alone():
    arm, packets = controller(write_changed_only=True)
    gripper_ramp(arm)
    assert len(packets[0][1]) == 5  # first write after start/hold sets every servo
    assert [p[1] for p in packets[1:]] == [[[SERVO_IDS["gripper"], g]] for g in (194, 203, 212)]
    arm.send(START | {"gripper": 212, "shoulder": 236})
    assert packets[-1][1] == [[SERVO_IDS["shoulder"], 236]]
    arm.send(START | {"gripper": 212, "shoulder": 236})  # unchanged goal: no write, as before
    assert len(packets) == 5
    arm.hold = lambda: setattr(arm, "last_goal", None) or setattr(arm, "last_written", None)
    arm.hold()
    arm.send(START)
    assert len(packets[-1][1]) == 5  # after a hold the next write re-bases every servo


def test_changed_joints_mode_skips_an_empty_write_when_the_squeeze_holds_the_gripper():
    arm, packets = controller(write_changed_only=True)
    arm.squeeze = SimpleNamespace(limit=lambda target, present: 425)  # clamped on the block
    arm.send(START | {"gripper": 600})
    n = len(packets)
    arm.send(START | {"gripper": 610})  # goal moved, squeeze-limited write unchanged
    assert len(packets) == n
