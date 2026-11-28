"""Gripper-tip kinematics for the SpiderPi gamepad teleop (pure Python, no LeRobot needed)."""
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "plugins/lerobot_teleoperator_spiderpi/lerobot_teleoperator_spiderpi/arm_ik.py"
spec = importlib.util.spec_from_file_location("spiderpi_arm_ik", PATH)
ik = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ik)

LIMITS = {"base": (0, 1000), "shoulder": (0, 1000), "elbow": (0, 1000), "wrist": (0, 1000), "gripper": (200, 700)}
WORKSPACE = {"x": (-15, 15), "y": (8, 26), "z": (-8, 25)}


def test_forward_of_hiwonder_joystick_home():
    # joystick.py start pose 500/705/90/330: tip 15 cm in front, 30 cm up, gripper horizontal.
    x, y, z, pitch = ik.forward({"base": 500, "shoulder": 705, "elbow": 90, "wrist": 330})
    assert (x, y, z, pitch) == pytest.approx((0.0, 15.0, 30.0, 0.0), abs=0.05)


@pytest.mark.parametrize("point", [(0, 16, 12), (5, 15, 10), (-8, 20, 5), (0, 20, -5)])
def test_inverse_then_forward_returns_the_point_pointing_down(point):
    pulses = ik.inverse(*point)
    assert pulses is not None
    x, y, z, pitch = ik.forward(pulses)
    assert (x, y, z) == pytest.approx(point, abs=0.01)  # Hiwonder rounds cosines to 4 decimals: < 0.1 mm
    assert pitch == pytest.approx(-90.0)


def test_inverse_relaxes_pitch_when_straight_down_is_unreachable():
    pulses = ik.inverse(0, 12, 18)
    assert pulses is not None
    assert ik.forward(pulses)[3] > -90.0
    assert ik.inverse(0, 60, 0) is None  # beyond the arm's reach


def test_sideways_moves_rotate_only_the_base_direction():
    left, right = ik.inverse(5, 15, 10), ik.inverse(-5, 15, 10)
    assert left["base"] < 500 < right["base"]
    assert left["shoulder"] == pytest.approx(right["shoulder"])


def make_integrator(**kw):
    args = dict(start_xyz=(0, 16, 12), start_gripper=200, limits=LIMITS, workspace=WORKSPACE)
    args.update(kw)
    return ik.CartesianIntegrator(**args)


def test_integrator_moves_tip_at_bounded_speed():
    integ = make_integrator(linear_speed=10.0)
    integ.step({"y": 1.0}, dt=0.1)
    assert integ.xyz == pytest.approx((0, 17, 12))
    integ.step({"y": 1.0}, dt=5.0)  # stalled loop: capped at 0.2 s
    assert integ.xyz == pytest.approx((0, 19, 12))
    integ.step({"z": -1.0}, dt=0.1, slow=True)
    assert integ.xyz == pytest.approx((0, 19, 11.7))
    action = integ.step({}, dt=0.1)
    assert set(action) == {"base.pos", "shoulder.pos", "elbow.pos", "wrist.pos", "gripper.pos"}
    assert ik.forward({j: action[f"{j}.pos"] for j in ik.ARM_JOINTS})[:3] == pytest.approx((0, 19, 11.7), abs=0.1)


def test_integrator_stays_inside_workspace_and_slides_along_edges():
    integ = make_integrator(linear_speed=100.0)
    for _ in range(20):
        integ.step({"x": 1.0, "z": -1.0}, dt=0.2)
    x, y, z = integ.xyz
    assert x <= 15 and z >= -8
    assert x > 10  # kept moving sideways after z hit the floor of the box


def test_integrator_gripper_and_home():
    integ = make_integrator()
    integ.step({"gripper": 1.0, "y": 1.0}, dt=0.2)
    assert integ.gripper == pytest.approx(300)
    integ.step({"gripper": 1.0}, dt=0.2)
    integ.step({"gripper": 1.0}, dt=0.2)
    assert integ.gripper == pytest.approx(500)
    integ.reset()
    assert integ.xyz == (0, 16, 12) and integ.gripper == 200


def test_unreachable_start_is_rejected():
    with pytest.raises(ValueError):
        make_integrator(start_xyz=(0, 40, 30))


def test_start_pulses_override_start_xyz():
    home = {"base": 500, "shoulder": 463, "elbow": 147, "wrist": 140, "gripper": 200}
    integ = make_integrator(start_xyz=(0, 0, 0), start_pulses=home)
    assert integ.xyz == pytest.approx((0, 15, 10), abs=0.05)
    first = integ.step({}, dt=0.1)
    assert first == {f"{j}.pos": float(v) for j, v in home.items()}
    integ.step({"y": 1.0}, dt=0.1)
    integ.reset()
    assert integ.step({}, dt=0.1) == first
    with pytest.raises(ValueError):
        make_integrator(start_pulses={**home, "wrist": 2000})


def test_tilt_rotates_gripper_about_fixed_tip_extends_reach_and_start_resets_it():
    # KIT5 2026-11-15: with the HOME pitch locked the tip could not reach the tray; tilting forward reaches further.
    home = ik.inverse(0, 20, 12, pitch=-80, pitch_range=(-80, -80))
    integ = make_integrator(start_pulses={**home, "gripper": 307}, pitch=-80, pitch_range=(-80, -80),
                            tilt_range=(-90, -10), pitch_speed=30.0, linear_speed=10.0)
    tip = integ.xyz
    for _ in range(10):
        integ.step({"pitch": 1.0}, dt=0.1)  # 30 deg/s for 1 s
    assert integ.pitch == pytest.approx(-50, abs=0.5)
    assert integ.xyz == pytest.approx(tip)
    assert ik.forward(integ.joints)[3] == pytest.approx(-50, abs=1)
    wide = {"x": (-15, 15), "y": (8, 45), "z": (-8, 25)}
    tilted = make_integrator(start_pulses={**home, "gripper": 307}, pitch=-80, pitch_range=(-80, -80),
                             tilt_range=(-90, -10), pitch_speed=30.0, linear_speed=10.0, workspace=wide)
    for _ in range(10):
        tilted.step({"pitch": 1.0}, dt=0.1)
    locked = make_integrator(start_pulses={**home, "gripper": 307}, pitch=-80, pitch_range=(-80, -80), workspace=wide)
    for integrator in (tilted, locked):
        for _ in range(100):
            integrator.step({"y": 1.0}, dt=0.1)
    assert tilted.xyz[1] > locked.xyz[1] + 5  # model: pitch -80 reaches y~24 cm at z=12, pitch -50 ~32 cm
    integ.reset()
    assert integ.pitch == pytest.approx(-80) and integ.xyz == pytest.approx(tip)


def test_tilt_is_ignored_without_tilt_range():
    integ = make_integrator()
    before = dict(integ.joints)
    integ.step({"pitch": 1.0}, dt=0.1)
    assert integ.joints == before


def test_locked_pitch_relaxes_instead_of_freezing_when_the_wrist_hits_its_limit():
    # KIT5 2026-11-15: wrist at its calibrated minimum (49) refused every step and the arm froze.
    home = ik.inverse(0, 20, 12, pitch=-80, pitch_range=(-80, -80))
    limits = {**LIMITS, "wrist": (home["wrist"] - 5, 1000)}  # wrist almost at its lower limit at HOME
    wide = {"x": (-15, 15), "y": (8, 45), "z": (-8, 25)}
    frozen = make_integrator(start_pulses={**home, "gripper": 307}, pitch=-80, pitch_range=(-80, -80),
                             limits=limits, workspace=wide, linear_speed=10.0)
    sliding = make_integrator(start_pulses={**home, "gripper": 307}, pitch=-80, pitch_range=(-80, -80),
                              limits=limits, workspace=wide, linear_speed=10.0, tilt_range=(-90, -10))
    for integrator in (frozen, sliding):
        for _ in range(20):
            integrator.step({"y": 1.0}, dt=0.1)
    assert sliding.xyz[1] > frozen.xyz[1] + 5
    assert all(limits[j][0] <= sliding.joints[j] <= limits[j][1] for j in ik.ARM_JOINTS)
    assert sliding.pitch != -80  # the pitch gave way, the tip kept moving
    sliding.reset()
    assert sliding.pitch == pytest.approx(-80)
