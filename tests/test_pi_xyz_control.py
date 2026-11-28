"""XYZ trial must preserve HOME/pitch, coordinate several joints, and bound each step."""
import importlib.util
from pathlib import Path
import pytest

PATH = Path(__file__).resolve().parents[1] / 'kit5_arm_act/pi/pad_test_kit5.py'
spec = importlib.util.spec_from_file_location('pad_xyz_trial', PATH)
pad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pad)
ik = pad.load_kinematics()
HOME = dict(base=492, shoulder=429, elbow=186, wrist=190, gripper=666)


def test_no_input_preserves_saved_pose_exactly():
    controller = pad.cartesian_from_pose(ik, HOME)
    assert pad.bounded_cartesian_step(ik, controller, {}, .04) == {j+'.pos': float(v) for j,v in HOME.items()}
    assert controller.pitch == pytest.approx(ik.forward(HOME)[3])


@pytest.mark.parametrize('axis', ['x','y','z'])
def test_single_axis_moves_tip_in_that_direction_without_changing_pitch(axis):
    controller = pad.cartesian_from_pose(ik, HOME)
    before = tuple(controller.xyz)
    action = pad.bounded_cartesian_step(ik, controller, {axis: 1.}, .04)
    fk = ik.forward({j: action[j+'.pos'] for j in ik.ARM_JOINTS})
    for i,a in enumerate('xyz'):
        assert fk[i] == pytest.approx(before[i] + (.24 if a == axis else 0.), abs=.015)
    assert fk[3] == pytest.approx(controller.pitch, abs=.05)
    if axis in ('y','z'):
        assert sum(abs(action[j+'.pos'] - HOME[j]) > .1 for j in ik.ARM_JOINTS) >= 2


def test_large_tick_scales_xyz_move_and_gripper_remains_independent():
    controller = pad.cartesian_from_pose(ik, HOME, speed=100.)
    action = pad.bounded_cartesian_step(ik, controller, {'y': 1., 'z': 1.}, 2.)
    assert max(abs(action[j+'.pos'] - HOME[j]) for j in ik.ARM_JOINTS) <= 8.
    joints = dict(controller.joints)
    pad.bounded_cartesian_step(ik, controller, {'gripper': -1.}, .04)
    assert controller.joints == joints and controller.gripper < HOME['gripper']


def test_gripper_speed_is_not_reduced_when_ik_scales_the_xyz_step():
    controller = pad.cartesian_from_pose(ik, HOME, speed=100.)
    pad.bounded_cartesian_step(ik,controller,{'y':1.,'z':1.,'gripper':-1.},.04,max_step=1.)
    assert controller.last_step_scale < 1.
    assert controller.gripper == pytest.approx(HOME['gripper']-5.)


def test_inverse_retains_subpulse_continuity_close_to_extension():
    for elbow in (499.,499.8,499.95,500.):
        pose=dict(base=500,shoulder=250,elbow=elbow,wrist=125)
        x,y,z,pitch=ik.forward(pose)
        solved=ik.inverse(x,y,z,pitch=pitch,pitch_range=(pitch,pitch))
        assert solved is not None
        assert solved==pytest.approx(pose,abs=1e-5)
