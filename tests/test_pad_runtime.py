"""Input, scheduling and I/O regressions for responsive standalone manual XYZ control."""
import json
import math
import threading
from pathlib import Path

import pytest
from lerobot_robot_spiderpi.gamepad import cartesian_rates
from lerobot_robot_spiderpi.gamepad import PadState
from lerobot_robot_spiderpi import control_runtime as runtime


@pytest.mark.parametrize('hat,expected', [((-1,0),(-1,0)),((1,0),(1,0)),((0,1),(0,1)),((0,-1),(0,-1))])
def test_dpad_alone_controls_xy(hat,expected):
    rates=cartesian_rates({},hat)
    assert (rates['x'],rates['y'])==expected


def test_diagonal_motion_is_normalized_and_dpad_overrides_same_axis():
    rates=cartesian_rates({'x':-1.,'y':1.,'z':1.},(1,0))
    assert rates['x']>0
    assert math.sqrt(sum(v*v for v in rates.values()))==pytest.approx(1.)
    assert rates['x'] > rates['y']  # D-pad overrides X; Y retains the stick's radial magnitude
    diagonal=cartesian_rates({},(1,1))
    assert diagonal['x']==pytest.approx(diagonal['y'])


def test_soft_deadzone_has_no_velocity_jump_at_the_threshold():
    assert cartesian_rates({'x':.149})['x']==0
    assert 0 < cartesian_rates({'x':.151})['x'] < .002
    assert cartesian_rates({'x':1.})['x']==1.


def test_input_change_clock_ignores_small_jitter_but_tracks_accumulated_movement_and_buttons():
    state=PadState()
    state.update(name='pad',axes=[0.]*4,buttons=[0]*10,hats=[(0,0)])
    initial=state.snapshot()['input_sequence']
    state.update(name='pad',axes=[.008,0,0,0],buttons=[0]*10,hats=[(0,0)])
    assert state.snapshot()['input_sequence']==initial
    state.update(name='pad',axes=[.03,0,0,0],buttons=[0]*10,hats=[(0,0)])
    assert state.snapshot()['input_sequence']==initial+1
    pressed=[0]*10;pressed[3]=1
    state.update(name='pad',axes=[.03,0,0,0],buttons=pressed,hats=[(0,0)])
    assert state.snapshot()['input_sequence']==initial+2
    assert 0 <= state.snapshot()['change_age_s'] < 1.


def test_l1_is_optional_and_scales_both_xyz_and_gripper():
    ramp=runtime.VelocityRamp(acceleration=180.)
    for _ in range(10): normal=ramp.step({'y':1.,'gripper':-1.},.02)
    assert normal['y']==1. and normal['gripper']==-1.
    for _ in range(10): slow=ramp.step({'y':1.,'gripper':-1.},.02,slow=True)
    assert slow['y']==.25 and slow['gripper']==-.25


def test_velocity_changes_are_bounded_and_release_settles_quickly():
    ramp=runtime.VelocityRamp(acceleration=180.)
    first=ramp.step({'x':1.},.02)
    assert 0 < first['x'] < 1.
    second=ramp.step({'x':1.},.02)
    assert second['x']==1.
    for _ in range(3): stopped=ramp.step({},.02)
    assert stopped['x']==pytest.approx(0.)


def test_sd_write_blocking_does_not_block_control_and_final_snapshot_is_saved(tmp_path,monkeypatch):
    entered,release=threading.Event(),threading.Event()
    original=Path.write_text
    def delayed_write(path,*a,**kw):
        entered.set()
        assert release.wait(2)
        return original(path,*a,**kw)
    monkeypatch.setattr(Path,'write_text',delayed_write)
    writer=runtime.AsyncStatus(tmp_path/'status.json')
    writer.submit({'sequence':0})
    assert entered.wait(1)
    for i in range(1,20): writer.submit({'sequence':i})  # returns while writer is blocked
    release.set()
    writer.close({'sequence':20,'phase':'stopped'})
    assert json.loads((tmp_path/'status.json').read_text())['sequence']==20
    assert not writer.thread.is_alive()


def test_fixed_rate_uses_absolute_deadlines_and_skips_a_long_stall(monkeypatch):
    clock=[0.]
    monkeypatch.setattr(runtime.time,'monotonic',lambda:clock[0])
    class Event:
        def wait(self,seconds): clock[0]+=seconds
    pacer=runtime.FixedRate(50,start=0.)
    for _ in range(10):
        clock[0]+=.003
        pacer.wait(Event())
    assert clock[0]==pytest.approx(.2)
    clock[0]+=.09
    pacer.wait(Event())
    assert pacer.next>.29
    assert pacer.next<=.31
