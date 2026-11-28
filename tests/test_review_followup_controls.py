"""START must leave the recorded attempt via DISCARD, without an in-episode HOME action."""
from types import SimpleNamespace as NS
import pytest

pytest.importorskip('lerobot')
from lerobot_teleoperator_spiderpi import SpiderPiGamepad,SpiderPiGamepadConfig,episode_events

HOME=dict(base=500,shoulder=655,elbow=66,wrist=109,gripper=307)


@pytest.mark.parametrize('phase',['recording','review'])
def test_start_discards_the_attempt_without_retargeting_home_inside_it(phase):
    teleop=SpiderPiGamepad(SpiderPiGamepadConfig(start_pulses=HOME,home=HOME))
    axes=[0.]*4;buttons=set()
    pad=NS(get_axis=lambda i:axes[i],get_button=lambda i:int(i in buttons),
           get_numhats=lambda:1,get_hat=lambda i:(0,0))
    teleop.pygame=NS(event=NS(pump=lambda:None));teleop.joystick=pad
    events=dict(exit_early=False,rerecord_episode=False,stop_recording=False)
    episode_events.attach(events,managed=True)
    try:
        initial=teleop.get_action()
        axes[0]=1.;teleop.last_time-=.2
        moved=teleop.get_action()
        assert moved!=initial
        axes[0]=0.;buttons.add(teleop.buttons['home']);episode_events.set_phase(phase)
        action=teleop.get_action()
        assert action==moved
        assert events['decision']=='discard' and events['exit_early'] and events['rerecord_episode']
    finally:episode_events.attach(None)
