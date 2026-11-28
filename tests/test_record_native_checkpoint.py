"""Real LeRobot encoders/parquet/readback under the KIT5 save/discard coordinator; synthetic frames only."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest

pytest.importorskip('lerobot')
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import RGBEncoderConfig
from lerobot_robot_spiderpi.home import JOINTS
from lerobot_robot_spiderpi.setup_contract import runtime_setup,envelope,stamp_dataset,validate_dataset
from lerobot_teleoperator_spiderpi import record_session as rs


@pytest.mark.parametrize('episode_time_s',[10,0])
def test_saved_discarded_saved_episodes_have_no_extra_frames_and_resume_cleanly(tmp_path,monkeypatch,episode_time_s):
    root=tmp_path/'dataset';names=[j+'.pos' for j in JOINTS];home=dict(zip(JOINTS,[500,655,66,109,307]))
    runtime=runtime_setup(home,{j:(0,1000) for j in JOINTS},'stand',{'arm':0},width=64,height=48,mock=True)
    setup=envelope(dict(version=1,setup_id='SOFTWARE_FIXTURE',runtime=runtime,fps=15,task='pick'))
    features={'action':dict(dtype='float32',shape=(5,),names=names),
              'observation.state':dict(dtype='float32',shape=(5,),names=names),
              'observation.images.arm':dict(dtype='video',shape=(48,64,3),names=['height','width','channels'])}
    def opener(resume):
        options=dict(root=root,streaming_encoding=True,encoder_threads=1,
                     rgb_encoder=RGBEncoderConfig(vcodec='h264',video_backend='pyav'))
        ds=LeRobotDataset.resume('local/native_fixture',**options) if resume else LeRobotDataset.create(
            'local/native_fixture',15,features,robot_type='spiderpi_arm',**options)
        stamp_dataset(root,setup);return ds
    events=dict(exit_early=False,rerecord_episode=False,stop_recording=False,decision=None)
    statuses=[];attempt=[0]
    cfg=NS(resume=False,dataset=NS(fps=15,num_episodes=2,episode_time_s=episode_time_s),display_data=False)
    teleop=NS(config=NS(start_pulses=home,home=home))
    run=rs.RecorderSession(cfg,NS(cooling_aware=False),teleop,opener,{},
        NS(emit=lambda phase,*a,**kw:statuses.append(phase)),events)
    run.home_and_ready=lambda *a,**kw:run.clear_events()
    def capture(**kw):
        assert kw['control_time_s']==(float('inf') if episode_time_s==0 else episode_time_s)
        attempt[0]+=1
        for i in range(3):
            pose=np.array([500+i,650-i,66,109,307],dtype=np.float32)
            kw['dataset'].add_frame({'action':pose,'observation.state':pose,
                'observation.images.arm':np.full((48,64,3),attempt[0]*30,dtype=np.uint8),'task':'pick'})
        events['decision']='discard' if attempt[0]==2 else 'save'
    monkeypatch.setattr(rs,'_record_loop_with_sent_targets',capture)
    run.run()
    assert statuses.count('SAVED')==2 and statuses.count('DISCARDED')==1
    quality=validate_dataset(root,setup)
    assert quality['episodes']==2 and quality['frames']==6
    assert quality['decoded_frames']=={'observation.images.arm':6}
    # A second invocation adds episodes, preserving all saved data and indices.
    cfg.resume=True;cfg.dataset.num_episodes=1
    run.run()
    quality=validate_dataset(root,setup)
    assert statuses.count('SAVED')==3 and quality['episodes']==3 and quality['frames']==9
    assert quality['decoded_frames']=={'observation.images.arm':9}
