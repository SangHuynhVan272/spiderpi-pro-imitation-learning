"""Save failures cannot announce success; phase gates prevent early/queued episode transitions."""
from types import SimpleNamespace as NS
import pytest
pytest.importorskip('lerobot')
from lerobot_teleoperator_spiderpi import episode_events
from lerobot_teleoperator_spiderpi import record_session as session


def test_managed_phase_gate_and_review_do_not_consume_future_start():
    events=dict(exit_early=False,rerecord_episode=False,stop_recording=False)
    episode_events.attach(events,managed=True)
    try:
        for phase in ('homing','waiting_neutral','saving','discarding'):
            episode_events.set_phase(phase)
            assert not episode_events.end_phase() and not episode_events.redo_episode()
            assert not events['exit_early']
        episode_events.set_phase('ready')
        assert episode_events.end_phase() and events['decision']=='start'
        events.update(exit_early=False,decision=None)
        assert not episode_events.redo_episode()
        episode_events.set_phase('recording')
        assert episode_events.redo_episode() and events['decision']=='discard'
        episode_events.set_phase('review')
        assert episode_events.end_phase() and events['decision']=='save'
    finally: episode_events.attach(None)


def test_failed_save_cannot_report_saved_or_prepare_next_attempt(monkeypatch):
    events=dict(exit_early=False,rerecord_episode=False,stop_recording=False)
    dataset=NS(num_episodes=0,writer=NS(_streaming_encoder=None,episode_buffer={'size':5}))
    statuses=[];homes=[]
    cfg=NS(resume=False,dataset=NS(fps=15,num_episodes=2,episode_time_s=60))
    teleop=NS(config=NS(start_pulses={'base':500},home={}))
    run=session.RecorderSession(cfg,None,teleop,lambda _:dataset,{},NS(emit=lambda phase,*a,**k:statuses.append(phase)),events)
    monkeypatch.setattr(run,'home_and_ready',lambda index:homes.append(index))
    monkeypatch.setattr(session,'_record_loop_with_sent_targets',lambda **_:events.update(decision='save'))
    def fail(*_): raise OSError('disk full')
    monkeypatch.setattr(session,'checkpoint',fail)
    with pytest.raises(OSError,match='disk full'):run.run()
    assert statuses==['RECORDING','SAVING'] and homes==[0]


def test_encoder_dropped_frames_rejects_episode_before_native_save():
    calls=[]
    encoder=NS(_dropped_frames={'camera':1},finish_episode=lambda:calls.append('finished'))
    session.strict_video(NS(writer=NS(_streaming_encoder=encoder)))
    with pytest.raises(RuntimeError,match='dropped'):encoder.finish_episode()
    assert not calls


def test_checkpoint_failure_does_not_finalize_before_failed_save(tmp_path):
    calls=[]
    def fail(): calls.append('save');raise OSError('write failed')
    dataset=NS(save_episode=fail,finalize=lambda:calls.append('finalize'),root=tmp_path)
    with pytest.raises(OSError):session.checkpoint(dataset,0,5)
    assert calls==['save']


def test_failed_dataset_cannot_be_silently_resumed(tmp_path):
    import inspect
    (tmp_path/'KIT5_CAPTURE_ERROR.json').write_text('{"error":"disk full"}')
    cfg=NS(dataset=NS(video_encoding_batch_size=1,num_episodes=1,root=tmp_path,push_to_hub=False),
           home_timeout_s=25,home_tolerance_pulses=10)
    with pytest.raises(RuntimeError,match='Previous recording/save failed'):
        inspect.unwrap(session.record)(cfg)
