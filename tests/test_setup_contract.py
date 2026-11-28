"""Setup provenance, numeric/video integrity, and model bindings. All files are software fixtures."""
import copy
import json
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'plugins/lerobot_robot_spiderpi'))
from lerobot_robot_spiderpi import setup_contract as sc
from lerobot_robot_spiderpi.home import JOINTS,atomic_json


def setup(legs='stand'):
    home=dict(zip(JOINTS,[500,655,66,109,307]));limits={j:(0,1000) for j in JOINTS}
    runtime=sc.runtime_setup(home,limits,legs,{'arm':'0'},width=64,height=48,mock=True)
    return sc.envelope(dict(version=1,setup_id='SOFTWARE_FIXTURE',runtime=runtime,fps=15,task='pick',
                            state_order=[j+'.pos' for j in JOINTS],action_order=[j+'.pos' for j in JOINTS]))


def make_dataset(root,manifest=None):
    np=pytest.importorskip('numpy');pa=pytest.importorskip('pyarrow');pq=pytest.importorskip('pyarrow.parquet');av=pytest.importorskip('av')
    manifest=manifest or setup();names=[j+'.pos' for j in JOINTS]
    (root/'meta/episodes/chunk-000').mkdir(parents=True);(root/'data/chunk-000').mkdir(parents=True)
    video=root/'videos/observation.images.arm/chunk-000';video.mkdir(parents=True)
    info=dict(total_frames=0,total_episodes=0,total_tasks=1,fps=15,
        video_path='videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4',features={
        'action':dict(names=names,shape=[5],dtype='float32'),
        'observation.state':dict(names=names,shape=[5],dtype='float32'),
        'observation.images.arm':dict(dtype='video',shape=[48,64,3])})
    atomic_json(root/'meta/info.json',info);sc.stamp_dataset(root,manifest)
    rows=[]
    for eid in range(2):
        for i in range(3):rows.append(dict(index=eid*3+i,episode_index=eid,frame_index=i,timestamp=i/15,task_index=0,
            action=[500.,650.,66.,109.,307.],**{'observation.state':[500.,650.,66.,109.,307.]}))
    pq.write_table(pa.Table.from_pylist(rows),root/'data/chunk-000/file-000.parquet')
    with av.open(str(video/'file-000.mp4'),'w') as container:
        stream=container.add_stream('libx264',rate=15);stream.width=64;stream.height=48;stream.pix_fmt='yuv420p'
        for _ in rows:
            frame=av.VideoFrame.from_ndarray(np.zeros((48,64,3),dtype=np.uint8),format='rgb24')
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)
    info.update(total_frames=6,total_episodes=2);atomic_json(root/'meta/info.json',info)
    pq.write_table(pa.Table.from_pylist([dict(task_index=0,task=manifest['contract']['task'])]),root/'meta/tasks.parquet')
    episodes=[]
    for eid in range(2):
        episodes.append(dict(episode_index=eid,tasks=[manifest['contract']['task']],length=3,
            dataset_from_index=eid*3,dataset_to_index=(eid+1)*3,**{
            'videos/observation.images.arm/chunk_index':0,'videos/observation.images.arm/file_index':0,
            'videos/observation.images.arm/from_timestamp':eid*3/15,
            'videos/observation.images.arm/to_timestamp':(eid+1)*3/15}))
    pq.write_table(pa.Table.from_pylist(episodes),root/'meta/episodes/chunk-000/file-000.parquet')
    return manifest


def test_manifest_is_canonical_and_rejects_tampering(tmp_path):
    original=setup();path=tmp_path/'setup.json';atomic_json(path,original)
    assert sc.read_manifest(path)==original
    bad=copy.deepcopy(original);bad['contract']['runtime']['home']['base']+=1;atomic_json(path,bad)
    with pytest.raises(ValueError,match='hash'):sc.read_manifest(path)


@pytest.mark.parametrize('change',[lambda r:r['home'].update(base=510),lambda r:r.update(legs_mode='box'),
                                  lambda r:r['cameras']['arm'].update(width=640),lambda r:r.update(thermal_mode='guard')])
def test_runtime_change_is_rejected_before_motion(change):
    expected=setup();actual=copy.deepcopy(expected['contract']['runtime']);change(actual)
    with pytest.raises(ValueError,match='Host setup differs'):sc.match_runtime(expected,actual)


def test_unbound_existing_data_cannot_be_stamped_or_resumed(tmp_path):
    (tmp_path/'meta').mkdir();atomic_json(tmp_path/'meta/info.json',dict(total_frames=5,total_episodes=1))
    with pytest.raises(ValueError,match='no KIT5_SETUP'):sc.check_dataset(tmp_path,setup())
    with pytest.raises(ValueError,match='already-captured'):sc.stamp_dataset(tmp_path,setup())


def test_stance_or_home_change_cannot_append_to_the_same_dataset(tmp_path):
    (tmp_path/'meta').mkdir();atomic_json(tmp_path/'meta/info.json',dict(total_frames=0,total_episodes=0))
    sc.stamp_dataset(tmp_path,setup())
    with pytest.raises(ValueError,match='mix different setups'):sc.check_dataset(tmp_path,setup('box'))


def test_real_numeric_video_validation_and_frozen_input(tmp_path):
    root=tmp_path/'data';manifest=make_dataset(root)
    report=sc.validate_dataset(root,manifest)
    assert report['frames']==6 and report['decoded_frames']=={'observation.images.arm':6}
    path=tmp_path/'input.json';sc.prepare_training(root,path);assert sc.verify_input(root,path)
    info=json.loads((root/'meta/info.json').read_text());info['total_frames']=7;atomic_json(root/'meta/info.json',info)
    with pytest.raises(ValueError,match='snapshot differs'):sc.verify_input(root,path)


def test_feature_order_corruption_is_rejected(tmp_path):
    manifest=make_dataset(tmp_path)
    info=json.loads((tmp_path/'meta/info.json').read_text());info['features']['action']['names'].reverse();atomic_json(tmp_path/'meta/info.json',info)
    with pytest.raises(ValueError,match='feature order'):sc.validate_dataset(tmp_path,manifest)


def test_nan_action_is_rejected(tmp_path):
    manifest=make_dataset(tmp_path);pq=pytest.importorskip('pyarrow.parquet');pa=pytest.importorskip('pyarrow')
    path=tmp_path/'data/chunk-000/file-000.parquet';rows=pq.read_table(path).to_pylist();rows[1]['action'][2]=float('nan');pq.write_table(pa.Table.from_pylist(rows),path)
    with pytest.raises(ValueError,match='nonfinite'):sc.validate_dataset(tmp_path,manifest)


def test_wrong_video_frame_count_is_rejected(tmp_path):
    manifest=make_dataset(tmp_path)
    original=tmp_path/'videos/observation.images.arm/chunk-000/file-000.mp4'
    (original.parent/'extra.mp4').write_bytes(original.read_bytes())
    with pytest.raises(ValueError,match='Video/data frame mismatch'):sc.validate_dataset(tmp_path,manifest)


def test_wrong_episode_video_offset_is_rejected_even_with_correct_total_frames(tmp_path):
    manifest=make_dataset(tmp_path);pq=pytest.importorskip('pyarrow.parquet');pa=pytest.importorskip('pyarrow')
    path=tmp_path/'meta/episodes/chunk-000/file-000.parquet';rows=pq.read_table(path).to_pylist()
    rows[1]['videos/observation.images.arm/from_timestamp']=0.
    rows[1]['videos/observation.images.arm/to_timestamp']=3/15
    pq.write_table(pa.Table.from_pylist(rows),path)
    with pytest.raises(ValueError,match='overlap'):sc.validate_dataset(tmp_path,manifest)


def test_wrong_task_metadata_is_rejected(tmp_path):
    manifest=make_dataset(tmp_path);pq=pytest.importorskip('pyarrow.parquet');pa=pytest.importorskip('pyarrow')
    pq.write_table(pa.Table.from_pylist([dict(task_index=0,task='another task')]),tmp_path/'meta/tasks.parquet')
    with pytest.raises(ValueError,match='Task metadata'):sc.validate_dataset(tmp_path,manifest)


def test_episode_start_far_from_measured_home_is_rejected(tmp_path):
    manifest=make_dataset(tmp_path);pq=pytest.importorskip('pyarrow.parquet');pa=pytest.importorskip('pyarrow')
    path=tmp_path/'data/chunk-000/file-000.parquet';rows=pq.read_table(path).to_pylist()
    rows[3]['observation.state'][0]+=50
    pq.write_table(pa.Table.from_pylist(rows),path)
    with pytest.raises(ValueError,match='does not start at recorded HOME'):sc.validate_dataset(tmp_path,manifest)


def make_bound_checkpoint(tmp_path):
    source=dict(dataset_setup=setup(),dataset_sha256='source-data-hash');atomic_json(tmp_path/'input.json',source)
    path=tmp_path/'run/checkpoints/000001/pretrained_model';path.mkdir(parents=True)
    cfg=dict(type='act',chunk_size=4,n_action_steps=4,input_features={'observation.state':{'shape':[5]},
        'observation.images.arm':{'shape':[3,48,64]}},output_features={'action':{'shape':[5]}})
    atomic_json(path/'config.json',cfg);(path/'model.safetensors').write_bytes(b'fixture weights, not a neural model')
    for name in ('policy_preprocessor.json','policy_postprocessor.json'):atomic_json(path/name,{'steps':[{'state_file':'stats.safetensors'}]})
    (path/'stats.safetensors').write_bytes(b'fixture stats')
    assert sc.bind_run(tmp_path/'run',tmp_path/'input.json')
    return path


def test_bound_model_detects_setup_and_normalization_changes(tmp_path):
    path=make_bound_checkpoint(tmp_path)
    assert sc.check_model(path,setup())['dataset_sha256']=='source-data-hash'
    with pytest.raises(ValueError,match='different HOME'):sc.check_model(path,setup('box'))
    (path/'stats.safetensors').write_bytes(b'changed normalization')
    with pytest.raises(ValueError,match='normalization artifact'):sc.check_model(path,setup())


def test_registration_preserves_saved_execution_settings_and_separates_variants(tmp_path):
    checkpoint=make_bound_checkpoint(tmp_path);plan_file=tmp_path/'plan.json'
    plan=sc.register_candidate(checkpoint,setup(),plan_file,'A')
    assert plan['candidates']['A']['overrides']==[]  # no hidden five-action prefix
    assert plan['setup']['setup_sha256']==setup()['sha256']
    plan=sc.register_candidate(checkpoint,setup(),plan_file,'A2',n_action_steps=2,role='diagnostic')
    assert plan['candidates']['A2']['overrides']==['--policy.n_action_steps=2']
    with pytest.raises(ValueError,match='already exists'):sc.register_candidate(checkpoint,setup(),plan_file,'A')
    with pytest.raises(ValueError,match='horizon'):sc.register_candidate(checkpoint,setup(),plan_file,'bad',n_action_steps=5)
    with pytest.raises(ValueError,match='Diffusion only'):sc.register_candidate(checkpoint,setup(),plan_file,'bad',inference_steps=5)


def test_temporal_ensembling_variant_executes_one_action_per_prediction(tmp_path):
    checkpoint=make_bound_checkpoint(tmp_path);plan_file=tmp_path/'plan.json'
    plan=sc.register_candidate(checkpoint,setup(),plan_file,'ATE',temporal_ensemble_coeff=.01,role='diagnostic')
    assert plan['candidates']['ATE']['overrides']==['--policy.n_action_steps=1','--policy.temporal_ensemble_coeff=0.01']
    with pytest.raises(ValueError,match='one action'):
        sc.register_candidate(checkpoint,setup(),plan_file,'bad',n_action_steps=2,temporal_ensemble_coeff=.01)
    with pytest.raises(ValueError,match='coefficient'):
        sc.register_candidate(checkpoint,setup(),plan_file,'bad',temporal_ensemble_coeff=2.)


def test_old_box_plan_cannot_be_reused_by_a_new_standing_model(tmp_path):
    checkpoint=make_bound_checkpoint(tmp_path);plan_file=tmp_path/'old_plan.json'
    atomic_json(plan_file,dict(setup=dict(legs_mode='box'),candidates={}))
    with pytest.raises(ValueError,match='another setup'):sc.register_candidate(checkpoint,setup(),plan_file,'A')
