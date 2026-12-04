"""Bind a physical setup to captured data and exported models. No hardware imports or motion."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from .home import JOINTS, atomic_json, validate_home

DATA_MANIFEST = 'KIT5_SETUP.json'
MODEL_MANIFEST = 'KIT5_MODEL_SETUP.json'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def file_digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def runtime_setup(home, limits, legs, cameras, *, width=640,height=480,camera_fps=30,
                  grip_squeeze=25.,move_time_s=.1,max_relative_target=40.,thermal_mode='off',startup_home=True,
                  calibration_fingerprint=None,mock=False,gait=None):
    result=dict(version=1,home=validate_home(home,limits),
        joint_limits={j:[int(x) for x in limits[j]] for j in JOINTS},joint_order=list(JOINTS),
        legs_mode=legs,leg_posture='vendor_initial_pos' if legs=='stand' else 'supported_box',
        cameras={name:dict(source=str(source),width=int(width),height=int(height),channels=3,
                          fps=int(camera_fps),color='RGB') for name,source in cameras.items()},
        grip_squeeze=float(grip_squeeze),move_time_s=float(move_time_s),
        max_relative_target=None if max_relative_target is None else float(max_relative_target),
        thermal_mode=thermal_mode,startup_home=bool(startup_home),calibration_sha256=calibration_fingerprint,mock=bool(mock))
    if gait is not None:  # walk task only; the arm task's runtime (and its signature) has no gait key
        result['gait']=gait
    return result


def envelope(contract):
    return dict(version=1,contract=contract,sha256=digest(contract))


def read_manifest(path):
    record=json.loads(Path(path).read_text())
    if record.get('version')!=1 or record.get('sha256')!=digest(record.get('contract')):
        raise ValueError('Invalid setup manifest or hash: '+str(path))
    return record


def differences(expected, actual, prefix=''):
    if isinstance(expected,dict) and isinstance(actual,dict):
        result=[]
        for key in sorted(set(expected)|set(actual)):
            where=prefix+'.'+key if prefix else key
            if key not in expected or key not in actual:result.append(where)
            else:result.extend(differences(expected[key],actual[key],where))
        return result
    return [] if expected==actual else [prefix]


def match_runtime(expected_manifest, actual):
    expected=expected_manifest['contract']['runtime']
    changed=differences(expected,actual or {})
    if changed:
        raise ValueError('Host setup differs from capture setup: '+', '.join(changed)+
                         '. Restart/sync the host before any capture or model action.')


def check_dataset(root,expected=None,*,allow_legacy=False):
    root=Path(root);path=root/DATA_MANIFEST
    if (root/'KIT5_CAPTURE_ERROR.json').exists():raise ValueError('Dataset has an unresolved KIT5_CAPTURE_ERROR.json')
    if path.exists():
        record=read_manifest(path)
        if expected and record['sha256']!=expected['sha256']:
            changed=differences(expected['contract'],record['contract'])
            raise ValueError('Refusing to mix different setups in one dataset: '+', '.join(changed))
        return record
    if (root/'meta/info.json').exists() and not allow_legacy:
        raise ValueError('Existing dataset has no KIT5_SETUP.json; do not append another HOME/stance to it')
    return None


def stamp_dataset(root,expected):
    root=Path(root)
    if (root/DATA_MANIFEST).exists():return check_dataset(root,expected)
    if not (root/'meta/info.json').exists():raise ValueError('Create the LeRobot dataset before stamping setup')
    info=json.loads((root/'meta/info.json').read_text())
    if info.get('total_frames')!=0 or info.get('total_episodes')!=0:
        raise ValueError('Do not attach new setup provenance to already-captured unbound data')
    atomic_json(Path(root)/DATA_MANIFEST,expected)
    return expected


def dataset_content(root):
    root=Path(root)
    paths=sorted(set((root/'data').rglob('*.parquet'))|set((root/'videos').rglob('*.mp4'))|
                 {p for p in (root/'meta').rglob('*') if p.is_file() and p.suffix in ('.json','.jsonl','.parquet')})
    entries=[dict(path=str(p.relative_to(root)),sha256=file_digest(p)) for p in paths]
    return digest(entries),entries


def validate_episode_links(root, info, values, contract, video_counts):
    """Check the v3 episode/task tables used to associate images with joint rows."""
    import numpy as np
    import pyarrow.parquet as pq
    task_file=root/'meta/tasks.parquet'
    if not task_file.is_file():raise ValueError('Missing task metadata')
    tasks=pq.read_table(task_file).to_pylist()
    if len(tasks)!=1 or tasks[0].get('task')!=contract['task'] or info.get('total_tasks')!=1:
        raise ValueError('Task metadata differs from the single-task capture contract')
    if not np.all(np.asarray(values['task_index'])==tasks[0]['task_index']):
        raise ValueError('Frame task index differs from task metadata')
    episode_files=sorted((root/'meta/episodes').rglob('*.parquet'))
    episodes=[row for path in episode_files for row in pq.read_table(path).to_pylist()]
    if sorted(row['episode_index'] for row in episodes)!=list(range(info['total_episodes'])):
        raise ValueError('Missing/duplicate episode metadata')
    video_ranges={}
    for row in episodes:
        eid=row['episode_index'];indices=np.flatnonzero(values['episode_index']==eid);length=len(indices)
        if (row['length']!=length or row['dataset_from_index']!=int(indices[0]) or
                row['dataset_to_index']!=int(indices[-1])+1 or row['tasks']!=[contract['task']]):
            raise ValueError('Episode metadata/data range mismatch: '+str(eid))
        for camera in contract['runtime']['cameras']:
            key='observation.images.'+camera;prefix='videos/'+key+'/'
            path=root/info['video_path'].format(video_key=key,chunk_index=row[prefix+'chunk_index'],
                                                file_index=row[prefix+'file_index'])
            start,end=float(row[prefix+'from_timestamp']),float(row[prefix+'to_timestamp'])
            if (not np.isfinite([start,end]).all() or start<0 or
                    abs((end-start)*info['fps']-length)>1e-3 or
                    abs(start*info['fps']-round(start*info['fps']))>1e-3 or not path.is_file()):
                raise ValueError('Episode video time/file mismatch: '+str(eid))
            first=round(start*info['fps']);last=first+length
            relative=str(path.relative_to(root));video_ranges.setdefault(relative,[]).append((first,last))
            if video_counts and last>video_counts.get(relative,-1):
                raise ValueError('Episode video time outside decoded frames: '+str(eid))
    for path,ranges in video_ranges.items():
        cursor=0
        for first,last in sorted(ranges):
            if first!=cursor:raise ValueError('Episode video ranges overlap or have a gap: '+path)
            cursor=last
        if video_counts and cursor!=video_counts[path]:raise ValueError('Unassigned video frames: '+path)


def validate_dataset(root,manifest,*,decode_videos=True):
    """Full numeric and video integrity; does not label grasp success or guarantee learning quality."""
    import numpy as np
    import pyarrow.parquet as pq
    root=Path(root)
    if (root/'KIT5_CAPTURE_ERROR.json').exists():raise ValueError('Unresolved KIT5_CAPTURE_ERROR.json')
    info=json.loads((root/'meta/info.json').read_text());contract=manifest['contract']
    orders={'action':contract.get('action_order',[j+'.pos' for j in JOINTS]),
            'observation.state':contract.get('state_order',[j+'.pos' for j in JOINTS])}
    for name in ('action','observation.state'):
        feature=info.get('features',{}).get(name,{})
        if feature.get('names')!=orders[name] or feature.get('shape')!=[len(orders[name])]:
            raise ValueError('Wrong feature order or shape: '+name)
    if info.get('fps')!=contract['fps']:raise ValueError('Dataset FPS differs from setup')
    cameras=[k for k,v in info['features'].items() if v.get('dtype')=='video']
    if sorted(cameras)!=sorted('observation.images.'+k for k in contract['runtime']['cameras']):
        raise ValueError('Dataset cameras differ from setup')
    files=sorted((root/'data').rglob('*.parquet'))
    if not files:raise ValueError('No saved parquet data')
    values={k:[] for k in ('action','observation.state','episode_index','frame_index','timestamp','index','task_index')}
    for path in files:
        table=pq.read_table(path,columns=list(values))
        for k in values:values[k].extend(table[k].to_pylist())
    n=len(values['index']);eps=np.asarray(values['episode_index'],dtype=int)
    if n!=info.get('total_frames') or n<2:raise ValueError('Saved frame count mismatch/empty dataset')
    if sorted(set(eps))!=list(range(info.get('total_episodes',0))):raise ValueError('Episode index gap/count mismatch')
    order_indices=np.argsort(np.asarray(values['index']))
    if not np.array_equal(np.asarray(values['index'])[order_indices],np.arange(n)):raise ValueError('Global frame indices are not continuous')
    values={k:np.asarray(v)[order_indices] for k,v in values.items()};eps=values['episode_index']
    lengths=[]
    for eid in sorted(set(eps)):
        mask=eps==eid;length=int(mask.sum());lengths.append(length)
        if length<2 or not np.array_equal(np.asarray(values['frame_index'])[mask],np.arange(length)):
            raise ValueError('Invalid frame indices/episode length: '+str(eid))
        if not np.allclose(np.asarray(values['timestamp'])[mask],np.arange(length)/info['fps'],atol=1e-4):
            raise ValueError('Invalid nominal timestamps: '+str(eid))
        first_state=np.asarray(values['observation.state'])[mask][0].astype(float)[:len(JOINTS)]
        home=np.asarray([contract['runtime']['home'][j] for j in JOINTS],dtype=float)
        if not np.isfinite(first_state).all() or np.max(np.abs(first_state-home))>contract.get('home_tolerance_pulses',20):
            raise ValueError('Episode does not start at recorded HOME: '+str(eid))
    stats={}
    for key in ('action','observation.state'):
        array=np.asarray(values[key],dtype=float)
        if array.shape!=(n,len(orders[key])) or not np.isfinite(array).all():raise ValueError('Invalid/nonfinite '+key)
        stats[key]=dict(min=array.min(0).tolist(),max=array.max(0).tolist(),std=array.std(0).tolist())
        if key=='action':
            for i,j in enumerate(JOINTS):
                lo,hi=contract['runtime']['joint_limits'][j]
                if np.any(array[:,i]<lo) or np.any(array[:,i]>hi):raise ValueError('Action outside calibration: '+j)
    decoded={};video_counts={}
    if decode_videos:
        import av
        for key in cameras:
            count=0;camera=contract['runtime']['cameras'][key.removeprefix('observation.images.')]
            videos=sorted((root/'videos'/key).rglob('*.mp4'))
            if not videos:raise ValueError('Missing video: '+key)
            for path in videos:
                file_count=0
                with av.open(str(path)) as stream:
                    stream.streams.video[0].codec_context.thread_count=1
                    if abs(float(stream.streams.video[0].average_rate)-info['fps'])>1e-3:
                        raise ValueError('Video FPS differs from nominal dataset FPS')
                    for frame in stream.decode(video=0):
                        if (frame.width,frame.height)!=(camera['width'],camera['height']):raise ValueError('Video shape mismatch')
                        count+=1;file_count+=1
                video_counts[str(path.relative_to(root))]=file_count
            if count!=n:raise ValueError(f'Video/data frame mismatch for {key}: {count} != {n}')
            decoded[key]=count
    validate_episode_links(root,info,values,contract,video_counts)
    motion=[]
    for eid in sorted(set(eps)):
        span=np.ptp(np.asarray(values['action'])[eps==eid],axis=0)
        motion.append(dict(episode_index=int(eid),duration_nominal_s=int((eps==eid).sum())/info['fps'],
                           action_span_pulses=span.tolist()))
    return dict(episodes=info['total_episodes'],frames=n,fps=info['fps'],episode_lengths=lengths,
                numeric=stats,decoded_frames=decoded,all_videos_decoded=decode_videos,episode_motion=motion)


def prepare_training(root,output,*,allow_legacy=False):
    root=Path(root)
    if (root/'KIT5_CAPTURE_ERROR.json').exists():raise ValueError('Dataset has an unresolved recording/save error')
    setup=check_dataset(root,allow_legacy=allow_legacy)
    if setup is None and not allow_legacy:raise ValueError('Training requires a captured KIT5 setup manifest')
    fingerprint,files=dataset_content(root)
    quality=validate_dataset(root,setup) if setup else {'legacy_unbound':True}
    if dataset_content(root)[0]!=fingerprint:raise ValueError('Dataset changed during validation; finish capture before training')
    record=dict(version=1,dataset_name=root.name,dataset_setup=setup,dataset_sha256=fingerprint,
                files=files,quality=quality,created_at_unix=time.time(),
                note='Integrity/provenance only; successful demonstrations and task generalization still need review')
    atomic_json(output,record)
    return record


def verify_input(root,input_file):
    expected=json.loads(Path(input_file).read_text())
    if not expected.get('dataset_setup'):return True  # explicit legacy mode has no physical setup binding
    if check_dataset(root)['sha256']!=expected['dataset_setup']['sha256'] or dataset_content(root)[0]!=expected['dataset_sha256']:
        raise ValueError('Training dataset snapshot differs from validated input')
    return True


def bind_run(run,input_file):
    source=json.loads(Path(input_file).read_text())
    if not source.get('dataset_setup'):
        return []  # Explicit legacy/fixture training is not eligible for the new bound robot evaluation.
    setup=source['dataset_setup'];read_manifest_record(setup)
    paths=sorted(Path(run).glob('checkpoints/*/pretrained_model'))
    if not paths:raise ValueError('No exported checkpoints to bind')
    written=[]
    for path in paths:
        cfg=json.loads((path/'config.json').read_text())
        n_state=len(setup['contract'].get('state_order',JOINTS));n_action=len(setup['contract'].get('action_order',JOINTS))
        if cfg.get('input_features',{}).get('observation.state',{}).get('shape')!=[n_state] or cfg.get('output_features',{}).get('action',{}).get('shape')!=[n_action]:
            raise ValueError('Exported policy state/action shapes differ from dataset')
        for name,camera in setup['contract']['runtime']['cameras'].items():
            if cfg['input_features'].get('observation.images.'+name,{}).get('shape')!=[3,camera['height'],camera['width']]:
                raise ValueError('Exported policy camera mismatch')
        for name in ('model.safetensors','policy_preprocessor.json','policy_postprocessor.json'):
            if not (path/name).is_file():raise ValueError('Incomplete exported checkpoint: '+str(path/name))
        for name in ('policy_preprocessor.json','policy_postprocessor.json'):
            for step in json.loads((path/name).read_text()).get('steps',[]):
                state=step.get('state_file')
                if state and not (path/state).is_file():raise ValueError('Missing normalization state: '+str(state))
        record=dict(version=1,dataset_setup=setup,dataset_sha256=source['dataset_sha256'],
                    weights_sha256=file_digest(path/'model.safetensors'),
                    policy_type=cfg['type'],policy_config_sha256=file_digest(path/'config.json'),
                    artifacts={p.name:file_digest(p) for p in path.iterdir() if p.is_file() and
                               p.name!='train_config.json' and p.suffix in ('.json','.safetensors') and p.name!=MODEL_MANIFEST})
        atomic_json(path/MODEL_MANIFEST,record);written.append(str(path))
    return written


def read_manifest_record(record):
    if record.get('version')!=1 or record.get('sha256')!=digest(record.get('contract')):
        raise ValueError('Invalid embedded setup hash')


def check_model(checkpoint,expected):
    path=Path(checkpoint);binding=path/MODEL_MANIFEST
    if not binding.is_file():raise ValueError('Checkpoint has no KIT5_MODEL_SETUP.json; it is not bound to this standing setup')
    record=json.loads(binding.read_text());setup=record['dataset_setup'];read_manifest_record(setup)
    if setup['sha256']!=expected['sha256']:
        raise ValueError('Model was trained for a different HOME/stance/camera: '+', '.join(differences(expected['contract'],setup['contract'])))
    if file_digest(path/'model.safetensors')!=record['weights_sha256'] or file_digest(path/'config.json')!=record['policy_config_sha256']:
        raise ValueError('Checkpoint weights/config changed after setup binding')
    for name,value in record.get('artifacts',{}).items():
        if not (path/name).is_file() or file_digest(path/name)!=value:
            raise ValueError('Exported processor/normalization artifact changed: '+name)
    return record


def register_candidate(checkpoint,expected,output,candidate_id,*,n_action_steps=None,inference_steps=None,role='main',
                       temporal_ensemble_coeff=None):
    path=Path(checkpoint).resolve();binding=check_model(path,expected)
    cfg=json.loads((path/'config.json').read_text());kind=cfg['type']
    overrides=[]
    if n_action_steps is not None:
        limit=cfg.get('chunk_size') if kind=='act' else cfg.get('horizon',1)-cfg.get('n_obs_steps',1)+1
        if not 1<=n_action_steps<=limit:raise ValueError('Execution horizon outside policy prediction horizon')
        overrides.append('--policy.n_action_steps='+str(n_action_steps))
    if inference_steps is not None:
        if kind!='diffusion' or inference_steps<1:raise ValueError('Denoising override is for Diffusion only')
        overrides.append('--policy.num_inference_steps='+str(inference_steps))
    if temporal_ensemble_coeff is not None:
        # ACT temporal ensembling: predict a chunk every tick and average the overlapping predictions (exponential
        # weights). LeRobot requires one executed action per prediction.
        if kind!='act' or not 0<=temporal_ensemble_coeff<=1:raise ValueError('Temporal ensembling is for ACT only, coefficient 0..1')
        if n_action_steps not in (None,1):raise ValueError('Temporal ensembling executes one action per prediction (n_action_steps 1)')
        if n_action_steps is None:overrides.append('--policy.n_action_steps=1')
        overrides.append('--policy.temporal_ensemble_coeff='+str(temporal_ensemble_coeff))
    target=Path(output)
    contract=expected['contract'];runtime=contract['runtime']
    plan=dict(protocol='kit5_standing_eval_v1',timeout_s=60,setup=dict(
        setup_sha256=expected['sha256'],legs_mode=runtime['legs_mode'],fps=contract['fps'],
        home_pulses=','.join(str(runtime['home'][j]) for j in JOINTS),camera='arm same mount as capture'),candidates={})
    if target.exists():
        plan=json.loads(target.read_text())
        if plan.get('setup',{}).get('setup_sha256')!=expected['sha256']:
            raise ValueError('Evaluation plan belongs to another setup; use a new plan filename')
    if candidate_id in plan['candidates']:raise ValueError('Candidate id already exists; keep variants in separate rows')
    plan['candidates'][candidate_id]=dict(label=f'{kind} {path.parent.name}: '+(' '.join(overrides) or 'saved execution settings'),
        checkpoint=str(path),sha256=binding['weights_sha256'],policy_type=kind,overrides=overrides,role=role)
    atomic_json(target,plan)
    return plan


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    current=s.add_parser('current')
    for name in ('home-file','calibration-file','home','setup-id','legs','camera','fps','task','output'):
        current.add_argument('--'+name,required=True)
    current.add_argument('--verified',required=True)
    current.add_argument('--thermal-mode',default='off')
    current.add_argument('--camera-fps',type=int,default=30)
    current.add_argument('--move-time-s',type=float,default=.1)
    current.add_argument('--max-relative-target',type=float,default=40.)
    current.add_argument('--grip-squeeze',type=float,default=25.)
    current.add_argument('--home-tolerance-pulses',type=float,default=20.)
    current.add_argument('--runtime-only',action='store_true')
    # Walk task (opt-in): same values as the host's --gait-* flags; adds gait.vx/vy/wz to state and action.
    current.add_argument('--gait',action='store_true')
    for name,value in (('stride-mm',50.),('side-mm',50.),('turn-deg',10.),('fine-fraction',.25),
                       ('speed',80.),('turn-speed',100.)):
        current.add_argument('--gait-'+name,type=float,default=value)
    current.add_argument('--gait-forward-trim-deg',type=float,default=0.)  # 24/11 drift trim (0 = off, old contracts)
    current.add_argument('--gait-forward-trim-every',type=int,default=2)
    current.add_argument('--gait-forward-trim-first',type=int,default=0)
    for command in ('check-dataset','stamp-dataset'):
        sub=s.add_parser(command);sub.add_argument('root');sub.add_argument('--expected',required=True)
    train=s.add_parser('prepare-train');train.add_argument('root');train.add_argument('--output',required=True);train.add_argument('--allow-legacy',action='store_true')
    bind=s.add_parser('bind-run');bind.add_argument('run');bind.add_argument('--input',required=True)
    verify=s.add_parser('verify-input');verify.add_argument('root');verify.add_argument('--input',required=True)
    check=s.add_parser('check-model');check.add_argument('checkpoint');check.add_argument('--expected',required=True)
    check.add_argument('--plan');check.add_argument('--candidate')
    register=s.add_parser('register');register.add_argument('checkpoint');register.add_argument('--expected',required=True)
    register.add_argument('--output',required=True);register.add_argument('--candidate',required=True)
    register.add_argument('--n-action-steps',type=int);register.add_argument('--inference-steps',type=int)
    register.add_argument('--role',choices=('main','diagnostic'),default='main')
    register.add_argument('--temporal-ensemble-coeff',type=float)
    a=p.parse_args(argv)
    if a.command=='current':
        if not math.isfinite(a.home_tolerance_pulses) or a.home_tolerance_pulses<=0:
            raise ValueError('HOME tolerance must be positive and finite')
        from .hardware import load_limits,parse_pose
        record=json.loads(Path(a.home_file).read_text());limits=load_limits(a.calibration_file)
        if a.verified!='true' or record.get('source')!='real_servo_feedback_operator_selected' or not record.get('operator_selected'):
            raise ValueError('Select/capture the real standing HOME before recording')
        home=validate_home(record['home'],limits)
        if home!=parse_pose(a.home):raise ValueError('PC config and measured HOME differ')
        if not a.setup_id.strip() or a.legs not in ('stand','box'):raise ValueError('Missing setup id or invalid stance')
        expected_context=dict(legs_mode=a.legs,setup_id=a.setup_id,camera_source=str(a.camera),
                              calibration_sha256=digest(json.loads(Path(a.calibration_file).read_text())))
        if record.get('setup_context')!=expected_context:
            raise ValueError('HOME was not captured for this stance/camera/setup/calibration; capture the new HOME first')
        gait=None;order=[j+'.pos' for j in JOINTS]
        if a.gait:
            from .gait import GAIT_KEYS,GaitSteps
            gait=GaitSteps(a.gait_stride_mm,a.gait_side_mm,a.gait_turn_deg,a.gait_fine_fraction,
                           a.gait_speed,a.gait_turn_speed,a.gait_forward_trim_deg,a.gait_forward_trim_every,
                           a.gait_forward_trim_first).describe()
            order+=list(GAIT_KEYS)
        runtime=runtime_setup(home,limits,a.legs,{'arm':a.camera},thermal_mode=a.thermal_mode,
            camera_fps=a.camera_fps,move_time_s=a.move_time_s,max_relative_target=a.max_relative_target,
            grip_squeeze=a.grip_squeeze,calibration_fingerprint=digest(json.loads(Path(a.calibration_file).read_text())),
            gait=gait)
        contract=dict(version=1,setup_id=a.setup_id,runtime=runtime,fps=int(a.fps),task=a.task,
                      home_tolerance_pulses=a.home_tolerance_pulses,
                      state_order=list(order),action_order=list(order),
                      action_semantics='bounded_joint_goals_before_gripper_squeeze',units='hiwonder_pulses')
        result=envelope(contract);atomic_json(a.output,result)
        print(digest(runtime) if a.runtime_only else result['sha256'])
    elif a.command in ('check-dataset','stamp-dataset'):
        expected=read_manifest(a.expected)
        result=check_dataset(a.root,expected) if a.command=='check-dataset' else stamp_dataset(a.root,expected)
        print(result['sha256'] if result else 'new dataset')
    elif a.command=='prepare-train':
        result=prepare_training(a.root,a.output,allow_legacy=a.allow_legacy);print(json.dumps(result['quality']))
    elif a.command=='bind-run':print(json.dumps(bind_run(a.run,a.input)))
    elif a.command=='verify-input':verify_input(a.root,a.input);print('Training snapshot verified')
    elif a.command=='register':
        register_candidate(a.checkpoint,read_manifest(a.expected),a.output,a.candidate,
            n_action_steps=a.n_action_steps,inference_steps=a.inference_steps,role=a.role,
            temporal_ensemble_coeff=a.temporal_ensemble_coeff)
        print('Registered bound model:',a.candidate)
    else:
        expected=read_manifest(a.expected);result=check_model(a.checkpoint,expected)
        if a.plan:
            plan=json.loads(Path(a.plan).read_text())
            setup=plan.get('setup',{})
            if setup.get('setup_sha256')!=expected['sha256']:raise ValueError('Evaluation plan setup fingerprint differs')
            if (setup.get('legs_mode')!=expected['contract']['runtime']['legs_mode'] or
                    setup.get('home_pulses')!=','.join(str(expected['contract']['runtime']['home'][j]) for j in JOINTS) or
                    setup.get('fps')!=expected['contract']['fps']):
                raise ValueError('Evaluation plan has an old/different HOME, stance or FPS')
            if a.candidate and plan['candidates'][a.candidate]['policy_type']!=result['policy_type']:
                raise ValueError('Candidate type differs from bound checkpoint')
        print('Model/setup match')


if __name__=='__main__':main()
