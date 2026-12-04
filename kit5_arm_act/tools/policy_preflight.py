"""CPU-only strict checkpoint load and finite-output checks on saved observations. Never connects to a robot."""
import argparse
import json
from pathlib import Path
import time
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class,make_pre_post_processors
from lerobot_robot_spiderpi.setup_contract import read_manifest,check_model


def run(checkpoint,dataset_root,output):
    path=Path(checkpoint);root=Path(dataset_root)
    manifest=read_manifest(root/'KIT5_SETUP.json');binding=check_model(path,manifest)
    torch.set_num_threads(2)
    cfg=PreTrainedConfig.from_pretrained(path,local_files_only=True);cfg.device='cpu';cfg.use_amp=False
    if hasattr(cfg,'pretrained_backbone_weights'):cfg.pretrained_backbone_weights=None
    policy=get_policy_class(cfg.type).from_pretrained(path,config=cfg,local_files_only=True,strict=True)
    policy.eval()
    pre,post=make_pre_post_processors(cfg,pretrained_path=str(path),preprocessor_overrides={'device_processor':{'device':'cpu'}})
    dataset=LeRobotDataset('local/'+root.name,root=root,video_backend='pyav')
    results=[]
    with torch.inference_mode():
        for index in sorted(set([0,len(dataset)//3,2*len(dataset)//3])):
            row=dataset[index];raw={}
            current_state=row['observation.state'].float().cpu().clone()
            if cfg.n_obs_steps==1:
                for key in cfg.input_features:raw[key]=row[key].unsqueeze(0)
            elif cfg.n_obs_steps==2:
                previous=dataset[max(0,index-1)]
                if int(previous['episode_index'])!=int(row['episode_index']):previous=row
                for key in cfg.input_features:raw[key]=torch.stack([previous[key],row[key]]).unsqueeze(0)
            else:raise ValueError('Preflight needs an explicit observation-history implementation for this policy')
            policy.reset();torch.manual_seed(1000+index)
            start=time.perf_counter();pred=post(policy.predict_action_chunk(pre(raw))).cpu()
            prediction_ms=1000*(time.perf_counter()-start)
            if pred.ndim!=3 or pred.shape[0]!=1 or pred.shape[-1]!=5 or not bool(pred.isfinite().all()):
                raise ValueError('Invalid/nonfinite policy output')
            sequence=pred[0];displacement=(sequence-current_state).abs()
            truth=[]
            for offset in range(len(sequence)):
                if index+offset>=len(dataset):break
                future=dataset[index+offset]
                if int(future['episode_index'])!=int(row['episode_index']):break
                truth.append(future['action'])
            mae=(sequence[:len(truth)]-torch.stack(truth)).abs().mean(0)
            results.append(dict(frame=index,shape=list(pred.shape),first_action=pred[0,0].tolist(),
                                predicted_span_pulses=(sequence.max(0).values-sequence.min(0).values).tolist(),
                                first5_displacement_from_state_pulses=displacement[:5].max(0).values.tolist(),
                                returned_chunk_displacement_from_state_pulses=displacement.max(0).values.tolist(),
                                saved_demo_compared_steps=len(truth),saved_demo_mae_pulses=mae.tolist(),
                                prediction_cpu_ms=prediction_ms,
                                elapsed_ms=1000*(time.perf_counter()-start)))
    report=dict(checkpoint=str(path),dataset=str(root),weights_sha256=binding['weights_sha256'],
                setup_sha256=manifest['sha256'],policy_type=cfg.type,checks=results,
                saved_execution_steps=cfg.n_action_steps,
                note='Three saved anchors only, not a held-out benchmark or grasp-success test. Compare early/full ACT displacement for prefix stalls; Diffusion returns its configured action slice.')
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint');p.add_argument('dataset_root');p.add_argument('--output',required=True)
    args=p.parse_args();print(json.dumps(run(args.checkpoint,args.dataset_root,args.output)))
