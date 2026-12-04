"""Combine model F's standing grasp episodes with the walk + grasp episodes into one training dataset.

    python tools/merge_walk_dataset.py OUT_ROOT SETUP_JSON --arm ROOT --arm-episodes 0,1,... --walk ROOT [--walk ...]

F's episodes have 5-joint state/action; they get gait.vx/vy/wz = 0 (the robot stood still, which is what the walk
policy must do while grasping). Frames are copied as recorded (images decoded and re-encoded once, h264 like the
recorder); task string = the walk task for every episode. The result is stamped with the walk setup contract and
validated with it, so 08_train sees one consistent 8-channel dataset. Source datasets are only read.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def episodes_arg(text):
    return [int(x) for x in text.split(',') if x.strip()] if text else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('setup')
    p.add_argument('--arm', required=True, help="F's dataset (5 joints), e.g. kit5_arm_act/data/spiderpi_stand_v4")
    p.add_argument('--arm-episodes', required=True, help="F's 73 training+validation episodes, comma separated")
    p.add_argument('--walk', action='append', required=True, help='walk dataset(s), all episodes')
    p.add_argument('--repo-id', default=None)
    args = p.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot_robot_spiderpi.setup_contract import read_manifest, stamp_dataset, validate_dataset

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; choose a new name')
    manifest = read_manifest(args.setup)
    contract = manifest['contract']
    task = contract['task']
    walk0 = LeRobotDataset(f'local/{Path(args.walk[0]).name}', root=args.walk[0], video_backend='pyav')
    features = {k: v for k, v in walk0.meta.features.items()
                if k not in ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index')}
    assert features['action']['names'] == contract['action_order'], 'walk dataset is not the walk contract'
    from lerobot.configs.video import RGBEncoderConfig  # h264 + pyav, as the recorder (06_record.sh) writes
    dst = LeRobotDataset.create(args.repo_id or f'local/{out.name}', contract['fps'], root=out,
                                robot_type=walk0.meta.robot_type, features=features, use_videos=True,
                                batch_encoding_size=1, streaming_encoding=True, encoder_threads=4,
                                rgb_encoder=RGBEncoderConfig(vcodec='h264', video_backend='pyav'))
    stamp_dataset(out, manifest)  # provenance is attached while the dataset is still empty (as the recorder does)
    image_keys = [k for k, v in features.items() if v['dtype'] in ('video', 'image')]
    log = []

    def copy(src, episodes, pad, label):
        for ep in episodes:
            start, end = src.meta.episodes['dataset_from_index'][ep], src.meta.episodes['dataset_to_index'][ep]
            for i in range(start, end):
                row = src[i]
                frame = {'task': task}
                for key in ('observation.state', 'action'):
                    value = row[key].numpy().astype(np.float32)
                    frame[key] = np.concatenate([value, np.zeros(3, np.float32)]) if pad else value
                for key in image_keys:  # CHW float [0,1] -> HWC uint8 as recorded
                    frame[key] = (row[key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                dst.add_frame(frame)
            dst.save_episode()
            log.append(dict(new_episode=dst.meta.total_episodes - 1, source=label, source_episode=int(ep),
                            frames=int(end - start)))
            print(f'{label} episode {ep} -> {dst.meta.total_episodes - 1} ({end - start} frames)', flush=True)

    arm = LeRobotDataset(f'local/{Path(args.arm).name}', root=args.arm, video_backend='pyav')
    assert tuple(arm.meta.features['action']['shape']) == (5,)
    copy(arm, episodes_arg(args.arm_episodes), True, Path(args.arm).name)
    for root in args.walk:
        src = LeRobotDataset(f'local/{Path(root).name}', root=root, video_backend='pyav')
        copy(src, range(src.meta.total_episodes), False, Path(root).name)
    dst.finalize()
    (out / 'KIT5_MERGE.json').write_text(json.dumps(dict(arm=args.arm, arm_episodes=args.arm_episodes,
                                                          walk=args.walk, episodes=log), indent=1))
    validate_dataset(out, manifest)
    print(f'Merged {dst.meta.total_episodes} episodes, {dst.meta.total_frames} frames -> {out} (validated)')


if __name__ == '__main__':
    main()
