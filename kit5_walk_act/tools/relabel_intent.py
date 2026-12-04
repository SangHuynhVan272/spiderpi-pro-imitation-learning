"""Walk v3b dataset: gait labels as intent, pre-arm wait cut (19/11/2026, agreed with the main session).

    python tools/relabel_intent.py SRC_ROOT OUT_ROOT SETUP_JSON --walk-from 73 [--keep-wait-s 1.0]

Why: ACT's L1 loss regresses to the median. The operator tapped the D-pad (pressed on ~59 % of the approach frames,
gaps of median 1.9 s) and waited a median 5.1 s at HOME before the arm moved, so "stand" / "HOME" won frame by frame:
v1 and v2 stopped short and stood still (evidence/06_eval, evidence/07_offline).

Episodes before --walk-from (model F's 73, gait 0) are copied unchanged. In each walk episode:
  * approach = first gait command .. the operator's last gait command; every frame with no command inside it gets the
    NEXT command the operator gave (intent: keep going the way you are about to go). After the last command: 0.
  * pre-arm wait: frames after the legs have settled (gait state back to 0) + keep_wait_s, up to the first arm motion,
    are dropped (the robot and camera are still there, so the cut is invisible except for the clock).
State, images and arm actions are copied as recorded. The source must have the gait state masked (mask_gait_state.py),
so the 'nogaitstate' name and the inference-side masking still apply. The source dataset is only read.
"""
import argparse
import json
from pathlib import Path

import numpy as np

HOME = np.array([499, 470, 60, 240, 111.])
FPS = 15


def plan_walk(A, S):
    """(gait action array with intent labels, list of frame indices to keep)."""
    n = len(A)
    gait = A[:, 5:].copy()
    pressed = np.abs(gait).max(1) >= 0.25
    arm = np.nonzero(np.abs(A[:, :5] - HOME).max(1) > 15)[0]
    arm0 = int(arm[0]) if len(arm) else n
    idx = np.nonzero(pressed[:arm0])[0]
    if not len(idx):
        return gait, list(range(n)), dict(filled=0, cut=0)
    first, last = int(idx[0]), int(idx[-1])
    filled = 0
    nxt = gait[last].copy()
    for i in range(last, first - 1, -1):  # backwards: carry the next command into the gaps
        if pressed[i]:
            nxt = gait[i].copy()
        else:
            gait[i] = nxt
            filled += 1
    return gait, None, dict(first=first, last=last, arm0=arm0, filled=filled)


def keep_frames(info, S, n, keep_wait_s):
    if 'arm0' not in info:
        return list(range(n))
    last, arm0 = info['last'], info['arm0']
    moving_state = np.abs(S[:, 5:]).max(1) >= 0.25 if S.shape[1] > 5 else np.zeros(n, bool)
    settle = last + 1
    while settle < arm0 and moving_state[settle]:
        settle += 1
    settle = min(arm0, settle + int(0.5 * FPS))  # ik.stand() back to the stance takes 0.5 s
    keep_until = min(arm0, settle + int(round(keep_wait_s * FPS)))
    return list(range(0, keep_until)) + list(range(arm0, n))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('src'); p.add_argument('out'); p.add_argument('setup')
    p.add_argument('--walk-from', type=int, required=True)
    p.add_argument('--keep-wait-s', type=float, default=1.0)
    p.add_argument('--raw-state', default=None, help='unmasked dataset with the same episodes (gait state for settling)')
    a = p.parse_args()

    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot_robot_spiderpi.setup_contract import read_manifest, stamp_dataset, validate_dataset

    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; choose a new name')
    manifest = read_manifest(a.setup)
    src = LeRobotDataset(f'local/{Path(a.src).name}', root=a.src, video_backend='pyav')
    raw = LeRobotDataset(f'local/{Path(a.raw_state).name}', root=a.raw_state, video_backend='pyav') if a.raw_state else None
    features = {k: v for k, v in src.meta.features.items()
                if k not in ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index')}
    dst = LeRobotDataset.create(f'local/{out.name}', manifest['contract']['fps'], root=out,
                                robot_type=src.meta.robot_type, features=features, use_videos=True,
                                batch_encoding_size=1, streaming_encoding=True, encoder_threads=4,
                                rgb_encoder=RGBEncoderConfig(vcodec='h264', video_backend='pyav'))
    stamp_dataset(out, manifest)
    image_keys = [k for k, v in features.items() if v['dtype'] in ('video', 'image')]
    task = manifest['contract']['task']
    log = []
    hf = src.hf_dataset.with_format('numpy')
    hf_raw = raw.hf_dataset.with_format('numpy') if raw else None
    for ep in range(src.meta.total_episodes):
        start, end = int(src.meta.episodes['dataset_from_index'][ep]), int(src.meta.episodes['dataset_to_index'][ep])
        A = np.stack(hf[start:end]['action']).astype(np.float32)
        S = np.stack((hf_raw or hf)[start:end]['observation.state']).astype(np.float32)
        frames, info = list(range(end - start)), {}
        if ep >= a.walk_from:
            gait, _, info = plan_walk(A, S)
            A[:, 5:] = gait
            frames = keep_frames(info, S, end - start, a.keep_wait_s)
        for j in frames:
            row = src[start + j]
            frame = {'task': task, 'action': A[j],
                     'observation.state': row['observation.state'].numpy().astype(np.float32)}
            for key in image_keys:
                frame[key] = (row[key].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            dst.add_frame(frame)
        dst.save_episode()
        log.append(dict(episode=ep, source_frames=end - start, kept=len(frames), **{k: int(v) for k, v in info.items()}))
        print(log[-1], flush=True)
    dst.finalize()
    (out / 'KIT5_RELABEL.json').write_text(json.dumps(dict(source=a.src, walk_from=a.walk_from,
                                                          keep_wait_s=a.keep_wait_s, episodes=log), indent=1))
    validate_dataset(out, manifest)
    print(f'{out}: {dst.meta.total_episodes} episodes, {dst.meta.total_frames} frames (validated)')


if __name__ == '__main__':
    main()
