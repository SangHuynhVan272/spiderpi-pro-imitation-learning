"""Carry v1 training dataset (20/11): walk labels as intent, operator waits cut to ~1 s. Order arm -> walk -> release.

    python tools/relabel_carry.py SRC_ROOT OUT_ROOT SETUP_JSON [--keep-wait-s 1.0]
then  python tools/mask_gait_state.py OUT_ROOT OUT_ROOT_nogaitstate

Same reason as walk v3b (relabel_intent.py): ACT's L1 loss regresses to the median, so idle frames teach "stand
still". Per episode, from the recorded actions:
  * grasp -> START: the frames where the arm held still right before the START ramp to HOME are cut to keep_wait_s;
  * HOME -> first step: the HOME hold before the first gait command is cut to keep_wait_s;
  * walk: every frame between the first and the last gait command with no command gets the NEXT command (intent);
  * stop -> R1: frames after the legs settled (gait state 0 + 0.5 s stance) up to the release are cut to keep_wait_s;
  * tail: frames later than keep_wait_s after the gripper reached open are dropped.
  * --keep-approach-pause-s P (carry v3b, 22/11): while the arm reaches for the block (it leaves HOME .. first close),
    every pause where the arm command did not change is cut to P s. Carry v2 hovered over the block on the robot;
    its demos paused a median 8.9 s per approach (stretches > 0.5 s), which L1 learns as "hold still".
  * --episodes 4,5,9 copies only those source episodes (carry v3b: grasp style B only; evidence/04_dataset).
State, images and the recorded arm / gripper actions are copied unchanged; the source dataset is only read.
"""
import argparse
import json
from pathlib import Path

import numpy as np

FPS = 15


def phases(A, S, home, still=0.5):
    """Frame indices of the carry phases (None when the episode lacks one), from actions A and state S (8 channels)."""
    n = len(A)
    pressed = np.abs(A[:, 5:]).max(1) >= 0.25
    walk = np.nonzero(pressed)[0]
    if not len(walk):
        return None
    first, last = int(walk[0]), int(walk[-1])
    at_home = np.abs(A[:, :4] - home[:4]).max(1) < 1
    away = np.nonzero(~at_home[:first])[0]
    reach = int(away[-1]) + 1 if len(away) else 0  # first frame of the HOME hold before walking
    # START ramp: the moving stretch that ends at `reach`; the operator's wait is the still stretch before it.
    moving = np.r_[False, np.abs(np.diff(A[:, :5], axis=0)).max(1) > still]  # frame i changed from frame i-1
    k = min(reach, n - 1)
    while k > 0 and moving[k]:
        k -= 1
    ramp = k + 1 if k < reach else reach  # first frame of the START ramp
    while k > 0 and not moving[k]:
        k -= 1
    idle = k  # last frame the operator still moved the arm (end of the grasp)
    grip = A[first, 4]
    opened = np.nonzero(A[first:, 4] < grip - 20)[0]
    release = first + int(opened[0]) if len(opened) else None
    settle = last + 1
    stepping = np.abs(S[:, 5:]).max(1) >= 0.25
    limit = release if release is not None else n
    while settle < limit and stepping[settle]:
        settle += 1
    settle = min(limit, settle + int(0.5 * FPS))
    open_at = None
    if release is not None:
        low = A[release:, 4].min()
        open_at = release + int(np.nonzero(A[release:, 4] <= low + 0.5)[0][0])
    return dict(first=first, last=last, reach=reach, ramp=ramp, idle=idle, release=release, settle=settle,
                open_at=open_at, n=n)


def approach_pauses(A, home, keep_s, still=0.5):
    """Frames to drop: the part beyond keep_s of each still stretch (no arm command change) between the arm leaving
    HOME and the first gripper close."""
    closed = np.nonzero(A[:, 4] > 200)[0]
    if not len(closed):
        return set()
    close = int(closed[0])
    away = np.nonzero(np.abs(A[:close, :4] - home[:4]).max(1) >= 5)[0]
    if not len(away):
        return set()
    keep, drop, run = int(round(keep_s * FPS)), set(), 0
    for i in range(int(away[0]) + 1, close):  # frame i is still when its command equals frame i-1's
        run = run + 1 if np.abs(A[i, :5] - A[i - 1, :5]).max() <= still else 0
        if run > keep:
            drop.add(i)
    return drop


def plan(A, S, home, keep_wait_s=1.0, keep_approach_pause_s=None):
    """(gait actions with intent labels, kept frame indices, info)."""
    gait = A[:, 5:].copy()
    p = phases(A, S, home)
    if p is None:
        return gait, list(range(len(A))), dict(no_walk=1)
    pressed = np.abs(gait).max(1) >= 0.25
    nxt, filled = gait[p['last']].copy(), 0
    for i in range(p['last'], p['first'] - 1, -1):
        if pressed[i]:
            nxt = gait[i].copy()
        else:
            gait[i], filled = nxt, filled + 1
    drop = set()
    if keep_wait_s is not None:
        keep = int(round(keep_wait_s * FPS))
        drop.update(range(p['idle'] + 1 + keep, p['ramp']))       # grasp -> START wait
        drop.update(range(p['reach'] + keep, p['first']))         # HOME -> first step
        if p['release'] is not None:
            drop.update(range(p['settle'] + keep, p['release']))  # stop -> R1
            drop.update(range(p['open_at'] + keep + 1, p['n']))   # tail after the gripper is open
    paused = approach_pauses(A, home, keep_approach_pause_s) if keep_approach_pause_s is not None else set()
    drop |= paused
    frames = [i for i in range(p['n']) if i not in drop]
    return gait, frames, dict(filled=filled, cut=len(drop), approach_cut=len(paused), **{k: (-1 if v is None else int(v)) for k, v in p.items()})


def episode_images(root, episodes_meta, ep, key, count, fps=FPS):
    """The episode's frames (count, H, W, 3) uint8, decoded once in order with PyAV from the episode's start
    timestamp (24/11: LeRobotDataset.__getitem__ seeks per frame, ~1.2 min per carry episode)."""
    import av
    v = f'videos/{key}/'
    path = Path(root) / v / f"chunk-{int(episodes_meta[v + 'chunk_index'][ep]):03d}" / \
        f"file-{int(episodes_meta[v + 'file_index'][ep]):03d}.mp4"
    start = float(episodes_meta[v + 'from_timestamp'][ep])
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 4
        container.seek(int(start / stream.time_base), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.time is None or frame.time < start - 0.5 / fps:
                continue
            frames.append(frame.to_ndarray(format='rgb24'))
            if len(frames) == count:
                break
    if len(frames) != count:
        raise ValueError(f'{path}: decoded {len(frames)} of {count} frames for episode {ep}')
    return np.stack(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('setup')
    waits = ap.add_mutually_exclusive_group()
    waits.add_argument('--keep-wait-s', type=float, default=1.0)
    waits.add_argument('--keep-all-time', action='store_true', help='relabel gait without dropping any frames')
    ap.add_argument('--keep-approach-pause-s', type=float, default=None)
    ap.add_argument('--episodes', help='comma-separated source episode indices to copy (default: all)')
    a = ap.parse_args()
    keep_wait_s = None if a.keep_all_time else a.keep_wait_s
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot_robot_spiderpi.setup_contract import read_manifest, stamp_dataset, validate_dataset

    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists; choose a new name')
    manifest = read_manifest(a.setup)
    home = np.array([manifest['contract']['runtime']['home'][j]
                     for j in ('base', 'shoulder', 'elbow', 'wrist', 'gripper')], dtype=float)
    src = LeRobotDataset(f'local/{Path(a.src).name}', root=a.src, video_backend='pyav')
    features = {k: v for k, v in src.meta.features.items()
                if k not in ('timestamp', 'frame_index', 'episode_index', 'index', 'task_index')}
    dst = LeRobotDataset.create(f'local/{out.name}', manifest['contract']['fps'], root=out,
                                robot_type=src.meta.robot_type, features=features, use_videos=True,
                                batch_encoding_size=1, streaming_encoding=True, encoder_threads=4,
                                encoder_queue_maxsize=100000,  # 24/11 v4: a full queue dropped 2 frames (offline: never drop)
                                rgb_encoder=RGBEncoderConfig(vcodec='h264', video_backend='pyav'))
    stamp_dataset(out, manifest)
    image_keys = [k for k, v in features.items() if v['dtype'] in ('video', 'image')]
    task = manifest['contract']['task']
    hf = src.hf_dataset.with_format('numpy')
    log = []
    chosen = ([int(e) for e in a.episodes.split(',')] if a.episodes else list(range(src.meta.total_episodes)))
    for ep in chosen:
        start, end = int(src.meta.episodes['dataset_from_index'][ep]), int(src.meta.episodes['dataset_to_index'][ep])
        A = np.stack(hf[start:end]['action']).astype(np.float32)
        S = np.stack(hf[start:end]['observation.state']).astype(np.float32)
        gait, frames, info = plan(A, S, home, keep_wait_s, a.keep_approach_pause_s)
        A[:, 5:] = gait
        images = {key: episode_images(a.src, src.meta.episodes, ep, key, end - start) for key in image_keys}
        for j in frames:
            frame = {'task': task, 'action': A[j], 'observation.state': S[j]}
            for key in image_keys:
                frame[key] = images[key][j]
            dst.add_frame(frame)
        dst.save_episode()
        log.append(dict(episode=len(log), source_episode=ep, source_frames=end - start, kept=len(frames), **info))
        print(log[-1], flush=True)
    dst.finalize()
    (out / 'KIT5_RELABEL.json').write_text(json.dumps(dict(source=a.src, tool='relabel_carry.py',
                                                          keep_wait_s=keep_wait_s,
                                                          keep_approach_pause_s=a.keep_approach_pause_s,
                                                          source_episodes=chosen, episodes=log), indent=1))
    validate_dataset(out, manifest)
    print(f'{out}: {dst.meta.total_episodes} episodes, {dst.meta.total_frames} frames (validated)')


if __name__ == '__main__':
    main()
