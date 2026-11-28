"""Offline gate of a carry policy on recorded validation episodes (no robot), 20/11/2026. Order arm -> walk -> release.

    python tools/offline_carry_probe.py CKPT DATASET_ROOT SETUP_JSON --episodes 6,13,29,35,40 [--out CSV] [--device cuda]

Open loop on the recorded images and state, with the rollout's ACT action schedule (TE by default).
The gate compares grasp pose, gait direction, pauses, stop and release timing against the reference.
It checks all predicted gait commands for ordering, arm position and movement after release.
"""
import argparse
import csv
import re
import sys
from time import perf_counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'plugins/lerobot_robot_spiderpi'))
from lerobot_robot_spiderpi.gait import decode  # noqa: E402
import relabel_carry  # noqa: E402

FPS = 15
KEYS = ('gait.vx', 'gait.vy', 'gait.wz')


def gait_direction(g):
    step = decode(dict(zip(KEYS, map(float, g), strict=True)))
    return None if step is None else step[:2]


def sustained(mask, n=8):
    if len(mask) < n:
        return None
    run = np.convolve(mask.astype(int), np.ones(n, int), 'valid') == n
    return int(np.argmax(run)) if run.any() else None


def gate(A, P, home):
    """Gate metrics for one episode from recorded (A) and predicted (P) actions, both (frames, 8)."""
    if A.shape != P.shape or A.ndim != 2 or A.shape[1] != 8 or not (np.isfinite(A).all() and np.isfinite(P).all()):
        raise ValueError("Expected paired finite (frames, 8) action arrays")
    p = relabel_carry.phases(A, np.zeros_like(A), home)
    if p is None or p['release'] is None:
        raise ValueError("Carry reference needs walking and release phases")
    f, l, ramp = p['first'], p['last'], p['ramp']
    ref_dir = [gait_direction(g) for g in A[:, 5:]]
    predicted_dir = [gait_direction(g) for g in P[:, 5:]]
    pred_walk = np.array([g is not None for g in predicted_dir])
    directions = [x == y for x, y in zip(ref_dir[f:l + 1], predicted_dir[f:l + 1], strict=True) if x is not None]
    walk_frac = float(pred_walk[f:l + 1].mean())
    direction_frac = float(np.mean(directions))
    pauses = np.flatnonzero(np.diff(np.r_[False, ~pred_walk[f:l + 1], False])).reshape(-1, 2)
    longest_pause_s = max((end - start for start, end in pauses), default=0) / FPS
    pw = np.flatnonzero(pred_walk)
    stop_diff = None if not len(pw) else (int(pw[-1]) - l) / FPS
    arm_off = sustained(pred_walk & (np.abs(P[:, :4] - home[:4]).max(1) > 15), n=4) is not None
    closed = float(np.median(A[f:l + 1, 4]))
    ref_grasp = sustained(A[:f, 4] >= closed - 100, n=5)
    pred_grasp = sustained(P[:f, 4] >= closed - 100, n=5)
    grasp_error = None
    grasp_shift = None
    if ref_grasp is not None and pred_grasp is not None:
        grasp_error = float(np.abs(P[pred_grasp, :4] - A[ref_grasp, :4]).max())
        grasp_shift = (pred_grasp - ref_grasp) / FPS
    ref_open = sustained(A[l:, 4] < closed - 100)
    pred_rel = None
    if pred_grasp is not None:
        opened = sustained(P[pred_grasp:, 4] < closed - 100)
        pred_rel = None if opened is None else pred_grasp + opened
    release_diff = None if ref_open is None or pred_rel is None else (pred_rel - l - ref_open) / FPS
    before_grasp = pred_grasp is None or bool(pred_walk[:pred_grasp].any())
    early_open = sustained(pred_walk & (P[:, 4] < closed - 100), n=4) is not None
    after_release = pred_rel is not None and bool(pred_walk[pred_rel:].any())
    out = dict(grip_at_ramp=round(float(P[ramp, 4]), 0), grasp_no_walk=not before_grasp,
               grasp_pose_error_pulses=None if grasp_error is None else round(grasp_error, 1),
               grasp_close_shift_s=None if grasp_shift is None else round(grasp_shift, 2),
               walk_frac=round(walk_frac, 3), direction_frac=round(direction_frac, 3),
               longest_pause_s=round(longest_pause_s, 2),
               stop_diff_s=None if stop_diff is None else round(stop_diff, 2),
               arm_left_home_while_walking=arm_off, released_while_walking=early_open or after_release,
               release_diff_s=None if release_diff is None else round(release_diff, 2),
               arm_mae_grasp=round(float(np.abs(P[:ramp, :4] - A[:ramp, :4]).mean()), 1) if ramp else None)
    out['gate_pass'] = bool(
        grasp_error is not None and grasp_error <= 60 and not before_grasp
        and walk_frac >= .8 and direction_frac >= .8 and longest_pause_s <= 1.5
        and stop_diff is not None and abs(stop_diff) <= 1.5
        and not arm_off and not early_open and not after_release
        and release_diff is not None and abs(release_diff) <= 1.5
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('dataset'); ap.add_argument('setup')
    ap.add_argument('--episodes', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--variant', help='te, grasp-first or chunkN for ACT, ddimN for Diffusion Policy')
    ap.add_argument('--seed', type=int, default=1000, help='random seed for the diffusion rollout')
    a = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot_robot_spiderpi.setup_contract import read_manifest

    contract = read_manifest(a.setup)['contract']
    home = np.array([contract['runtime']['home'][j]
                     for j in ('base', 'shoulder', 'elbow', 'wrist', 'gripper')], dtype=float)
    config = PreTrainedConfig.from_pretrained(a.ckpt)
    config.device = a.device
    if config.type == 'act':
        variant = a.variant or 'te'
        if variant in ('te', 'grasp-first'):
            config.n_action_steps = 1
            config.temporal_ensemble_coeff = .01
        elif (match := re.fullmatch(r'chunk([1-9]\d*)', variant)) and int(match[1]) <= config.chunk_size:
            config.n_action_steps = int(match[1])
            config.temporal_ensemble_coeff = None
        else:
            ap.error(f'expected te, grasp-first or chunkN with N in [1, {config.chunk_size}]')
    elif config.type == 'diffusion':
        variant = a.variant or f'ddim{config.num_inference_steps or config.num_train_timesteps}'
        match = re.fullmatch(r'ddim([1-9]\d*)', variant)
        if config.noise_scheduler_type != 'DDIM' or match is None or int(match[1]) > config.num_train_timesteps:
            ap.error('Diffusion probe requires a DDIM checkpoint and a supported ddimN schedule')
        config.num_inference_steps = int(match[1])
    else:
        ap.error(f'carry probe does not support {config.type}')
    policy = get_policy_class(config.type).from_pretrained(a.ckpt, config=config).to(a.device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.ckpt,
                                         preprocessor_overrides={'device_processor': {'device': a.device}})
    ds = LeRobotDataset(f'local/{Path(a.dataset).name}', root=a.dataset, video_backend='pyav')
    if ds.fps != FPS:
        ap.error(f'expected a {FPS} Hz carry dataset, got {ds.fps}')

    @torch.no_grad()
    def predict(item, direct):
        obs = {'observation.state': item['observation.state'].clone(),
               'observation.images.arm': item['observation.images.arm'], 'task': item.get('task', '')}
        obs['observation.state'][5:8] = 0
        batch = pre(obs)
        normalized = policy.predict_action_chunk(batch)[:, 0] if direct else policy.select_action(batch)
        return post(normalized)[0].float().cpu().numpy()

    rows = []
    for ep in [int(x) for x in a.episodes.split(',')]:
        start, end = int(ds.meta.episodes['dataset_from_index'][ep]), int(ds.meta.episodes['dataset_to_index'][ep])
        policy.reset()
        torch.manual_seed(a.seed + ep)
        actions, predictions, latency_ms = [], [], []
        grasp_guard = None
        if variant == 'grasp-first':
            from carry_guard import CarryGuard

            grasp_guard = CarryGuard(contract)
        direct_frames = 0
        for i in range(start, end):
            item = ds[i]
            actions.append(item['action'].numpy())
            direct = grasp_guard is not None and grasp_guard.before_walk
            direct_frames += int(direct)
            before = perf_counter()
            prediction = predict(item, direct)
            latency_ms.append((perf_counter() - before) * 1000)
            predictions.append(prediction)
            if grasp_guard is not None:
                grasp_guard.command(dict(zip(contract['action_order'], prediction, strict=True)),
                                    dict(zip(contract['state_order'], item['observation.state'].tolist(), strict=True)),
                                    None, (i - start) / FPS)
        A = np.asarray(actions, dtype=float)
        P = np.asarray(predictions, dtype=float)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            np.savez(Path(a.out).with_name(f'{Path(a.out).stem}_ep{ep}.npz'), pred=P, rec=A)
        measured = latency_ms[5:] or latency_ms
        rows.append(dict(episode=ep, frames=len(A), variant=variant, direct_grasp_frames=direct_frames,
                         action_latency_p95_ms=round(float(np.percentile(measured, 95)), 2),
                         **gate(A, P, home)))
        print(rows[-1], flush=True)
    print(f"Gate: {sum(r['gate_pass'] for r in rows)}/{len(rows)} episodes pass")
    if a.out:
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
