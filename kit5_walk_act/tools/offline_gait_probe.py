"""Offline gait checks of a walk policy on recorded validation episodes (no robot). 19/11/2026, main-session review.

    python tools/offline_gait_probe.py CKPT DATASET_ROOT --episodes 77,85,93,101,109 [--zero-gait-state] [--out CSV]

For every frame of each episode the policy gets the recorded observation (image + state) and predicts a chunk; the
first action's gait is compared with the recorded gait command (what the operator pressed). Reports:
  * per episode: agreement (same quantised axis/sign), predicted gait in the 3 s before / 2 s after the operator's
    final stop, and at the first arm motion;
  * copycat probe (v1): (a) mid-walk frames re-run with the gait state forced to 0, (b) the frame where an operator
    pause starts (action 0 while still approaching) re-run with the gait state forced to the previous walking value.
    If the prediction follows the forced state instead of the image, the policy copies its leg state.
--zero-gait-state feeds 0 in the gait state channels (v2 models, trained that way); the probe is skipped then.
Quantisation is the host's (gait.py): |v| < 0.25 stop, < 0.75 fine, else normal; priority wz > vx > vy.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'plugins/lerobot_robot_spiderpi'))
from lerobot_robot_spiderpi.gait import decode  # noqa: E402

FPS = 15
HOME = np.array([499, 470, 60, 240, 111.])
KEYS = ('gait.vx', 'gait.vy', 'gait.wz')


def q(g):
    """Quantised command as a short label, e.g. 'vx+', 'vx+f', '0'."""
    step = decode(dict(zip(KEYS, map(float, g))))
    if step is None:
        return '0'
    key, sign, fine = step
    return f"{key[5:]}{'+' if sign > 0 else '-'}{'f' if fine else ''}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument('ckpt')
    p.add_argument('dataset')
    p.add_argument('--episodes', required=True)
    p.add_argument('--zero-gait-state', action='store_true')
    p.add_argument('--out', default=None)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = ACTPolicy.from_pretrained(a.ckpt).to(a.device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.ckpt,
                                         preprocessor_overrides={'device_processor': {'device': a.device}})
    ds = LeRobotDataset(f'local/{Path(a.dataset).name}', root=a.dataset, video_backend='pyav')

    @torch.no_grad()
    def predict(item, gait_state=None):
        obs = {'observation.state': item['observation.state'].clone(),
               'observation.images.arm': item['observation.images.arm'], 'task': item.get('task', '')}
        if a.zero_gait_state:
            obs['observation.state'][5:8] = 0
        if gait_state is not None:
            obs['observation.state'][5:8] = torch.tensor(gait_state, dtype=torch.float32)
        batch = pre(obs)
        chunk = policy.predict_action_chunk(batch)  # (1, chunk, 8), normalised
        act = post(chunk[:, 0])
        return act[0].float().cpu().numpy()

    rows, probe = [], []
    for ep in [int(x) for x in a.episodes.split(',')]:
        start, end = int(ds.meta.episodes['dataset_from_index'][ep]), int(ds.meta.episodes['dataset_to_index'][ep])
        items = [ds[i] for i in range(start, end)]
        A = np.stack([it['action'].numpy() for it in items])
        S = np.stack([it['observation.state'].numpy() for it in items])
        P = np.stack([predict(it) for it in items])
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            np.savez(Path(a.out).with_name(f'{Path(a.out).stem}_ep{ep}.npz'), pred=P, rec=A, state=S)
        rec = [q(g) for g in A[:, 5:]]
        pred = [q(g) for g in P[:, 5:]]
        walking = np.array([r != '0' for r in rec])
        arm_moving = np.nonzero(np.abs(A[:, :5] - HOME).max(1) > 15)[0]
        arm0 = int(arm_moving[0]) if len(arm_moving) else len(items)
        walk_idx = np.nonzero(walking[:arm0])[0]
        stop = int(walk_idx[-1]) + 1 if len(walk_idx) else 0  # first frame after the operator's last gait command
        agree = np.mean([r == s for r, s in zip(rec[:arm0], pred[:arm0])])
        pred_walk = np.array([s != '0' for s in pred])
        first_pred_walk = int(np.argmax(pred_walk)) if pred_walk.any() else None
        first_rec_walk = int(walk_idx[0]) if len(walk_idx) else None
        # did the prediction stop early: frames in the approach (rec walking) where prediction says 0
        approach = slice(first_rec_walk or 0, stop)
        early_stop = float(np.mean(~pred_walk[approach])) if stop > (first_rec_walk or 0) else None
        # gate (main session): stop within ~1 step of the operator's, arm leaves HOME within ~1.5 s of the recording
        pw = np.nonzero(pred_walk[:arm0 + 3 * FPS])[0]
        pred_stop = int(pw[-1]) + 1 if len(pw) else 0
        off = np.abs(P[:, :5] - HOME).max(1) > 15  # sustained >= 8 frames (0.5 s): lone gripper twitches are noise
        run = np.convolve(off.astype(int), np.ones(8, int), 'valid') == 8
        pred_arm0 = int(np.argmax(run)) if run.any() else None
        approach_walk_frac = float(pred_walk[approach].mean()) if stop > (first_rec_walk or 0) else None
        gate = dict(pred_walk_frac_in_walking=None if approach_walk_frac is None else round(approach_walk_frac, 3),
                    pred_stop_minus_rec_s=round((pred_stop - stop) / FPS, 1),
                    pred_arm_start_minus_rec_s=None if pred_arm0 is None else round((pred_arm0 - arm0) / FPS, 1))
        gate['gate_pass'] = bool(approach_walk_frac is not None and approach_walk_frac >= 0.8
                                 and pred_arm0 is not None and abs(pred_arm0 - arm0) <= 1.5 * FPS)
        win_before = slice(max(0, stop - 3 * FPS), stop)
        win_after = slice(stop, min(arm0, stop + 2 * FPS))
        rows.append(dict(episode=ep, frames=len(items), walk_end_s=round(stop / FPS, 1), arm_start_s=round(arm0 / FPS, 1),
                         agree_before_arm=round(float(agree), 3),
                         first_walk_rec_s=None if first_rec_walk is None else round(first_rec_walk / FPS, 1),
                         first_walk_pred_s=None if first_pred_walk is None else round(first_pred_walk / FPS, 1),
                         approach_pred_stand_frac=None if early_stop is None else round(early_stop, 3),
                         pred_walk_frac_3s_before_stop=round(float(pred_walk[win_before].mean()), 3),
                         pred_walk_frac_2s_after_stop=(round(float(pred_walk[win_after].mean()), 3)
                                                      if win_after.stop > win_after.start else None),
                         pred_vx_3s_before=' '.join(f'{v:.2f}' for v in P[win_before, 5][::5]),
                         pred_vx_2s_after=' '.join(f'{v:.2f}' for v in P[win_after, 5][::5]),
                         pred_arm_move_at_arm0=round(float(np.abs(P[min(arm0, len(P) - 1), :5] - HOME).max()), 1),
                         rec_arm_move_at_arm0=round(float(np.abs(A[min(arm0, len(A) - 1), :5] - HOME).max()), 1),
                         **gate))
        print(rows[-1], flush=True)
        if a.zero_gait_state:
            continue
        # (a) mid-walk frames: state walking -> force 0
        mids = [i for i in walk_idx if np.abs(S[i, 5:]).max() >= 0.25][len(walk_idx) // 4::max(1, len(walk_idx) // 6)][:5]
        for i in mids:
            forced = predict(items[i], gait_state=[0, 0, 0])
            probe.append(dict(episode=ep, frame=i, test='a: mid-walk, state forced 0', recorded=rec[i],
                              state=q(S[i, 5:]), pred_real=q(P[i, 5:]), pred_forced=q(forced[5:]),
                              vx_real=round(float(P[i, 5]), 2), vx_forced=round(float(forced[5]), 2)))
        # (b) pause starts: recorded action 0 between two walking frames of the approach
        pauses = [i for i in range(1, stop) if not walking[i] and walking[i - 1] and walking[i:stop].any()][:5]
        for i in pauses:
            prev = S[i - 1, 5:] if np.abs(S[i - 1, 5:]).max() >= 0.25 else A[i - 1, 5:]
            forced = predict(items[i], gait_state=list(prev))
            probe.append(dict(episode=ep, frame=i, test='b: pause start, state forced walking', recorded=rec[i],
                              state=q(S[i, 5:]), pred_real=q(P[i, 5:]), pred_forced=q(forced[5:]),
                              vx_real=round(float(P[i, 5]), 2), vx_forced=round(float(forced[5]), 2)))
    if probe:
        print('\nCopycat probe:')
        for r in probe:
            print(r)
        for t in sorted({r['test'] for r in probe}):
            sel = [r for r in probe if r['test'] == t]
            follows = sum(r['pred_forced'] != r['pred_real'] for r in sel)
            print(f'{t}: prediction changed with the forced state in {follows}/{len(sel)} frames')
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        if probe:
            with open(Path(a.out).with_name(Path(a.out).stem + '_probe.csv'), 'w', newline='') as f:
                w = csv.DictWriter(f, list(probe[0]))
                w.writeheader()
                w.writerows(probe)


if __name__ == '__main__':
    main()
