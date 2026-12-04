"""Why does the carry policy close lower on the robot than in the data? Offline check, no robot (25/11/2026).

    python tools/approach_drift_probe.py CKPT DATASET SETUP --val 6,14,24,31,35 --runs DIR [DIR ...] --out OUTDIR

Four measurements around the close request (first gripper command >= 300):
  1. data:      operator command and servo state of shoulder/elbow/wrist on every recorded episode;
  2. open loop: the policy (TE, as on the robot) on the recorded val episodes vs the operator command;
  3. state gain: first action of the chunk when the shoulder state is shifted by -20/-10/+10/+20 pulses
                 (same image), on recorded val frames and on recorded robot frames;
  4. robot:     commands and states of the robot runs, and a TE replay of the policy on the robot frames.
It writes per-tick CSVs and summary.json into OUTDIR.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'plugins/lerobot_robot_spiderpi'))

FPS = 15
CLOSE = 300.0
OFFSETS = (-30, -20, -10, -5, 0)
SHIFTS = (-20, -10, 10, 20)
SH, EL, WR, GR = 1, 2, 3, 4


def close_index(grip_cmd):
    hit = np.flatnonzero(np.asarray(grip_cmd) >= CLOSE)
    return int(hit[0]) if len(hit) else None


def at(arr, i0, offsets=OFFSETS):
    return {o: (None if not 0 <= i0 + o < len(arr) else float(arr[i0 + o])) for o in offsets}


def med(rows, key, o):
    v = [r[key][o] for r in rows if r[key][o] is not None]
    return round(float(np.median(v)), 1) if v else None


def load_run(run):
    """Robot trace -> list of ticks (state, image path, requested, sent) paired command <- latest observation."""
    ticks, last = [], None
    for line in open(run / 'ticks.jsonl'):
        x = json.loads(line)
        if x['kind'] == 'observation' and x.get('rgb_image'):
            last = x
        elif x['kind'] == 'command' and x.get('phase') == 'policy' and last is not None:
            ticks.append(dict(state=[last['state'][k] for k in ('base.pos', 'shoulder.pos', 'elbow.pos', 'wrist.pos',
                                                                'gripper.pos')],
                              image=run / last['rgb_image'], obs=last['observation_index'],
                              req=[x['requested'][k] for k in ('base.pos', 'shoulder.pos', 'elbow.pos', 'wrist.pos',
                                                               'gripper.pos')]))
    return ticks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('dataset'); ap.add_argument('setup')
    ap.add_argument('--val', required=True)
    ap.add_argument('--runs', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    config = PreTrainedConfig.from_pretrained(a.ckpt)
    config.device = a.device
    config.n_action_steps, config.temporal_ensemble_coeff = 1, .01        # rollout schedule (tegrasp5 grasp phase)
    policy = get_policy_class(config.type).from_pretrained(a.ckpt, config=config).to(a.device).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=a.ckpt,
                                         preprocessor_overrides={'device_processor': {'device': a.device}})
    task = 'Pick the block, walk to the basket and drop it in'

    def obs(state5, image):
        s = torch.zeros(8)
        s[:5] = torch.as_tensor(state5, dtype=torch.float32)
        return {'observation.state': s, 'observation.images.arm': image, 'task': task}

    @torch.no_grad()
    def te(o):
        return post(policy.select_action(pre(o)))[0].float().cpu().numpy()

    @torch.no_grad()
    def first(o):
        return post(policy.predict_action_chunk(pre(o))[:, 0])[0].float().cpu().numpy()

    def gains(state5, image):
        base = first(obs(state5, image))[SH]
        g = {}
        for d in SHIFTS:
            s = list(state5); s[SH] += d
            g[d] = float(first(obs(s, image))[SH] - base)
        return float(base), g

    summary = {}
    # 1. data -----------------------------------------------------------------------------------------------------
    ds = LeRobotDataset(f'local/{Path(a.dataset).name}', root=a.dataset, video_backend='pyav')
    hf = ds.hf_dataset.with_format('numpy')
    act = np.stack(hf['action']); st = np.stack(hf['observation.state']); ep_of = np.asarray(hf['episode_index'])
    data_rows = []
    for ep in np.unique(ep_of):
        idx = np.flatnonzero(ep_of == ep)
        c = close_index(act[idx, GR])
        if c is None:
            continue
        data_rows.append(dict(episode=int(ep), close=c,
                              cmd_sh=at(act[idx, SH], c), st_sh=at(st[idx, SH], c),
                              cmd_wr=at(act[idx, WR], c), st_wr=at(st[idx, WR], c),
                              cmd_el=at(act[idx, EL], c), st_el=at(st[idx, EL], c)))
    summary['data'] = {k: {o: med(data_rows, k, o) for o in OFFSETS}
                       for k in ('cmd_sh', 'st_sh', 'cmd_el', 'st_el', 'cmd_wr', 'st_wr')}
    summary['data']['episodes'] = len(data_rows)
    sag = [r['cmd_sh'][o] - r['st_sh'][o] for r in data_rows for o in (-10, -5, 0) if r['st_sh'][o] is not None]
    summary['data']['shoulder_cmd_minus_state_last_0p7s'] = round(float(np.median(sag)), 1)

    # 2 + 3. open loop on val episodes ----------------------------------------------------------------------------
    val_rows, val_gain = [], []
    with open(out / 'val_open_loop.csv', 'w') as f:
        f.write('episode,offset,cmd_sh,pred_sh,state_sh,cmd_wr,pred_wr,state_wr,pred_grip\n')
        for ep in map(int, a.val.split(',')):
            start = int(ds.meta.episodes['dataset_from_index'][ep])
            idx = np.flatnonzero(ep_of == ep)
            c = close_index(act[idx, GR])
            policy.reset()
            pred = []
            for i in range(c + 11):
                item = ds[start + i]
                pred.append(te(obs(item['observation.state'][:5].tolist(), item['observation.images.arm'])))
                if c - 20 <= i <= c and (c - i) % 5 == 0:
                    b, g = gains(item['observation.state'][:5].tolist(), item['observation.images.arm'])
                    val_gain.append(dict(episode=ep, offset=i - c, base=b, **{f'd{d}': g[d] for d in SHIFTS}))
            pred = np.asarray(pred)
            pc = close_index(pred[:, GR])
            val_rows.append(dict(episode=ep, close=c, pred_close=pc,
                                 cmd_sh=at(act[idx, SH], c), pred_sh=at(pred[:, SH], c), st_sh=at(st[idx, SH], c),
                                 cmd_wr=at(act[idx, WR], c), pred_wr=at(pred[:, WR], c)))
            for o in OFFSETS:
                i = c + o
                f.write(f'{ep},{o},{act[idx[i], SH]:.1f},{pred[i, SH]:.1f},{st[idx[i], SH]:.1f},'
                        f'{act[idx[i], WR]:.1f},{pred[i, WR]:.1f},{st[idx[i], WR]:.1f},{pred[i, GR]:.1f}\n')
            print('val', ep, 'close', c, 'pred close', pc, 'cmd/pred shoulder at close',
                  val_rows[-1]['cmd_sh'][0], round(val_rows[-1]['pred_sh'][0], 1), flush=True)
    summary['val_open_loop'] = {
        'episodes': [r['episode'] for r in val_rows],
        'close_frame_error': [None if r['pred_close'] is None else r['pred_close'] - r['close'] for r in val_rows],
        'pred_minus_cmd_shoulder': {o: med([dict(x={o: (None if r['pred_sh'][o] is None else
                                                        r['pred_sh'][o] - r['cmd_sh'][o])}) for r in val_rows], 'x', o)
                                    for o in OFFSETS},
        'pred_minus_cmd_wrist': {o: med([dict(x={o: (None if r['pred_wr'][o] is None else
                                                     r['pred_wr'][o] - r['cmd_wr'][o])}) for r in val_rows], 'x', o)
                                 for o in OFFSETS}}
    summary['state_gain_val'] = {f'd{d}': round(float(np.median([g[f'd{d}'] for g in val_gain])), 1) for d in SHIFTS}

    # 4. robot runs -----------------------------------------------------------------------------------------------
    robot_rows, robot_gain = [], []
    with open(out / 'robot_replay.csv', 'w') as f:
        f.write('run,offset,req_sh,replay_sh,state_sh,req_wr,state_wr,base_first_sh,'
                + ','.join(f'gain_d{d}' for d in SHIFTS) + '\n')
        for run in map(Path, a.runs):
            ticks = load_run(run)
            req = np.asarray([t['req'] for t in ticks]); state = np.asarray([t['state'] for t in ticks])
            c = close_index(req[:, GR])
            if c is None:
                print('no close request in', run.name)
                continue
            policy.reset()
            replay = []
            for t in ticks[:c + 1]:
                img = torch.from_numpy(np.asarray(Image.open(t['image']).convert('RGB'))).permute(2, 0, 1).float() / 255
                t['tensor'] = img
                replay.append(te(obs(t['state'], img)))
            replay = np.asarray(replay)
            row = dict(run=run.name, close=c, req_sh=at(req[:, SH], c), st_sh=at(state[:, SH], c),
                       req_wr=at(req[:, WR], c), st_wr=at(state[:, WR], c), replay_sh=at(replay[:, SH], c))
            for o in OFFSETS:
                i = c + o
                if i < 0:
                    continue
                b, g = gains(ticks[i]['state'], ticks[i]['tensor'])
                robot_gain.append(dict(run=run.name, offset=o, base=b, **{f'd{d}': g[d] for d in SHIFTS}))
                f.write(f'{run.name},{o},{req[i, SH]:.1f},{replay[i, SH]:.1f},{state[i, SH]:.1f},{req[i, WR]:.1f},'
                        f'{state[i, WR]:.1f},{b:.1f},' + ','.join(f'{g[d]:.1f}' for d in SHIFTS) + '\n')
            robot_rows.append(row)
            print('robot', run.name[-40:], 'req/replay shoulder at close', round(row['req_sh'][0], 1),
                  round(row['replay_sh'][0], 1), 'state', row['st_sh'][0], flush=True)
    if robot_rows:
        summary['robot'] = {k: {o: med(robot_rows, k, o) for o in OFFSETS}
                            for k in ('req_sh', 'replay_sh', 'st_sh', 'req_wr', 'st_wr')}
        summary['robot']['runs'] = len(robot_rows)
        rs = [r['req_sh'][o] - r['st_sh'][o] for r in robot_rows for o in (-10, -5, 0) if r['st_sh'][o] is not None]
        summary['robot']['shoulder_cmd_minus_state_last_0p7s'] = round(float(np.median(rs)), 1)
        summary['state_gain_robot'] = {f'd{d}': round(float(np.median([g[f'd{d}'] for g in robot_gain])), 1)
                                       for d in SHIFTS}
    json.dump(summary, open(out / 'summary.json', 'w'), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == '__main__':
    main()
