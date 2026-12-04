"""Frame-by-frame review of a walk dataset: phases, grasp/release events, stop pose vs model F's HOME view, and one
contact sheet per episode (16 key frames).  python tools/review_walk_episodes.py DATASET_ROOT OUT_DIR [F_HOME_JPG]"""
import glob, json, sys
import av, cv2, numpy as np, pandas as pd, pyarrow.parquet as pq

root, out = sys.argv[1], sys.argv[2]
ref_path = sys.argv[3] if len(sys.argv) > 3 else 'evidence/01_offset/home_O00_r1.jpg'
HOME = np.array([499, 470, 60, 240, 111.])
t = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(root + '/data/**/*.parquet', recursive=True))])


def plan(t):
    """Per episode: phases and the global frame indices to look at (decoding everything at once ran out of RAM)."""
    out, start = {}, 0
    for ep, g in t.groupby('episode_index'):
        A, n = np.stack(g['action'].values), len(g)
        gait = np.abs(A[:, 5:]).max(1) >= 0.25
        walk = np.nonzero(gait)[0]
        moving = np.nonzero(np.abs(A[:, :5] - HOME).max(1) > 2)[0]
        arm0 = moving[0] if len(moving) else n
        stop = max(walk[-1] + 10, 0) if len(walk) else 0
        stop = min(stop, arm0 - 1) if arm0 > stop else stop
        keys = sorted(set([0, walk[0] if len(walk) else 0] + list(np.linspace(0, max(walk[-1] if len(walk) else 1, 1), 5)
                          .astype(int)) + [stop, arm0 if arm0 < n else n - 1] +
                          list(np.linspace(min(arm0, n - 1), n - 1, 7).astype(int))))[:18]
        out[ep] = dict(start=start, n=n, stop=stop, arm0=arm0, keys=keys)
        start += n
    return out


PLAN = plan(t)
wanted = {p['start'] + i for p in PLAN.values() for i in p['keys'] + [p['stop']]}
frames, i = {}, 0
for v in sorted(glob.glob(root + '/videos/**/*.mp4', recursive=True)):
    with av.open(v) as c:
        for f in c.decode(video=0):
            if i in wanted:
                frames[i] = f.to_ndarray(format='bgr24')
            i += 1
assert i == len(t), (i, len(t))
orb, bf = cv2.ORB_create(4000), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
ref = cv2.imread(ref_path, 0); kr, dr = orb.detectAndCompute(ref, None)


def align(img):
    k, d = orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    m = sorted(bf.match(d, dr), key=lambda x: x.distance)[:500]
    a = np.float32([k[x.queryIdx].pt for x in m]); b = np.float32([kr[x.trainIdx].pt for x in m])
    T, inl = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=3)
    c = T @ [320, 240, 1]
    return round(c[0] - 320), round(c[1] - 240), round(float(np.degrees(np.arctan2(T[1, 0], T[0, 0]))), 1), int(inl.sum())


rows, start = [], 0
for ep, g in t.groupby('episode_index'):
    A, S, n = np.stack(g['action'].values), np.stack(g['observation.state'].values), len(g)
    gait = np.abs(A[:, 5:]).max(1) >= 0.25
    walk = np.nonzero(gait)[0]
    arm_moving = np.nonzero(np.abs(A[:, :5] - HOME).max(1) > 2)[0]
    arm0 = arm_moving[0] if len(arm_moving) else n
    gait_after_arm = int(gait[arm0:].sum())
    closed = A[:, 4] > 550
    closes = int(closed[0]) + int(((closed[1:].astype(int) - closed[:-1].astype(int)) == 1).sum())
    opens = int(((closed[:-1].astype(int) - closed[1:].astype(int)) == 1).sum())
    held = (S[:, 4] > 340) & (S[:, 4] < 475) & closed  # task_done.py band: block between the fingers
    stop = PLAN[ep]['stop']
    dx, dy, deg, inl = align(frames[start + stop])
    gstate_lag = 0 if not len(walk) else float(np.mean(np.abs(S[walk, 5:]).max(1) >= 0.25))
    r = dict(ep=int(ep), len_s=round(n / 15, 1), walk_end_s=round(walk[-1] / 15, 1) if len(walk) else None,
             pause_s=round((arm0 - walk[-1]) / 15, 1) if len(walk) else None, arm_start_s=round(arm0 / 15, 1),
             gait_after_arm=gait_after_arm, closes=closes, opens=opens, held_s=round(held.sum() / 15, 1),
             stop_dx_px=dx, stop_dy_px=dy, stop_deg=deg, stop_inliers=inl, gait_state_on=round(gstate_lag, 2),
             end_grip_cmd=int(A[-1, 4]), end_grip_fb=int(S[-1, 4]))
    rows.append(r)
    keys = PLAN[ep]['keys']
    tiles = []
    for i in keys:
        im = cv2.resize(frames[start + i], (240, 180))
        tag = 'W' if gait[i] else ('A' if i >= arm0 else '-')
        cv2.putText(im, f'{i / 15:.1f}s {tag} g{int(A[i, 4])}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 1)
        tiles.append(im)
    while len(tiles) % 6: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(f'{out}/ep{ep:02d}_sheet.jpg', np.vstack([np.hstack(tiles[k:k + 6]) for k in range(0, len(tiles), 6)]))
    start += n
pd.DataFrame(rows).to_csv(f'{out}/review.csv', index=False)
print(pd.DataFrame(rows).to_string(index=False))
