"""Check a walk dataset after a session: setup-contract integrity, then one line per episode.

    python tools/check_walk_dataset.py DATASET_ROOT SETUP_JSON [PLAN_CSV]
Carry datasets (task string with "basket") get the carry report instead (carry_report below).
Per episode: length, walk / arm phases, gait presses per axis (normal and L1 fine), turns used, arm held at HOME while
walking, and the start heading measured from the floor tape in the first frame (the operator sets the start angle
freely; 19/11). Heading > 3 deg without any turn is flagged.
"""
import csv
import glob
import sys

import math

import av
import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from lerobot_robot_spiderpi.setup_contract import read_manifest, validate_dataset

root, setup = sys.argv[1], sys.argv[2]
plan = {int(r['episode']): r for r in csv.DictReader(open(sys.argv[3]))} if len(sys.argv) > 3 else {}
manifest = read_manifest(setup)
validate_dataset(root, manifest)
print('Integrity: OK (8 channels, frames/videos, every episode starts at HOME)')
home = np.array([manifest['contract']['runtime']['home'][j] for j in ('base', 'shoulder', 'elbow', 'wrist', 'gripper')],
                dtype=float)
table = pd.concat([pq.read_table(f).to_pandas() for f in sorted(glob.glob(root + '/data/**/*.parquet', recursive=True))])


def tape(bgr):
    """Dark tape in the lower image half (rows 300 and 440): (x offset from the centre px, angle from vertical deg)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    xs = []
    for row in (300, 440):
        band = gray[row - 6:row + 6, 60:580]
        cols = np.nonzero((band < max(60, np.percentile(band, 5) + 10)).any(axis=0))[0]
        if len(cols) < 5 or len(cols) > 120:
            return None
        xs.append(60 + float(np.median(cols)))
    return round((xs[0] + xs[1]) / 2 - 320), round(math.degrees(math.atan2(xs[0] - xs[1], 140)), 1)


starts = sorted(g.index.min() for _, g in table.reset_index(drop=True).groupby('episode_index'))
wanted, first_frames, i = set(starts), {}, 0
for video in sorted(glob.glob(root + '/videos/**/*.mp4', recursive=True)):
    with av.open(video) as container:
        for frame in container.decode(video=0):
            if i in wanted:
                first_frames[i] = frame.to_ndarray(format='bgr24')
            i += 1
DETECTOR = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                                   cv2.aruco.DetectorParameters())


def start_pose(bgr):
    """Start tag on the tape (seen at every start): (x offset of its centre from the image centre px, edge angle deg,
    0 = robot square to the tag). Falls back to the tape when no tag is found."""
    corners, ids, _ = DETECTOR.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return tape(bgr)
    c = corners[0][0]
    angle = math.degrees(math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0]))
    angle = (angle + 90) % 180 - 90  # square tag: fold to [-90, 90)
    angle = (angle + 45) % 90 - 45   # and to [-45, 45)
    return round(float(c[:, 0].mean()) - 320), round(angle, 1)


heading = {ep: start_pose(first_frames[s]) if s in first_frames else None for ep, s in enumerate(starts)}


def carry_report():
    """Carry task (20/11): grasp at the start -> START ramp to HOME (gripper kept) -> walk -> R1 release. Flags the
    lessons from earlier walk runs: waits > 1 s between phases, tapped D-pad, gripper moving while walking, no release."""
    print(' ep   len  grasp+ramp  wait  walk s       grip  arm@HOME  release  tail  presses fwd side turn  start tag')
    for ep, g in table.groupby('episode_index'):
        A, n = np.stack(g['action'].values), len(g)
        gait = A[:, 5:]
        walk = np.nonzero(np.abs(gait).max(1) >= 0.25)[0]
        if not len(walk):
            print(f'{ep:3d} {n / 15:5.1f}s  no walking!'); continue
        at_home = np.abs(A[:, :4] - home[:4]).max(1) < 1
        away = np.nonzero(~at_home[:walk[0]])[0]
        reach = int(away[-1]) + 1 if len(away) else 0  # first frame of the HOME hold before walking
        grip = A[walk[0]:walk[-1] + 1, 4]
        opened = np.nonzero(A[walk[0]:, 4] < grip[0] - 20)[0]
        release = walk[0] + int(opened[0]) if len(opened) else None
        dev = np.abs(A[walk[0]:walk[-1] + 1, :4] - home[:4]).max()

        def presses(col):
            on = np.abs(gait[:, col]) >= 0.25
            return int(on[0]) + int(((on[1:].astype(int) - on[:-1].astype(int)) == 1).sum())
        flags = []
        if (walk[0] - reach) / 15 > 1: flags.append('wait>1s')
        if grip.max() - grip.min() > 5: flags.append('grip moved while walking')
        if grip[0] < home[4] + 50: flags.append('gripper not closed')
        if release is None: flags.append('no release')
        elif release < walk[-1] - 1: flags.append('released while walking')
        elif (n - release) / 15 > 3: flags.append('tail>3s')
        if presses(0) > 6: flags.append('tapped D-pad?')
        h = heading.get(int(ep))
        rel = f'{release / 15:5.1f}s' if release is not None else '   - '
        tail = f'{(n - release) / 15:4.1f}' if release is not None else '  - '
        print(f'{ep:3d} {n / 15:5.1f}s  {reach / 15:6.1f}s  {(walk[0] - reach) / 15:4.1f}  {walk[0] / 15:4.1f}-{walk[-1] / 15:4.1f}'
              f'  {grip[0]:5.0f}  {"ok" if dev < 1 else f"moved {dev:.0f}":>7}  {rel}  {tail}  '
              f'{presses(0):3d} {presses(1):3d} {presses(2):3d}  {h if h else "-"}  {" ".join(flags)}')


if 'basket' in manifest['contract']['task']:
    carry_report()
    raise SystemExit
print(' ep   len   walk s  arm s  presses fwd/back side turn (fine)  arm@HOME  start tag (dx px, deg)')
for ep, g in table.groupby('episode_index'):
    A, S, n = np.stack(g['action'].values), np.stack(g['observation.state'].values), len(g)
    gait = A[:, 5:]
    walk = np.nonzero(np.abs(gait).max(1) >= 0.25)[0]
    if not len(walk):
        print(f'{ep:3d} {n / 15:5.1f}s  no walking!'); continue

    def presses(col, fine=None):
        on = np.abs(gait[:, col]) >= 0.25
        if fine is not None:
            on &= (np.abs(gait[:, col]) < 0.75) == fine
        return int(on[0]) + int(((on[1:].astype(int) - on[:-1].astype(int)) == 1).sum())
    dev = np.abs(A[:walk[-1] + 1, :5] - home).max()
    h = heading.get(int(ep))
    flag = '  <- turned start, no turn' if h and abs(h[1]) > 3 and presses(2) == 0 else ''
    print(f'{ep:3d} {n / 15:5.1f}s {walk[0] / 15:5.1f}-{walk[-1] / 15:4.1f} {(n - walk[-1]) / 15:5.1f}  '
          f'{presses(0):3d} ({presses(0, True)})  {presses(1):3d} ({presses(1, True)})  {presses(2):3d} ({presses(2, True)})'
          f'     {"ok" if dev < 1 else f"moved {dev:.0f}"}     {h if h else "tag/tape not seen"}{flag}')
