#!/usr/bin/env python3
"""Explain one recorded episode: what ACT will learn from it (PLAN_V4_20261118).

    explain_episode_v4.py EPISODE_INDEX [--dataset data/spiderpi_stand_v4] [--out DIR]

Prints the schedule entry, the phase timeline, the pose at the first close compared with the v2 demos per cell,
the final-approach correction (what "centre, then close" looks like in the joints), the grip, the end, and a
plain-language summary. Writes a frame sheet <out>/ep<N>.jpg (camera frames around the close and the release).
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 15
KIT = Path(__file__).resolve().parents[1]
JOINTS = ("base", "shoulder", "elbow", "wrist", "gripper")
# mean pose at the first close in the 48 v2 demos (base, shoulder, elbow, wrist), from the v2 dataset
V2_CLOSE = {"B4": (577, 207, 205, 389), "B5": (560, 149, 241, 553), "C4": (523, 209, 194, 397),
            "C5": (518, 174, 214, 527), "D4": (464, 211, 195, 375), "D5": (471, 178, 206, 536),
            "E4": (411, 209, 186, 436), "E5": (423, 152, 238, 557)}


def load(dataset, ep):
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{dataset}/data/chunk-*/*.parquet")))
    g = df[df.episode_index == ep]
    if g.empty:
        raise SystemExit(f"episode {ep} not in {dataset}")
    return np.stack(g["action"].values), np.stack(g["observation.state"].values)


def schedule_row(ep):
    for name in ("recording_cells_v4.csv", "recording_schedule_v4.csv"):
        path = KIT / "evidence/03_recording" / name
        if path.exists():
            for row in csv.DictReader(path.open()):
                if row.get("episode_index") == str(ep):
                    return name, row
    return None, {}


def frames(dataset, ep, times):
    meta = pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{dataset}/meta/episodes/*/*.parquet")))
    m = meta[meta.episode_index == ep].iloc[0]
    key = "videos/observation.images.arm"
    video = Path(dataset) / f"videos/observation.images.arm/chunk-{int(m[key + '/chunk_index']):03d}" \
        / f"file-{int(m[key + '/file_index']):03d}.mp4"
    start = float(m[key + "/from_timestamp"])
    import av
    wanted = sorted((start + t, t) for t in times)
    out, i = {}, 0
    with av.open(str(video)) as container:
        for frame in container.decode(video=0):
            ts = float(frame.pts * frame.time_base)
            while i < len(wanted) and ts >= wanted[i][0] - 0.5 / FPS:
                out[wanted[i][1]] = frame.to_ndarray(format="rgb24")
                i += 1
            if i == len(wanted):
                break
    return out


def sheet(images, path):
    from PIL import Image, ImageDraw
    tiles = []
    for label, img in images:
        tile = Image.fromarray(img).resize((320, 240))
        ImageDraw.Draw(tile).text((6, 4), label, fill=(255, 255, 0))
        d = ImageDraw.Draw(tile)  # image centre line: where the jaws close in a centred grasp
        d.line([(160, 0), (160, 240)], fill=(255, 0, 255), width=1)
        tiles.append(tile)
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * 320, rows * 240))
    for k, tile in enumerate(tiles):
        canvas.paste(tile, ((k % cols) * 320, (k // cols) * 240))
    canvas.save(path, quality=85)


def still_runs(step, start, end, min_s=0.7):
    runs, run_start = [], None
    for k in range(start, end):
        if step[k] == 0:
            run_start = k if run_start is None else run_start
        elif run_start is not None:
            runs.append((run_start, k))
            run_start = None
    if run_start is not None:
        runs.append((run_start, end))
    return [(a / FPS, b / FPS) for a, b in runs if (b - a) >= min_s * FPS]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("episode", type=int)
    p.add_argument("--dataset", default=str(KIT / "data/spiderpi_stand_v4"))
    p.add_argument("--out", default=str(KIT / "evidence/03_recording/v4_episode_sheets"))
    args = p.parse_args()
    A, S = load(args.dataset, args.episode)
    T = len(A) / FPS
    source, row = schedule_row(args.episode)
    print(f"# Episode {args.episode}  ({T:.1f} s)")
    if row:
        print(f"schedule ({source}): " + ", ".join(f"{k}={v}" for k, v in row.items() if k != "episode_index" and v))

    closed = A[:, 4] > 300
    ups = list(np.flatnonzero(~closed[:-1] & closed[1:]) + 1)
    downs = list(np.flatnonzero(closed[:-1] & ~closed[1:]) + 1)
    step = np.abs(np.diff(A[:, :4], axis=0)).max(1)
    moving = np.flatnonzero(step > 0)
    t_move = moving[0] / FPS if len(moving) else 0.0
    if not ups:
        print("no close: the policy would learn an approach that never grasps -> reject")
        return
    c = ups[0]
    settled = S[min(c + int(2.5 * FPS), len(S) - 1), 4]
    rel = next((d for d in downs if d > c), None)

    # timeline
    print("\n## Timeline")
    print(f"- first Pad move {t_move:.1f} s; first close {c / FPS:.1f} s; closes in total {len(ups)}")
    lift = next((k for k in range(c, len(S)) if S[k, 1] > S[c, 1] + 60), None)
    if lift:
        print(f"- lift (shoulder +60 from the grasp pose) {lift / FPS:.1f} s")
    if rel is not None:
        print(f"- release {rel / FPS:.1f} s at shoulder {S[rel, 1]:.0f}, elbow {S[rel, 2]:.0f} "
              f"(cup poses seen: shoulder 467-556, elbow -3..45)")
    tail = 0
    for s in step[::-1]:
        if s != 0:
            break
        tail += 1
    print(f"- still at the end {tail / FPS:.1f} s (want >= 1.5 s at HOME); final pose "
          + ", ".join(f"{j} {v:.0f}" for j, v in zip(JOINTS, S[-1])) + "  (HOME 499, 470, 60, 240, 111)")

    # pose at the close vs v2
    pose = S[c, :4]
    dist = {cell: float(np.abs(np.array(v) - pose).mean()) for cell, v in V2_CLOSE.items()}
    near = sorted(dist, key=dist.get)[:2]
    print("\n## Pose at the first close (what the policy should reach for this block position)")
    print("- " + ", ".join(f"{j} {v:.0f}" for j, v in zip(JOINTS[:4], pose)))
    print(f"- nearest v2 cell poses: {near[0]} (mean |diff| {dist[near[0]]:.0f}), {near[1]} ({dist[near[1]]:.0f}); "
          f"{'new pose between the v2 centres' if dist[near[0]] > 15 else 'close to a v2 centre'}")

    # final approach correction
    a = max(0, c - 3 * FPS)
    corr = S[c, :4] - S[a, :4]
    print("\n## Last 3 s before the close (the centring the policy learns)")
    print("- joint change: " + ", ".join(f"{j} {v:+.0f}" for j, v in zip(JOINTS[:4], corr)))
    base_moves = np.abs(np.diff(A[a:c, 0])).sum()
    print(f"- base command travel {base_moves:.0f} pulses (lateral centring), wrist command travel "
          f"{np.abs(np.diff(A[a:c, 3])).sum():.0f}")
    runs = still_runs(step, moving[0] if len(moving) else 0, c)
    paused = sum(b - a_ for a_, b in runs)
    print(f"- still periods >= 0.7 s before the close: {len(runs)}, total {paused:.1f} s "
          + (", ".join(f"{a_:.1f}-{b:.1f}" for a_, b in runs) if runs else ""))
    last_still = runs[-1][1] if runs else None
    if last_still is not None and abs(last_still - c / FPS) < 0.2:
        print(f"  the last pause ends at the close: a deliberate 'check, then close' ({runs[-1][1] - runs[-1][0]:.1f} s)")

    # grip
    print("\n## Grip")
    held = 360 <= settled <= 470
    print(f"- gripper feedback 2.5 s after the close {settled:.0f} "
          f"({'block held (400-470)' if held else 'empty (~650)' if settled > 600 else 'unclear'})")
    for k, u in enumerate(ups[1:], 2):
        print(f"- close #{k} at {u / FPS:.1f} s: the policy will also learn this re-grasp")

    # summary
    print("\n## What ACT learns from this episode")
    lines = []
    lines.append(f"reach a {'new' if dist[near[0]] > 15 else 'known'} grasp pose near {near[0]}"
                 + (f"/{near[1]}" if dist[near[0]] > 15 else ""))
    if base_moves > 20 or abs(corr[0]) > 10:
        lines.append(f"correct sideways in the last seconds (base {corr[0]:+.0f}) before closing: the centring we want")
    else:
        lines.append("little lateral correction near the block: the approach was already aligned")
    if len(ups) == 1 and held:
        lines.append("close once and hold")
    elif not held:
        lines.append("WARNING: the close did not hold the block")
    if len(ups) > 1:
        lines.append("WARNING: more than one close (it teaches hesitation unless it is a planned recovery)")
    if paused > 5:
        lines.append(f"WARNING: {paused:.1f} s standing still before the close teaches hesitation")
    at_cup = S[-1, 1] >= 440 and S[-1, 2] <= 50
    if tail < 1.5 * FPS:
        lines.append("WARNING: no still hold at the end")
    else:
        lines.append(f"stay still after the release ({'at the cup, like the v2 demos' if at_cup else 'away from the cup pose'})")
    for line in lines:
        print(f"- {line}")

    # frames
    times = [max(0.0, c / FPS - d) for d in (3, 2, 1, 0.5)] + [c / FPS, c / FPS + 1, c / FPS + 2.5]
    labels = ["close-3s", "close-2s", "close-1s", "close-0.5s", "close", "close+1s", "close+2.5s"]
    if rel is not None:
        times.append(rel / FPS); labels.append("release")
    try:
        imgs = frames(args.dataset, args.episode, times)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"ep{args.episode:03d}.jpg"
        sheet([(f"{lab} {t:.1f}s", imgs[t]) for lab, t in zip(labels, times) if t in imgs], path)
        print(f"\nframe sheet: {path}")
    except Exception as exc:  # frames are an aid, the numbers above stand on their own
        print(f"\nframe sheet skipped: {exc}")


if __name__ == "__main__":
    main()
