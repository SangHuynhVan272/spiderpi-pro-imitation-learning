#!/usr/bin/env python3
"""Dataset statistics for rubric step 4: episodes, frames, duration, fps, features, episode lengths, joint ranges.

    dataset_report.py data/spiderpi_pick_place --repo-id local/spiderpi_pick_place
"""
import argparse
import json
import statistics
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--repo-id", default=None)
    args = p.parse_args()
    root = Path(args.root)
    info = json.loads((root / "meta" / "info.json").read_text())
    fps = info.get("fps")
    print(f"Dataset: {root}")
    print(f"Episodes: {info.get('total_episodes')}  Frames: {info.get('total_frames')}  FPS: {fps}  "
          f"Duration: {info.get('total_frames', 0) / (fps or 1) / 60:.1f} min  Codebase: {info.get('codebase_version')}")
    print("Features:")
    for name, feat in info.get("features", {}).items():
        print(f"  {name:<28} {feat.get('dtype'):<8} {feat.get('shape')}")

    lengths = None
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(args.repo_id or f"local/{root.name}", root=root)
        lengths = [int(n) for n in meta.episodes["length"]]
    except Exception as error:  # report still useful without the per-episode table
        print(f"(episode lengths unavailable: {error})")
    if lengths:
        secs = [n / fps for n in lengths]
        print(f"Episode length: mean {statistics.mean(secs):.1f} s, min {min(secs):.1f} s, max {max(secs):.1f} s")
        print("Per episode (s): " + ", ".join(f"{i}:{s:.0f}" for i, s in enumerate(secs)))

    stats_path = root / "meta" / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        names = info["features"].get("action", {}).get("names") or ["base", "shoulder", "elbow", "wrist", "gripper"]
        for key in ("observation.state", "action"):
            if key in stats:
                lo, hi = stats[key]["min"], stats[key]["max"]
                ranges = ", ".join(f"{n} {a:.0f}-{b:.0f}" for n, a, b in zip(names, lo, hi))
                print(f"{key} range (pulses): {ranges}")


if __name__ == "__main__":
    main()
