#!/usr/bin/env python3
"""Fix and record the train/validation split before training (rubric step 4: "split manifest").

LeRobot 0.6.2 (`--dataset.eval_split`) holds out the LAST ceil(n * eval_split) episodes of each task, in the
order of `--dataset.episodes` (recording order by default), and does not save which ones. This tool:
  * computes that split and writes it to a CSV (episode, split, length);
  * with --hold-out, keeps a chosen validation set (e.g. an earlier run's) by putting those episodes last in
    `--dataset.episodes` and picking eval_split so LeRobot holds out exactly them. Needed when correction
    episodes are recorded last and would otherwise become validation instead of training data.

    split_report.py data/spiderpi_pick_place --eval-split 0.2 --csv evidence/04_dataset/split_act_spiderpi_run1.csv
    split_report.py data/spiderpi_pick_place --hold-out evidence/04_dataset/split_act_spiderpi_run1.csv \
        --csv evidence/04_dataset/split_act_spiderpi_run2.csv --bash

--exclude 2,7 leaves failed episodes out of training and validation (they stay in the dataset and are listed
as "excluded" in the CSV); the kept episodes go to LeRobot through `--dataset.episodes`.

--bash prints two shell lines (EVAL_SPLIT_USED=..., EPISODES_ARG=...) for scripts/08_train.sh.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path


def load_episodes(root, repo_id):
    """Return [(index, task, length_frames)] in index order."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(repo_id or f"local/{root.name}", root=root)
        eps = meta.episodes
        return [(int(i), (t[0] if len(t) else ""), int(n))
                for i, t, n in zip(eps["episode_index"], eps["tasks"], eps["length"])]
    except Exception as error:  # fall back to the parquet files, then to info.json
        try:
            import pyarrow.parquet as pq

            files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
            rows = []
            for f in files:
                t = pq.read_table(f, columns=["episode_index", "tasks", "length"]).to_pylist()
                rows += [(r["episode_index"], (r["tasks"] or [""])[0], r["length"]) for r in t]
            if rows:
                return sorted(rows)
        except Exception:
            pass
        info = json.loads((root / "meta" / "info.json").read_text())
        print(f"(episode metadata unavailable: {error}; assuming one task)", file=sys.stderr)
        return [(i, "", -1) for i in range(info["total_episodes"])]



def read_hold_out(value):
    """'40,41,45' or a split CSV from an earlier run -> ({index: length or None}, source)."""
    path = Path(value)
    if path.suffix == ".csv" and path.exists():
        with open(path) as f:
            return {int(r["episode_index"]): int(r["length_frames"])
                    for r in csv.DictReader(f) if r["split"] == "val"}, str(path)
    return {int(v): None for v in value.replace(" ", "").split(",") if v}, "list"


def lerobot_split(order, tasks, eval_split):
    """Same rule as lerobot.datasets.factory.make_train_eval_datasets."""
    by_task = {}
    for i in order:
        by_task.setdefault(tasks[i], []).append(i)
    val = set()
    for eps in by_task.values():
        n_eval = math.ceil(len(eps) * eval_split)
        val.update(eps[len(eps) - n_eval:])
    return val


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--repo-id", default=None)
    p.add_argument("--eval-split", type=float, default=0.2)
    p.add_argument("--hold-out", default=None, help="validation episodes to keep: '40,41' or an earlier split CSV")
    p.add_argument("--exclude", default="", help="episodes to leave out of training and validation: '2,7'")
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--csv", default=None)
    p.add_argument("--bash", action="store_true")
    args = p.parse_args()

    root = Path(args.root)
    fps = args.fps or json.loads((root / "meta" / "info.json").read_text()).get("fps") or 1
    episodes = load_episodes(root, args.repo_id)
    tasks = {i: t for i, t, _ in episodes}
    lengths = {i: n for i, _, n in episodes}
    all_indices = [i for i, _, _ in episodes]
    excluded = {int(v) for v in args.exclude.replace(" ", "").split(",") if v}
    if sorted(excluded - set(all_indices)):
        sys.exit(f"Excluded episodes not in the dataset: {sorted(excluded - set(all_indices))}")
    indices = [i for i in all_indices if i not in excluded]
    if not indices:
        sys.exit("--exclude leaves no episodes")

    episodes_arg, eval_split = None, args.eval_split
    if args.hold_out:
        hold, source = read_hold_out(args.hold_out)
        missing = sorted(set(hold) - set(indices))
        if missing:
            sys.exit(f"Hold-out episodes not in the dataset: {missing}")
        changed = [i for i, n in hold.items() if n is not None and lengths[i] not in (n, -1)]
        if changed:
            sys.exit(f"Episodes {changed} have a different length than in {source}: the dataset was renumbered "
                     "(episodes deleted before them). Pick the validation episodes again.")
        if set(hold) & excluded:
            sys.exit(f"Episodes {sorted(set(hold) & excluded)} are both held out and excluded")
        if len({tasks[i] for i in indices}) > 1:
            sys.exit("--hold-out supports one task only")
        if len(hold) >= len(indices):
            sys.exit("Hold-out set leaves no training episodes")
        order = [i for i in indices if i not in hold] + sorted(hold)
        # ceil(N * s) == k for s = (k - 0.5) / N, safe from float rounding
        eval_split = (len(hold) - 0.5) / len(order)
        episodes_arg = order
    else:
        order = indices
        if excluded:
            episodes_arg = order

    val = lerobot_split(order, tasks, eval_split)
    if args.hold_out:
        assert val == set(hold), "internal: hold-out split does not match LeRobot's rule"

    rows = [{"episode_index": i, "split": "excluded" if i in excluded else "val" if i in val else "train",
             "length_frames": lengths[i], "length_s": round(lengths[i] / fps, 1) if lengths[i] >= 0 else "",
             "task": tasks[i]}
            for i in all_indices]
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    n_val = len(val)
    summary = f"Split: {len(indices) - n_val} train / {n_val} val episodes; val = {sorted(val)}"
    if excluded:
        summary += f"; excluded = {sorted(excluded)}"
    print(summary, file=sys.stderr if args.bash else sys.stdout)
    if args.csv:
        print(f"Saved {args.csv}", file=sys.stderr if args.bash else sys.stdout)
    if args.bash:
        print(f"EVAL_SPLIT_USED={eval_split!r}")
        print("EPISODES_ARG=" + (f"'[{','.join(map(str, episodes_arg))}]'" if episodes_arg else "''"))


if __name__ == "__main__":
    main()
