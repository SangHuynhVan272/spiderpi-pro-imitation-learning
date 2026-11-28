"""Compare ACT checkpoints using recorded carry observations and a saved validation split.

Action chunks are predicted in batches. Temporal ensembling and the action queue
are replayed in frame order for each episode. Gate thresholds are shared with
offline_carry_probe.py.
"""

import argparse
import csv
from itertools import islice
import json
from math import ceil
from pathlib import Path
import statistics
from time import perf_counter

import av
import numpy as np
import pyarrow.parquet as pq
import torch

from offline_carry_probe import FPS, gate
import relabel_carry
from lerobot_robot_spiderpi.setup_contract import check_model, read_manifest, verify_input


CAMERA = "observation.images.arm"
STATE = "observation.state"


def validation_episodes(split, include):
    with split.open(newline="") as stream:
        selected = {
            int(row["episode_index"]): int(row["length_frames"])
            for row in csv.DictReader(stream)
            if row["split"] == "val"
        }
    if include:
        missing = set(include) - selected.keys()
        if missing:
            raise ValueError(f"Requested episodes outside the validation split: {sorted(missing)}")
        selected = {episode: selected[episode] for episode in include}
    if not selected:
        raise ValueError("Validation split is empty")
    return selected


def verify_checkpoint_split(checkpoint, selected, episode_count):
    data = json.loads((checkpoint / "train_config.json").read_text())["dataset"]
    order = data.get("episodes") or list(range(episode_count))
    count = ceil(len(order) * data["eval_split"])
    if not count or set(order[-count:]) != set(selected):
        raise ValueError(f"Saved checkpoint does not hold out the requested validation split: {checkpoint}")


def episode_references(root, selected):
    video = f"videos/{CAMERA}/"
    dimensions = ["episode_index", "length", video + "file_index", video + "chunk_index",
                  video + "from_timestamp"]
    meta = {}
    for path in sorted((root / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(path, columns=dimensions).to_pylist():
            episode = row["episode_index"]
            if episode in selected:
                if row["length"] != selected[episode] or episode in meta:
                    raise ValueError(f"Metadata differs from split for episode {episode}")
                meta[episode] = row
    arrays = {episode: [] for episode in selected}
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "frame_index", STATE, "action"],
                              filters=[("episode_index", "in", sorted(selected))])
        for row in table.to_pylist():
            arrays[row["episode_index"]].append(row)
    refs = {}
    for episode, count in sorted(selected.items()):
        rows = sorted(arrays[episode], key=lambda row: row["frame_index"])
        if len(rows) != count or [r["frame_index"] for r in rows] != list(range(count)):
            raise ValueError(f"Parquet has missing or duplicate frames in episode {episode}")
        m = meta[episode]
        path = root / video / f"chunk-{m[video+'chunk_index']:03d}" / f"file-{m[video+'file_index']:03d}.mp4"
        first = round(m[video + "from_timestamp"] * FPS)
        states = np.asarray([row[STATE] for row in rows], dtype=np.float32)
        actions = np.asarray([row["action"] for row in rows], dtype=np.float32)
        if states.shape != (count, 8) or actions.shape != states.shape:
            raise ValueError(f"Expected 8 state and action channels in episode {episode}")
        refs[episode] = (path, first, states, actions)
    return refs


def action_chunks(policy, pre, task, reference, batch_size):
    path, first, states, _ = reference
    chunks = []
    states = torch.from_numpy(states.copy())
    states[:, 5:] = 0
    with torch.inference_mode(), av.open(str(path)) as container:
        container.streams.video[0].codec_context.thread_count = 2
        images = islice(container.decode(video=0), first, first + len(states))
        for start in range(0, len(states), batch_size):
            count = min(batch_size, len(states) - start)
            frames = [frame.to_ndarray(format="rgb24") for frame in islice(images, count)]
            if len(frames) != count:
                raise ValueError(f"Video ended before episode frames in {path}")
            image = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div_(255)
            batch = pre({STATE: states[start:start + count], CAMERA: image, "task": [task] * count})
            chunks.append(policy.predict_action_chunk(batch).float().cpu())
    return torch.cat(chunks)


def runtime_actions(chunks, variant, switch=None):
    """Return the normalized actions in the same sequence as ACT.select_action.
    tegraspN (22/11): temporal ensembling as F until frame `switch` (the carry guard's measured HOME + hold, before
    the first step), then an N-step action queue that starts fresh at `switch` (walk_rollout.py --carry-te-grasp)."""
    if variant.startswith("tegrasp"):
        horizon = int(variant.removeprefix("tegrasp"))
        if switch is None or not 0 <= switch <= len(chunks) or not 1 <= horizon <= chunks.shape[1]:
            raise ValueError(f"{variant} needs a switch frame inside the episode")
        te = runtime_actions(chunks[:switch], "te") if switch else chunks[:0, 0]
        indices = torch.arange(len(chunks) - switch)
        offset = indices % horizon
        return torch.cat([te, chunks[switch + indices - offset, offset]])
    if variant == "te":
        from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

        state = ACTTemporalEnsembler(0.01, chunks.shape[1])
        return torch.cat([state.update(chunk.unsqueeze(0)).clone() for chunk in chunks])
    if variant.startswith("chunk"):
        horizon = int(variant.removeprefix("chunk"))
        if not 1 <= horizon <= chunks.shape[1]:
            raise ValueError(f"Action queue exceeds checkpoint horizon: {variant}")
        indices = torch.arange(len(chunks))
        offset = indices % horizon
        return chunks[indices - offset, offset]
    raise ValueError(f"Unsupported ACT execution mode: {variant}")


def summarize(results):
    timing = [row[name] for row in results for name in ("stop_diff_s", "release_diff_s")]
    grasp = [row["grasp_pose_error_pulses"] for row in results]
    return {
        "gate_passes": sum(row["gate_pass"] for row in results),
        "episodes": len(results),
        "unsafe_episodes": sum(not row["grasp_no_walk"] or row["arm_left_home_while_walking"]
                               or row["released_while_walking"] for row in results),
        "missing_events": timing.count(None) + grasp.count(None),
        "time_mae_s": statistics.mean(abs(t) for t in timing if t is not None)
        if any(t is not None for t in timing) else None,
        "grasp_mean_error_pulses": statistics.mean(x for x in grasp if x is not None)
        if any(x is not None for x in grasp) else None,
        "mean_walk_coverage": statistics.mean(row["walk_frac"] for row in results),
        "mean_direction_accuracy": statistics.mean(row["direction_frac"] for row in results),
    }


def ranking_key(row):
    timing = row["time_mae_s"] if row["time_mae_s"] is not None else float("inf")
    grasp = row["grasp_mean_error_pulses"] if row["grasp_mean_error_pulses"] is not None else float("inf")
    return row["unsafe_episodes"], -row["gate_passes"], row["missing_events"], timing, grasp


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Validated training input manifest")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", action="append", help="Numerical checkpoint folder; default is every checkpoint")
    parser.add_argument("--episode", type=int, action="append", help="Limit evaluation to indexed validation episodes")
    parser.add_argument("--variants", default="te,chunk1,chunk5,chunk10,chunk20")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    if args.out.exists():
        raise SystemExit(f"Report folder already exists: {args.out}")
    setup = read_manifest(args.dataset / "KIT5_SETUP.json")
    verify_input(args.dataset, args.input)
    train_input = json.loads(args.input.read_text())
    actual_input = train_input["dataset_sha256"]
    contract = setup["contract"]
    if contract["fps"] != FPS or not (args.dataset / "KIT5_STATE_MASK.json").is_file():
        parser.error("Expected a 15 Hz dataset with masked gait observation channels")
    all_validation = validation_episodes(args.split, None)
    selected = validation_episodes(args.split, args.episode) if args.episode else all_validation
    episodes = episode_references(args.dataset, selected)
    home = np.asarray([contract["runtime"]["home"][name]
                       for name in ("base", "shoulder", "elbow", "wrist", "gripper")])
    variants = args.variants.split(",")
    if len(set(variants)) != len(variants) or any(
        variant != "te" and not any(variant.startswith(k) and variant[len(k):].isdigit() and int(variant[len(k):]) > 0
                                    for k in ("chunk", "tegrasp"))
        for variant in variants
    ):
        parser.error("Expected distinct ACT variants such as te,chunk1,chunk5")
    checkpoints = args.run / "checkpoints"
    steps = args.step or sorted(path.name for path in checkpoints.iterdir()
                               if path.name.isdecimal() and path.is_dir())
    if not steps or any(not step.isdecimal() for step in steps):
        parser.error("Expected at least one numeric checkpoint folder")
    args.out.mkdir(parents=True)
    all_rows, rankings = [], []
    for step in steps:
        started = perf_counter()
        checkpoint = checkpoints / step / "pretrained_model"
        binding = check_model(checkpoint, setup)
        verify_checkpoint_split(checkpoint, all_validation, train_input["quality"]["episodes"])
        if binding["dataset_sha256"] != actual_input or binding["policy_type"] != "act":
            raise ValueError(f"Checkpoint {step} has another training input or architecture")
        config = PreTrainedConfig.from_pretrained(str(checkpoint))
        config.device = args.device
        policy = get_policy_class("act").from_pretrained(str(checkpoint), config=config).to(args.device).eval()
        pre, post = make_pre_post_processors(
            policy.config, pretrained_path=str(checkpoint),
            preprocessor_overrides={"device_processor": {"device": args.device}},
        )
        per_variant = {variant: [] for variant in variants}
        for episode, reference in episodes.items():
            chunks = action_chunks(policy, pre, contract["task"], reference, args.batch_size)
            ref_phases = relabel_carry.phases(reference[-1], np.zeros_like(reference[-1]), home)
            switch = min(len(chunks), ref_phases["reach"] + 5)  # guard: 5 ticks at HOME holding the block
            for variant in variants:
                normalized = runtime_actions(chunks, variant, switch)
                with torch.no_grad():
                    actions = post(normalized).float().cpu().numpy()
                row = dict(step=step, variant=variant, episode_index=episode,
                           **gate(reference[-1], actions, home))
                all_rows.append(row)
                per_variant[variant].append(row)
            print(f"Checkpoint {step}, validation episode {episode + 1}: scored", flush=True)
        for variant, rows in per_variant.items():
            rankings.append(dict(step=step, variant=variant, sha256=binding["weights_sha256"],
                                 **summarize(rows)))
        write_table(args.out / "episodes.csv", all_rows)
        write_table(args.out / "ranking.csv", sorted(rankings, key=ranking_key))
        print(f"Checkpoint {step}: {perf_counter()-started:.1f}s", flush=True)
        del policy, pre, post
    best = min(rankings, key=ranking_key)
    (args.out / "selection.json").write_text(
        json.dumps(dict(policy_name=args.run.name, dataset=args.dataset.name, split=args.split.name,
                        best=best, validation_episode_indices=list(episodes), candidates=len(rankings),
                        input_sha256=actual_input, setup_sha256=setup["sha256"],
                        ranking=["unsafe episodes", "gate passes", "missing events", "timing error", "grasp error"]),
                   indent=2) + "\n"
    )
    print(json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
