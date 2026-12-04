#!/usr/bin/env python3
"""Evaluation trial sheet for the robot trials (rubric step 6 and the final demo).

One row per STARTED trial: successes, failures, timeouts, interventions, crashes and COOLING aborts all get a row.
Labelling never interrupts a run: 09_eval_trial.sh writes the automatic fields (`add`), the operator fills the
phase fields afterwards (`label`), from memory, the phone video and the rollout log.

    trial_log.py add trials_v1.csv --candidate A --checkpoint <path> --sha <sha256> --overrides="--policy.n_action_steps=5" \
        --layout L03 --n-objects 1 --set main --exit-code 0 --timing logs/<trial>.json --rollout-log logs/<trial>.log
    trial_log.py label trials_v1.csv 7 [--video phone/IMG_0042.mp4]      asks every field, current value = Enter
    trial_log.py pending trials_v1.csv                                    trials still to label
    trial_log.py summary trials_v1.csv

Phases, in order: select_object, approach_align, close_gripper, lift, transfer, release, stable2s (still 2 s in the
cup). success = 1 when every phase was reached, no person helped, no timeout before completion and no COOLING
abort. An operator stop after completion may have a nonzero exit code, which remains recorded. The object chosen
and whether the near/straight-first priority of the box50
operator was followed are recorded separately and are NOT part of success.
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

PHASES = ["select_object", "approach_align", "close_gripper", "lift", "transfer", "release", "stable2s"]
SYMPTOMS = ["none", "object_lost_from_image", "misaligned", "missed_grasp", "slipped_dropped", "did_not_release",
            "waiting_stalled", "timeout", "other"]
PRIORITY = ["yes", "no", "unclear", "n/a"]
AUTO = ["host_events", "max_temp_c", "setup_s", "active_s", "first_action_time", "loop_p50_ms", "loop_p95_ms",
        "chunk_p95_ms", "inference_tick_overruns"]
FIELDS = (["trial_id", "time", "set", "candidate", "checkpoint", "sha256", "overrides", "layout", "repetition", "n_objects",
           "labelled"] + PHASES
          + ["failed_phase", "failed_at_s", "symptom", "object_chosen", "priority_object", "priority_followed",
             "success", "intervention", "timeout", "aborted_cooling", "exit_code"] + AUTO
          + ["timing_json", "rollout_log", "video", "notes"])


def ask(prompt, choices=None, default=""):
    while True:
        hint = f" [{'/'.join(choices)}]" if choices else ""
        hint += f" (Enter = {default})" if default != "" else ""
        answer = input(f"{prompt}{hint}: ").strip() or default
        if not choices or answer in choices:
            return answer


def clock(seconds):
    return time.strftime("%H:%M:%S", time.localtime(seconds)) + f"{seconds % 1:.1f}"[1:]


def read_timing(path):
    if not path or not Path(path).exists():
        return {}, {}
    data = json.loads(Path(path).read_text())
    s = data.get("summary", {})
    loop, chunk = s.get("loop_ms") or {}, s.get("chunk_inference_ms") or {}
    events = [h["state"] for h in data.get("host_states", [])] + data.get("faults", [])
    if data.get("error"):
        events.append(data["error"][:120])
    first = data.get("first_ack")
    auto = {"host_events": " | ".join(events), "max_temp_c": data.get("max_temp_c") or "",
            "setup_s": s.get("setup_s") or "", "active_s": s.get("active_s") or "",
            "first_action_time": clock(first) if first else "",
            "loop_p50_ms": loop.get("p50", ""), "loop_p95_ms": loop.get("p95", ""), "chunk_p95_ms": chunk.get("p95", ""),
            "inference_tick_overruns": s.get("inference_tick_overruns", "")}
    flags = {"cooling": any(h["state"] != "ok" for h in data.get("host_states", [])),
             "full_duration": bool(s.get("active_s") and data.get("timeout_s")
                                   and s["active_s"] >= data["timeout_s"] - 2)}
    return auto, flags


def load(path):
    path = Path(path)
    if not path.exists():
        sys.exit(f"No trials yet ({path})")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:row.setdefault('repetition','1')  # historical sheets keep their original meaning
    if rows and set(FIELDS) - set(rows[0]):
        sys.exit(f"{path} has another column layout; start a new file for this protocol")
    return rows


def save(path, rows):
    tmp = Path(path).with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def judge(row):
    """success from the labelled fields; empty while not labelled.

    The rollout runs until the timeout, so the operator may stop the robot (B, Ctrl-C) once the block has been
    still in the cup for 2 s. That stop ends the trial: it is not an intervention, and the non-zero exit code it
    causes is kept in the row but does not undo a success reached before it."""
    if row["labelled"] != "1":
        return ""
    ok = (all(row[p] == "1" for p in PHASES) and row["intervention"] == "0" and row["timeout"] == "0"
          and row["aborted_cooling"] == "0")
    return "1" if ok else "0"


def add(args):
    if args.repetition<1:sys.exit('Trial repetition must be positive')
    path = Path(args.csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = load(path) if path.exists() else []
    auto, flags = read_timing(args.timing)
    cooling = int(args.cooling if args.cooling is not None else flags.get("cooling", False))
    row = {k: "" for k in FIELDS}
    row.update({"trial_id": str(len(rows) + 1), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "set": args.set,
                "candidate": args.candidate, "checkpoint": args.checkpoint, "sha256": args.sha,
                "overrides": args.overrides, "layout": args.layout, "repetition":str(args.repetition), "n_objects": str(args.n_objects),
                "priority_object": args.priority_object, "aborted_cooling": str(cooling),
                "exit_code": str(args.exit_code), "timing_json": args.timing or "",
                "rollout_log": args.rollout_log or "", "notes": args.notes, "labelled": "0", **auto})
    if flags.get("full_duration"):
        row["timeout"] = "1"  # proposal from the run length; the operator confirms it in `label`
    if cooling:  # not a policy result: nothing to label
        row.update({"labelled": "1", "intervention": "0", "timeout": "0", "symptom": "other",
                    "priority_followed": "n/a", **{p: "0" for p in PHASES}})
    row["success"] = judge(row)
    rows.append(row)
    save(path, rows)
    verdict = "COOLING abort (not a policy result)" if cooling else "to label"
    print(f"Logged trial {row['trial_id']}: {args.candidate} on {args.layout}, exit {args.exit_code} -> {verdict}")
    if not cooling:
        print(f"Label it when convenient: bash scripts/09_eval_trial.sh label {row['trial_id']}")


def show_context(row):
    print(f"\nTrial {row['trial_id']}: candidate {row['candidate']} ({row['overrides']}) on layout {row['layout']}, "
          f"{row['n_objects']} object(s), exit code {row['exit_code']}")
    print(f"  first accepted action at {row['first_action_time'] or '?'} (align the phone video to this clock); "
          f"active {row['active_s'] or '?'} s; host events: {row['host_events'] or 'none'}")
    if row["priority_object"] not in ("", "n/a"):
        print(f"  near/straight-first priority object for this layout: {row['priority_object']}")
    log = Path(row["rollout_log"]) if row["rollout_log"] else None
    if log and log.exists():
        keys = ("Error", "COOLING", "Duration limit", "Interrupted", "effective cadence")
        lines = [line.rstrip() for line in log.open(errors="ignore") if any(k in line for k in keys)]
        for line in lines[-6:]:
            print("  log:", line[:160])
    if row["video"]:
        print(f"  video: {row['video']}")


def label(args):
    rows = load(args.csv)
    match = [r for r in rows if r["trial_id"] == str(args.trial_id)]
    if not match:
        sys.exit(f"No trial {args.trial_id} in {args.csv}")
    row = match[0]
    if row["aborted_cooling"] == "1":
        sys.exit(f"Trial {row['trial_id']} is a COOLING abort: not a policy result, nothing to label")
    if args.video is not None:
        row["video"] = args.video
    show_context(row)
    scripted = args.phases is not None
    if scripted:
        reached = [p for p in args.phases.split(",") if p]
        unknown = set(reached) - set(PHASES)
        if unknown:
            sys.exit(f"Unknown phases {sorted(unknown)}; use {','.join(PHASES)}")
        if reached != PHASES[:len(reached)]:
            sys.exit(f"Phases are ordered: give a prefix of {','.join(PHASES)}")
    else:
        reached = []
        print("Phases, in order (stop at the first one not reached):")
        for p in PHASES:
            default = "y" if row[p] == "1" else ("n" if row["labelled"] == "1" else "")
            if ask(f"  {p} reached?", ["y", "n"], default) == "y":
                reached.append(p)
            else:
                break
    for p in PHASES:
        row[p] = "1" if p in reached else "0"
    first_missing = next((p for p in PHASES if p not in reached), "")

    def field(name, value, prompt, choices=None):
        if value is not None:
            row[name] = value
        elif not scripted:
            row[name] = ask(prompt, choices, row[name] or "")
        if choices and row[name] not in choices:
            sys.exit(f"{name} must be one of {', '.join(choices)} (got {row[name]!r})")

    row["intervention"] = row["intervention"] or "0"
    row["timeout"] = row["timeout"] or "0"
    field("intervention", args.intervention, "Before the block was still 2 s in the cup, did a person help, move a "
          "block or stop the robot? (a stop after that is the normal end, answer 0) 1/0", ["0", "1"])
    field("timeout", args.timeout, "Did the timeout run out before success? 1/0", ["0", "1"])
    if first_missing:
        row["failed_phase"] = first_missing
        field("failed_at_s", args.failed_at, f"Seconds after the first action when {first_missing} failed")
        field("symptom", args.symptom, "Symptom", SYMPTOMS[1:])
    else:
        row["failed_phase"], row["failed_at_s"] = "", ""
        field("symptom", args.symptom or ("none" if scripted else None), "Symptom", SYMPTOMS)
    field("object_chosen", args.object, "Object the policy went for (colour/cell, '-' if none)")
    default_priority = "n/a" if row["n_objects"] == "1" else None
    if not row["priority_followed"] and default_priority:
        row["priority_followed"] = default_priority
    field("priority_followed", args.priority or (default_priority if scripted else None),
          "Near/straight-first priority followed?", PRIORITY)
    field("notes", args.notes, "Notes")
    row["labelled"] = "1"
    row["success"] = judge(row)
    save(args.csv, rows)
    print(f"Trial {row['trial_id']} labelled: success {row['success']}"
          + (f", failed at {row['failed_phase']} ({row['symptom']})" if row["failed_phase"] else ""))


def pending(args):
    rows = [r for r in load(args.csv) if r["labelled"] != "1"]
    for r in rows:
        print(f"trial {r['trial_id']}: {r['candidate']} on {r['layout']} at {r['time']}")
    print(f"{len(rows)} trial(s) to label")


def variant(row):
    return f"{row['candidate']} [{row['sha256'][:8]} {row['overrides']}]"


def summary(args):
    rows = load(args.csv)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["set"], variant(r))].append(r)
    ids = defaultdict(set)
    for r in rows:
        ids[r["candidate"]].add(variant(r))
    for cid, variants in ids.items():
        if len(variants) > 1:
            print(f"WARNING: candidate {cid} was run as {len(variants)} variants; they are reported separately.")
    todo = [r["trial_id"] for r in rows if r["labelled"] != "1"]
    if todo:
        print(f"WARNING: {len(todo)} trial(s) not labelled yet ({', '.join(todo)}); they count as started, "
              "not as success.")
    print(f"{'set':<6} {'variant':<64} {'scene':<9} {'S/N':>7} {'S/N no COOLING':>15} timeout interv. cooling "
          "crash unlabelled")
    for (set_, var), rs in sorted(groups.items()):
        by_n = defaultdict(list)
        for r in rs:
            by_n[r["n_objects"]].append(r)
        for scene, sub in [("all", rs)] + [(f"{n} obj", by_n[n]) for n in sorted(by_n)]:
            s = sum(r["success"] == "1" for r in sub)
            n = len(sub)
            cool = sum(r["aborted_cooling"] == "1" for r in sub)
            print(f"{set_:<6} {var:<64} {scene:<9} {f'{s}/{n}':>7} {f'{s}/{n - cool}':>15} "
                  f"{sum(r['timeout'] == '1' for r in sub):>7} {sum(r['intervention'] == '1' for r in sub):>7} "
                  f"{cool:>7} {sum(r['exit_code'] not in ('0', '') for r in sub):>5} "
                  f"{sum(r['labelled'] != '1' for r in sub):>10}")
    print("\nS/N counts every started trial (failures, timeouts, interventions, crashes, COOLING aborts).")
    print("\nNear/straight-first priority, separate from success (multi-object scenes, labelled trials):")
    for (set_, var), rs in sorted(groups.items()):
        multi = [r for r in rs if r["n_objects"] != "1" and r["labelled"] == "1" and r["aborted_cooling"] != "1"]
        counts = {k: sum(r["priority_followed"] == k for r in multi) for k in ("yes", "no", "unclear")}
        print(f"  {set_:<6} {var:<64} followed {counts['yes']}/{counts['yes'] + counts['no']}"
              f" (unclear {counts['unclear']})")
    print("\nPhases reached, failed phase and symptom (labelled trials):")
    for (set_, var), rs in sorted(groups.items()):
        done = [r for r in rs if r["labelled"] == "1" and r["aborted_cooling"] != "1"]
        phases = " ".join(f"{p}={sum(r[p] == '1' for r in done)}" for p in PHASES)
        fails = defaultdict(int)
        for r in done:
            if r["failed_phase"]:
                fails[f"{r['failed_phase']}:{r['symptom']}"] += 1
        print(f"  {set_:<6} {var:<64} {phases} | {dict(fails) or '-'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("csv")
    a.add_argument("--candidate", required=True)
    a.add_argument("--checkpoint", required=True)
    a.add_argument("--sha", required=True)
    a.add_argument("--overrides", default="")
    a.add_argument("--layout", required=True)
    a.add_argument('--repetition',type=int,default=1)
    a.add_argument("--n-objects", required=True, type=int)
    a.add_argument("--priority-object", default="")
    a.add_argument("--set", default="main", choices=("pilot", "main", "diagnostic"))
    a.add_argument("--exit-code", type=int, required=True)
    a.add_argument("--timing", default=None, help="JSON from eval/rollout_trial.py")
    a.add_argument("--rollout-log", default=None)
    a.add_argument("--cooling", type=lambda v: v in ("1", "true", "y"), default=None)
    a.add_argument("--notes", default="")
    lb = sub.add_parser("label")
    lb.add_argument("csv")
    lb.add_argument("trial_id")
    lb.add_argument("--video", default=None, help="path of the phone/scene video for this trial")
    lb.add_argument("--phases", default=None, help="scripted: comma list of phases reached, in order")
    lb.add_argument("--intervention", choices=("0", "1"), default=None)
    lb.add_argument("--timeout", choices=("0", "1"), default=None)
    lb.add_argument("--failed-at", default=None, help="seconds after the first accepted action")
    lb.add_argument("--symptom", default=None, choices=SYMPTOMS)
    lb.add_argument("--object", default=None, help="object the policy went for")
    lb.add_argument("--priority", default=None, choices=PRIORITY)
    lb.add_argument("--notes", default=None)
    for name in ("pending", "summary"):
        sub.add_parser(name).add_argument("csv")
    args = p.parse_args()
    {"add": add, "label": label, "pending": pending, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
