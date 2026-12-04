#!/usr/bin/env python3
"""Replay the end-of-task stop (eval/task_done.py) offline on recorded trial traces and compare with the labels.

    replay_task_done.py evidence/06_evaluation/trials_stand_v4eval.csv [more.csv ...] [--json out.json]

For every labelled trial with a trace (evidence/06_evaluation/<trial>/ticks.jsonl) it feeds the policy-phase
observations, with the gripper command in force at each one, to the detector and reports when the run would have
stopped. A labelled success should stop shortly after the release; a failure should never stop.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT / "eval"))
from task_done import TaskDone  # noqa: E402


def trace_of(row, evidence):
    return evidence / Path(row["timing_json"]).stem / "ticks.jsonl"


def replay(ticks):
    detector, command, t0 = TaskDone(), None, None
    for line in ticks.open():
        event = json.loads(line)
        if event["phase"] != "policy":
            continue
        if event["kind"] == "command":
            command = event["requested"]["gripper.pos"]
        elif event["kind"] == "observation":
            t0 = t0 or event["unix_s"]
            if detector.update(event["unix_s"], event["state"], command):
                break
    return detector.report(t0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trials", nargs="+", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    results, mismatches = [], 0
    for sheet in args.trials:
        for row in csv.DictReader(sheet.open(newline="")):
            ticks = trace_of(row, sheet.parent)
            if row.get("success") not in ("0", "1") or not ticks.exists():
                continue
            report = replay(ticks)
            success, stopped = row["success"] == "1", report["done_at"] is not None
            mismatches += success != stopped
            results.append({"sheet": sheet.name, "trial_id": row["trial_id"], "candidate": row["candidate"],
                            "layout": row["layout"], "success": success, "agrees": success == stopped, **report})
            path = " > ".join(f"{e['t']:.1f} {e['phase']}" for e in report["events"]) or "-"
            print(f"{sheet.stem} #{row['trial_id']} {row['candidate']} {row['layout']} success={int(success)} "
                  f"stop={report['done_at']} | {path}{'' if success == stopped else '  <-- differs'}")
    print(f"{len(results)} trials, {mismatches} differ from the label")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
