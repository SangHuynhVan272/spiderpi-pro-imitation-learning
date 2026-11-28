#!/usr/bin/env python3
"""Run `lerobot-rollout` unchanged and write a timing/event JSON next to the trial (rubric step 6 evidence).

    rollout_trial.py --out logs/<trial>.json -- --strategy.type=base --policy.path=... --robot.type=... ...

Everything after `--` goes to lerobot-rollout as is. The wrapper only observes, it changes no action:
  * first_ack: the first policy action the host accepted (its acknowledgement carries the command id back in the
    observation header). The trial clock starts there; model loading and connecting are setup time.
  * ticks: interval between consecutive accepted actions (the real control period at the robot).
  * inference: time of every policy call, and which calls computed a new chunk (queue empty before the call).
    An "overrun" is an inference tick longer than the 1/fps budget.
  * host: COOLING/fault states seen in the observation header, hottest servo temperature.
The rollout's own exit status is returned (non-zero on a crash, a COOLING stop or a lost host).
With --stop-when-done (off by default) the run also ends after grasp -> cup -> release; see eval/task_done.py.
With --start-offset the policy starts from HOME + offset instead of HOME; see eval/start_pose.py.
"""
import argparse
import atexit
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

RECORD = {"argv": [], "setup_start": None, "first_ack": None, "first_ack_host_time": None, "last_ack": None,
          "acks": 0, "ack_intervals_ms": [], "chunk_ticks": [], "last_call_chunk": False, "obs_age_ms": [], "obs_host_age_ms": [], "tick_ms": [], "send_offset_ms": [], "tick_start": None, "inference_ms": [], "chunk_inference_ms": [], "host_states": [],
          "faults": [], "loop_end": None, "max_temp_c": None, "hottest": None, "error": None, "exit_code": None}


def percentiles(values):
    if not values:
        return None
    a = np.asarray(values, float)
    return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "max": round(float(a.max()), 2), "mean": round(float(a.mean()), 2)}


def summarize(record, fps):
    budget = 1000.0 / fps
    ticks, chunk = record["ack_intervals_ms"], record["chunk_inference_ms"]
    flags = record["chunk_ticks"]
    chunk_ticks = [t for t, f in zip(ticks, flags) if f]
    plain_ticks = [t for t, f in zip(ticks, flags) if not f]
    return {
        "fps": fps, "budget_ms": round(budget, 2),
        "setup_s": (round(record["first_ack"] - record["setup_start"], 2)
                    if record["first_ack"] and record["setup_start"] else None),
        "active_s": (round(record["last_ack"] - record["first_ack"], 2)
                     if record["first_ack"] and record["last_ack"] else None),
        "tick_ms": percentiles(record.get("tick_ms", [])),  # tick start to tick start (control cadence)
        "tick_over_budget": sum(t > budget * 1.1 for t in record.get("tick_ms", [])),
        "send_offset_ms": percentiles(record.get("send_offset_ms", [])),  # tick start -> command sent
        "send_offset_over_budget": sum(t > budget for t in record.get("send_offset_ms", [])),
        "loop_ms": percentiles(ticks),  # interval between accepted policy actions
        "loop_over_budget": sum(t > budget * 1.1 for t in ticks),  # ticks longer than 1.1 x 1/fps
        "loop_ms_inference_ticks": percentiles(chunk_ticks),  # ticks that computed a new chunk
        "loop_ms_queue_ticks": percentiles(plain_ticks),  # ticks that only popped a queued action
        "inference_tick_overruns": sum(t > budget * 1.1 for t in chunk_ticks),
        "inference_ms": percentiles(record["inference_ms"]),
        "chunk_inference_ms": percentiles(chunk),
        # the first chunk includes CUDA warm-up; it is reported but not counted below
        "first_chunk_ms": round(chunk[0], 1) if chunk else None,
        "chunk_overruns": sum(t > budget for t in chunk[1:]),  # model call alone longer than 1/fps
        "obs_age_ms": percentiles(record.get("obs_age_ms", [])),  # since received by the PC, at get_observation
        "obs_host_age_ms": percentiles(record.get("obs_host_age_ms", [])),  # since the host stamped it
        "achieved_hz": round(1000.0 / float(np.mean(ticks)), 2) if ticks else None,
    }


TEMP = re.compile(r"=(\d+(?:\.\d+)?)C")


def note_header(header):
    """COOLING/fault states and temperature from one observation header."""
    state = header.get("_state", "ok")
    if state != "ok" and (not RECORD["host_states"] or RECORD["host_states"][-1]["state"] != state):
        RECORD["host_states"].append({"t": time.time(), "state": state, "hottest": header.get("_hottest")})
    fault = header.get("_fault")
    if fault and fault not in RECORD["faults"]:
        RECORD["faults"].append(fault)
    hottest = header.get("_hottest")
    match = TEMP.search(hottest or "")
    if match and (RECORD["max_temp_c"] is None or float(match.group(1)) > RECORD["max_temp_c"]):
        RECORD["max_temp_c"], RECORD["hottest"] = float(match.group(1)), hottest


def queued_actions(policy):
    """Actions left in a chunking policy's queue (ACT: _action_queue, Diffusion: _queues['action']); None if unknown."""
    queue = getattr(policy, "_action_queue", None)
    if queue is None:
        queue = (getattr(policy, "_queues", None) or {}).get("action")
    return None if queue is None else len(queue)


def instrument():
    from lerobot.rollout.inference.sync import SyncInferenceEngine
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient

    receive, send = SpiderPiArmClient._receive, SpiderPiArmClient.send_action

    def _receive(self, *args, **kwargs):
        got = receive(self, *args, **kwargs)
        if getattr(self, "last_header", None):
            note_header(self.last_header)
        return got

    def send_action(self, action, **extra):
        sent = send(self, action, **extra)
        if not extra and RECORD["loop_end"] is None:  # policy actions only, not HOME moves or the teardown return
            now = time.time()
            if RECORD["first_ack"] is None:
                RECORD["first_ack"], RECORD["first_ack_host_time"] = now, self.last_header.get("_host_time")
            elif RECORD["last_ack"] is not None:
                RECORD["ack_intervals_ms"].append((now - RECORD["last_ack"]) * 1000)
                RECORD["chunk_ticks"].append(RECORD["last_call_chunk"])
            RECORD["last_ack"] = now
            RECORD["acks"] += 1
            if RECORD["tick_start"] is not None:  # command latency inside the tick: observe + inference + send
                RECORD["send_offset_ms"].append((now - RECORD["tick_start"]) * 1000)
            # age of the observation this action was computed from: since the PC received it, and since the host
            # stamped it (host clock; only meaningful when PC and Pi clocks agree, e.g. the mock host on the PC)
            if getattr(self, "last_observation_age", None) is not None:
                RECORD["obs_age_ms"].append(self.last_observation_age * 1000)
            host_time = (getattr(self, "_obs_header", None) or {}).get("_host_time")
            if host_time:
                RECORD["obs_host_age_ms"].append((self._obs_returned_at - host_time) * 1000)
        return sent

    get_observation = SpiderPiArmClient.get_observation

    def timed_get_observation(self):
        start = time.time()
        if RECORD["first_ack"] is not None and RECORD["loop_end"] is None and RECORD["tick_start"] is not None:
            RECORD["tick_ms"].append((start - RECORD["tick_start"]) * 1000)
        RECORD["tick_start"] = start
        obs = get_observation(self)
        self._obs_header, self._obs_returned_at = dict(self.last_header), time.time()
        return obs

    SpiderPiArmClient.get_observation = timed_get_observation
    get_action = SyncInferenceEngine.get_action

    def timed_get_action(self, obs_frame):
        before = queued_actions(self._policy)
        start = time.perf_counter()
        action = get_action(self, obs_frame)
        if action is not None:
            elapsed = (time.perf_counter() - start) * 1000
            RECORD["inference_ms"].append(elapsed)
            RECORD["last_call_chunk"] = before == 0
            if before == 0:
                RECORD["chunk_inference_ms"].append(elapsed)
        return action

    SpiderPiArmClient._receive, SpiderPiArmClient.send_action = _receive, send_action

    from lerobot.rollout.strategies.core import RolloutStrategy

    teardown_hardware = RolloutStrategy._teardown_hardware

    def _teardown_hardware(self, *args, **kwargs):
        RECORD["loop_end"] = RECORD["loop_end"] or time.time()
        return teardown_hardware(self, *args, **kwargs)

    RolloutStrategy._teardown_hardware = _teardown_hardware
    SyncInferenceEngine.get_action = timed_get_action


def arg_value(argv, name, default):
    for arg in argv:
        if arg.startswith(f"--{name}="):
            return float(arg.split("=", 1)[1])
    return default


def fps_from(argv):
    return arg_value(argv, "fps", 30.0)  # lerobot-rollout default


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="JSON written at exit, also after a crash")
    p.add_argument("--trace-dir", default=None, help="numeric per-tick trace, RGB images and model tensors")
    p.add_argument("--stop-when-done", action="store_true",
                   help="end the run once the block was grasped, carried to the cup and released (eval/task_done.py)")
    p.add_argument("--start-offset", default="",
                   help='start the policy from HOME + offset, servo pulses, e.g. "base=+50,wrist=-30" (eval/start_pose.py)')
    p.add_argument("--start-move-s", type=float, default=2.0, help="duration of the timed move to the offset pose")
    p.add_argument("rollout_args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    rollout_args = args.rollout_args[1:] if args.rollout_args[:1] == ["--"] else args.rollout_args
    if args.start_offset:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from start_pose import parse_offset
        parse_offset(args.start_offset)  # a typo fails here, before the robot moves
    RECORD["argv"], RECORD["setup_start"] = rollout_args, time.time()
    out, fps = Path(args.out), fps_from(rollout_args)

    def write():
        out.parent.mkdir(parents=True, exist_ok=True)
        data = {**RECORD, "timeout_s": arg_value(rollout_args, "duration", None), "summary": summarize(RECORD, fps)}
        out.write_text(json.dumps(data, indent=1))
        s = data["summary"]
        print(f"[trial] exit {RECORD['exit_code']} | setup {s['setup_s']} s | active {s['active_s']} s | "
              f"loop {s['loop_ms']} | inference ticks {s['loop_ms_inference_ticks']} | "
              f"inference-tick overruns {s['inference_tick_overruns']} | obs age {s['obs_host_age_ms']} | "
              f"chunk inference {s['chunk_inference_ms']} | "
              f"host states {[h['state'] for h in RECORD['host_states']]} | max temp {RECORD['max_temp_c']} -> {out}",
              file=sys.stderr)

    atexit.register(write)
    from lerobot.scripts import lerobot_rollout
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    instrument()
    from trial_trace import TrialTrace, instrument_trace
    trace_dir = Path(args.trace_dir) if args.trace_dir else (
        Path(__file__).resolve().parents[1] / 'evidence/06_evaluation' / out.stem)
    trace = TrialTrace(trace_dir)
    RECORD['trace_directory'] = str(trace_dir)
    instrument_trace(trace)
    if args.stop_when_done:
        from task_done import TaskDone, instrument_task_done
        instrument_task_done(TaskDone(), RECORD)
    else:
        RECORD["task_done"] = {"enabled": False}
    if args.start_offset:
        from start_pose import instrument_start_offset, parse_offset
        instrument_start_offset(parse_offset(args.start_offset), args.start_move_s, RECORD)
    sys.argv = ["lerobot-rollout", *rollout_args]
    try:
        lerobot_rollout.rollout()
        RECORD["exit_code"] = 0
    except SystemExit as stop:
        RECORD["exit_code"] = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
        raise
    except BaseException as error:  # crash, COOLING stop, lost host
        RECORD["exit_code"], RECORD["error"] = 1, f"{type(error).__name__}: {error}"
        raise
    finally:
        RECORD['trace_summary'] = trace.close()


if __name__ == "__main__":
    main()
