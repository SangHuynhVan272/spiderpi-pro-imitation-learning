"""Optional end-of-task stop for a trial: ends the rollout once the block was grasped, carried to the cup and released.

Without it the policy keeps running after a successful release and reaches for the floor again until the timeout
(v4eval, 18/11: every model did this). The stop is off by default (09_eval_trial.sh: KIT5_STOP_WHEN_DONE=1) so a
trial without it keeps the protocol B was measured with.

The sequence, from gripper feedback, gripper command and arm joints (all already in the observation):
  1. holding:  gripper commanded closed and its feedback stays in the "block between the fingers" band for >= 1 s.
               Closing on nothing ends near 647, holding the 3 cm block near 411-425 (36 v4eval trials).
  2. at_cup:   still holding, the arm is lifted to the cup pose (shoulder high, elbow folded).
  3. released: the gripper opens while the arm is at the cup; the run stops `settle_s` later so the block lands.
A drop (closed feedback leaves the band towards "empty") or an opening away from the cup resets to the start; the
block leaving the closed fingers while the arm is at the cup counts as the release.
It is not a success label: the operator still labels the trial (block in the cup, still 2 s).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DoneConfig:
    closed_cmd: float = 550.0  # gripper command at or above this = commanded closed (open ~110, closed ~660)
    held_min: float = 340.0  # feedback band with the block between the fingers (seen 399-429; corner holds of a 45° block 366-369)
    held_max: float = 475.0  # empty closed gripper settles near 647; a squared-up 45° block settles at 430-463
    hold_s: float = 1.0  # band held continuously this long before it counts as a grasp
    drop_s: float = 0.3  # feedback above the band this long while closed = block lost
    cup_shoulder_min: float = 440.0  # release poses 467-556; floor grasps 145-212
    cup_elbow_max: float = 55.0  # policy releases -3..45; must stay below HOME (elbow 60). A higher release only skips the stop
    open_cmd: float = 300.0  # command below this = commanded open
    open_fb: float = 300.0  # feedback below this = fingers actually opened (open ~135)
    settle_s: float = 1.0  # wait after the opening before ending the run


@dataclass
class TaskDone:
    config: DoneConfig = field(default_factory=DoneConfig)
    phase: str = "search"
    done_at: float | None = None
    events: list = field(default_factory=list)
    _band_since: float | None = None
    _above_since: float | None = None
    _opened_at: float | None = None

    def _go(self, t, phase, why):
        self.phase = phase
        self.events.append({"t": round(t, 3), "phase": phase, "why": why})

    def at_cup(self, state):
        c = self.config
        return state["shoulder.pos"] >= c.cup_shoulder_min and state["elbow.pos"] <= c.cup_elbow_max

    def update(self, t, state, gripper_cmd):
        """Feed one observation (time in s, joint feedback) with the gripper command in force; True once done."""
        if self.done_at is not None:
            return True
        if gripper_cmd is None:
            return False
        c, fb = self.config, state["gripper.pos"]
        closed = gripper_cmd >= c.closed_cmd
        in_band = closed and c.held_min <= fb <= c.held_max

        if self.phase == "search":
            self._band_since = (self._band_since if self._band_since is not None else t) if in_band else None
            if in_band and t - self._band_since >= c.hold_s:
                self._go(t, "holding", f"gripper {fb:.0f} held {c.hold_s:.1f} s")
            return False

        if self.phase in ("holding", "at_cup"):
            above = closed and fb > c.held_max
            self._above_since = (self._above_since if self._above_since is not None else t) if above else None
            if above and t - self._above_since >= c.drop_s:
                if self.phase == "at_cup" and self.at_cup(state):  # fingers lost the block over the cup
                    self._opened_at = t
                    self._go(t, "released", f"block left the fingers at the cup (gripper {fb:.0f})")
                else:
                    self._reset(t, f"dropped: gripper {fb:.0f}")
                return False
            if gripper_cmd < c.open_cmd:  # commanded open
                # The arm policy starts opening while still lowering into the cup, so the release can come straight from
                # "holding": what counts is the arm pose when the command reaches open.
                if self.at_cup(state):
                    if fb <= c.open_fb:
                        self._opened_at = t
                        self._go(t, "released", f"opened at cup (gripper {fb:.0f})")
                    return False
                self._reset(t, "opened away from the cup")
                return False
            if self.phase == "holding" and c.held_min <= fb <= c.held_max and self.at_cup(state):
                self._go(t, "at_cup", f"shoulder {state['shoulder.pos']:.0f}, elbow {state['elbow.pos']:.0f}")
            return False

        if self.phase == "released" and t - self._opened_at >= c.settle_s:
            self.done_at = t
            self._go(t, "done", f"{c.settle_s:.1f} s after the release")
            return True
        return False

    def _reset(self, t, why):
        self._band_since = self._above_since = self._opened_at = None
        self._go(t, "search", why)

    def report(self, t0=None):
        shift = (lambda t: round(t - t0, 3)) if t0 else (lambda t: t)
        return {"enabled": True, "config": self.config.__dict__, "phase": self.phase,
                "done_at": shift(self.done_at) if self.done_at is not None else None,
                "events": [dict(e, t=shift(e["t"])) for e in self.events]}


def instrument_task_done(detector, record):
    """Feed every policy-phase observation to `detector`; set the rollout's shutdown event once it reports done.

    Actions are unchanged: the wrapper only reads the gripper command sent and the observation returned.
    """
    import time
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    from lerobot.rollout.strategies.base import BaseStrategy

    live = {"ctx": None, "cmd": None, "t0": None}
    record["task_done"] = detector.report()

    send = SpiderPiArmClient.send_action

    def send_action(self, action, **extra):
        result = send(self, action, **extra)
        if not extra and live["ctx"] is not None:  # policy actions only, not HOME moves or the teardown return
            live["cmd"] = float(action["gripper.pos"])
        return result

    observe = SpiderPiArmClient.get_observation

    def get_observation(self):
        observation = observe(self)
        ctx = live["ctx"]
        if ctx is not None:
            now = time.time()
            live["t0"] = live["t0"] or now
            state = {k: float(v) for k, v in observation.items() if k.endswith(".pos")}
            before = len(detector.events)
            if detector.update(now, state, live["cmd"]) and not ctx.runtime.shutdown_event.is_set():
                ctx.runtime.shutdown_event.set()  # the base loop ends; teardown returns the arm as usual
            if len(detector.events) != before:
                record["task_done"] = detector.report(live["t0"])
                event = record["task_done"]["events"][-1]
                print(f"[task-done] {event['t']:.1f} s {event['phase']}: {event['why']}", flush=True)
        return observation

    run = BaseStrategy.run

    def traced_run(self, ctx):
        live["ctx"] = ctx
        try:
            return run(self, ctx)
        finally:
            live["ctx"] = None
            record["task_done"] = detector.report(live["t0"])

    SpiderPiArmClient.send_action, SpiderPiArmClient.get_observation = send_action, get_observation
    BaseStrategy.run = traced_run
