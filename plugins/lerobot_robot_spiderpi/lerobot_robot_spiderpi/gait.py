"""Opt-in leg gait channel for the KIT5 walk task (host --gait, client/teleop gait=True). Pure Python, no LeRobot.

Three action channels, each in [-1, 1]:
  gait.vx  forward (+) / back (-)
  gait.vy  side step left (+) / right (-)
  gait.wz  turn left (+) / right (-)
|value| < 0.25 means stop on that axis, 0.25..0.75 a fine step (L1 held on the pad: the normal step times
fine_fraction, default 1/4), >= 0.75 a normal step.
Only one axis moves at a time, priority turn > forward/back > side: Hiwonder's IK gait runs one motion per call.
A worker thread runs the (blocking) vendor gait calls so the host's 30 Hz loop never waits for a step. When every
channel is back to 0 the legs return to `ik.stand(ik.initial_pos)`, the posture the arm task was recorded in.
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass

GAIT_KEYS = ("gait.vx", "gait.vy", "gait.wz")
ZERO = {k: 0.0 for k in GAIT_KEYS}
STOP_BELOW, NORMAL_FROM = 0.25, 0.75


@dataclass(frozen=True)
class GaitSteps:
    """One gait call per step. Normal = the boot pad's legs mode (vendor joystick.py); fine = L1 held, the normal
    step times fine_fraction (1/4: 12.5 mm, 2.5 deg). Turn 10 deg: the vendor's 20 deg was too coarse (19/11)."""
    stride_mm: float = 50.0
    side_mm: float = 50.0
    turn_deg: float = 10.0
    fine_fraction: float = 0.25
    speed_mm_s: float = 80.0
    turn_speed: float = 100.0
    # 24/11 drift trim: the legs yaw ~1.1 deg left per normal forward step (operator: 8 steps then 3-4 fine right
    # turns). After every `forward_trim_every` normal forward steps the worker turns forward_trim_deg in place
    # (sign as gait.wz: + left, - right). 0 = off; off keeps describe() and so the setup contract unchanged.
    forward_trim_deg: float = 0.0
    forward_trim_every: int = 2
    # First trim after this many forward steps of a walk (0 = after forward_trim_every). 24/11: every 3 from step 2
    # (2, 5, 8) gives 3 trims (7.5 deg) for both 8- and 9-step walks to the basket.
    forward_trim_first: int = 0
    # The step count restarts once the legs have stood still this long (a new walk; short pauses keep counting).
    forward_trim_reset_s: float = 2.0

    def __post_init__(self):
        if not 0 < self.fine_fraction <= 1:
            raise ValueError("fine_fraction must be in (0, 1]")
        if self.forward_trim_every < 1 or self.forward_trim_every != int(self.forward_trim_every):
            raise ValueError("forward_trim_every must be a positive integer")
        if not abs(self.forward_trim_deg) <= self.turn_deg:
            raise ValueError("forward_trim_deg must be finite and at most one normal turn")
        if self.forward_trim_first < 0 or self.forward_trim_first != int(self.forward_trim_first):
            raise ValueError("forward_trim_first must be a non-negative integer")
        if not self.forward_trim_reset_s > 0:
            raise ValueError("forward_trim_reset_s must be positive")

    def trims_after(self, forward_steps):
        """True when the drift trim follows this normal forward step (1-based count within the walk)."""
        if not self.forward_trim_deg:
            return False
        first = self.forward_trim_first or self.forward_trim_every
        return forward_steps >= first and (forward_steps - first) % self.forward_trim_every == 0

    def size(self, key, fine):
        base = {"gait.vx": self.stride_mm, "gait.vy": self.side_mm, "gait.wz": self.turn_deg}[key]
        return round(base * self.fine_fraction, 2) if fine else base

    def describe(self) -> dict:
        fields = asdict(self)
        if not self.forward_trim_deg:  # contracts recorded before the trim stay identical
            for key in ("forward_trim_deg", "forward_trim_every", "forward_trim_first", "forward_trim_reset_s"):
                fields.pop(key)
        elif not self.forward_trim_first:  # 24/11 morning tests: every-N trims without these two fields
            fields.pop("forward_trim_first")
            fields.pop("forward_trim_reset_s")
        return dict(channels=list(GAIT_KEYS), priority=["gait.wz", "gait.vx", "gait.vy"],
                    thresholds=[STOP_BELOW, NORMAL_FROM], **fields)


def clip_command(command: dict | None) -> dict[str, float]:
    """The three channels from an action/command dict (missing -> 0), clipped to [-1, 1]."""
    command = command or {}
    out = {}
    for key in GAIT_KEYS:
        value = float(command.get(key, 0.0))
        if value != value:  # NaN
            raise ValueError(f"{key} is NaN")
        out[key] = max(-1.0, min(1.0, value))
    return out


def decode(command: dict) -> tuple[str, int, bool] | None:
    """(key, sign, fine) of the axis to step, or None to stand still."""
    for key in ("gait.wz", "gait.vx", "gait.vy"):
        value = command.get(key, 0.0)
        if abs(value) >= STOP_BELOW:
            return key, (1 if value > 0 else -1), abs(value) < NORMAL_FROM
    return None


def quantize(command: dict) -> dict[str, float]:
    """The command as executed: one axis at +-1 (normal) or +-0.5 (fine), the others 0."""
    out = dict(ZERO)
    step = decode(command)
    if step:
        key, sign, fine = step
        out[key] = sign * (0.5 if fine else 1.0)
    return out


class LockedBoard:
    """Board proxy: every method call holds one lock, so the arm loop and the gait thread never interleave packets on
    the servo UART. Attributes that are not callables pass through."""

    def __init__(self, board, lock=None):
        self._board, self.lock = board, lock or threading.RLock()

    def __getattr__(self, name):
        attr = getattr(self._board, name)
        if not callable(attr):
            return attr
        lock = self.lock

        def call(*args, **kwargs):
            with lock:
                return attr(*args, **kwargs)
        return call

    @property
    def unwrapped(self):
        return self._board


class MockIK:
    """Stand-in for kinematics.IK on the mock board / in tests: records calls, sleeps a scaled step time."""

    initial_pos = [[-199.53, -177.73, -100.0], [0.0, -211.27, -100.0], [199.53, -177.73, -100.0],
                   [199.53, 177.73, -100.0], [0.0, 211.27, -100.0], [-199.53, 177.73, -100.0]]

    def __init__(self, step_s=0.0, sleep=time.sleep):
        self.calls, self.step_s, self.sleep = [], step_s, sleep

    def _step(self, name, *args):
        self.calls.append((name, args[2:4]))
        if self.step_s:
            self.sleep(self.step_s)

    def go_forward(self, *a): self._step("go_forward", *a)
    def back(self, *a): self._step("back", *a)
    def left_move(self, *a): self._step("left_move", *a)
    def right_move(self, *a): self._step("right_move", *a)
    def turn_left(self, *a): self._step("turn_left", *a)
    def turn_right(self, *a): self._step("turn_right", *a)

    def stand(self, pos, t=500):
        self.calls.append(("stand", (t,)))


def load_ik(board):
    try:
        from common import kinematics
    except ImportError:
        import kinematics  # Hiwonder demos import it from inside common/
    return kinematics.IK(board)


class GaitWorker:
    """Runs vendor gait steps in a thread from the newest command; see the module docstring."""

    def __init__(self, ik, steps: GaitSteps = GaitSteps(), *, watchdog_s=0.5, stand_ms=500, stand_delay_s=0.1,
                 clock=time.monotonic, sleep=time.sleep):
        self.ik, self.steps = ik, steps
        self.watchdog_s, self.stand_ms, self.stand_delay_s = watchdog_s, stand_ms, stand_delay_s
        self.clock, self.sleep = clock, sleep
        self.lock = threading.Lock()
        self._command, self._command_at = dict(ZERO), None
        self._executing = dict(ZERO)
        self.enabled = True
        self.fault = None
        self.steps_done = 0
        self.forward_steps = 0  # normal forward steps of the current walk, for the drift trim
        self.idle_since = None
        self.trims_done = 0
        self.running = False
        self.thread = None

    # --- host loop side ---
    def set(self, command: dict | None) -> dict[str, float]:
        """Newest command from the PC (clipped). Returns it, for the acknowledgement."""
        command = clip_command(command)
        with self.lock:
            self._command, self._command_at = (command if self.enabled else dict(ZERO)), self.clock()
        return command

    def halt(self):
        """B / fault / COOLING: stop after the step in progress and ignore commands until resume()."""
        with self.lock:
            self.enabled = False
            self._command = dict(ZERO)

    def resume(self):
        with self.lock:
            self.enabled = True

    def state(self) -> dict[str, float]:
        """What the legs are doing now (quantized), for the observation."""
        with self.lock:
            return dict(self._executing)

    # --- worker side ---
    def _current(self):
        with self.lock:
            stale = self._command_at is None or self.clock() - self._command_at > self.watchdog_s
            return dict(ZERO) if stale or not self.enabled else dict(self._command)

    def step_once(self, moved_at):
        """One worker iteration (also called directly by tests). Returns the new moved_at."""
        command = self._current()
        step = decode(command)
        if step is None:
            if self.idle_since is None:
                self.idle_since = self.clock()
            with self.lock:
                self._executing = dict(ZERO)
            if moved_at is not None and self.clock() - moved_at >= self.stand_delay_s:
                self.ik.stand(self.ik.initial_pos, self.stand_ms)
                self.sleep(self.stand_ms / 1000)
                return None
            self.sleep(0.01)
            return moved_at
        key, sign, fine = step
        if self.idle_since is not None and self.clock() - self.idle_since >= self.steps.forward_trim_reset_s:
            self.forward_steps = 0  # 24/11 fix: the count ran on across episodes, shifting the trims each walk
        self.idle_since = None
        with self.lock:
            self._executing = quantize(command)
        s, pos, size = self.steps, self.ik.initial_pos, self.steps.size(key, fine)
        if key == "gait.vx":
            (self.ik.go_forward if sign > 0 else self.ik.back)(pos, 2, size, s.speed_mm_s, 1)
        elif key == "gait.vy":
            (self.ik.left_move if sign > 0 else self.ik.right_move)(pos, 2, size, s.speed_mm_s, 1)
        else:
            (self.ik.turn_left if sign > 0 else self.ik.turn_right)(pos, 2, size, s.turn_speed, 1)
        self.steps_done += 1
        if key == "gait.vx" and sign > 0 and not fine and s.forward_trim_deg:
            self.forward_steps += 1
            if s.trims_after(self.forward_steps):
                # Part of the forward motion: the observation keeps reporting forward while the trim turns.
                trim = s.forward_trim_deg
                (self.ik.turn_left if trim > 0 else self.ik.turn_right)(pos, 2, abs(trim), s.turn_speed, 1)
                self.trims_done += 1
        return self.clock()

    def _loop(self):
        moved_at = None
        try:
            while self.running:
                moved_at = self.step_once(moved_at)
        except Exception as error:  # the host latches on .fault
            logging.exception("Gait worker failed")
            self.fault = f"gait worker: {error}"
            with self.lock:
                self._executing = dict(ZERO)

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, name="kit5-gait", daemon=True)
        self.thread.start()
        return self

    def close(self, stand=True):
        self.halt()
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=5)
        if stand and self.fault is None:
            try:
                self.ik.stand(self.ik.initial_pos, self.stand_ms)
            except Exception:
                logging.exception("Final stand failed")
