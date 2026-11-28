"""Pi gamepad input and a latest-state ZMQ bridge. No LeRobot, SDK or servo commands.

Button press counters preserve short SELECT/X presses between recorder ticks. Both ends
use monotonic ages; no clock synchronisation between PC and Pi is required.
"""
from __future__ import annotations

import copy
import math
import os
import threading
import time
import uuid


BUTTON_PROFILES = {
    "shanwan": {"open": 7, "close": 9, "slow": 6, "home": 11, "done": 10, "redo": 3, "stop": 1},
    "default": {"open": 5, "close": 7, "slow": 4, "home": 9, "done": 8, "redo": 3, "stop": 1},
}


def cartesian_rates(sticks, hat=(0, 0), deadzone=.15):
    """Rescale the deadband continuously; D-pad overrides the same stick axis.

    Return a unit XYZ vector at most: diagonal input must not be faster than
    cardinal input. D-pad up is +Y, right is +X.
    """
    if not 0 <= deadzone < 1: raise ValueError('deadzone must be in [0,1)')
    x, y, z = (max(-1., min(1., float(sticks.get(k, 0.)))) for k in 'xyz')
    magnitude = math.hypot(x, y)
    if magnitude <= deadzone:
        x = y = 0.
    else:
        gain = (min(magnitude, 1.) - deadzone) / (1. - deadzone) / magnitude
        x, y = x * gain, y * gain
    z = math.copysign((abs(z) - deadzone) / (1. - deadzone), z) if abs(z) > deadzone else 0.
    if hat[0]: x = float(hat[0])
    if hat[1]: y = float(hat[1])
    magnitude = math.sqrt(x*x + y*y + z*z)
    scale = max(1., magnitude)
    return dict(x=x/scale, y=y/scale, z=z/scale)


def pad_rates(axis, hat, button, buttons, *, axes_map, pitch_axis, tilt_up, tilt_down, deadzone=.15):
    """Gripper-tip rates from the pad, shared by the PC teleop (recording) and the KIT5 boot pad XYZ mode.

    axis(i) / button(i) read the pad; buttons = button_profile(...). Returns x, y, z (cartesian_rates: continuous
    deadband, D-pad, unit vector), pitch (right stick X past the deadband, plus Y/A buttons, clamped to [-1, 1])
    and gripper (+1 = close with R2, -1 = open with R1)."""
    rates = cartesian_rates({name: axis(index) * sign for name, (index, sign) in axes_map.items()}, hat, deadzone)
    index, sign = pitch_axis
    tilt = axis(index) * sign
    rates["pitch"] = math.copysign((abs(tilt) - deadzone) / (1 - deadzone), tilt) if abs(tilt) > deadzone else 0.0
    pressed = lambda b: b >= 0 and bool(button(b))  # noqa: E731
    rates["pitch"] = max(-1.0, min(1.0, rates["pitch"] + float(pressed(tilt_up)) - float(pressed(tilt_down))))
    rates["gripper"] = float(bool(button(buttons["close"]))) - float(bool(button(buttons["open"])))
    return rates


def button_profile(name, profile="auto"):
    if profile == "auto":
        profile = "shanwan" if "SHANWAN" in name.upper() else "default"
    if profile not in BUTTON_PROFILES:
        raise ValueError(f"Unknown button profile {profile!r}")
    return dict(BUTTON_PROFILES[profile])


class PadState:
    """Thread-safe state sampled at 100 Hz, including cumulative rising edges."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sampled = time.monotonic()
        self.changed, self.change_axes = self.sampled, []
        self.value = dict(version=1, session=uuid.uuid4().hex, sequence=0,
                          input_sequence=0, connected=False, name="", axes=[], buttons=[], presses=[], hats=[])

    def update(self, *, name="", axes=(), buttons=(), hats=(), connected=True, event_presses=()):
        axes = [float(x) for x in axes]
        if not all(math.isfinite(x) and -1.01 <= x <= 1.01 for x in axes):
            raise ValueError("Invalid gamepad axes")
        buttons = [int(bool(x)) for x in buttons]
        with self.lock:
            old = self.value
            hats = [list(h) for h in hats]
            changed = (bool(connected) != old['connected'] or buttons != old['buttons'] or hats != old['hats']
                       or len(axes) != len(self.change_axes) or bool(event_presses)
                       or any(abs(a-b) >= .02 for a,b in zip(axes,self.change_axes)))
            if changed:
                self.changed, self.change_axes = time.monotonic(), list(axes)
            counts = list(old["presses"]) if len(old["presses"]) == len(buttons) else [0] * len(buttons)
            previous = old["buttons"] if len(old["buttons"]) == len(buttons) else [0] * len(buttons)
            for i, down in enumerate(buttons):
                counts[i] += max(int(down and not previous[i]), event_presses.count(i))
            self.value = dict(version=1, session=old["session"], sequence=old["sequence"] + 1,
                              input_sequence=old['input_sequence']+int(changed),
                              connected=bool(connected), name=name, axes=axes, buttons=buttons,
                              presses=counts, hats=hats)
            self.sampled = time.monotonic()

    def snapshot(self):
        with self.lock:
            return {**copy.deepcopy(self.value), "sample_age_s": time.monotonic() - self.sampled,
                    "change_age_s":time.monotonic()-self.changed}


class PiGamepad:
    """All SDL work stays on one worker thread; a missing/unplugged pad ends sampling."""

    def __init__(self, index=0, hz=100):
        self.index, self.hz = index, hz
        self.state, self.stop_event, self.ready = PadState(), threading.Event(), threading.Event()
        self.thread, self.error = None, None

    def start(self, timeout_s=5):
        self.thread = threading.Thread(target=self._loop, name="kit5-pad", daemon=True)
        self.thread.start()
        if not self.ready.wait(timeout_s) or self.error:
            self.close()
            raise ConnectionError(f"Pi gamepad unavailable: {self.error or 'initialisation timed out'}")

    def _loop(self):
        pygame = pad = None
        try:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame

            pygame.display.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() <= self.index:
                raise ConnectionError("No gamepad on the Pi; check the USB receiver and pad power")
            pad = pygame.joystick.Joystick(self.index)
            pad.init()
            instance = pad.get_instance_id() if hasattr(pad, 'get_instance_id') else pad.get_id()
            while not self.stop_event.is_set():
                events = pygame.event.get()
                removed = any(e.type == pygame.JOYDEVICEREMOVED
                              and getattr(e, 'instance_id', None) == instance for e in events)
                attached = getattr(pad, 'get_attached', None)
                if removed or (attached is not None and not attached()) or not pad.get_init():
                    raise ConnectionError("Gamepad USB receiver disconnected")
                downs = [e.button for e in events if e.type == pygame.JOYBUTTONDOWN
                         and getattr(e, 'instance_id', getattr(e, 'joy', None)) == instance]
                self.state.update(name=pad.get_name(), axes=[pad.get_axis(i) for i in range(pad.get_numaxes())],
                                  buttons=[pad.get_button(i) for i in range(pad.get_numbuttons())],
                                  hats=[pad.get_hat(i) for i in range(pad.get_numhats())], event_presses=downs)
                self.ready.set()
                self.stop_event.wait(1 / self.hz)
        except Exception as error:
            self.error = str(error)
            self.state.update(connected=False)
            self.ready.set()
        finally:
            if pad is not None:
                pad.quit()
            if pygame is not None:
                pygame.joystick.quit()
                pygame.display.quit()

    def snapshot(self):
        return self.state.snapshot()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=2)


def validate_snapshot(value):
    if value.get("version") != 1 or not value.get("session") or not isinstance(value.get("sequence"), int):
        raise ConnectionError("Invalid gamepad bridge message")
    axes, buttons, counts = value.get("axes", []), value.get("buttons", []), value.get("presses", [])
    age = value.get("sample_age_s", math.inf)
    if (not math.isfinite(age) or age < 0 or len(axes) < 4 or len(buttons) < 10
            or len(counts) != len(buttons) or not all(math.isfinite(x) and -1.01 <= x <= 1.01 for x in axes)
            or not all(b in (0, 1) for b in buttons)
            or not all(isinstance(n, int) and n >= 0 for n in counts)):
        raise ConnectionError("Invalid or unsupported gamepad axes/buttons")
    return value


class PadCommandGate:
    """Host latches a fault on pad loss/staleness or B held for hold_s. Restart the host to resume.

    KIT5 15/11: two recordings stopped with "B pressed" although the operator never meant to press B. B sits between
    Y and A, which tilt the gripper, so a brush of the thumb (shorter than one host loop) was enough. B now has to be
    held for hold_s (0.5 s) to stop the session; a deliberate stop is still quick.
    """

    def __init__(self, max_age_s=0.35, stop_button=1, hold_s=0.5, clock=time.monotonic):
        self.max_age_s, self.stop_button, self.hold_s, self.clock = max_age_s, stop_button, hold_s, clock
        self.fault = None
        self.stop_count = 0  # kept for callers that rebase it; presses alone no longer stop
        self.held_since = None
        self.fault_state = None  # pad snapshot that caused the fault (logged by the host)

    def allow(self, state):
        if self.fault:
            return False
        if not state["connected"] or state["sample_age_s"] > self.max_age_s:
            self.fault = "Gamepad disconnected or stale"
        elif state["buttons"][self.stop_button]:
            now = self.clock()
            self.held_since = now if self.held_since is None else self.held_since
            if now - self.held_since >= self.hold_s:
                self.fault = "B pressed: stop session"
        else:
            self.held_since = None
            self.stop_count = state["presses"][self.stop_button]
        if self.fault:
            self.fault_state = state
        return self.fault is None


class RemoteGamepad:
    """PC side: uses only pyzmq; pygame and the USB receiver remain on the Pi."""

    def __init__(self, host, port=5557, timeout_s=0.35):
        self.host, self.port, self.timeout_s = host, port, timeout_s
        self.context = self.socket = self.state = None
        self.received = 0.0
        self.new_presses = set()

    def connect(self, timeout_s=5):
        import zmq

        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.connect(f"tcp://{self.host}:{self.port}")
        try:
            self.poll(timeout_ms=int(timeout_s * 1000))
        except BaseException:
            self.close()
            raise

    def poll(self, timeout_ms=0):
        import zmq

        self.new_presses = set()
        if self.socket.poll(timeout_ms, zmq.POLLIN):
            state = validate_snapshot(self.socket.recv_json())
            if not state["connected"]:
                raise ConnectionError("Pi gamepad disconnected; stop and restart the session")
            if self.state is not None:
                if state["session"] != self.state["session"]:
                    raise ConnectionError("Pi pad bridge restarted; restart teleop/recording")
                if len(state["presses"]) != len(self.state["presses"]):
                    raise ConnectionError("Gamepad layout changed")
                if any(a < b for a, b in zip(state["presses"], self.state["presses"])):
                    raise ConnectionError("Gamepad counters went backwards")
                self.new_presses = {i for i, (a, b) in enumerate(zip(state["presses"], self.state["presses"])) if a > b}
            if self.state is None or state["sequence"] > self.state["sequence"]:
                self.state, self.received = state, time.monotonic() - state["sample_age_s"]
        if self.state is None or time.monotonic() - self.received > self.timeout_s:
            raise ConnectionError("Pi gamepad data timed out; no further targets will be sent")
        return self.state

    def get_name(self):
        return self.state["name"]

    def get_axis(self, index):
        return self.state["axes"][index]

    def get_button(self, index):
        return self.state["buttons"][index]

    def get_hat(self, index):
        hats = self.state.get('hats', [])
        return tuple(hats[index]) if index < len(hats) else (0, 0)

    def get_numhats(self):
        return len(self.state.get('hats', []))

    def close(self):
        if self.socket is not None:
            self.socket.close(linger=0)
        if self.context is not None:
            self.context.term()
        self.context = self.socket = self.state = None
