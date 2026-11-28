"""Keyboard/gamepad teleoperators that output absolute SpiderPi arm targets ("<joint>.pos", pulses)."""
import json
import logging
import threading
import math
import time
from pathlib import Path

from lerobot.teleoperators import Teleoperator
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from . import episode_events
from .arm_ik import ArmGeometry, CartesianIntegrator, forward
from .config_spiderpi_teleop import (DEFAULT_LIMITS, JOINTS, SpiderPiGamepadConfig, SpiderPiKeyboardConfig,
                                     SpiderPiScriptedConfig, SpiderPiTeleopConfig)

logger = logging.getLogger(__name__)


class JointIntegrator:
    """Holds the commanded pose and moves it at a bounded speed; pure logic, unit-tested."""

    def __init__(self, home, limits, speed, gripper_speed):
        self.home = {j: float(home[j]) for j in JOINTS}
        self.limits = {j: (float(limits[j][0]), float(limits[j][1])) for j in JOINTS}
        self.speed, self.gripper_speed = speed, gripper_speed
        self.reset()

    def reset(self):
        self.target = {j: min(max(self.home[j], self.limits[j][0]), self.limits[j][1]) for j in JOINTS}

    def step(self, rates: dict[str, float], dt: float) -> dict[str, float]:
        dt = min(max(dt, 0.0), 0.2)  # a stalled loop must not turn into a jump
        for joint, rate in rates.items():
            speed = self.gripper_speed if joint == "gripper" else self.speed
            value = self.target[joint] + max(-1.0, min(1.0, rate)) * speed * dt
            self.target[joint] = min(max(value, self.limits[joint][0]), self.limits[joint][1])
        return {f"{j}.pos": round(self.target[j], 1) for j in JOINTS}


def load_limits(config: SpiderPiTeleopConfig):
    if not config.limits_file:
        return DEFAULT_LIMITS
    data = json.loads(Path(config.limits_file).expanduser().read_text())
    return {j: (data[j]["range_min"], data[j]["range_max"]) for j in JOINTS}


class _SpiderPiTeleop(Teleoperator):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.integrator = JointIntegrator(config.home, load_limits(config), config.speed, config.gripper_speed)
        self.last_time = None

    @property
    def action_features(self) -> dict:
        return {f"{j}.pos": float for j in JOINTS}

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def send_feedback(self, feedback: dict) -> None:
        pass

    def _rates(self) -> tuple[dict[str, float], bool]:
        raise NotImplementedError

    @check_if_not_connected
    def get_action(self) -> dict:
        now = time.monotonic()
        dt = 0.0 if self.last_time is None else now - self.last_time
        self.last_time = now
        rates, home = self._rates()
        if home:
            self.integrator.reset()
        return self.integrator.step(rates, dt)


class SpiderPiKeyboard(_SpiderPiTeleop):
    """Hold keys to move joints (needs a desktop session, like lerobot's keyboard teleop)."""

    config_class = SpiderPiKeyboardConfig
    name = "spiderpi_keyboard"

    def __init__(self, config: SpiderPiKeyboardConfig):
        super().__init__(config)
        self.pressed = set()
        self.lock = threading.Lock()
        self.listener = None

    @property
    def is_connected(self) -> bool:
        return self.listener is not None and self.listener.is_alive()

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        from pynput import keyboard

        def char(key):
            return getattr(key, "char", None)

        def on_press(key):
            if char(key):
                with self.lock:
                    self.pressed.add(char(key).lower())

        def on_release(key):
            if char(key):
                with self.lock:
                    self.pressed.discard(char(key).lower())

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()
        keys = ", ".join(f"{j}: {k[0]}/{k[1]}" for j, k in self.config.keys.items())
        logger.info("SpiderPi keyboard teleop: %s, home: %s", keys, self.config.home_key)

    def _rates(self):
        with self.lock:
            pressed = set(self.pressed)
        rates = {j: float(k[1] in pressed) - float(k[0] in pressed) for j, k in self.config.keys.items()}
        return rates, self.config.home_key in pressed

    @check_if_not_connected
    def disconnect(self) -> None:
        self.listener.stop()
        self.listener = None


class SpiderPiScripted(_SpiderPiTeleop):
    """Interpolates through configured waypoints (clipped to limits); deterministic, no human input."""

    config_class = SpiderPiScriptedConfig
    name = "spiderpi_scripted"

    def __init__(self, config: SpiderPiScriptedConfig):
        super().__init__(config)
        if len(config.waypoints) < 2 or config.segment_s <= 0:
            raise ValueError("Need at least two waypoints and a positive segment_s")
        self.start = None

    @property
    def is_connected(self) -> bool:
        return self.start is not None

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.start = time.monotonic()

    @check_if_not_connected
    def get_action(self) -> dict:
        points = self.config.waypoints
        phase = (time.monotonic() - self.start) / self.config.segment_s
        index, fraction = int(phase) % len(points), phase - int(phase)
        a, b = points[index], points[(index + 1) % len(points)]
        result = {}
        for joint in JOINTS:
            lo, hi = self.integrator.limits[joint]
            value = a[joint] + (b[joint] - a[joint]) * fraction
            result[f"{joint}.pos"] = round(min(max(value, lo), hi), 1)
        return result

    @check_if_not_connected
    def disconnect(self) -> None:
        self.start = None


LEG_TURN_BUTTONS = {"default": (6, 7), "shanwan": (8, 9)}  # (L2, R2) as in kit5_pad_service.VENDOR_* maps


def gait_from_pad(hat, turn_left, turn_right, slow):
    """Walk-recording legs mode (mode 1), seven buttons: D-pad up / down / left / right = forward / back / side step,
    L2 / R2 = turn left / right, L1 held (slow) = fine step (0.5 -> the host steps normal x fine_fraction). Sticks
    and every other button are ignored in this mode except MODE and the recorder's SELECT / X / B."""
    from lerobot_robot_spiderpi.gait import ZERO

    mag = 0.5 if slow else 1.0
    hx, hy = tuple(hat) if hat else (0, 0)
    out = dict(ZERO)
    if hy:
        out["gait.vx"] = mag if hy > 0 else -mag
    if hx:
        out["gait.vy"] = mag if hx < 0 else -mag
    if turn_left:
        out["gait.wz"] = mag
    elif turn_right:
        out["gait.wz"] = -mag
    return out


class SpiderPiGamepad(_SpiderPiTeleop):
    """Gamepad on the PC via pygame.

    mode="cartesian" (default): sticks move the gripper tip forward/back, sideways and up/down with the gripper
    pointing down; joint targets come from Hiwonder's inverse kinematics (see arm_ik.py). mode="joint": one joint
    per stick axis. R1/R2 open/close the gripper, L1 slows down, START returns to the start pose.
    When recording through `python -m lerobot_teleoperator_spiderpi.record`, SELECT ends the episode (or the reset)
    and X re-records it; both also return the arm to the start pose. D-pad moves X/Y.
    """

    config_class = SpiderPiGamepadConfig
    name = "spiderpi_gamepad"

    def __init__(self, config: SpiderPiGamepadConfig):
        super().__init__(config)
        if config.mode not in ("cartesian", "joint"):
            raise ValueError(f"mode must be 'cartesian' or 'joint', got {config.mode!r}")
        self.cartesian = None
        if config.mode == "cartesian":
            geo = ArmGeometry(*config.link_lengths)
            pitch, pitch_range = config.pitch, tuple(config.pitch_range)
            if config.start_pulses and config.preserve_home_pitch:
                pitch = forward(config.start_pulses, geo)[3]
                pitch_range = (pitch, pitch)
            self.cartesian = CartesianIntegrator(
                config.start_xyz, config.start_gripper, load_limits(config), config.workspace,
                geo=geo, pitch=pitch, pitch_range=pitch_range,
                linear_speed=config.linear_speed, gripper_speed=config.gripper_speed, slow_factor=config.slow_factor,
                start_pulses=config.start_pulses, tilt_range=config.tilt_range, pitch_speed=config.pitch_speed,
                pitch_schedule=config.pitch_schedule if config.pitch_schedule_enabled else None,
                pitch_tau=config.pitch_tau_s)
        self.pygame = self.joystick = None
        self.remote_pad = None
        self.buttons = {"open": config.gripper_open_button, "close": config.gripper_close_button,
                        "slow": config.slow_button, "home": config.home_button, "done": config.done_button,
                        "redo": config.redo_button, "stop": config.stop_button}
        self.home_next = False
        self.stop_since = None
        self.held = set()  # episode buttons pressed at the previous tick (act on the press, not while held)
        if config.gait and config.start_mode not in ("legs", "arm"):
            raise ValueError(f"start_mode must be 'legs' or 'arm', got {config.start_mode!r}")
        if config.task_flow not in ("walk", "carry"):
            raise ValueError(f"task_flow must be 'walk' or 'carry', got {config.task_flow!r}")
        self.carry = config.task_flow == "carry"
        if self.carry and not config.gait:
            raise ValueError("task_flow='carry' needs gait=True (walk recording)")
        # Carry task: every episode opens in arm mode (grasp first), whatever start_mode says.
        self.episode_start_mode = "arm" if self.carry else config.start_mode
        self.mode = self.episode_start_mode if config.gait else "arm"
        self.start_held = False  # START at the previous tick (carry: act on the press edge only)
        self.carry_start = False  # carry: START pressed during capture, handled in get_action
        self.carry_ramp = None  # carry: arm targets on the recorded way to HOME (gripper kept), None = no ramp
        self.release = False  # carry: R1 pressed in legs mode, the gripper keeps opening until fully open
        self.on_mode_change = None  # recorder hook (beep, status line)
        self.mode_held = False
        self.turn_buttons = (config.turn_left_button, config.turn_right_button)

    @property
    def action_features(self) -> dict:
        features = super().action_features
        if self.config.gait:
            from lerobot_robot_spiderpi.gait import GAIT_KEYS
            features.update({k: float for k in GAIT_KEYS})
        return features

    @property
    def is_connected(self) -> bool:
        return self.joystick is not None

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        if self.config.remote_ip:
            from lerobot_robot_spiderpi.gamepad import RemoteGamepad

            remote = RemoteGamepad(self.config.remote_ip, self.config.port_zmq_gamepad, self.config.input_timeout_s)
            try:
                remote.connect()
                self.joystick = self.remote_pad = remote
                self._configure_buttons()
                state = remote.state
                if any(abs(x) > self.config.deadzone for x in state["axes"]) or any(state["buttons"]):
                    raise ConnectionError("Release all pad buttons and centre sticks, then restart teleop/record")
            except BaseException:
                remote.close()
                self.joystick = self.remote_pad = None
                raise
            logger.info("Pi gamepad teleop (%s): %s", self.config.mode, remote.get_name())
            return
        import pygame

        pygame.init()
        pygame.joystick.init()
        if pygame.joystick.get_count() <= self.config.joystick_index:
            raise ConnectionError("No gamepad found")
        self.pygame = pygame
        self.joystick = pygame.joystick.Joystick(self.config.joystick_index)
        self.joystick.init()
        self._configure_buttons()
        logger.info("SpiderPi gamepad teleop (%s mode): %s", self.config.mode, self.joystick.get_name())

    def _configure_buttons(self):
        if self.config.button_profile != "manual":
            from lerobot_robot_spiderpi.gamepad import button_profile

            self.buttons = button_profile(self.joystick.get_name(), self.config.button_profile)
        if self.remote_pad and max(self.buttons.values()) >= len(self.remote_pad.state["buttons"]):
            raise ConnectionError("Gamepad button profile does not match the detected button count; run probe")
        if self.config.gait:
            name = self.joystick.get_name().upper()
            left, right = LEG_TURN_BUTTONS["shanwan" if "SHANWAN" in name else "default"]
            self.turn_buttons = (left if self.config.turn_left_button is None else self.config.turn_left_button,
                                 right if self.config.turn_right_button is None else self.config.turn_right_button)
            count = len(self.remote_pad.state["buttons"]) if self.remote_pad else self.joystick.get_numbuttons()
            if max(self.config.mode_button, *self.turn_buttons) >= count:
                raise ConnectionError(f"Pad has {count} buttons; MODE {self.config.mode_button} / L2 R2 "
                                      f"{self.turn_buttons} not available. Run probe and set them")

    def _read(self):
        """Returns (rates, home, slow) from the pad; rates keys are joints (joint mode) or x/y/z (cartesian)."""
        if self.remote_pad:
            self.remote_pad.poll()
        else:
            self.pygame.event.pump()
        mapping = self.config.axes if self.cartesian else self.config.joint_axes
        rates = {}
        for name, (axis, sign) in mapping.items():
            value = self.joystick.get_axis(axis) * sign
            rates[name] = 0.0 if abs(value) < self.config.deadzone else value
        if self.cartesian:
            from lerobot_robot_spiderpi.gamepad import pad_rates  # same function as the KIT5 boot pad XYZ mode
            hat = ((self.joystick.get_hat(0)) if hasattr(self.joystick,'get_numhats')
                   and self.joystick.get_numhats() else (0,0))
            rates = pad_rates(self.joystick.get_axis, hat, self.joystick.get_button, self.buttons, axes_map=mapping,
                              pitch_axis=self.config.pitch_axis, tilt_up=self.config.tilt_up_button,
                              tilt_down=self.config.tilt_down_button, deadzone=self.config.deadzone)
            rates.pop("gripper")  # set below for both modes
        button = self.joystick.get_button
        # B held for stop_hold_s stops the session (same rule as the Pi host); a brush of the thumb between Y and A
        # stopped two KIT5 recordings on 15/11.
        if button(self.buttons["stop"]):
            now = time.monotonic()
            self.stop_since = now if self.stop_since is None else self.stop_since
            if now - self.stop_since >= self.config.stop_hold_s:
                episode_events.stop_session()
                raise KeyboardInterrupt("B pressed: stop KIT5 session")
        else:
            self.stop_since = None
        rates["gripper"] = float(button(self.buttons["close"])) - float(button(self.buttons["open"]))
        # An episode button sends the arm home on the NEXT tick: the tick it is pressed is still recorded, and its
        # action must not be a jump to the start pose.
        pressed = self._episode_buttons(button)
        start = bool(button(self.buttons['home']))
        if self.carry:
            new = (self.buttons['home'] in self.remote_pad.new_presses) if self.remote_pad else (start and not self.start_held)
            self.start_held = start
            if episode_events.capturing():
                # Carry: START never resets the arm here (the reset would set the gripper to HOME = open and drop
                # the block); get_action ramps it HOME keeping the gripper, in arm mode only.
                self.carry_start = self.carry_start or new
                home = self.home_next
                self.home_next = pressed and not episode_events.managed()
                return rates, home, bool(button(self.buttons["slow"]))
        # Walk task: START = arm target back to HOME in both modes, also while recording (X discards). In legs mode
        # the arm already holds HOME, so it changes nothing there.
        if start and episode_events.capturing() and not self.config.gait:
            # The coordinator discards this attempt and performs its slow HOME
            # outside the dataset, just like X. Do not reset the integrator here.
            episode_events.redo_episode()
            return {}, False, bool(button(self.buttons['slow']))
        home = self.home_next or start
        self.home_next = pressed and not episode_events.managed()
        return rates, home, bool(button(self.buttons["slow"]))

    def _episode_buttons(self, button) -> bool:
        """SELECT / X act on press edges only, and only while attached to the recorder."""
        pressed = {b for b in (self.buttons["done"], self.buttons["redo"]) if button(b)}
        new = self.remote_pad.new_presses if self.remote_pad else pressed - self.held
        self.held = pressed
        if not episode_events.attached():
            return False
        if self.buttons["redo"] in new:
            return episode_events.redo_episode()
        elif self.buttons["done"] in new:
            return episode_events.end_phase()
        return False

    def _rates(self):
        rates, home, _ = self._read()
        return rates, home

    def reset_episode_state(self):
        """Recorder: a new episode (READY / after SELECT or X) starts in the episode start mode, no carry state."""
        if self.config.gait:
            self.mode = self.episode_start_mode
        self.carry_start = False
        self.carry_ramp = None
        self.release = False

    def _arm_targets(self):
        if self.cartesian is not None:
            targets = {j: float(self.cartesian.joints[j]) for j in JOINTS if j != "gripper"}
            targets["gripper"] = float(self.cartesian.gripper)
            return targets
        return {j: float(self.integrator.target[j]) for j in JOINTS}

    def _home_targets(self):
        if self.cartesian is not None:
            return {j: float(self.cartesian.start_joints[j]) for j in JOINTS if j != "gripper"}
        return {j: float(self.integrator.home[j]) for j in JOINTS if j != "gripper"}

    def _carry_ramp_step(self, dt):
        """Carry: one recorded step of the coordinated move to HOME (all joints arrive together), gripper kept.
        At HOME the integrator holds HOME with the kept gripper and the pad switches to legs (1 beep)."""
        home = self._home_targets()
        ramp = self.carry_ramp
        distance = max(abs(home[j] - ramp[j]) for j in home)
        step = self.config.carry_home_speed * min(max(dt, 0.0), 0.2)
        if distance <= max(step, 0.5):
            ramp.update(home)
            gripper = ramp["gripper"]
            if self.cartesian is not None:
                self.cartesian.reset()
                self.cartesian.gripper = gripper
            else:
                self.integrator.reset()
                self.integrator.target["gripper"] = gripper
            self.carry_ramp = None
            self.set_mode("legs")
        else:
            fraction = step / distance
            for j in home:
                ramp[j] += (home[j] - ramp[j]) * fraction
        return {f"{j}.pos": round(ramp[j], 1) for j in JOINTS}

    def set_mode(self, mode):
        if mode != self.mode:
            self.mode = mode
            logger.info("Pad mode: %s", mode)
            if self.on_mode_change:
                self.on_mode_change(mode)

    def _mode_pressed(self) -> bool:
        button = self.config.mode_button
        if self.remote_pad:
            return button in self.remote_pad.new_presses
        down = bool(self.joystick.get_button(button))
        pressed, self.mode_held = down and not self.mode_held, down
        return pressed

    def _gait(self, slow):
        pad = self.joystick
        hat = pad.get_hat(0) if hasattr(pad, "get_numhats") and pad.get_numhats() else (0, 0)
        if self.carry:  # carry: right stick sideways = turn; L2/R2 unused (R1 releases)
            axis, sign = self.config.turn_axis
            value = pad.get_axis(axis) * sign
            limit = self.config.stick_turn_threshold
            return gait_from_pad(hat, value < -limit, value > limit, slow)
        left, right = self.turn_buttons
        return gait_from_pad(hat, pad.get_button(left), pad.get_button(right), slow)

    @check_if_not_connected
    def get_action(self) -> dict:
        if self.cartesian is None and not self.config.gait:
            return super().get_action()
        now = time.monotonic()
        dt = 0.0 if self.last_time is None else now - self.last_time
        self.last_time = now
        rates, home, slow = self._read()
        gait = None
        if self.config.gait:
            from lerobot_robot_spiderpi.gait import ZERO
            # MODE during the carry ramp (< 2 s) is ignored: the ramp ends in legs mode anyway.
            if self._mode_pressed() and self.carry_ramp is None:
                self.set_mode("arm" if self.mode == "legs" else "legs")
            if self.carry:
                if self.carry_start and self.mode == "arm" and self.carry_ramp is None:
                    self.carry_ramp = self._arm_targets()
                    logger.info("Carry: START -> arm to HOME keeping gripper %.0f, then legs", self.carry_ramp["gripper"])
                self.carry_start = False
                if self.carry_ramp is not None:
                    action = self._carry_ramp_step(dt)
                    action.update(ZERO)
                    return action
            gait = self._gait(slow) if self.mode == "legs" else dict(ZERO)
            if self.mode == "legs":
                opening = bool(self.joystick.get_button(self.buttons["open"]))  # R1 (R2 is turn right here)
                rates = {k: 0.0 for k in rates}  # the arm holds its target while walking
                if self.carry:
                    self.release = self.release or opening
                    if self.release:
                        rates["gripper"] = -1.0  # carry: release into the basket, recorded as an open command
            elif self.carry:
                self.release = False
        if self.cartesian is None:
            if home:
                self.integrator.reset()
            action = self.integrator.step(rates, dt)
        else:
            if home:
                self.cartesian.reset()
            # L1 in legs mode = fine steps; it must not slow the carry release.
            action = self.cartesian.step(rates, dt, slow=slow and self.mode != "legs")
        if gait is not None:
            action.update(gait)
        return action

    @check_if_not_connected
    def disconnect(self) -> None:
        if self.remote_pad:
            self.remote_pad.close()
            self.remote_pad = None
        else:
            self.joystick.quit()
            self.pygame.quit()
        self.joystick = None
