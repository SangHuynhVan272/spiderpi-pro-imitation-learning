"""SpiderPi Pro arm hardware layer. No LeRobot import: this module also runs on the robot's Pi.

Arm servos (Hiwonder docs, lesson 5.5): bus servos 21..25 from base to gripper, position unit is
the Hiwonder pulse (0..1000). The legs are only ever commanded through Hiwonder's own stand
posture (`stand_up`, once at start-up); the policy and teleop never touch them.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

JOINTS = ("base", "shoulder", "elbow", "wrist", "gripper")
SERVO_IDS = {"base": 21, "shoulder": 22, "elbow": 23, "wrist": 24, "gripper": 25}
ROBOT_REST_STATE = Path('/dev/shm/kit5_robot_rest.json')
# Hiwonder joystick.py start pose; gripper 200 = open, 700 = closed (joystick.py clamps 200..700).
DEFAULT_HOME = {"base": 500, "shoulder": 705, "elbow": 90, "wrist": 330, "gripper": 700}
# Task start pose: gripper tip 15 cm forward, 10 cm up, pointing down, gripper open (Hiwonder IK with its generic
# link lengths). Replace with the look-down pose measured on the kit (kit_check.py --pose).
LOOK_DOWN_HOME = {"base": 500, "shoulder": 463, "elbow": 147, "wrist": 140, "gripper": 200}


def parse_pose(text: str) -> dict[str, int]:
    """'500,463,147,140,200' (base,shoulder,elbow,wrist,gripper pulses) -> joint dict."""
    values = [int(round(float(v))) for v in text.split(",")]
    if len(values) != len(JOINTS):
        raise ValueError(f"Expected {len(JOINTS)} pulses (base,shoulder,elbow,wrist,gripper), got {text!r}")
    return dict(zip(JOINTS, values))


def stand_up(board, move_ms: int = 800) -> bool:
    """Put the six legs in Hiwonder's standard standing posture (ik.stand(ik.initial_pos), as joystick.py does).

    Uses Hiwonder's leg kinematics library, shipped compiled on the robot image (`common/kinematics*.so`);
    the SDK path must already be importable (ArmBus.connect adds it). Returns False on the mock board.
    """
    if isinstance(board, MockBoard):
        logging.info("Mock board: skipping stand-up")
        return False
    try:
        from common import kinematics
    except ImportError:
        import kinematics  # Hiwonder demos also import it from inside the common/ folder
    ik = kinematics.IK(board)
    ik.stand(ik.initial_pos, t=move_ms)
    time.sleep(move_ms / 1000 + 0.3)
    logging.info("Legs in Hiwonder standing posture")
    return True
# Only for the mock board. Real hardware must use measured ranges from calibration.
MOCK_LIMITS = {"base": (0, 1000), "shoulder": (0, 1000), "elbow": (0, 1000),
               "wrist": (0, 1000), "gripper": (200, 700)}
CALIBRATION_MARGIN = 10


def feature(joint: str) -> str:
    return f"{joint}.pos"


def load_limits(path: str | Path) -> dict[str, tuple[int, int]]:
    """Read ranges from a LeRobot MotorCalibration JSON written by `calibrate_ranges`."""
    data = json.loads(Path(path).expanduser().read_text())
    limits = {}
    for joint in JOINTS:
        entry = data[joint]
        if entry["id"] != SERVO_IDS[joint]:
            raise ValueError(f"Calibration for {joint} has servo id {entry['id']}, expected {SERVO_IDS[joint]}")
        lo, hi = int(entry["range_min"]), int(entry["range_max"])
        if not 0 <= lo < hi <= 1000:
            raise ValueError(f"Invalid range for {joint}: {lo}..{hi}")
        limits[joint] = (lo, hi)
    return limits


def save_limits(path: str | Path, limits: dict[str, tuple[int, int]]) -> Path:
    """Write the same structure as lerobot.motors.MotorCalibration so Robot._load_calibration reads it."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {joint: {"id": SERVO_IDS[joint], "drive_mode": 0, "homing_offset": 0,
                    "range_min": int(limits[joint][0]), "range_max": int(limits[joint][1])}
            for joint in JOINTS}
    path.write_text(json.dumps(data, indent=4))
    return path


def clip_targets(targets: dict[str, float], present: dict[str, float] | None,
                 limits: dict[str, tuple[int, int]], max_relative: float | None) -> dict[str, int]:
    """Clamp goal positions to the calibrated range and to a maximum step from the present position."""
    result = {}
    for joint in JOINTS:
        goal = float(targets[joint])
        if not np.isfinite(goal):
            raise ValueError(f"Non-finite target for {joint}")
        if max_relative is not None and present is not None:
            goal = min(max(goal, present[joint] - max_relative), present[joint] + max_relative)
        lo, hi = limits[joint]
        result[joint] = int(round(min(max(goal, lo), hi)))
    return result


def _import_board(sdk_path: str | None):
    if sdk_path:
        sys.path.insert(0, str(Path(sdk_path).expanduser()))
    errors = []
    for name in ("common.ros_robot_controller_sdk", "ros_robot_controller_sdk"):
        try:
            return importlib.import_module(name).Board
        except ImportError as error:
            errors.append(f"{name}: {error}")
    raise ImportError("Hiwonder Board SDK not found; pass sdk_path. Tried " + "; ".join(errors))


class MockBoard:
    """Software stand-in for the Hiwonder Board (servos follow commands with their move time)."""

    def __init__(self):
        self.positions = {SERVO_IDS[j]: float(DEFAULT_HOME[j]) for j in JOINTS}
        self.goals = dict(self.positions)
        self.speed = {i: 0.0 for i in self.positions}
        self.torque = {i: True for i in self.positions}
        self.last = time.monotonic()

    def _advance(self):
        now = time.monotonic()
        dt, self.last = now - self.last, now
        for i, goal in self.goals.items():
            if not self.torque[i]:
                continue
            delta = goal - self.positions[i]
            step = self.speed[i] * dt
            self.positions[i] = goal if abs(delta) <= step else self.positions[i] + np.sign(delta) * step

    def enable_reception(self, enable=True):
        pass

    def bus_servo_set_position(self, duration, positions):
        self._advance()
        for servo, value in positions:
            struct.pack("<BH", servo, value)  # same packing (and struct.error) as the Hiwonder SDK
        for servo, value in positions:
            self.goals[servo] = float(value)
            self.torque[servo] = True
            self.speed[servo] = abs(value - self.positions[servo]) / max(duration, 1e-3)

    def bus_servo_read_position(self, servo, fake=False):
        self._advance()
        return [int(round(self.positions[servo]))]

    def bus_servo_read_temp(self, servo):
        return [30]

    def bus_servo_enable_torque(self, servo, enable):
        # Same inverted flag as the Hiwonder SDK on the real board (see ArmBus.torque).
        self.torque[servo] = not enable

    def set_buzzer(self, freq, on_time, off_time, repeat=1):
        self.beeps = getattr(self, "beeps", 0) + repeat

    def bus_servo_stop(self, servos):
        self._advance()
        for servo in servos:
            self.goals[servo] = self.positions[servo]

    def close(self):
        pass


def pid_alive(pid) -> bool:
    try:
        pid = int(pid)
        os.kill(pid, 0)
    except (TypeError, ValueError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    return pid > 0


class BusClaim:
    """Hands the servo UART between the KIT5 boot pad (kit5-pad.service) and PC-started programs, without sudo.

    A PC-started program (host, HOME setup, kit check) writes `claim` with its PID before opening the port. If the
    boot pad is alive (`alive` holds its PID) it stops the arm where it is (legs keep standing, no re-stand), closes
    the port and answers in `released`; the program then opens the port. When the program exits, or dies (its PID
    is gone), or the PC is unplugged (the host exits after --idle-exit-s), the claim lapses and the boot pad takes
    the bus back by itself. Files live in /dev/shm, so a reboot clears them.
    """

    def __init__(self, directory="/dev/shm", timeout_s=900.0, poll_s=0.1, clock=time.monotonic, sleep=time.sleep):
        directory = Path(directory)
        self.claim, self.released = directory / "kit5_bus_claim", directory / "kit5_bus_released"
        self.alive = directory / "kit5_pad_alive"
        self.timeout_s, self.poll_s, self.clock, self.sleep = timeout_s, poll_s, clock, sleep
        self.pid = os.getpid()

    @staticmethod
    def _read(path):
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None

    def _write(self, path, data):
        temp = path.with_suffix(".tmp%d" % self.pid)
        temp.write_text(json.dumps(data))
        temp.replace(path)

    # --- PC-started program side ---
    def pad_alive(self):
        data = self._read(self.alive)
        return bool(data) and pid_alive(data.get("pid"))

    def acquire(self):
        self._write(self.claim, dict(pid=self.pid, at=time.time()))
        start, said = self.clock(), None
        while self.pad_alive():
            answer = self._read(self.released)
            if answer and answer.get("pid") == self.pid:
                return True
            state = (self._read(self.alive) or {}).get("state", "busy")
            if state != said:
                said = state
                logging.info("Waiting for the KIT5 boot pad to release the servo bus (boot pad is %s)", state)
            if self.clock() - start > self.timeout_s:
                self.release()
                raise ConnectionError("KIT5 boot pad did not release the servo bus")
            self.sleep(self.poll_s)
        return False

    def release(self):
        data = self._read(self.claim)
        if data and data.get("pid") == self.pid:
            self.claim.unlink(missing_ok=True)

    # --- boot pad side ---
    def announce(self, state="driving"):
        self._write(self.alive, dict(pid=self.pid, state=state, at=time.time()))

    def claimed_by(self):
        """PID of a live PC-started program that wants the bus, else None (stale claims are removed)."""
        data = self._read(self.claim)
        if not data:
            return None
        if data.get("pid") != self.pid and pid_alive(data.get("pid")):
            return data["pid"]
        self.claim.unlink(missing_ok=True)
        return None

    def answer(self, pid):
        self._write(self.released, dict(pid=pid, at=time.time()))

    def withdraw(self):
        for path in (self.alive, self.released):
            data = self._read(path)
            if path == self.released or (data and data.get("pid") == self.pid):
                path.unlink(missing_ok=True)


class ArmBus:
    """Owns the serial Board for servos 21..25 only."""

    def __init__(self, port="/dev/ttyAMA0", sdk_path=None, mock=False, read_retries=3, sdk_read_retries=None,
                 claim=True):
        self.port, self.sdk_path, self.mock, self.read_retries = port, sdk_path, mock, read_retries
        self.sdk_read_retries = sdk_read_retries
        # Real hardware: take the bus from the KIT5 boot pad first (the boot pad itself passes claim=False).
        self.bus_claim = BusClaim() if claim and not mock else None
        self.board = None
        self.last = None
        self.failures = 0

    @property
    def connected(self):
        return self.board is not None

    def connect(self):
        if not self.mock and ROBOT_REST_STATE.exists():
            raise RuntimeError('Robot is resting with torque OFF. Run 00_start_session.sh --wake before using the arm.')
        if self.mock:
            self.board = MockBoard()
        else:
            if self.bus_claim is not None:
                self.bus_claim.acquire()
            self.board = _import_board(self.sdk_path)(device=self.port)
            if self.sdk_read_retries is not None:
                self.board.retry_times = max(0, int(self.sdk_read_retries))
            self.board.enable_reception(True)
        self.last = self.read()

    MAX_STALE_READS = 10  # consecutive read cycles that may reuse a previous value

    def read(self) -> dict[str, float]:
        values, missed = {}, []
        for joint in JOINTS:
            info = None
            for _ in range(self.read_retries):
                info = self.board.bus_servo_read_position(SERVO_IDS[joint])
                if info is not None:
                    break
            if info is None:
                if self.last is None:
                    raise ConnectionError(f"No position feedback from servo {SERVO_IDS[joint]} ({joint})")
                missed.append(joint)
                values[joint] = self.last[joint]
            else:
                values[joint] = float(info[0])
        self.failures = self.failures + 1 if missed else 0
        if self.failures > self.MAX_STALE_READS:
            raise ConnectionError(f"Servos stopped answering: {missed}")
        if missed:
            logging.warning("Reused last position for %s (%d stale cycles)", missed, self.failures)
        self.last = values
        return values

    def write(self, goals: dict[str, int], move_time_s: float):
        """One timed move for the joints in goals (all five, or a subset of them)."""
        self.board.bus_servo_set_position(float(move_time_s), [[SERVO_IDS[j], int(goals[j])] for j in JOINTS
                                                               if j in goals])

    def torque(self, enable: bool, joints=None):
        joints = tuple(JOINTS if joints is None else joints)
        if not joints or any(joint not in JOINTS for joint in joints):
            raise ValueError('Torque commands are restricted to arm servos 21-25')
        # The Hiwonder SDK flag is inverted: bus_servo_enable_torque(id, True) sends 0x0B, which turns
        # torque OFF on the real servo; False sends 0x0C (torque ON). Verified on KIT5 on 2026-11-15
        # with bus_servo_read_torque_state. So pass "not enable".
        for joint in joints:
            self.board.bus_servo_enable_torque(SERVO_IDS[joint], not enable)

    def stop(self):
        self.board.bus_servo_stop([SERVO_IDS[j] for j in JOINTS])

    def close(self):
        if self.board is None:
            return
        try:
            if not self.mock:
                close_board_port(self.board)
        finally:
            self.board = None
            if self.bus_claim is not None:
                self.bus_claim.release()


LEG_SERVO_IDS = tuple(range(1, 19))  # six legs x three servos; only their temperature is ever READ


class ThermalGuard:
    """Servo temperature watch: one servo read per poll, round robin.

    Application entry points default to mode='off' (operator decision, 2026-11-16): no temperature reads,
    warnings, faults or cooling transitions. 'monitor' reads temperatures without threshold actions.
    'guard' retains the earlier opt-in policy for historical experiments; the library default is retained for
    callers explicitly constructing that guard. No mode writes the servo's firmware temperature settings.
    The observed firmware limit is 85 C; its exact cut-out/recovery behaviour has not been verified.

    - warn_c: log once per servo.
    - rest_c (None = off): `hot` names the servo; the caller runs the cooling flow (CoolingFlow) and the session
      continues afterwards. `cool_enough()` says when every servo, read again after cooling started, is back
      under resume_arm_c (arm) / resume_leg_c (legs).
    - stop_c: last resort, latched `fault`; the host stops accepting targets until it is restarted.
    """

    def __init__(self, warn_c=65.0, stop_c=82.0, period_s=1.0, clock=time.monotonic, watch_legs=False,
                 rest_c=None, resume_arm_c=50.0, resume_leg_c=55.0, on_warn=None, mode="guard"):
        if mode not in ("off", "monitor", "guard"):
            raise ValueError("thermal mode must be off, monitor or guard")
        self.mode = mode
        self.warn_c, self.stop_c, self.period_s, self.clock = warn_c, stop_c, period_s, clock
        self.rest_c, self.resume_arm_c, self.resume_leg_c = rest_c, resume_arm_c, resume_leg_c
        self.servos = [(SERVO_IDS[j], j) for j in JOINTS]
        if watch_legs:
            self.servos += [(sid, f"leg{sid}") for sid in LEG_SERVO_IDS]
        # Arm servos once per period_s; with legs the full cycle takes proportionally longer (23 servos: ~4.6 s).
        self.interval = period_s / len(JOINTS)
        self.temps: dict[str, float] = {}
        self.stamps: dict[str, float] = {}
        self.fault = None
        self.hot = None  # (name, sid, temp) of the servo that reached rest_c; cleared by clear_hot()
        self.on_warn = on_warn  # called once per servo crossing warn_c (the host beeps twice)
        self._next, self._index, self._warned = 0.0, 0, set()

    def poll(self, bus: "ArmBus") -> str | None:
        if self.mode == "off":
            return None
        now = self.clock()
        if self.fault or now < self._next:
            return self.fault
        self._next = now + self.interval
        sid, name = self.servos[self._index % len(self.servos)]
        self._index += 1
        try:
            reply = bus.board.bus_servo_read_temp(sid)
        except Exception:  # a missed reply only delays the next reading
            reply = None
        if not reply:
            return None
        temp = float(reply[0])
        self.temps[name], self.stamps[name] = temp, now
        if self.mode == "monitor":
            return None
        what = "leg" if name.startswith("leg") else "arm"
        if temp >= self.stop_c:
            self.fault = (f"Servo {sid} ({name}) at {temp:.0f} C >= {self.stop_c:.0f} C: let the {what} rest"
                          + (" (sit the robot down or switch it off)" if what == "leg" else ""))
        elif self.rest_c is not None and temp >= self.rest_c and self.hot is None:
            self.hot = (name, sid, temp)
        elif temp >= self.warn_c and name not in self._warned:
            self._warned.add(name)
            logging.warning("Servo %d (%s) at %.0f C (%s at %.0f C)", sid, name, temp,
                            "rest" if self.rest_c is not None else "stop",
                            self.rest_c if self.rest_c is not None else self.stop_c)
            if self.on_warn:
                self.on_warn(name, temp)
        return self.fault

    def hottest(self, group=None):
        """(name, temp) of the warmest servo read so far; group 'arm' or 'legs' narrows it."""
        temps = {n: t for n, t in self.temps.items()
                 if group is None or (group == "legs") == n.startswith("leg")}
        if not temps:
            return None
        name = max(temps, key=temps.get)
        return name, temps[name]

    def group_cool(self, group, since):
        """True when every servo of the group was read after `since` and is under its resume temperature."""
        names = [n for _, n in self.servos if (group == "legs") == n.startswith("leg")]
        limit = self.resume_leg_c if group == "legs" else self.resume_arm_c
        return all(self.stamps.get(n, -1e18) >= since and self.temps[n] <= limit for n in names)

    def cool_enough(self, since):
        return self.group_cool("arm", since) and self.group_cool("legs", since)

    def clear_hot(self):
        self.hot = None
        self._warned.clear()

    def summary(self) -> str:
        if self.mode == "off":
            return "temperature policy off"
        arm = " ".join(f"{j[:2]}={self.temps[j]:.0f}" for j in JOINTS if j in self.temps)
        legs = {n: t for n, t in self.temps.items() if n.startswith("leg")}
        if legs:
            hottest = max(legs, key=legs.get)
            arm += f" | legs max {hottest}={legs[hottest]:.0f}"
        return arm


# Hiwonder joystick.py arm pose (boot and its START), proven collision-free on the kit. Its gripper value (700)
# drives the gripper past its stop (measured max 655 on KIT5): the rest pose keeps the HOME gripper opening instead.
VENDOR_REST_ARM = {"base": 500, "shoulder": 705, "elbow": 90, "wrist": 330}


def buzzer(board, on_s=0.1, off_s=0.1, repeat=1):
    """Pi buzzer (Hiwonder board), never raising: the operator hears warnings without looking at a screen."""
    fn = getattr(board, "set_buzzer", None)
    if fn:
        try:
            fn(2400, on_s, off_s, repeat)
        except Exception:
            logging.exception("Buzzer failed")


def heat_beeper(board):
    """Beep patterns for the operator (KIT5 15/11): COOLING start = one long 1.5 s beep, COOLING done = one short
    beep as the arm goes back HOME. No warning beep and no 2/3-beep patterns: those mean modes on the pad."""
    return dict(warn=None, cooling=lambda: buzzer(board, 1.5, 0.1, 1), done=lambda: buzzer(board, 0.1, 0.1, 1))


def parse_rest(text: str | None, home: dict) -> dict[str, int]:
    """REST_POSE setting -> rest pose. 'home' = stay at HOME, 'vendor' (or empty) = Hiwonder joystick.py arm pose,
    else 'base,shoulder,elbow,wrist' pulses. Gripper always at the HOME opening.

    KIT5 15/11 afternoon: with the low, close HOME 498,657,75,110 the vendor pose was the hotter one (elbow 40 -> 62 C
    in ~1.5 min held folded, 40 C at HOME), so REST_POSE=home is the default since then."""
    text = (text or "vendor").strip().lower()
    if text == "home":
        return {j: int(home[j]) for j in JOINTS}
    if text == "vendor":
        return rest_pose(home)
    values = [int(round(float(v))) for v in text.split(",")]
    if len(values) != 4:
        raise ValueError(f"rest pose needs 'home', 'vendor' or 4 pulses base,shoulder,elbow,wrist, got {text!r}")
    return rest_pose(home, dict(zip(JOINTS[:4], values)))


def rest_pose(home: dict, arm: dict | None = None) -> dict[str, int]:
    """Folded rest pose: vendor arm pose (or `arm`), gripper at the HOME opening."""
    pose = dict(arm or VENDOR_REST_ARM)
    pose["gripper"] = int(home["gripper"])
    return {j: int(pose[j]) for j in JOINTS}


class GripSqueeze:
    """Limits how hard the gripper presses once it has closed on something (host side only).

    KIT5 dataset 2026-11-15: the operator closes to the stop (655) while the block stops the jaws at ~424, so the
    servo pushes with a 120-150 pulse error in 32-45 % of the frames. When the gripper is commanded closed beyond
    `stall_error` pulses and has not moved more than `still_pulses` for `still_s`, the goal written to the servo
    becomes present + squeeze. The recorded action stays the operator's command (655 = close), so a policy that
    outputs 655 gets the same clamp at rollout. Opening (target below present + stall_error) releases the clamp.
    """

    def __init__(self, squeeze=25.0, stall_error=30.0, still_pulses=3.0, still_s=0.3, closing_sign=1,
                 clock=time.monotonic):
        self.squeeze, self.stall_error, self.still_pulses, self.still_s = squeeze, stall_error, still_pulses, still_s
        self.sign, self.clock = closing_sign, clock
        self.anchor = self.since = None

    def reset(self):
        self.anchor = self.since = None

    def limit(self, target: float, present: float) -> float:
        if self.squeeze <= 0 or present is None:
            return target
        if (target - present) * self.sign <= self.stall_error:
            self.reset()
            return target
        now = self.clock()
        if self.anchor is None or abs(present - self.anchor) > self.still_pulses:
            self.anchor, self.since = present, now
            return target
        if now - self.since >= self.still_s:
            # From the anchor, not the live reading: feedback noise of 1-3 pulses would change the goal every cycle,
            # and each change rewrites all five joints, restarting their ramps (the twitch fixed on 2026-11-15).
            clamped = self.anchor + self.sign * self.squeeze
            return min(target, clamped) if self.sign > 0 else max(target, clamped)
        return target


class LegPosture:
    """Sit / stand / unload the six legs with Hiwonder's leg kinematics (`kinematics.IK`, compiled on the robot).

    The vendor library has no sit function: `sit` lowers the body by `sit_lift_mm` (every foot tip moves up by
    that much relative to the body) with IK.stand, slowly, until the belly rests on the floor. `unload` then
    turns leg torque off so the leg servos carry nothing. `stand` is the same call joystick.py makes at boot.
    Measure sit_lift_mm on the kit (arm mounted): too small and the legs still carry the body when unloaded.
    """

    def __init__(self, board, sit_lift_mm=70.0, ik=None):
        if ik is None:
            try:
                from common import kinematics
            except ImportError:
                import kinematics
            ik = kinematics.IK(board)
        self.board, self.ik, self.sit_lift_mm = board, ik, sit_lift_mm

    def stand(self, move_ms=1000):
        self.ik.stand(self.ik.initial_pos, t=move_ms)
        return move_ms / 1000 + 0.3

    def sit(self, move_ms=1500):
        pose = [list(p) for p in self.ik.initial_pos]
        for tip in pose:
            tip[2] += self.sit_lift_mm
        self.ik.stand(pose, t=move_ms)
        return move_ms / 1000 + 0.3

    def unload(self):
        for sid in LEG_SERVO_IDS:
            self.board.bus_servo_enable_torque(sid, True)  # inverted SDK flag: True = torque OFF (see ArmBus.torque)


def unload_legs(board):
    """Torque off leg servos 1-18 (inverted SDK flag: True = OFF). For the robot resting on a stand (LEGS_MODE=box)."""
    for sid in LEG_SERVO_IDS:
        board.bus_servo_enable_torque(sid, True)


class MockLegs:
    """Records leg actions for the mock host and the tests."""

    def __init__(self):
        self.actions = []

    def stand(self, move_ms=1000):
        self.actions.append("stand")
        return move_ms / 1000

    def sit(self, move_ms=1500):
        self.actions.append("sit")
        return move_ms / 1000

    def unload(self):
        self.actions.append("unload")


class CoolingFlow:
    """Overheat flow shared by the host and the boot pad, instead of stopping the session.

    ok --(any watched servo >= rest_c)--> to_rest: arm to the folded rest pose
       --> sitting: legs sit --> cooling: legs unloaded (arm unloaded if arm_unload, else held in the rest pose)
       --(arm <= resume_arm_c and legs <= resume_leg_c, all re-read)--> standing: legs stand
       --> to_home: arm to HOME --> ok. The caller then waits for the operator as usual (READY).
    Non-blocking: call update() every loop; every transition is a timed command. Each rest is logged with its
    trigger and the time the arm and the legs needed to cool (CSV if log_path is set).
    """

    def __init__(self, thermal, arm, legs, rest, home, *, arm_unload=False, clock=time.monotonic,
                 log_path=None, rest_s=1.5, home_s=2.0, beep_start=None, beep_done=None):
        self.thermal, self.arm, self.legs, self.rest, self.home = thermal, arm, legs, dict(rest), dict(home)
        self.arm_unload, self.clock, self.log_path = arm_unload, clock, log_path
        self.rest_s, self.home_s = rest_s, home_s
        self.beep_start, self.beep_done = beep_start, beep_done
        self.state, self.until, self.started = "ok", 0.0, None
        self.trigger, self.arm_cool_at, self.legs_cool_at, self.count = None, None, None, 0
        self._next_progress = 0.0

    @property
    def active(self):
        return self.state != "ok"

    def detail(self):
        hot = self.thermal.hottest()
        text = f"{hot[0]}={hot[1]:.0f}C" if hot else "-"
        return dict(state=self.state, hottest=text, trigger=self.trigger,
                    cooling_s=None if self.started is None else round(self.clock() - self.started, 1),
                    temperature_c=dict(self.thermal.temps),
                    read_age_s={name: round(self.clock() - stamp, 2) for name, stamp in self.thermal.stamps.items()},
                    arm_unloaded=self.arm_unload and self.state == "cooling",
                    resume_arm_c=self.thermal.resume_arm_c, resume_leg_c=self.thermal.resume_leg_c)

    def _progress(self, now):
        """Expose the readings owned by this process; monitors never open a second UART client."""
        detail = self.detail()
        logging.info("COOLING status: %s elapsed=%ss arm_unloaded=%s temps [%s]; resume arm<=%.0fC legs<=%.0fC",
                     self.state, detail['cooling_s'], detail['arm_unloaded'], self.thermal.summary(),
                     self.thermal.resume_arm_c, self.thermal.resume_leg_c)
        if self.log_path:
            path = Path(self.log_path).expanduser().with_suffix('.status.json')
            temporary = path.with_suffix(f'.tmp{os.getpid()}')
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(json.dumps(dict(unix_s=time.time(), pid=os.getpid(), **detail)) + '\n')
                temporary.replace(path)
            except OSError:
                logging.exception('Could not write cooling status (temperature guard remains active)')
        self._next_progress = now + 5.0

    def update(self, bus):
        """Poll temperatures and advance. Returns the state."""
        self.thermal.poll(bus)
        now = self.clock()
        previous = self.state
        if self.state == "ok":
            if self.thermal.hot:
                name, sid, temp = self.thermal.hot
                self.trigger, self.started, self.count = f"{name}={temp:.0f}C", now, self.count + 1
                self.arm_cool_at = self.legs_cool_at = None
                logging.warning("COOLING #%d: servo %d (%s) at %.0f C >= %.0f C; arm to rest pose, %s; arm=%s",
                                self.count, sid, name, temp, self.thermal.rest_c,
                                "legs sit" if self.legs else "legs unchanged (box support)",
                                "unload" if self.arm_unload else "hold")
                if self.beep_start:
                    self.beep_start()
                self.arm.move_to(self.rest, self.rest_s)
                self.state, self.until = "to_rest", now + self.rest_s + 0.2
        elif now < self.until:
            pass
        elif self.state == "to_rest":
            self.until = now + (self.legs.sit() if self.legs else 0.0)
            self.state = "sitting"
        elif self.state == "sitting":
            if self.legs:
                self.legs.unload()
            if self.arm_unload:
                self.arm.unload()
            self.state = "cooling"
        elif self.state == "cooling":
            since = self.started
            if self.arm_cool_at is None and self.thermal.group_cool("arm", since):
                self.arm_cool_at = now
            if self.legs_cool_at is None and self.thermal.group_cool("legs", since):
                self.legs_cool_at = now
            if self.thermal.cool_enough(since):
                self._log(now)
                self.until = now + (self.legs.stand() if self.legs else 0.0)
                self.state = "standing"
        elif self.state == "standing":
            self.arm.move_to(self.home, self.home_s)
            self.state, self.until = "to_home", now + self.home_s + 0.2
        elif self.state == "to_home":
            self.thermal.clear_hot()
            self.state, self.started, self.trigger = "ok", None, None
            if self.beep_done:
                self.beep_done()
            logging.info("COOLING done: %s, arm at HOME",
                         "legs standing" if self.legs else "legs unchanged (box support)")
        if (self.active and (now >= self._next_progress or previous != self.state)) or (previous != 'ok' and self.state == 'ok'):
            self._progress(now)
        return self.state

    def _log(self, now):
        arm_s = round(self.arm_cool_at - self.started, 1)
        legs_s = round(self.legs_cool_at - self.started, 1)
        hottest = self.thermal.hottest()
        logging.info("COOLING #%d finished after %.0f s (trigger %s): arm cool after %.0f s, legs after %.0f s, "
                     "now hottest %s", self.count, now - self.started, self.trigger, arm_s, legs_s, hottest)
        if self.log_path:
            path = Path(self.log_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.exists()
            with path.open("a") as stream:
                if new:
                    stream.write("unix_time,rest,trigger,total_s,arm_cool_s,legs_cool_s,resume_arm_c,resume_leg_c,"
                                 "legs_sat,arm_unloaded\n")
                stream.write(f"{time.time():.0f},{self.count},{self.trigger},{now - self.started:.1f},{arm_s},"
                             f"{legs_s},{self.thermal.resume_arm_c:g},{self.thermal.resume_leg_c:g},"
                             f"{int(bool(self.legs))},{int(self.arm_unload)}\n")


def close_board_port(board):
    """Close the Hiwonder board's serial port without the SDK reader thread crashing.

    The SDK thread blocks in port.read() (5 s timeout); closing the port under it printed
    "TypeError: 'NoneType' object cannot be interpreted as an integer" after every [SAVED HOME].
    """
    board.enable_reception(False)
    port = board.port
    cancel = getattr(port, 'cancel_read', None)
    if cancel:
        try:
            cancel()
        except Exception:
            pass
        time.sleep(0.05)
    port.close()


class ArmController:
    """Calibrated limits + safe motion on top of ArmBus. Shared by the direct robot and the Pi host."""

    def __init__(self, bus: ArmBus, limits=None, home=None, max_relative=40.0, move_time_s=0.1, squeeze=None,
                 max_timed_speed=400.0, write_changed_only=False):
        self.bus = bus
        # Policy rollout only (25/11/2026): write just the servos whose goal changed. Carry ACT ramps the gripper
        # ~9 pulses per tick before a close, and a full write then also restarted the loaded shoulder's ramp every
        # tick: the shoulder sagged ~27 pulses under its goal, 11 in the recorded data. Recording keeps full writes.
        self.write_changed_only = write_changed_only
        self.squeeze = squeeze  # GripSqueeze or None
        self.max_timed_speed = max_timed_speed  # pulses/s; a timed move is never faster than this
        self.limits = dict(limits) if limits is not None else None  # never default to full range on hardware
        self.home = dict(home or DEFAULT_HOME)
        self.max_relative = max_relative
        self.move_time_s = move_time_s
        self.present = None
        self.last_goal = None  # last goal written to the servos; None after stop/home (re-base on feedback)
        self.last_written = None  # what went to the bus (gripper may be squeeze-limited)

    def observe(self) -> dict[str, float]:
        self.present = self.bus.read()
        return self.present

    def send(self, targets: dict[str, float]) -> dict[str, int]:
        if self.limits is None:
            raise RuntimeError("Arm is not calibrated; refusing to move")
        # Step limit from the last goal sent, not from feedback: a loaded joint that sags (KIT5 shoulder lagged
        # 30-100 pulses on 2026-11-15) made goal = present + max_relative follow the noisy feedback every cycle.
        reference = self.last_goal or self.present or self.bus.last
        goals = clip_targets(targets, reference, self.limits, self.max_relative)
        self._write(goals, self.move_time_s)
        return goals

    def _write(self, goals, seconds):
        """Write goals (gripper squeeze-limited), skipping a repeat; last_goal keeps the unclamped goals."""
        written = dict(goals)
        if self.squeeze is not None and self.present is not None:
            lo, hi = self.limits["gripper"]
            written["gripper"] = int(round(min(max(self.squeeze.limit(goals["gripper"], self.present["gripper"]),
                                                   lo), hi)))
        # Re-sending an unchanged goal restarts the servo's ramp under load: the whole arm twitched at the
        # command rate as soon as teleop started. The servo keeps its last goal by itself, so skip the write.
        if goals != self.last_goal or written != self.last_written:
            if self.write_changed_only and self.last_written is not None:
                changed = {j: v for j, v in written.items() if v != self.last_written.get(j)}
                if changed:  # a goal can change while the squeeze-limited write stays the same
                    self.bus.write(changed, seconds)
            else:
                self.bus.write(written, seconds)
            self.last_goal, self.last_written = goals, written

    def move_to(self, targets: dict[str, float], seconds: float) -> dict[str, int]:
        """One timed, coordinated move (all joints arrive together), within the calibrated limits.

        For the rest pose and the rest->HOME transit: per-command step limits move each joint at its own pace,
        so the joints would arrive one after another. Never faster than max_timed_speed."""
        if self.limits is None:
            raise RuntimeError("Arm is not calibrated; refusing to move")
        goals = clip_targets(targets, None, self.limits, None)
        start = self.last_goal or self.present or self.bus.last
        if start:
            seconds = max(seconds, max(abs(goals[j] - start[j]) for j in JOINTS) / self.max_timed_speed)
        if self.squeeze is not None:
            self.squeeze.reset()
        self.bus.write(goals, seconds)
        self.last_goal = self.last_written = goals
        return goals

    def unload(self):
        """Torque off servos 21-25 (only where the pose lets the arm rest safely)."""
        self.bus.torque(False)
        self.last_goal = self.last_written = None

    def hold(self):
        """Stop where the servos are now; the next send re-bases its step limit on feedback."""
        self.bus.stop()
        self.last_goal = self.last_written = None

    def go_home(self, seconds=2.0, should_stop=None):
        if self.limits is None:
            raise RuntimeError("Arm is not calibrated; refusing to move")
        goals = clip_targets(self.home, None, self.limits, None)
        self.bus.write(goals, seconds)
        self.last_goal = self.last_written = None
        if should_stop is None:
            time.sleep(seconds + 0.2)
        else:
            deadline = time.monotonic() + seconds + 0.2
            while time.monotonic() < deadline:
                if should_stop():
                    self.bus.stop()
                    raise ConnectionError("Homing cancelled by gamepad stop/disconnection")
                time.sleep(0.01)
        return self.observe()


def _range_bar(lo: float, pos: float, hi: float, width: int = 30) -> str:
    """0..1000 pulse scale: '=' covers the recorded min..max, '|' marks the present position."""
    cell = lambda v: min(max(int(round(v / 1000 * (width - 1))), 0), width - 1)
    bar = [" "] * width
    for i in range(cell(lo), cell(hi) + 1):
        bar[i] = "="
    bar[cell(pos)] = "|"
    return "[" + "".join(bar) + "]"


def format_calibration_table(lows: dict, values: dict, highs: dict, elapsed_s: float | None = None,
                             samples: int | None = None) -> list[str]:
    """Live min / present / max table for the hand calibration (same columns as LeRobot's
    record_ranges_of_motion, plus servo id, range and a 0..1000 bar). One line per arm servo 21-25."""
    head = "SpiderPi Pro arm calibration | servos 21-25 | torque OFF | pulses 0..1000"
    if elapsed_s is not None:
        head += f" | {elapsed_s:6.1f} s"
    if samples is not None:
        head += f" | {samples} reads"
    lines = [head, "-" * 86,
             f"{'JOINT':<9}{'ID':>3} | {'MIN':>5} | {'POS':>5} | {'MAX':>5} | {'RANGE':>5} | {'0 ... 500 ... 1000':^32}"]
    for joint in JOINTS:
        lo, pos, hi = float(lows[joint]), float(values[joint]), float(highs[joint])
        lines.append(f"{joint:<9}{SERVO_IDS[joint]:>3} | {lo:5.0f} | {pos:5.0f} | {hi:5.0f} | {hi - lo:5.0f} | "
                     + _range_bar(lo, pos, hi))
    return lines


def calibrate_ranges(bus: ArmBus, path: str | Path, input_fn=input, sample_hz=20.0,
                     stop_event: threading.Event | None = None, display: bool = False,
                     out=None) -> dict[str, tuple[int, int]]:
    """Torque off the arm, record each joint's min/max while the operator moves it by hand, save ranges.

    The arm drops when torque is released: hold it before pressing Enter.
    """
    input_fn("Hold the arm in a safe middle pose, then press Enter to release torque on servos 21-25...")
    bus.torque(False)
    lows = bus.read()
    highs = dict(lows)
    done = stop_event or threading.Event()

    out = out or sys.stdout
    prompt = ("Move EVERY joint (base, shoulder, elbow, wrist, gripper) through its full SAFE range. "
              "Press Enter when finished...")

    def wait():
        input_fn("" if display else prompt)
        done.set()

    if display:
        print(prompt, file=out, flush=True)
    waiter = threading.Thread(target=wait, daemon=True)
    waiter.start()
    start, samples, drawn = time.monotonic(), 0, 0
    try:
        while not done.is_set():
            values = bus.read()
            samples += 1
            for joint, value in values.items():
                lows[joint] = min(lows[joint], value)
                highs[joint] = max(highs[joint], value)
            if display:
                lines = format_calibration_table(lows, values, highs, time.monotonic() - start, samples)
                # Redraw in place (cursor up over the previous table), like lerobot-calibrate.
                text = (f"\x1b[{drawn}F" if drawn else "") + "".join(line + "\x1b[K\n" for line in lines)
                out.write(text)
                out.flush()
                drawn = len(lines)
            time.sleep(1.0 / sample_hz)
    finally:
        if display and drawn:
            # Pressing Enter echoed a newline under the table: redraw the final table one line higher.
            lines = format_calibration_table(lows, values, highs, time.monotonic() - start, samples)
            out.write(f"\x1b[{drawn + 1}F" + "".join(line + "\x1b[K\n" for line in lines) + "\x1b[K")
            out.flush()
        held = bus.read()
        # Commanding the held pose re-enables torque. A back-driven servo can read past 0..1000 (elbow -63 on
        # 2026-11-18) and the SDK packs goals as unsigned 16-bit, so clamp to the commandable range first.
        bus.write({j: min(max(int(round(held[j])), 0), 1000) for j in JOINTS}, 0.5)
    limits = {}
    for joint in JOINTS:
        # Back-driven servos can read past 0..1000 (KIT5 elbow read -59..1069 on 2026-11-15); only 0..1000
        # can be commanded, so clamp before the margin.
        lo = max(int(lows[joint]), 0) + CALIBRATION_MARGIN
        hi = min(int(highs[joint]), 1000) - CALIBRATION_MARGIN
        if hi - lo < 20:
            raise ValueError(f"{joint} moved only {lows[joint]:.0f}..{highs[joint]:.0f}; repeat calibration")
        limits[joint] = (lo, hi)
    save_limits(path, limits)
    if display:
        print("\nSaved ranges (raw min/max clamped to 0..1000, minus a %d-pulse margin):" % CALIBRATION_MARGIN, file=out)
        for joint in JOINTS:
            print(f"  {joint:<9}{SERVO_IDS[joint]:>3}  raw {lows[joint]:5.0f}..{highs[joint]:5.0f}"
                  f"  ->  saved {limits[joint][0]:4d}..{limits[joint][1]:4d}", file=out)
        print(f"File: {Path(path).expanduser()}", file=out, flush=True)
    logging.info("Saved SpiderPi arm calibration to %s: %s", path, limits)
    return limits


class SyntheticCamera:
    """Mock camera: draws the arm pose and a block so mock datasets have a pose-dependent image."""

    def __init__(self, width=640, height=480):
        self.width, self.height = width, height

    def render(self, positions: dict[str, float]) -> np.ndarray:
        import cv2

        image = np.full((self.height, self.width, 3), 235, np.uint8)
        cv2.rectangle(image, (int(self.width * .62), int(self.height * .70)),
                      (int(self.width * .70), int(self.height * .80)), (40, 170, 60), -1)
        x, y = self.width / 2, self.height * .9
        heading = (positions["base"] - 500) / 500 * np.pi / 2 - np.pi / 2
        for joint, length in (("shoulder", .30), ("elbow", .25), ("wrist", .15)):
            heading += (positions[joint] - 500) / 1000 * np.pi
            nx, ny = x + np.cos(heading) * self.height * length, y + np.sin(heading) * self.height * length
            cv2.line(image, (int(x), int(y)), (int(nx), int(ny)), (60, 60, 200), 8)
            x, y = nx, ny
        opening = int(8 + (700 - positions["gripper"]) / 500 * 20)
        cv2.circle(image, (int(x), int(y)), max(opening, 4), (200, 80, 40), 3)
        return image


def camera_telemetry(cap):
    """Read raw driver properties without guessing manual-mode enum values or changing the camera."""
    import cv2
    values={}
    for name in ('AUTO_EXPOSURE','EXPOSURE','AUTO_WB','WB_TEMPERATURE','GAIN','BRIGHTNESS','AUTOFOCUS','FOCUS'):
        try:
            value=float(cap.get(getattr(cv2,'CAP_PROP_'+name)))
            values[name.lower()]=value if np.isfinite(value) else None
        except (AttributeError,TypeError,ValueError,cv2.error):values[name.lower()]=None
    return dict(raw_driver_properties=values,
                note='Startup snapshot only. Zero can mean unsupported; enum values are backend-specific. No exposure/WB lock applied.')


class CvCamera:
    """Latest-frame OpenCV reader for the host (RGB output, like LeRobot cameras)."""

    def __init__(self, index=0, width=640, height=480, fps=30):
        self.index, self.width, self.height, self.fps = index, width, height, fps
        self.cap = None
        self.startup_settings = None
        self.frame = None
        self.frame_time = 0.0
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

    def connect(self, timeout_s=5.0):
        import cv2

        self.cap = cv2.VideoCapture(self.index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.startup_settings = camera_telemetry(self.cap)  # before the capture thread owns VideoCapture
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + timeout_s
        while self.frame is None:
            if time.monotonic() > deadline:
                self.close()
                raise ConnectionError(f"Camera {self.index} gave no frame within {timeout_s}s")
            time.sleep(0.02)

    def _loop(self):
        import cv2

        while self.running:
            ok, bgr = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if bgr.shape[:2] != (self.height, self.width):
                bgr = cv2.resize(bgr, (self.width, self.height))
            with self.lock:
                self.frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.frame_time = time.monotonic()

    def settings(self):
        return self.startup_settings

    def read(self, max_age_s=0.5) -> np.ndarray:
        with self.lock:
            frame, age = self.frame, time.monotonic() - self.frame_time
        if frame is None or age > max_age_s:
            raise ConnectionError(f"Camera {self.index} frame is stale ({age:.2f}s)")
        return frame.copy()

    def close(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1)
        if self.cap is not None:
            self.cap.release()
