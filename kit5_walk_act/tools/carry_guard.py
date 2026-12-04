"""Feedback checks for the standing KIT5 carry rollout."""

from collections import deque
from math import isfinite

import cv2
import numpy as np

from lerobot_robot_spiderpi.gait import GAIT_KEYS, ZERO, decode


ARM_KEYS = ("base.pos", "shoulder.pos", "elbow.pos", "wrist.pos")
GRIP = "gripper.pos"
OPEN_COMMAND = 300
CLOSED_COMMAND = 550
EMPTY_FEEDBACK = 590
HOLD_MIN, HOLD_MAX = 340, 475
HOME_TOLERANCE = 20
STABLE_TICKS = 5
STAND_SECONDS = 0.75  # The gait worker can still be settling into stand after its last step.
TURN_TIMEOUT_S = 3.0  # Allows the worker to stand and complete a fine turn, with feedback.
DEFAULT_START_REGION = (0.2, 0.45, 0.8, 0.85)
# 25/11 grasp audit: at the first close, carry v4 train frames show the block top edge at y >= 268 px (p10 309,
# median 368). Every robot latch on V201/V202 was at 100-261 px with the shoulder ~20 pulses lower than in the data,
# and the latch then let the arm rise 10-20 pulses while the fingers closed (data: the arm sinks ~3). Misses had the
# lowest top edges. Align lets the arm stop, raises the shoulder by the step the view asks for, checks, then closes.
# 25/11 evening, first align (ramp +2/tick until the view matched): 0/3. The loaded shoulder trailed its target by
# 30-40 pulses, then jumped 18 pulses in one tick; the target was already +40, the block left the view (~6.5 px per
# shoulder pulse near the grasp) and the gripper closed above it. Now each raise is one target set from the measured
# lag, and the arm must be still before the view is read.
ALIGN_TOP = 270  # target block top edge; the old latch held from 216-301 px at contact
ALIGN_PX_PER_PULSE = 6.5
ALIGN_MAX = 30.0  # total shoulder raise
ALIGN_STEPS = 2  # raise, check, at most one more raise (or one step back after an overshoot)
ALIGN_OVERSHOOT = 400  # top edge beyond this (or block out of view) after a raise: step back
ALIGN_GRIP = 190  # gripper held this open while aligning (train: ~185 when the close starts)
ALIGN_SETTLE_PULSES = 2  # shoulder feedback span over STABLE_TICKS for "stopped"
ALIGN_SETTLE_S = 1.0  # read the view anyway this long after a target change
NEAR_HOME_SHOULDER = 100  # a close request this near HOME (retry reset) is not a grasp
RETRY_MAX_TILT_DEG = 15


def start_block(frame, region=DEFAULT_START_REGION):
    """Largest colored region in the expected start area."""
    if frame is None:
        return None
    height, width = frame.shape[:2]
    left, top, right, bottom = region
    x, y = round(width * left), round(height * top)
    crop = frame[y:round(height * bottom), x:round(width * right)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 85, 55), (179, 255, 255))
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    w, h, area = stats[idx, cv2.CC_STAT_WIDTH:]
    if not .003 * height * width <= area <= .08 * height * width:
        return None
    return centers[idx] + (x, y), np.array([w, h]), area


def block_top(frame):
    """Top edge (px) of the largest colored region in the central columns of the arm view, or None."""
    if frame is None:
        return None
    height, width = frame.shape[:2]
    x0, x1 = round(width * .15), round(width * .85)
    hsv = cv2.cvtColor(frame[:, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 85, 55), (179, 255, 255))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[idx, cv2.CC_STAT_AREA] < .02 * height * width:
        return None
    return int(stats[idx, cv2.CC_STAT_TOP])


def block_tilt(frame, region):
    """Tilt (deg, 0-45) of the largest colored region in the start area, and whether it touches the region edge."""
    height, width = frame.shape[:2]
    left, top, right, bottom = region
    x, y = round(width * left), round(height * top)
    crop = frame[y:round(height * bottom), x:round(width * right)]
    mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (0, 85, 55), (179, 255, 255))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None, False
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    points = cv2.findNonZero((labels == idx).astype(np.uint8))
    angle = cv2.minAreaRect(points)[2] % 90
    bx, by, bw, bh = stats[idx, :4]
    clipped = by == 0 and y == 0  # cut off by the top of the image
    return min(angle, 90 - angle), bool(clipped)


class TagStopReference:
    """Match the visible destination tags to an image taken at the drop pose with a held block."""

    def __init__(self, path, contract):
        camera = contract["runtime"]["cameras"]["arm"]
        shape = (camera["height"], camera["width"], 3)
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        )
        image = cv2.imread(str(path))
        if image is None or image.shape != shape:
            raise ValueError(f"Stop reference must be a readable {shape[1]}x{shape[0]} color image")
        self.corners = self.detect(image)
        if not self.corners:
            raise ValueError("Stop reference must show destination AprilTag 2 or 3")
        self.shape = shape

    def detect(self, frame):
        corners, ids, _ = self.detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if ids is None:
            return {}
        return {
            int(tag): points.reshape(4, 2)
            for tag, points in zip(ids.ravel(), corners, strict=True)
            if tag in (2, 3)
        }

    def matches(self, frame):
        if frame is None or frame.shape != self.shape:
            return False
        seen = self.detect(frame)
        return all(
            tag in seen and np.linalg.norm(seen[tag] - points, axis=1).max() <= 12
            for tag, points in self.corners.items()
        )


class CommandDeadband:
    """Hold each arm joint's command until the policy moves it by at least `pulses` (rollout only, 25/11/2026).

    The host writes all five servos whenever any integer goal changes and skips an unchanged goal. Teleop goals stay
    constant when the operator lets go (0.6 writes per 6 still-shoulder ticks in carry v4), but ACT jitters by about
    1 pulse, so the robot got 3.5 writes per 6 ticks. Each write restarts the loaded servo's ramp, and the shoulder
    sagged 23 pulses under its goal (18 without writes; 10-11 in the data). Holding sub-threshold changes gives the
    servo the same unchanged goal as during recording. Gait channels pass through.
    """

    KEYS = ARM_KEYS + (GRIP,)

    def __init__(self, pulses):
        if not pulses >= 0:
            raise ValueError("deadband needs a non-negative pulse count")
        self.pulses, self.held, self.writes, self.ticks = float(pulses), None, 0, 0

    def __call__(self, action):
        new = {k: float(round(float(action[k]))) for k in self.KEYS}
        if self.held is None:
            self.held = new
            changed = True
        else:
            changed = False
            for k in self.KEYS:
                if abs(new[k] - self.held[k]) >= self.pulses:
                    self.held[k], changed = new[k], True
        self.ticks += 1
        self.writes += changed
        return dict(action) | self.held

    def report(self):
        return dict(pulses=self.pulses, ticks=self.ticks, changed_ticks=self.writes)


class CarryGuard:
    def __init__(self, contract, stop_reference=None, *, start_region=DEFAULT_START_REGION, release_fallback_s=None,
                 grasp_latch=False, retain_final_turn=False, final_turn_fine=False, grasp_align=False,
                 max_attempts=2):
        rt = contract["runtime"]
        self.home = {key: float(rt["home"][key.removesuffix(".pos")]) for key in ARM_KEYS}
        self.open_grip = float(rt["home"]["gripper"])
        self.closed_grip = float(rt["joint_limits"]["gripper"][1])
        self.home_step = 300 / contract["fps"]  # Same pulse rate as the recorded START ramp.
        self.stop_reference = stop_reference
        # 24/11: v3A stopped at the basket and never commanded the release (view differed from the recorded drop
        # spot). Policy stop mode only: after walking, a policy that stands still this long at HOME holding the
        # block has chosen its stop; release there. Recorded stand-still before R1: 1.0-3.3 s.
        self.release_fallback_s = release_fallback_s
        self.idle_since = None
        self.release_trigger = None
        # 24/11 run 3: TE slowed the close to 1.8 s (R2 in the data: 0.87 s) and the learned lift started before the
        # gripper had closed, so the block twisted out. With the latch, once the policy commands the close (> OPEN_COMMAND)
        # the arm holds where it is and the gripper closes fully, as after R2; the HOME phase then lifts (as START).
        self.grasp_latch = grasp_latch or grasp_align
        self.latched = None
        self.grasp_align = grasp_align
        self.align = None
        if max_attempts < 1:
            raise ValueError("Carry guard needs at least one grasp attempt")
        self.max_attempts = max_attempts
        self.retain_final_turn = retain_final_turn
        # 26/11: the retained turn used to be one fine 2.5 deg step whatever the policy asked. Every recorded final
        # turn in carry v4 is a normal 10 deg step, and the policy asks for one (wz ~ -1.05); after 2.5 deg the robot
        # stayed angled left and mostly stopped short. Now the turn has the size the policy requested (fine only if
        # every retained request was fine); final_turn_fine=True restores the 25/11 fine step for comparison.
        self.final_turn_fine = final_turn_fine
        self.turn_fine = None
        self.turn_direction = None
        self.turn_sent_at = None
        self.turn_seen = self.turn_done = False
        self.last_walk_motion = None
        left, top, right, bottom = start_region
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("Carry start region must be normalized left, top, right, bottom coordinates")
        self.start_region = (left, top, right, bottom)
        self.phase = "grasp"
        self.events = []
        self.attempt = 1
        self.reset_requested = False
        self.block_at_start = None
        self.grip_feedback = deque(maxlen=STABLE_TICKS)
        self.last_grip = self.open_grip
        self.home_ticks = self.empty_ticks = self.lost_ticks = self.stop_ticks = 0
        self.walked = False
        self.still_since = self.opened_at = self.t0 = None
        self.blocked_gait_ticks = 0
        self.sent = None  # arm targets of the last command sent (policy or guard)
        self.ramp = None  # guard HOME ramp position; None while the policy drives the arm

    @property
    def finished(self):
        return self.phase in ("done", "failed")

    @property
    def before_walk(self):
        return self.phase in ("grasp", "retry_home", "home")

    def transition(self, phase, now, reason):
        self.phase = phase
        self._note(now, reason)

    def _note(self, now, reason):
        self.events.append({"t": round(now - self.t0, 3), "phase": self.phase, "reason": reason})
        print(f"[carry] {self.events[-1]['t']:.2f} s {self.phase}: {reason}", flush=True)

    def report(self):
        return dict(
            stop_mode="tag" if self.stop_reference else "policy",
            phase=self.phase,
            attempts=self.attempt,
            start_region=self.start_region,
            blocked_gait_ticks=self.blocked_gait_ticks,
            may_hold_block=self.opened_at is None and any(e["phase"] == "home" for e in self.events),
            release_fallback_s=self.release_fallback_s,
            release_trigger=self.release_trigger,
            grasp_latch=self.grasp_latch,
            grasp_align=self.grasp_align,
            max_attempts=self.max_attempts,
            retain_final_turn=self.retain_final_turn,
            final_turn_fine=self.final_turn_fine,
            events=self.events,
        )

    def _home_command(self, state, grip):
        """Open-loop ramp to HOME from the last target sent, like the recorder's START ramp (22/11 V202). Stepping
        from measured feedback stalled: holding the block, the shoulder sagged more than one step below its goal, so
        goal = feedback + step never rose (the host's ArmController.send avoids the same trap). Arrival is still judged
        on feedback (at_home)."""
        start = self.ramp or self.sent or {key: state[key] for key in ARM_KEYS}
        delta = {key: goal - start[key] for key, goal in self.home.items()}
        scale = self.home_step / max(self.home_step, max(abs(value) for value in delta.values()))
        self.ramp = {key: start[key] + scale * offset for key, offset in delta.items()}
        return dict(self.ramp) | {GRIP: grip, **ZERO}

    def _align_step(self, state, frame, now):
        """Wait until the arm is still, read the block top edge, set one shoulder target for the missing height
        (from the measured lag), repeat once; then latch that pose (gripper closes fully, arm held)."""
        align = self.align
        align["shoulder"].append(state["shoulder.pos"])
        span = max(align["shoulder"]) - min(align["shoulder"])
        settled = len(align["shoulder"]) == STABLE_TICKS and span <= ALIGN_SETTLE_PULSES
        if not settled and now - align["t"] < ALIGN_SETTLE_S:
            return
        top = block_top(frame)
        align["tops"].append(top)
        lag = align["cmd"] - state["shoulder.pos"]  # load sag of the shoulder at this pose
        base = align["arm"]["shoulder.pos"]
        step = None
        if align["steps"] < ALIGN_STEPS:
            if top is None or top > ALIGN_OVERSHOOT:
                if align["cmd"] > base:  # a raise overshot: go back half of it
                    step = -max(4.0, (align["cmd"] - base) / 2)
            elif top < ALIGN_TOP - 15:
                step = min((ALIGN_TOP - top) / ALIGN_PX_PER_PULSE, base + ALIGN_MAX - align["cmd"])
                step = step if step >= 2 else None
        if step is not None:
            align["steps"] += 1
            # target = where the arm is + its sag + the missing rise (not the old target + rise: the arm may trail)
            align["cmd"] = min(base + ALIGN_MAX, max(base, state["shoulder.pos"] + max(lag, 0) + step))
            align["t"] = now
            align["shoulder"].clear()
            return
        self.latched = align["arm"] | {"shoulder.pos": align["cmd"]}
        self.align = None
        tops = "->".join(str(t) for t in align["tops"])
        self._note(now, f"latch after align: shoulder +{align['cmd'] - base:g}, block top {align['top0']} then {tops} "
                        f"px, {'settled' if settled else 'settle timeout'}")

    def _retry_allowed(self, frame):
        found = start_block(frame, self.start_region)
        if found is None or self.block_at_start is None:
            return False
        center, _, area = found
        start, size, start_area = self.block_at_start
        near = bool(np.all(np.abs(center - start) <= .55 * size) and .5 <= area / start_area <= 1.8)
        if not near or not self.grasp_align:
            return near
        # 25/11 runs 2 and 3: the missed close had turned the block and pushed it partly out of view, yet the centre
        # and area check passed and the retry closed on it straight away.
        tilt, clipped = block_tilt(frame, self.start_region)
        return tilt is not None and tilt <= RETRY_MAX_TILT_DEG and not clipped

    def _walk_command(self, requested, executing, now):
        """Carry a policy-requested turn across a busy forward step, then consume one turn of the requested size."""
        command = {key: requested[key] for key in GAIT_KEYS}
        if not self.retain_final_turn:
            return command, False

        if executing is not None:
            self.last_walk_motion = executing[:2]
        step = decode(command)
        if self.turn_sent_at is not None and not self.turn_done:
            if self.turn_seen and executing is None:
                self.turn_done = True
                self._note(now, "final turn complete: legs stopped")
                return ZERO, True
            if now - self.turn_sent_at >= TURN_TIMEOUT_S:
                self.transition("failed", now, "final turn completion not confirmed")
                return ZERO, True
            if not self.turn_seen and executing == ("gait.wz", self.turn_direction, self._turn_is_fine()):
                self.turn_seen = True
                self._note(now, "final turn confirmed by gait feedback")
            if self.turn_seen or executing is not None:
                return ZERO, True  # Clear the request while the worker finishes the one turn.
            return self._turn_command(), True

        if step is not None and step[0] != "gait.wz":
            self.turn_direction = self.turn_sent_at = self.turn_fine = None  # The policy resumed translation.
            self.turn_seen = self.turn_done = False
            return command, False
        if self.turn_done:
            return ZERO, False  # The yaw requested after this forward segment has been consumed.
        if step is not None and self.last_walk_motion == ("gait.vx", 1):
            if self.turn_direction != step[1]:
                self._note(now, f"retained policy turn ({'right' if step[1] < 0 else 'left'}) during forward step")
                self.turn_fine = step[2]
            else:
                self.turn_fine = self.turn_fine and step[2]  # any normal-size request makes it a normal turn
            self.turn_direction = step[1]
        if self.turn_direction is None:
            return command, False
        if executing is not None:
            return ZERO, True
        self.turn_sent_at = now
        self._note(now, f"sent one {'fine' if self._turn_is_fine() else 'normal'} final turn after forward step")
        return self._turn_command(), True

    def _turn_is_fine(self):
        return self.final_turn_fine or bool(self.turn_fine)

    def _turn_command(self):
        return {**ZERO, "gait.wz": self.turn_direction * (.5 if self._turn_is_fine() else 1.0)}

    def command(self, requested, state, frame, now):
        for source in (requested, state):
            if not all(isfinite(source[key]) for key in (*ARM_KEYS, GRIP, *GAIT_KEYS)):
                raise ValueError("Carry guard received invalid arm or gait values")
        if self.t0 is None:
            self.t0 = now
            self.block_at_start = start_block(frame, self.start_region)
        grip = state[GRIP]
        at_home = all(abs(state[key] - goal) <= HOME_TOLERANCE for key, goal in self.home.items())
        self.home_ticks = self.home_ticks + 1 if at_home else 0
        holding = HOLD_MIN <= grip <= HOLD_MAX
        executing = decode(state)
        moving = executing is not None
        gait = decode(requested)
        if self.phase == "grasp":
            if self.last_grip >= CLOSED_COMMAND:
                self.grip_feedback.append(grip)
            else:
                self.grip_feedback.clear()
            held = (
                len(self.grip_feedback) == STABLE_TICKS
                and HOLD_MIN <= min(self.grip_feedback) <= max(self.grip_feedback) <= HOLD_MAX
                and max(self.grip_feedback) - min(self.grip_feedback) <= 12
            )
            self.empty_ticks = (
                self.empty_ticks + 1 if self.last_grip >= CLOSED_COMMAND and grip >= EMPTY_FEEDBACK else 0
            )
            if held:
                self.home_ticks = 0
                self.latched = self.align = None
                self.transition("home", now, "gripper feedback confirms a held block")
            elif self.empty_ticks >= STABLE_TICKS:
                phase = "retry_home" if self.attempt < self.max_attempts else "failed"
                self.home_ticks = 0
                self.latched = self.align = None
                self.transition(phase, now, "gripper closed without holding the block")
        elif self.phase == "retry_home" and self.home_ticks >= STABLE_TICKS and grip < OPEN_COMMAND:
            if self._retry_allowed(frame):
                self.attempt += 1
                self.reset_requested = True
                self.grip_feedback.clear()
                self.empty_ticks = 0
                self.transition("grasp", now, "retry from HOME with the block still near the start")
                self.last_grip = self.open_grip
                return self._home_command(state, self.open_grip)
            self.transition("failed", now, "block no longer verified near its start")
        elif self.phase == "home" and self.home_ticks >= STABLE_TICKS and holding:
            self.transition("walk", now, "measured arm at HOME and gripper holding")

        if self.phase in ("home", "walk", "stop"):
            self.lost_ticks = 0 if holding else self.lost_ticks + 1
            if self.lost_ticks >= STABLE_TICKS:
                self.transition("failed", now, "lost grip feedback")

        walk_command = ZERO
        turn_busy = False
        turn_in_flight = self.turn_sent_at is not None and not self.turn_done
        if self.phase == "walk" and ((at_home and holding) or turn_in_flight):
            walk_command, turn_busy = self._walk_command(requested, executing, now)

        if self.phase == "walk":
            self.walked |= moving
            policy_stopped = decode(walk_command) is None
            if self.stop_reference is not None:
                target = self.stop_reference.matches(frame)
            else:
                target = policy_stopped and requested[GRIP] < OPEN_COMMAND
            valid_stop = self.walked and at_home and holding and not turn_busy and target
            self.stop_ticks = self.stop_ticks + 1 if valid_stop else 0
            idle = (self.release_fallback_s is not None and self.stop_reference is None and self.walked
                    and at_home and holding and policy_stopped and not moving and not turn_busy)
            if not idle:
                self.idle_since = None
            elif self.idle_since is None:
                self.idle_since = now
            if self.stop_ticks >= 3:
                self.release_trigger = "tag" if self.stop_reference else "policy"
                self.transition("stop", now, "destination tag matched" if self.stop_reference else "policy requested release")
            elif self.idle_since is not None and now - self.idle_since >= self.release_fallback_s:
                self.release_trigger = "fallback"
                self.transition("stop", now, f"fallback: policy stood still {self.release_fallback_s:g} s after walking")

        if self.phase == "stop":
            tag_ok = self.stop_reference is None or self.stop_reference.matches(frame)
            if moving or not at_home or not holding or not tag_ok:
                self.still_since = None
            elif self.still_since is None:
                self.still_since = now
            if self.still_since is not None and now - self.still_since >= STAND_SECONDS:
                self.transition("release", now, "legs settled at the drop pose")
        elif self.phase == "release" and grip < OPEN_COMMAND:
            if self.opened_at is None:
                self.opened_at = now
            elif now - self.opened_at >= 2:
                self.transition("done", now, "release complete")

        near_home = abs(state["shoulder.pos"] - self.home["shoulder.pos"]) <= NEAR_HOME_SHOULDER
        close_requested = self.phase == "grasp" and requested[GRIP] >= OPEN_COMMAND
        if close_requested and self.grasp_align and near_home and self.latched is None and self.align is None:
            requested = dict(requested) | {GRIP: min(self.last_grip, OPEN_COMMAND - 1)}  # not a grasp: keep open
        elif close_requested and self.grasp_latch and self.latched is None and self.align is None:
            arm = dict(self.sent) if self.sent else {key: float(requested[key]) for key in ARM_KEYS}
            if self.grasp_align:
                top = block_top(frame)
                self.align = dict(arm=arm, cmd=arm["shoulder.pos"], t=now, steps=0, top0=top, tops=[],
                                  grip=min(self.last_grip, ALIGN_GRIP), shoulder=deque(maxlen=STABLE_TICKS))
                self._note(now, f"align: close requested, block top {top} px")
            else:
                self.latched = arm
                self._note(now, "latch: close commanded")
        if self.phase == "grasp" and self.align is not None:
            self._align_step(state, frame, now)
        if self.phase == "grasp" and self.align is not None:
            arm = self.align["arm"] | {"shoulder.pos": self.align["cmd"]}
            result = dict(requested) | arm | {GRIP: self.align["grip"], **ZERO}
        elif self.phase == "grasp" and self.latched is not None:
            result = dict(requested) | self.latched | {GRIP: self.closed_grip, **ZERO}
        elif self.phase == "grasp":
            result = dict(requested) | ZERO
        elif self.phase in ("retry_home", "release", "done"):
            result = self._home_command(state, self.open_grip)
        elif self.phase == "failed":
            result = {key: state[key] for key in ARM_KEYS} | {GRIP: self.last_grip, **ZERO}
        else:
            result = self._home_command(state, self.closed_grip)
            if self.phase == "walk" and at_home and holding:
                result.update(walk_command)
        if self.phase in ("grasp", "failed"):
            self.ramp = None  # the policy (or a hold in place) drives the arm again; a later ramp starts from there
        self.sent = {key: float(result[key]) for key in ARM_KEYS}
        self.last_grip = result[GRIP]
        self.blocked_gait_ticks += int(gait is not None and decode(result) is None)
        return result
