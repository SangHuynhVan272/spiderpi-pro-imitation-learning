"""Gripper-tip (Cartesian) control for the SpiderPi Pro arm; pure Python, no LeRobot import, unit-tested.

Kinematics and pulse mapping follow Hiwonder's SDK (spiderpi_sdk/arm_ik_sdk/arm_ik/inverse_kinematics.py and
arm_move_ik.py, commit 1a309b7): servos 21-24, 0-1000 pulses over 240 deg, coordinates in cm with Y pointing
forward from the arm base, X sideways and Z up, pitch in degrees (-90 = gripper pointing straight down).
Hiwonder's default link lengths (13, 13, 13, 15 cm) are generic; measure the delivered arm and set them in the config.
"""
from dataclasses import dataclass
from math import acos, atan2, cos, degrees, hypot, isfinite, radians, sin, sqrt

ARM_JOINTS = ("base", "shoulder", "elbow", "wrist")
PULSES_PER_DEG = 1000.0 / 240.0

# One set of gripper-tip control settings for the PC teleop (recording, config_spiderpi_teleop.py) and the KIT5 boot
# pad's XYZ mode on the Pi (kit5_pad_service.py), so practising without a PC feels the same as recording.
# linear_speed 9 cm/s = the value used on the kit since 15/11 (TELEOP_EXTRA). Change it here, not in one copy.
TELEOP_DEFAULTS = dict(
    linear_speed=9.0, slow_factor=0.25, gripper_speed=500.0, deadzone=0.15,
    workspace={"x": [-20.0, 20.0], "y": [4.0, 38.0], "z": [-10.0, 40.0]},
    tilt_range=[-90.0, -10.0], pitch_speed=30.0,
    pitch_schedule=[22.0, 33.0, -35.0], pitch_tau_s=0.3,
    axes={"x": [0, 1], "y": [1, -1], "z": [3, -1]}, pitch_axis=[2, 1], tilt_up_button=0, tilt_down_button=2,
    link_lengths=[13.0, 13.0, 13.0, 15.0],
)


@dataclass(frozen=True)
class ArmGeometry:
    l1: float = 13.0  # base centre to shoulder axis (servo 22), cm
    l2: float = 13.0  # shoulder to elbow (servo 23)
    l3: float = 13.0  # elbow to wrist (servo 24)
    l4: float = 15.0  # wrist axis to gripper tip


def angles_to_pulses(t21, t22, t23, t24):
    """Joint angles (deg, Hiwonder convention) -> servo pulses, or None outside Hiwonder's accepted servo ranges."""
    s24 = t24 * PULSES_PER_DEG + 500.0
    s23 = 500.0 - t23 * PULSES_PER_DEG
    s22 = 500.0 - (90.0 - t22) * PULSES_PER_DEG
    s21 = (30.0 + t21) * PULSES_PER_DEG if t21 >= -120.0 else (390.0 + t21) * PULSES_PER_DEG
    if not (60.0 <= s24 <= 1000.0 and 0.0 <= s23 <= 1000.0 and 125.0 <= s22 <= 875.0 and 0.0 <= s21 <= 1000.0):
        return None
    return {"base": s21, "shoulder": s22, "elbow": s23, "wrist": s24}


def pulses_to_angles(pulses):
    return (pulses["base"] / PULSES_PER_DEG - 30.0,
            90.0 + (pulses["shoulder"] - 500.0) / PULSES_PER_DEG,
            (500.0 - pulses["elbow"]) / PULSES_PER_DEG,
            (pulses["wrist"] - 500.0) / PULSES_PER_DEG)


def forward(pulses, geo: ArmGeometry = ArmGeometry()):
    """Servo pulses -> (x, y, z, pitch) of the gripper tip."""
    t21, t22, t23, t24 = pulses_to_angles(pulses)
    a3 = t22 - t23
    pitch = a3 + t24
    r = geo.l2 * cos(radians(t22)) + geo.l3 * cos(radians(a3)) + geo.l4 * cos(radians(pitch))
    z = geo.l1 + geo.l2 * sin(radians(t22)) + geo.l3 * sin(radians(a3)) + geo.l4 * sin(radians(pitch))
    return r * cos(radians(t21)), r * sin(radians(t21)), z, pitch


def _solve(x, y, z, pitch, geo):
    """Hiwonder IK.getRotationAngle for one pitch; returns joint angles (deg) or None."""
    t21 = degrees(atan2(y, x))
    p_o = sqrt(x * x + y * y)
    af = p_o - geo.l4 * cos(radians(pitch))
    cf = z - geo.l1 - geo.l4 * sin(radians(pitch))
    ac = sqrt(af * af + cf * cf)
    epsilon = 1e-9
    if cf < -geo.l1 - epsilon or ac > geo.l2 + geo.l3 + epsilon or ac == 0.0:
        return None
    cos_abc = -(ac * ac - geo.l2 ** 2 - geo.l3 ** 2) / (2 * geo.l2 * geo.l3)
    cos_bac = (ac * ac + geo.l2 ** 2 - geo.l3 ** 2) / (2 * geo.l2 * ac)
    if abs(cos_abc) > 1 + epsilon or abs(cos_bac) > 1 + epsilon:
        return None
    t23 = 180.0 - degrees(acos(max(-1., min(1., cos_abc))))
    t22 = degrees(atan2(cf, af) + acos(max(-1., min(1., cos_bac))))
    return t21, t22, t23, pitch - t22 + t23


def inverse(x, y, z, pitch=-90.0, pitch_range=(-90.0, 0.0), geo: ArmGeometry = ArmGeometry(), step=1.0):
    """Pulses that put the gripper tip at (x, y, z), using the reachable pitch closest to `pitch`.

    Same search as Hiwonder ArmIK.setPitchRangeMoving: walk from `pitch` towards both ends of `pitch_range`
    in `step`-degree increments and keep the solution whose pitch is nearest the requested one. None if unreachable.
    """
    lo, hi = min(pitch_range), max(pitch_range)
    n = int(max(pitch - lo, hi - pitch) / step) + 1
    for k in range(n):
        for candidate in (pitch - k * step, pitch + k * step):
            if lo <= candidate <= hi:
                angles = _solve(x, y, z, candidate, geo)
                pulses = angles and angles_to_pulses(*angles)
                if pulses:
                    return pulses
    return None


class CartesianIntegrator:
    """Holds the commanded gripper-tip position and gripper pulse; moves them at bounded speed.

    Each step tries the full move; if that point is unreachable it tries each axis on its own, so the tip slides
    along the edge of the workspace instead of freezing. Moves are clamped to the workspace box; targets that are
    unreachable or outside the joint limits are refused and the previous target is kept.
    """

    def __init__(self, start_xyz, start_gripper, limits, workspace, geo=ArmGeometry(), pitch=-90.0,
                 pitch_range=(-90.0, 0.0), linear_speed=6.0, gripper_speed=500.0, slow_factor=0.3, start_pulses=None,
                 tilt_range=None, pitch_speed=30.0, pitch_schedule=None, pitch_tau=0.3):
        """start_pulses (joint -> pulse, all five joints) overrides start_xyz/start_gripper so teleop starts exactly
        at the robot's home pose; pick one with the gripper pointing down or the first move turns the wrist."""
        self.limits = {j: (float(limits[j][0]), float(limits[j][1])) for j in (*ARM_JOINTS, "gripper")}
        self.workspace = {axis: (float(workspace[axis][0]), float(workspace[axis][1])) for axis in "xyz"}
        self.geo, self.pitch, self.pitch_range = geo, pitch, tuple(pitch_range)
        # Operator tilt (rates["pitch"]): the tip stays put and the gripper rotates about it within tilt_range.
        # With a fixed (locked) pitch the arm cannot reach far: KIT5 2026-11-15, the tray stayed out of reach.
        self.start_pitch, self.pitch_locked = pitch, self.pitch_range[0] == self.pitch_range[1]
        self.tilt_range = tuple(sorted(tilt_range)) if tilt_range else None
        self.pitch_speed = pitch_speed
        # Pitch from the radial distance r of the tip (KIT5 b/b2 datasets 15/11: pitch followed r, corr 0.7-0.9;
        # far reach needed -26..-50 deg, near picks stayed near -80). (r_near, r_far, pitch_far): start pitch up to
        # r_near (so HOME itself does not move), linear to pitch_far at r_far. Y/A add an offset (reset at HOME);
        # the pitch follows the target through a first-order filter (pitch_tau s) so shoulder/elbow are not jerked.
        self.pitch_schedule = tuple(pitch_schedule) if pitch_schedule and tilt_range else None
        self.pitch_tau, self.pitch_offset = pitch_tau, 0.0
        self.linear_speed, self.gripper_speed, self.slow_factor = linear_speed, gripper_speed, slow_factor
        if start_pulses:
            self.start_joints = {j: float(start_pulses[j]) for j in ARM_JOINTS}
            if any(not (self.limits[j][0] <= v <= self.limits[j][1]) for j, v in self.start_joints.items()):
                raise ValueError(f"start_pulses {dict(start_pulses)} are outside the joint limits")
            self.start_xyz = forward(self.start_joints, geo)[:3]
            self.start_gripper = float(start_pulses["gripper"])
        else:
            self.start_xyz = tuple(float(v) for v in start_xyz)
            self.start_gripper = float(start_gripper)
            self.start_joints = self._joints_for(self.start_xyz)
            if self.start_joints is None:
                raise ValueError(f"start_xyz {self.start_xyz} is unreachable with geometry {geo} or outside limits")
        self.reset()

    def _within_limits(self, pulses):
        return pulses is not None and all(self.limits[j][0] <= pulses[j] <= self.limits[j][1] for j in ARM_JOINTS)

    def _joints_for(self, xyz, relax=False):
        if any(not (self.workspace[a][0] <= v <= self.workspace[a][1]) for a, v in zip("xyz", xyz)):
            return None
        pulses = inverse(*xyz, pitch=self.pitch, pitch_range=self.pitch_range, geo=self.geo)
        if self._within_limits(pulses):
            return pulses
        if relax and self.pitch_locked and self.tilt_range:
            # KIT5 2026-11-15: with the pitch locked the wrist sat at its calibrated limit (49) and every step was
            # refused, so the arm froze. Take the nearest pitch in tilt_range whose solution respects the joint limits.
            lo, hi = self.tilt_range
            for k in range(1, int(hi - lo) + 1):
                for candidate in (self.pitch - k, self.pitch + k):
                    if lo <= candidate <= hi:
                        pulses = inverse(*xyz, pitch=candidate, pitch_range=(candidate, candidate), geo=self.geo)
                        if self._within_limits(pulses):
                            self._set_pitch(candidate)
                            return pulses
        return None

    def _set_pitch(self, pitch):
        self.pitch = pitch
        if self.pitch_locked:
            self.pitch_range = (pitch, pitch)

    def scheduled_pitch(self, r):
        r_near, r_far, pitch_far = self.pitch_schedule
        if r <= r_near:
            return self.start_pitch
        if r >= r_far:
            return pitch_far
        return self.start_pitch + (pitch_far - self.start_pitch) * (r - r_near) / (r_far - r_near)

    def _try_pitch(self, new):
        old = self.pitch
        self._set_pitch(new)
        joints = self._joints_for(self.xyz)
        if joints is None:
            self._set_pitch(old)  # unreachable at that tilt: keep the previous orientation
            return False
        self.joints = joints
        return True

    def _schedule_step(self, tilt, dt, scale):
        lo, hi = self.tilt_range
        base = self.scheduled_pitch(hypot(self.xyz[0], self.xyz[1]))
        if tilt:
            self.pitch_offset = min(max(self.pitch_offset + tilt * self.pitch_speed * scale * dt, lo - base), hi - base)
        desired = min(max(base + self.pitch_offset, lo), hi)
        gap = desired - self.pitch
        if abs(gap) < 1e-9:
            return
        # Snap the last half degree: endless tiny retargets would keep the servos hunting.
        alpha = 1.0 if self.pitch_tau <= 0 else min(1.0, dt / self.pitch_tau)
        new = desired if abs(gap) <= 0.5 else self.pitch + gap * alpha
        self._try_pitch(new)

    def reset(self):
        self.pitch_offset = 0.0
        self._set_pitch(self.start_pitch)
        self.xyz = self.start_xyz
        self.joints = dict(self.start_joints)
        lo, hi = self.limits["gripper"]
        self.gripper = min(max(self.start_gripper, lo), hi)

    def step(self, rates: dict[str, float], dt: float, slow: bool = False) -> dict[str, float]:
        """rates: x, y, z, gripper in [-1, 1] (gripper +1 = close). Returns '<joint>.pos' pulse targets."""
        dt = min(max(dt, 0.0), 0.2)  # a stalled loop must not turn into a jump
        scale = self.slow_factor if slow else 1.0
        delta = [max(-1.0, min(1.0, rates.get(a, 0.0))) * self.linear_speed * scale * dt for a in "xyz"]
        if any(delta):
            box = [self.workspace[a] for a in "xyz"]
            clamp = lambda xyz: [min(max(v, lo), hi) for v, (lo, hi) in zip(xyz, box)]  # noqa: E731
            candidates = [clamp([v + d for v, d in zip(self.xyz, delta)])]
            candidates += [clamp([v + (d if i == k else 0.0) for i, (v, d) in enumerate(zip(self.xyz, delta))])
                           for k in range(3) if delta[k]]
            for xyz in candidates:
                joints = self._joints_for(xyz, relax=True)
                if joints is not None:
                    self.xyz, self.joints = tuple(xyz), joints
                    break
        tilt = max(-1.0, min(1.0, rates.get("pitch", 0.0)))
        if self.pitch_schedule:
            self._schedule_step(tilt, dt, scale)
        elif tilt and self.tilt_range:
            old = self.pitch
            new = min(max(old + tilt * self.pitch_speed * scale * dt, self.tilt_range[0]), self.tilt_range[1])
            if new != old:
                self._try_pitch(new)
        lo, hi = self.limits["gripper"]
        grip = max(-1.0, min(1.0, rates.get("gripper", 0.0)))
        self.gripper = min(max(self.gripper + grip * self.gripper_speed * scale * dt, lo), hi)
        action = {f"{j}.pos": round(self.joints[j], 1) for j in ARM_JOINTS}
        action["gripper.pos"] = round(self.gripper, 1)
        return action


def validate_cartesian_home(home, limits=None, defaults=None):
    """Require a reachable HOME that stays still under the actual neutral XYZ control path.

    A fixed radial cutoff would also reject stable far HOMEs whose pitch already
    matches the schedule. Simulate the shared defaults instead of assuming that
    every IK-round-tripping pose is a neutral teleop starting pose.
    """
    d = TELEOP_DEFAULTS if defaults is None else defaults
    names = (*ARM_JOINTS, 'gripper')
    if set(home) != set(names) or any(isinstance(home[j], bool) or not isfinite(home[j]) for j in names):
        raise ValueError('HOME needs five finite arm positions')
    limits = limits or {j: (0, 1000) for j in names}
    if any(not limits[j][0] <= home[j] <= limits[j][1] for j in names):
        raise ValueError('HOME outside measured joint limits')
    geo = ArmGeometry(*d['link_lengths'])
    x, y, z, pitch = forward(home, geo)
    solved = inverse(x, y, z, pitch=pitch, pitch_range=(pitch, pitch), geo=geo)
    if solved is None or max(abs(solved[j]-home[j]) for j in ARM_JOINTS) > 2:
        raise ValueError('HOME does not round-trip through XYZ IK')
    if any(not d['workspace'][a][0] <= v <= d['workspace'][a][1] for a,v in zip('xyz',(x,y,z))):
        raise ValueError('HOME outside XYZ model workspace')
    if not min(d['tilt_range'])-1e-6 <= pitch <= max(d['tilt_range'])+1e-6:
        raise ValueError('HOME pitch outside TELEOP_DEFAULTS tilt_range')
    cart = CartesianIntegrator(None, None, limits, d['workspace'], geo=geo, pitch=pitch,
        pitch_range=(pitch,pitch), start_pulses=home, tilt_range=d['tilt_range'],
        pitch_schedule=d['pitch_schedule'], pitch_tau=d['pitch_tau_s'])
    drift = 0.
    for _ in range(30):
        action = cart.step({}, 1/15)
        drift = max(drift, max(abs(action[j+'.pos']-home[j]) for j in names))
    if drift > 2:
        raise ValueError(f'HOME drifts {drift:.1f} pulses under neutral XYZ controls; choose a stable pose or update shared TELEOP_DEFAULTS')
    return dict(x=x,y=y,z=z,pitch=pitch,neutral_drift_pulses=drift)
