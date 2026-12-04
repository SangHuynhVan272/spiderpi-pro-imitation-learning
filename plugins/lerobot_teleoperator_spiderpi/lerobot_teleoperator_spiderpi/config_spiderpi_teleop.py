from dataclasses import dataclass, field

from lerobot.teleoperators import TeleoperatorConfig

from .arm_ik import TELEOP_DEFAULTS as D  # shared with the KIT5 boot pad XYZ mode (same feel without a PC)

JOINTS = ("base", "shoulder", "elbow", "wrist", "gripper")
# Same start pose as Hiwonder joystick.py and lerobot_robot_spiderpi; gripper 200 = open, 700 = closed.
DEFAULT_HOME = {"base": 500, "shoulder": 705, "elbow": 90, "wrist": 330, "gripper": 700}
DEFAULT_LIMITS = {"base": [0, 1000], "shoulder": [0, 1000], "elbow": [0, 1000],
                  "wrist": [0, 1000], "gripper": [200, 700]}


@dataclass(kw_only=True)
class SpiderPiTeleopConfig(TeleoperatorConfig):
    home: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_HOME))
    # Copy of the robot calibration JSON; recommended so targets never leave the measured ranges.
    limits_file: str | None = None
    speed: float = 150.0  # pulses per second while a key/stick is held (1 pulse = 0.24 deg)
    gripper_speed: float = 500.0


@TeleoperatorConfig.register_subclass("spiderpi_keyboard")
@dataclass
class SpiderPiKeyboardConfig(SpiderPiTeleopConfig):
    # joint -> [decrease key, increase key]. Avoid n/r/q and arrows: lerobot-record uses them.
    keys: dict[str, list[str]] = field(default_factory=lambda: {
        "base": ["a", "d"], "shoulder": ["s", "w"], "elbow": ["k", "i"],
        "wrist": ["j", "l"], "gripper": ["o", "c"]})  # o = open (toward 200), c = close
    home_key: str = "h"


@TeleoperatorConfig.register_subclass("spiderpi_scripted")
@dataclass
class SpiderPiScriptedConfig(SpiderPiTeleopConfig):
    """Replays waypoints in a loop: pipeline smoke tests and the 'calibrated motion' video, not demonstrations."""

    # Each waypoint: joint -> pulse, reached linearly in `segment_s` seconds.
    waypoints: list[dict[str, int]] = field(default_factory=lambda: [
        {"base": 500, "shoulder": 705, "elbow": 90, "wrist": 330, "gripper": 300},
        {"base": 600, "shoulder": 560, "elbow": 200, "wrist": 400, "gripper": 300},
        {"base": 600, "shoulder": 560, "elbow": 200, "wrist": 400, "gripper": 650},
        {"base": 400, "shoulder": 650, "elbow": 150, "wrist": 350, "gripper": 650},
        {"base": 400, "shoulder": 650, "elbow": 150, "wrist": 350, "gripper": 300},
    ])
    segment_s: float = 2.0


@TeleoperatorConfig.register_subclass("spiderpi_gamepad")
@dataclass
class SpiderPiGamepadConfig(SpiderPiTeleopConfig):
    """Gamepad on the PC (pygame). Default mode "cartesian": sticks move the gripper tip, gripper pointing down.

    Axis/button numbers default to the Hiwonder wireless (PS2-style) handle used in joystick.py
    (L1=6, R1=7, L2=8, R2=9, SELECT=10, START=11; left stick axes 0/1, right stick axes 2/3). Check yours with
    `python -m lerobot_teleoperator_spiderpi.probe_gamepad`.
    """

    joystick_index: int = 0
    remote_ip: str | None = None  # set to Pi IP to keep USB receiver on Pi (no pygame needed on PC)
    port_zmq_gamepad: int = 5557
    input_timeout_s: float = 0.35
    button_profile: str = "manual"  # manual preserves fields below; auto/shanwan/default match Pi joystick.py
    stop_button: int = 1  # B (right face button), same index in both vendor maps
    stop_hold_s: float = 0.5  # B must be held this long to stop (a brief brush stopped KIT5 recordings on 15/11)
    mode: str = "cartesian"  # "cartesian" (gripper tip) or "joint" (one joint per stick axis, fallback)
    # Cartesian: x = sideways, y = forward, z = up (cm); value = [axis index, sign].
    axes: dict[str, list[int]] = field(default_factory=lambda: {k: list(v) for k, v in D["axes"].items()})
    # Joint mode only: joint -> [axis index, sign].
    joint_axes: dict[str, list[int]] = field(default_factory=lambda: {
        "base": [0, 1], "shoulder": [1, -1], "elbow": [3, -1], "wrist": [2, 1]})
    gripper_open_button: int = 7  # R1
    gripper_close_button: int = 9  # R2
    slow_button: int = 6  # L1, hold for fine positioning
    home_button: int = 11  # START, back to the look-down start pose
    # Episode buttons, active when recording through `python -m lerobot_teleoperator_spiderpi.record`
    # Outside recording these buttons do not home or create data.
    done_button: int = 10  # SELECT: end the episode (saved) / end the reset and start the next episode
    redo_button: int = 3  # X, left face button: drop this episode and record it again
    deadzone: float = D["deadzone"]
    # Cartesian kinematics (Hiwonder arm_ik convention, cm / deg). Measure the delivered arm and update.
    link_lengths: list[float] = field(default_factory=lambda: list(D["link_lengths"]))
    # Start pose. Prefer start_pulses = the host's --home pose (same five pulses, from kit_check.py --pose) so teleop
    # and robot start identically; otherwise start_xyz (cm) + start_gripper are used.
    start_pulses: dict[str, int] | None = None
    preserve_home_pitch: bool = True  # keep operator-selected HOME orientation, including after START
    start_xyz: list[float] = field(default_factory=lambda: [0.0, 15.0, 10.0])  # = host's default look-down pose
    start_gripper: int = 200  # open
    pitch: float = -90.0  # preferred gripper pitch; -90 = pointing down
    pitch_range: list[float] = field(default_factory=lambda: [-90.0, 0.0])  # allowed when -90 is unreachable
    # Gripper tilt from the right stick left/right (axis 2 is unused in cartesian mode): the tip stays and the
    # gripper rotates about it, -90 = pointing down, 0 = horizontal. Tilting forward reaches further.
    pitch_axis: list[int] = field(default_factory=lambda: list(D["pitch_axis"]))  # right = tilt toward horizontal
    tilt_range: list[float] = field(default_factory=lambda: list(D["tilt_range"]))
    pitch_speed: float = D["pitch_speed"]  # deg/s at full stick (L1 slows it too)
    # Two pad buttons do the same (operator request 2026-11-15). KIT5 probe 2026-11-15: Y = 0 (top), B = 1 (right),
    # A = 2 (bottom), X = 3 (left), PlayStation-style numbering. -1 disables a button.
    tilt_up_button: int = D["tilt_up_button"]  # Y: tilt toward horizontal (reach further)
    tilt_down_button: int = D["tilt_down_button"]  # A: tilt back toward pointing down
    # Pitch scheduled from the tip's radial distance r (cm): HOME pitch up to r_near, linear to pitch_far at r_far
    # (from the KIT5 15/11 datasets: far reach used -26..-50 deg, near picks ~-80). Y/A/right stick add an offset,
    # reset at HOME; the pitch follows through a pitch_tau_s low-pass. Off = pitch only from Y/A (and auto-relax).
    pitch_schedule_enabled: bool = True
    pitch_schedule: list[float] = field(default_factory=lambda: list(D["pitch_schedule"]))  # [r_near, r_far, p_far]
    pitch_tau_s: float = D["pitch_tau_s"]
    # Box the tip may move in (cm); tune so it covers the block zone and tray but not the robot body or table.
    workspace: dict[str, list[float]] = field(default_factory=lambda: {k: list(v) for k, v in D["workspace"].items()})
    linear_speed: float = D["linear_speed"]  # cm/s at full stick
    slow_factor: float = D["slow_factor"]
    # KIT5 walk task (opt-in): MODE toggles legs (mode 1, 1 beep) <-> arm (mode 2, 2 beeps). Legs mode uses seven
    # buttons only: D-pad = forward / back / side steps, L2 / R2 = turn, L1 held = fine steps; the arm holds its target
    # and the sticks, R1, Y and A do nothing. START = arm to HOME in both modes (the recorder starts an episode on it).
    # SELECT / X / B keep their recorder meaning in both modes.
    gait: bool = False
    mode_button: int = 12  # MODE on the USB WirelessGamepad (05_teleop.sh --probe, 2026-11-15)
    start_mode: str = "legs"  # every episode starts walking
    turn_left_button: int | None = None  # None = L2 of the detected pad (default 6, ShanWan 8)
    turn_right_button: int | None = None  # None = R2 of the detected pad (default 7, ShanWan 9)
    # KIT5 carry task (20/11, opt-in, needs gait): grasp standing, walk ~60 cm, release into a basket. "carry":
    # every episode opens in ARM mode; START while recording in arm mode ramps the arm to HOME at carry_home_speed
    # KEEPING the gripper value (the block stays gripped), then switches to legs (1 beep); the ramp is recorded.
    # In legs mode R1 opens the gripper (latched: one press opens fully at gripper_speed, recorded) and START does
    # not touch the arm. "walk" (default) = the walk v1 flow above, unchanged.
    task_flow: str = "walk"
    carry_home_speed: float = 300.0  # pulses/s of the joint with the longest way to HOME
    # Carry legs mode turns with the RIGHT stick pushed sideways, not L2/R2 (operator 20/11: R2 "turn right" sits next
    # to R1 "release"): left = turn left, right = turn right, past stick_turn_threshold. The right stick's up/down
    # (Z in arm mode) and the left stick do nothing in legs mode; L2/R2 neither. L1 still makes the turn fine (2.5 deg).
    turn_axis: list[int] = field(default_factory=lambda: [2, 1])  # [axis, sign]: + = pushed right = turn right
    stick_turn_threshold: float = 0.5
