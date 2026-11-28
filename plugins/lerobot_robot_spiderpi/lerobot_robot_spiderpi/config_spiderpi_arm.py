from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots import RobotConfig

from .hardware import LOOK_DOWN_HOME


def spiderpi_cameras() -> dict[str, CameraConfig]:
    # Camera on the SpiderPi Pro (USB, /dev/video0 on the Pi). Add a fixed USB webcam as "front" if available.
    return {"arm": OpenCVCameraConfig(index_or_path=0, fps=30, width=640, height=480)}


@RobotConfig.register_subclass("spiderpi_arm")
@dataclass
class SpiderPiArmConfig(RobotConfig):
    """Run LeRobot directly on the robot's Pi (needs Python 3.12 + LeRobot there), or `mock=True` anywhere."""

    port: str = "/dev/ttyAMA0"
    sdk_path: str | None = None  # folder that contains common/ros_robot_controller_sdk.py on the Pi image
    mock: bool = False
    cameras: dict[str, CameraConfig] = field(default_factory=spiderpi_cameras)
    move_time_s: float = 0.1  # servo interpolation time per command; keep close to 1/fps
    max_relative_target: float | None = 40.0  # max pulses per command (1 pulse = 0.24 deg)
    home: dict[str, int] = field(default_factory=lambda: dict(LOOK_DOWN_HOME))  # task start (look-down) pose
    go_home_on_connect: bool = True
    stand_on_connect: bool = True  # Hiwonder standing posture for the six legs (skipped on the mock board)
    home_time_s: float = 2.0
    num_read_retries: int = 3


@RobotConfig.register_subclass("spiderpi_arm_client")
@dataclass
class SpiderPiArmClientConfig(RobotConfig):
    """PC side of the LeKiwi-style split: `python -m lerobot_robot_spiderpi.host` runs on the robot's Pi."""

    remote_ip: str = "spiderpi.local"
    port_zmq_cmd: int = 5555
    port_zmq_observations: int = 5556
    # Only names and shapes are used on the client; they must match the host's camera settings.
    cameras: dict[str, CameraConfig] = field(default_factory=spiderpi_cameras)
    polling_timeout_ms: int = 100
    connect_timeout_s: int = 10
    max_observation_age_s: float = 0.5
    action_timeout_s: float = 1.0  # wait for host acknowledgement: dataset stores the targets actually sent
    # Rollout only (lerobot-rollout via kit5_arm_act/eval/rollout_trial.py), never recording: do not block the
    # control tick on the host's 30 Hz loop. get_observation returns the newest frame already received when it is
    # younger than fresh_observation_s (else it waits as usual); send_action sends and returns the commanded target,
    # and the host acknowledgement is checked on later calls (no ack for action_timeout_s -> error). Stale/silent
    # host, COOLING and host faults (B, pad lost, 82 C) still raise exactly as in the default mode.
    pipelined: bool = False
    fresh_observation_s: float = 0.05
    expected_setup_file: str | None = None  # bind this client to HOME/stance/calibration/camera before sending actions
    # KIT5 walk task (opt-in, host --gait): action and state gain gait.vx, gait.vy, gait.wz after the five joints.
    gait: bool = False
