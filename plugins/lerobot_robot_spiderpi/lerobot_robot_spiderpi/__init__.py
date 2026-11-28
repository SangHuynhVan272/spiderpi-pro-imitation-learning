"""LeRobot plugin for the Hiwonder SpiderPi Pro arm (servos 21-25).

On the robot's Pi only `hardware` and `host` are needed; LeRobot is optional there.
"""
try:
    from .config_spiderpi_arm import SpiderPiArmClientConfig, SpiderPiArmConfig
    from .spiderpi_arm import SpiderPiArm
    from .spiderpi_arm_client import SpiderPiArmClient
except ImportError as error:  # host-only install without LeRobot
    if not (error.name or "").startswith(("lerobot", "zmq")):
        raise
