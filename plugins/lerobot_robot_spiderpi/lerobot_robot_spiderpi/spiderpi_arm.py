import logging
from functools import cached_property

from lerobot.cameras import make_cameras_from_configs
from lerobot.robots import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .config_spiderpi_arm import SpiderPiArmConfig
from .hardware import (JOINTS, MOCK_LIMITS, ArmBus, ArmController, SyntheticCamera, calibrate_ranges, feature,
                       stand_up)

logger = logging.getLogger(__name__)


class SpiderPiArm(Robot):
    """SpiderPi Pro 5-DOF arm (bus servos 21-25) with absolute pulse targets, like so101_follower."""

    config_class = SpiderPiArmConfig
    name = "spiderpi_arm"

    def __init__(self, config: SpiderPiArmConfig):
        super().__init__(config)
        self.config = config
        self.bus = ArmBus(config.port, config.sdk_path, config.mock, config.num_read_retries)
        self.arm = ArmController(self.bus, limits=self._limits(), home=config.home,
                                 max_relative=config.max_relative_target, move_time_s=config.move_time_s)
        self.cameras = {} if config.mock else make_cameras_from_configs(config.cameras)
        self.synthetic = {name: SyntheticCamera(cam.width, cam.height) for name, cam in config.cameras.items()}

    def _limits(self):
        if self.calibration:
            return {j: (self.calibration[j].range_min, self.calibration[j].range_max) for j in JOINTS}
        return dict(MOCK_LIMITS) if self.config.mock else None

    @cached_property
    def _motors_ft(self) -> dict[str, type]:
        return {feature(j): float for j in JOINTS}

    @cached_property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {name: (cam.height, cam.width, 3) for name, cam in self.config.cameras.items()}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return self.bus.connected and all(cam.is_connected for cam in self.cameras.values())

    @property
    def is_calibrated(self) -> bool:
        return self.config.mock or all(j in self.calibration for j in JOINTS)

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        if not self.is_calibrated and calibrate:
            self.calibrate()
        for cam in self.cameras.values():
            cam.connect()
        if self.arm.limits is None:
            # lerobot-calibrate connects with calibrate=False, then calls calibrate() itself.
            logger.warning("%s is not calibrated: motion is disabled until calibrate() runs", self)
        else:
            self.configure()
        logger.info("%s connected", self)

    def calibrate(self) -> None:
        if self.config.mock:
            return
        calibrate_ranges(self.bus, self.calibration_fpath)
        self._load_calibration()
        self.arm.limits = self._limits()

    def configure(self) -> None:
        if self.arm.limits is None:
            raise RuntimeError("No calibrated limits")
        if self.config.stand_on_connect:
            stand_up(self.bus.board)
        if self.config.go_home_on_connect:
            self.arm.go_home(self.config.home_time_s)
        else:
            self.arm.observe()

    @check_if_not_connected
    def get_observation(self) -> dict:
        present = self.arm.observe()
        obs = {feature(j): present[j] for j in JOINTS}
        if self.config.mock:
            for name, cam in self.synthetic.items():
                obs[name] = cam.render(present)
        else:
            for name, cam in self.cameras.items():
                obs[name] = cam.async_read()
        return obs

    @check_if_not_connected
    def send_action(self, action: dict) -> dict:
        goals = self.arm.send({j: action[feature(j)] for j in JOINTS})
        return {feature(j): float(goals[j]) for j in JOINTS}

    @check_if_not_connected
    def disconnect(self) -> None:
        try:
            self.arm.hold()  # hold current pose; torque stays on so the arm does not drop
        finally:
            self.bus.close()
            for cam in self.cameras.values():
                cam.disconnect()
        logger.info("%s disconnected", self)
