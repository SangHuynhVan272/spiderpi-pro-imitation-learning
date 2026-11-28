"""PC side of the SpiderPi arm, following lerobot.robots.lekiwi.lekiwi_client (Apache-2.0, Hugging Face)."""
import json
import logging
import time
import uuid
from functools import cached_property

import cv2
import numpy as np
from lerobot.robots import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError

from .config_spiderpi_arm import SpiderPiArmClientConfig
from .gait import GAIT_KEYS
from .hardware import JOINTS, feature

logger = logging.getLogger(__name__)


class SpiderPiArmClient(Robot):
    config_class = SpiderPiArmClientConfig
    name = "spiderpi_arm_client"

    def __init__(self, config: SpiderPiArmClientConfig):
        import zmq

        self._zmq = zmq
        super().__init__(config)
        self.config = config
        # lerobot-record sizes its image writer with len(robot.cameras); frames arrive from the host.
        self.cameras = dict(config.cameras)
        self.context = self.cmd_socket = self.obs_socket = None
        self.last_state, self.last_frames, self.last_time = None, {}, 0.0
        self._connected = False
        self.command_prefix, self.command_number = uuid.uuid4().hex, 0
        self.last_header = {}
        self.last_ack = (None, None)  # (command_id, sent) of the newest acknowledged command seen in any frame
        # Only the KIT5 recorder handles the host's COOLING flow (discard, wait, READY). Anything else (lr rollout,
        # teleoperate) stops with an error when the host starts cooling: its actions are not applied anyway.
        self.cooling_aware = False
        # Pipelined (rollout-only) mode: command numbers sent/acknowledged and when the oldest unacknowledged one left.
        self.acked_number, self.unacked_since = 0, None
        self.last_observation_age = None
        # min(PC receive wall time - host stamp) seen so far: the clock offset plus the smallest transport delay, so
        # (now - host stamp) - offset estimates how old a frame is without synchronised PC/Pi clocks.
        self.clock_offset = None
        self.expected_setup = None
        if config.expected_setup_file:
            from .setup_contract import read_manifest
            self.expected_setup = read_manifest(config.expected_setup_file)

    @cached_property
    def _motors_ft(self) -> dict[str, type]:
        names = [feature(j) for j in JOINTS] + (list(GAIT_KEYS) if getattr(self.config, "gait", False) else [])
        return {name: float for name in names}

    def _gait_keys(self):
        return GAIT_KEYS if getattr(self.config, "gait", False) else ()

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
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True  # calibration lives on the host (python -m lerobot_robot_spiderpi.host --calibrate)

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        zmq = self._zmq
        self.context = zmq.Context()
        self.cmd_socket = self.context.socket(zmq.PUSH)
        self.cmd_socket.setsockopt(zmq.CONFLATE, 1)
        self.cmd_socket.connect(f"tcp://{self.config.remote_ip}:{self.config.port_zmq_cmd}")
        self.obs_socket = self.context.socket(zmq.PULL)
        self.obs_socket.setsockopt(zmq.RCVHWM, 2)
        self.obs_socket.connect(f"tcp://{self.config.remote_ip}:{self.config.port_zmq_observations}")
        try:
            if not self._receive(self.config.connect_timeout_s * 1000):
                raise DeviceNotConnectedError(
                    f"No observation from SpiderPi host at {self.config.remote_ip} within {self.config.connect_timeout_s}s")
        except BaseException:
            self.disconnect_sockets()
            raise
        self._connected = True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def _receive(self, timeout_ms) -> bool:
        zmq = self._zmq
        if not self.obs_socket.poll(timeout_ms, zmq.POLLIN):
            return False
        message = None
        while True:
            try:
                message = self.obs_socket.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
            # The host stamps a command's acknowledgement on ONE frame only. When several frames are drained at
            # once (a TCP backlog after an idle pause, live 17/11), keep that acknowledgement even if a newer frame
            # without it is the one used for the observation.
            batch_header = json.loads(message[0])
            if batch_header.get("_fault"):  # a stop signal on any drained frame, not only the newest one
                self.last_header = batch_header
                raise DeviceNotConnectedError(f"SpiderPi host stopped: {batch_header['_fault']}")
            if batch_header.get("_command_id") is not None and batch_header.get("_sent") is not None:
                self.last_ack = (batch_header["_command_id"], batch_header["_sent"])
                self._note_ack(batch_header)
        if message is None:
            return False
        header = batch_header
        if getattr(self,'expected_setup',None) is not None:
            from .setup_contract import match_runtime
            match_runtime(self.expected_setup, header.get('_setup'))
        if header.get("_fault"):
            raise DeviceNotConnectedError(f"SpiderPi host stopped: {header['_fault']}")
        names = header["_cams"]
        expected = set(self._cameras_ft)
        if set(names) != expected:
            raise ValueError(f"Host cameras {names} do not match client config {sorted(expected)}")
        frames = {}
        for name, jpeg in zip(names, message[1:], strict=True):
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
            if image is None or image.shape != self._cameras_ft[name]:
                raise ValueError(f"Camera {name}: got {None if image is None else image.shape}, "
                                 f"expected {self._cameras_ft[name]}; match --width/--height on the host")
            frames[name] = image
        self.last_state = {feature(j): float(header[feature(j)]) for j in JOINTS}
        for key in self._gait_keys():  # what the legs are doing now (host --gait)
            self.last_state[key] = float(header.get(key, 0.0))
        self.last_frames, self.last_time = frames, time.monotonic()
        self.last_header = header
        if header.get("_host_time") is not None:
            offset = time.time() - float(header["_host_time"])
            self.clock_offset = offset if self.clock_offset is None else min(self.clock_offset, offset)
        self._note_ack(header)
        return True

    def _note_ack(self, header) -> None:
        """Pipelined mode: the host echoes the id of the last command it applied (or, in COOLING, acknowledged)."""
        prefix, _, number = str(header.get("_command_id") or "").rpartition(":")
        if prefix == self.command_prefix and number.isdigit() and header.get("_sent") is not None:
            if int(number) > self.acked_number:
                self.acked_number = int(number)
                if self.acked_number >= self.command_number:
                    self.unacked_since = None
                else:  # a newer command is still in flight: its clock starts now
                    self.unacked_since = time.monotonic()

    def _stop_if_cooling(self):
        if self.host_state != "ok" and not self.cooling_aware:
            raise DeviceNotConnectedError(
                f"SpiderPi host COOLING ({self.last_header.get('_hottest')}): the arm is going to its rest pose and the "
                "robot sits down; actions are ignored and this run stops. The host stands up and goes HOME by itself "
                "when cool; start a new run then.")

    @check_if_not_connected
    def get_observation(self) -> dict:
        if self.config.pipelined:
            # Take the newest frame already received; wait only while it is older than fresh_observation_s. Frames
            # queued during a pause (model warm-up) are skipped here instead of being fed to the policy one by one.
            self._receive(0)
            deadline = time.monotonic() + self.config.max_observation_age_s
            while self.observation_lag() > self.config.fresh_observation_s and time.monotonic() < deadline:
                self._receive(self.config.polling_timeout_ms)
            self._check_ack_deadline()
            lag = self.observation_lag()
            if lag > self.config.max_observation_age_s:
                self._stop_if_cooling()
                raise DeviceNotConnectedError(f"SpiderPi host frames are {lag:.1f}s old")
        else:
            self._receive(self.config.polling_timeout_ms)
        self._stop_if_cooling()
        age = time.monotonic() - self.last_time
        self.last_observation_age = age
        if age > self.config.max_observation_age_s:
            raise DeviceNotConnectedError(f"SpiderPi host silent for {age:.1f}s")
        return {**self.last_state, **self.last_frames}

    def observation_lag(self) -> float:
        """Estimated age of the newest frame since the host stamped it (receive age if the host sends no stamp)."""
        host_time = self.last_header.get("_host_time")
        if host_time is None or self.clock_offset is None:
            return time.monotonic() - self.last_time
        return max(time.time() - float(host_time) - self.clock_offset, time.monotonic() - self.last_time)

    def _check_ack_deadline(self) -> None:
        if self.unacked_since is not None and time.monotonic() - self.unacked_since > self.config.action_timeout_s:
            raise DeviceNotConnectedError(
                f"No action acknowledgement from Pi for {self.config.action_timeout_s:.1f}s; stop this session")

    @property
    def host_state(self) -> str:
        """'ok', or a COOLING step reported by the host ('to_rest', 'sitting', 'cooling', 'standing', 'to_home')."""
        return self.last_header.get("_state", "ok")

    @property
    def host_detail(self) -> dict:
        return dict(self.last_header.get("_cooling") or {}, hottest=self.last_header.get("_hottest"))

    def beep_next(self, times: int = 1) -> None:
        """The Pi buzzer beeps when the next command arrives (a separate message could be conflated away)."""
        self.pending_beep = times

    @check_if_not_connected
    def move_to(self, action: dict, seconds: float) -> dict:
        """Coordinated timed move on the host (rest pose <-> HOME); returns the acknowledged goals."""
        return self.send_action(action, _move_s=float(seconds))

    @check_if_not_connected
    def hold(self) -> dict:
        """Ask the host to stop at current feedback; do not drive back to a cached observation."""
        return self.send_action(dict(self.last_state), _hold=True)

    @check_if_not_connected
    def send_action(self, action: dict, **extra) -> dict:
        command = {feature(j): float(action[feature(j)]) for j in JOINTS}
        for key in self._gait_keys():  # recorder holds/timed moves carry no gait keys: stand still
            command[key] = float(action.get(key, 0.0))
        command.update(extra)
        if getattr(self, "pending_beep", 0):
            command["_beep"], self.pending_beep = self.pending_beep, 0
        if self.config.pipelined and not extra:
            return self._send_pipelined(command)
        self.command_number += 1
        command_id = f"{self.command_prefix}:{self.command_number}"
        command["_command_id"] = command_id
        self.cmd_socket.send_string(json.dumps(command))
        deadline = time.monotonic() + self.config.action_timeout_s
        while time.monotonic() < deadline:
            self._receive(max(1, int((deadline - time.monotonic()) * 1000)))
            ack_id, ack_sent = getattr(self, "last_ack", (None, None))
            if ack_id != command_id and self.last_header.get("_command_id") == command_id:
                ack_id, ack_sent = command_id, self.last_header.get("_sent")
            if ack_id == command_id and ack_sent is not None:
                self._stop_if_cooling()
                result = {feature(j): float(ack_sent[feature(j)]) for j in JOINTS}
                for key in self._gait_keys():
                    if key not in ack_sent:
                        raise DeviceNotConnectedError("Host did not acknowledge gait channels; start it with --gait")
                    result[key] = float(ack_sent[key])
                return result
        raise DeviceNotConnectedError("No action acknowledgement from Pi; stop this session")

    def _send_pipelined(self, command: dict) -> dict:
        """Rollout only: send without waiting for this command's acknowledgement (it is checked on later calls).
        Returns the commanded targets; the host still applies its step limit and gripper squeeze. Never used by the
        recorder, which stores the acknowledged targets."""
        if self.cooling_aware:
            raise RuntimeError("pipelined mode is for lerobot-rollout only; the KIT5 recorder needs acknowledged targets")
        self._receive(0)
        self._stop_if_cooling()
        self._check_ack_deadline()
        self.command_number += 1
        command["_command_id"] = f"{self.command_prefix}:{self.command_number}"
        if self.unacked_since is None:
            self.unacked_since = time.monotonic()
        self.cmd_socket.send_string(json.dumps(command))
        return {k: command[k] for k in [feature(j) for j in JOINTS] + list(self._gait_keys())}

    def disconnect_sockets(self):
        for sock in (self.cmd_socket, self.obs_socket):
            if sock is not None:
                sock.close(linger=0)
        if self.context is not None:
            self.context.term()
        self.context = self.cmd_socket = self.obs_socket = None

    @check_if_not_connected
    def disconnect(self) -> None:
        self.disconnect_sockets()
        self._connected = False
