"""SpiderPiArmClient pipelined (rollout-only) mode: no blocking on the host loop, same safety errors; the default
(recording) mode still waits for and returns the host-acknowledged targets. Fake ZMQ sockets, no host process."""
import json
import time

import numpy as np
import pytest

pytest.importorskip("lerobot")
zmq = pytest.importorskip("zmq")
cv2 = pytest.importorskip("cv2")

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: E402
from lerobot.utils.errors import DeviceNotConnectedError  # noqa: E402
from lerobot_robot_spiderpi import SpiderPiArmClient, SpiderPiArmClientConfig  # noqa: E402

JOINTS = ["base", "shoulder", "elbow", "wrist", "gripper"]
JPEG = cv2.imencode(".jpg", np.zeros((6, 8, 3), np.uint8))[1].tobytes()


def message(host_time=None, state="ok", command_id=None, sent=None, fault=None, pos=500.0):
    header = {"_cams": ["arm"], "_host_time": time.time() if host_time is None else host_time, "_holding": False,
              "_state": state, "_command_id": command_id, "_sent": sent, "_hottest": "elbow=40C",
              **{f"{j}.pos": pos for j in JOINTS}}
    if fault:
        header["_fault"] = fault
    return [json.dumps(header).encode(), JPEG]


class FakeObs:
    def __init__(self):
        self.queue, self.polls = [], []

    def poll(self, timeout, flags):
        self.polls.append(timeout)
        return bool(self.queue)

    def recv_multipart(self, flags):
        if not self.queue:
            raise zmq.Again()
        return self.queue.pop(0)

    def close(self, linger=0):
        pass


class FakeCmd:
    """Records commands; in `ack` mode the host answers each one with a clipped target."""

    def __init__(self, obs, ack=False):
        self.obs, self.ack, self.sent = obs, ack, []

    def send_string(self, text):
        command = json.loads(text)
        self.sent.append(command)
        if self.ack:
            clipped = {f"{j}.pos": 540.0 for j in JOINTS}
            self.obs.queue.append(message(command_id=command["_command_id"], sent=clipped))

    def close(self, linger=0):
        pass


def client(tmp_path, ack=False, **config):
    robot = SpiderPiArmClient(SpiderPiArmClientConfig(
        remote_ip="127.0.0.1", calibration_dir=tmp_path,
        cameras={"arm": OpenCVCameraConfig(index_or_path=0, width=8, height=6, fps=30)}, **config))
    robot.obs_socket = FakeObs()
    robot.cmd_socket = FakeCmd(robot.obs_socket, ack=ack)
    robot.obs_socket.queue.append(message())
    assert robot._receive(0)
    robot._connected = True
    return robot


def action(value=600.0):
    return {f"{j}.pos": value for j in JOINTS}


def test_expected_runtime_mismatch_rejects_observation_before_any_command(tmp_path):
    from lerobot_robot_spiderpi.setup_contract import envelope
    robot=client(tmp_path)
    robot.expected_setup=envelope({'runtime':{'legs_mode':'stand'}})
    robot.obs_socket.queue.append(message())  # old host without setup metadata
    with pytest.raises(ValueError,match='Host setup differs'):robot.get_observation()
    assert robot.cmd_socket.sent==[]


def test_default_mode_is_unchanged_waits_and_returns_acknowledged_targets(tmp_path):
    robot = client(tmp_path, ack=True)
    assert robot.config.pipelined is False
    robot.obs_socket.queue.append(message())
    robot.get_observation()
    assert robot.obs_socket.polls[-1] == robot.config.polling_timeout_ms  # waits for the next frame
    sent = robot.send_action(action())
    assert sent["base.pos"] == 540.0  # the host-acknowledged (clipped) target, as the recorder stores
    with pytest.raises(DeviceNotConnectedError, match="acknowledgement"):
        robot.cmd_socket.ack = False
        robot.config.action_timeout_s = 0.05
        robot.send_action(action())


def test_pipelined_uses_the_newest_fresh_frame_without_waiting(tmp_path):
    robot = client(tmp_path, pipelined=True)
    for pos in (510.0, 520.0, 530.0):
        robot.obs_socket.queue.append(message(pos=pos))
    polls = len(robot.obs_socket.polls)
    obs = robot.get_observation()
    assert obs["base.pos"] == 530.0 and obs["arm"].shape == (6, 8, 3)
    assert robot.obs_socket.polls[polls:] == [0]  # one non-blocking look, no wait
    assert robot.last_observation_age < 0.05


def test_pipelined_skips_frames_queued_during_a_pause(tmp_path):
    robot = client(tmp_path, pipelined=True)
    now = time.time()
    robot.obs_socket.queue += [message(host_time=now - 0.6, pos=1.0), message(host_time=now - 0.5, pos=2.0)]
    robot.obs_socket.queue_later = [message(host_time=now, pos=3.0)]
    original = robot.obs_socket.poll

    def poll(timeout, flags):  # the fresh frame arrives once the client waits
        if timeout and getattr(robot.obs_socket, "queue_later", None):
            robot.obs_socket.queue += robot.obs_socket.queue_later
            robot.obs_socket.queue_later = []
        return original(timeout, flags)

    robot.obs_socket.poll = poll
    assert robot.get_observation()["base.pos"] == 3.0


def test_pipelined_still_raises_for_stale_or_silent_host(tmp_path):
    robot = client(tmp_path, pipelined=True, max_observation_age_s=0.15)
    robot.obs_socket.queue.append(message(host_time=time.time() - 2.0))  # only an old frame arrives
    with pytest.raises(DeviceNotConnectedError, match="old"):
        robot.get_observation()
    robot = client(tmp_path, pipelined=True, max_observation_age_s=0.1)
    time.sleep(0.15)  # nothing arrives at all
    with pytest.raises(DeviceNotConnectedError):
        robot.get_observation()


@pytest.mark.parametrize("pipelined", [False, True])
def test_cooling_and_host_faults_still_stop_the_run(tmp_path, pipelined):
    robot = client(tmp_path, pipelined=pipelined)
    robot.obs_socket.queue.append(message(state="to_rest"))
    with pytest.raises(DeviceNotConnectedError, match="COOLING"):
        robot.get_observation()
    robot = client(tmp_path, pipelined=pipelined)
    robot.obs_socket.queue.append(message(fault="B pressed"))
    with pytest.raises(DeviceNotConnectedError, match="B pressed"):
        robot.get_observation()
    if pipelined:
        robot = client(tmp_path, pipelined=True)
        robot.obs_socket.queue.append(message(state="cooling"))
        with pytest.raises(DeviceNotConnectedError, match="COOLING"):
            robot.send_action(action())


def test_pipelined_send_returns_at_once_and_checks_the_ack_later(tmp_path):
    robot = client(tmp_path, pipelined=True, action_timeout_s=0.1)
    sent = robot.send_action(action(600.0))
    assert sent["base.pos"] == 600.0 and len(robot.cmd_socket.sent) == 1
    first = robot.cmd_socket.sent[0]["_command_id"]
    robot.obs_socket.queue.append(message(command_id=first, sent=action(540.0)))
    robot.get_observation()
    assert robot.acked_number == 1 and robot.unacked_since is None
    robot.send_action(action())  # never acknowledged
    time.sleep(0.15)
    robot.obs_socket.queue.append(message())
    with pytest.raises(DeviceNotConnectedError, match="acknowledgement"):
        robot.get_observation()


def test_pipelined_ack_with_no_target_does_not_count(tmp_path):
    robot = client(tmp_path, pipelined=True, action_timeout_s=0.1)
    robot.send_action(action())
    cid = robot.cmd_socket.sent[0]["_command_id"]
    robot.obs_socket.queue.append(message(command_id=cid, sent=None))  # host refused (not allowed to move)
    time.sleep(0.15)
    with pytest.raises(DeviceNotConnectedError, match="acknowledgement"):
        robot.send_action(action())


def test_recorder_cannot_use_pipelined_mode(tmp_path):
    robot = client(tmp_path, pipelined=True)
    robot.cooling_aware = True  # set by the KIT5 recorder
    with pytest.raises(RuntimeError, match="rollout only"):
        robot.send_action(action())


def test_timed_home_moves_stay_acknowledged_in_pipelined_mode(tmp_path):
    robot = client(tmp_path, ack=True, pipelined=True)
    assert robot.move_to(action(), 1.0)["base.pos"] == 540.0  # _move_s commands keep the blocking path


def test_ack_on_a_drained_frame_is_kept_when_a_newer_frame_follows(tmp_path):
    """Live 17/11: after an idle pause the ack frame arrived together with newer frames and was discarded."""
    robot = client(tmp_path)

    def ack_then_more(text):
        command = json.loads(text)
        robot.cmd_socket.sent.append(command)
        robot.obs_socket.queue += [message(), message(command_id=command["_command_id"], sent=action(530.0)),
                                   message(), message()]
    robot.cmd_socket.send_string = ack_then_more
    sent = robot.send_action(action())
    assert sent["base.pos"] == 530.0 and robot.obs_socket.queue == []


@pytest.mark.parametrize("pipelined", [False, True])
def test_fault_on_a_middle_drained_frame_still_stops(tmp_path, pipelined):
    """A host stop signal must not be lost when newer frames without it are drained in the same batch."""
    robot = client(tmp_path, pipelined=pipelined)
    robot.obs_socket.queue += [message(), message(fault="servo bus lost"), message(), message()]
    with pytest.raises(DeviceNotConnectedError, match="servo bus lost"):
        robot.get_observation()
