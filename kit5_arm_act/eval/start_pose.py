"""Optional start pose off HOME for a trial (rubric step 6: start-pose variation).

The host always brings the arm to the measured HOME when it starts. With an offset, the wrapper then sends one timed,
coordinated move (the same host command the recorder uses for rest <-> HOME) to HOME + offset, waits until the arm
has settled, and only then lets the policy loop start. The trial clock (first accepted policy action) and the
rollout duration start after this move, so the policy still gets the full timeout. The setup signature and HOME are
unchanged; the offset, the target and the pose reached are written to the timing JSON.

Offsets are servo pulses (1000 = 240 deg): "base=+50,wrist=-30". The gripper is not moved.
"""
from __future__ import annotations

JOINTS = ("base", "shoulder", "elbow", "wrist")
MAX_OFFSET = 80  # pulses (~19 deg); a larger change is a different setup, not a start-pose variation


def parse_offset(text: str) -> dict[str, float]:
    offset = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        joint, _, value = part.partition("=")
        joint = joint.strip()
        if joint not in JOINTS:
            raise ValueError(f"start offset: unknown joint {joint!r} (use {', '.join(JOINTS)})")
        number = float(value)
        if abs(number) > MAX_OFFSET:
            raise ValueError(f"start offset {joint}={number:+.0f} is more than {MAX_OFFSET} pulses")
        offset[joint] = number
    if not offset:
        raise ValueError("start offset is empty")
    return offset


def offset_target(home: dict, offset: dict, limits: dict | None = None) -> dict[str, float]:
    """HOME (joint -> pulses) plus the offset, as client action keys, inside the calibrated limits if given."""
    target = {}
    for joint in (*JOINTS, "gripper"):
        value = float(home[joint]) + offset.get(joint, 0.0)
        if limits and joint in limits:
            low, high = limits[joint]
            value = min(max(value, low), high)
        target[f"{joint}.pos"] = value
    return target


def instrument_start_offset(offset: dict, seconds: float, record: dict, settle_s: float = 0.8):
    import time
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    from lerobot.rollout.strategies.base import BaseStrategy

    clients = []
    connect = SpiderPiArmClient.connect

    def tracked_connect(self, *args, **kwargs):
        result = connect(self, *args, **kwargs)
        clients.append(self)
        return result

    run = BaseStrategy.run

    def run_from_offset(self, ctx):
        client = clients[-1]
        setup = client.last_header.get("_setup") or {}
        home = setup.get("home")
        if not home:
            raise RuntimeError("start offset: the host header carries no HOME; refusing to move")
        target = offset_target(home, offset, setup.get("joint_limits"))
        record["start_offset"] = {"offset": offset, "home": home, "target": target, "seconds": seconds}
        print(f"[start-offset] HOME + {offset} -> {target} in {seconds:.1f} s", flush=True)
        record["start_offset"]["goals"] = client.move_to(target, seconds)
        end = time.monotonic() + seconds + settle_s
        while time.monotonic() < end:  # keep reading frames so the first policy observation is fresh
            client.get_observation()
            time.sleep(0.05)
        record["start_offset"]["reached"] = {k: float(v) for k, v in client.last_state.items()}
        return run(self, ctx)

    SpiderPiArmClient.connect = tracked_connect
    BaseStrategy.run = run_from_offset
