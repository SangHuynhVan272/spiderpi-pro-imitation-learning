#!/usr/bin/env python3
"""Runs ON THE PI (no LeRobot): first-session hardware check for the SpiderPi Pro arm.

    python3 kit_check.py --sdk-path <dir with common/> --out kit_check_x   # report.json + camera.jpg, arm does not move
    python3 kit_check.py --sdk-path <dir> --pose                            # torque off, print pulses + gripper-tip xyz
    python3 kit_check.py --mock --out /tmp/kc                               # software test without a robot

Deployed by scripts/01_deploy_pi.sh next to the lerobot_robot_spiderpi folder and arm_ik.py.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE / "lerobot_robot_spiderpi", HERE.parents[1] / "plugins" / "lerobot_robot_spiderpi"):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
for candidate in (HERE, HERE.parents[1] / "plugins" / "lerobot_teleoperator_spiderpi" / "lerobot_teleoperator_spiderpi"):
    if (candidate / "arm_ik.py").is_file():
        sys.path.insert(0, str(candidate))

from lerobot_robot_spiderpi.hardware import JOINTS, SERVO_IDS, ArmBus, camera_telemetry  # noqa: E402

try:
    import arm_ik
except ImportError:  # pose printing without xyz
    arm_ik = None


def tip(pulses, link_lengths):
    if arm_ik is None:
        return None
    x, y, z, pitch = arm_ik.forward(pulses, arm_ik.ArmGeometry(*link_lengths))
    return {"x": round(x, 1), "y": round(y, 1), "z": round(z, 1), "pitch": round(pitch, 1)}


def time_reads(bus, seconds):
    periods, start = [], time.monotonic()
    last = start
    while time.monotonic() - start < seconds:
        bus.read()
        now = time.monotonic()
        periods.append(now - last)
        last = now
    periods = sorted(periods[1:]) or [float("nan")]
    p50 = statistics.median(periods)
    p95 = periods[min(len(periods) - 1, int(0.95 * len(periods)))]
    return {"reads": len(periods), "hz": round(1.0 / p50, 1), "p50_ms": round(1000 * p50, 1),
            "p95_ms": round(1000 * p95, 1)}


def read_battery(bus, tries=20):
    board = bus.board
    if not hasattr(board, "get_battery"):
        return None
    for _ in range(tries):
        value = board.get_battery()
        if value:
            return value  # millivolts on the Hiwonder board; charge below ~10000
        time.sleep(0.05)
    return None


def grab_camera(index, path):
    import cv2

    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    frame, start = None, time.monotonic()
    count = 0
    while time.monotonic() - start < 3.0:
        ok, img = cap.read()
        if ok:
            frame, count = img, count + 1
    settings=camera_telemetry(cap)
    cap.release()
    if frame is None:
        return {"ok": False, "index": index}
    cv2.imwrite(str(path), frame)
    return {"ok": True, "index": index, "shape": list(frame.shape), "fps_measured": round(count / 3.0, 1),
            "image": path.name,'camera_settings':settings}


def pose_mode(bus, link_lengths):
    print("Torque OFF. Move the arm by hand; Ctrl+C keeps the current pose (torque back on).")
    bus.torque(False)
    try:
        while True:
            pulses = bus.read()
            arm = {j: pulses[j] for j in JOINTS if j != "gripper"}
            line = " ".join(f"{j}={pulses[j]:.0f}" for j in JOINTS)
            print(f"\r{line} | tip {tip(arm, link_lengths)}      ", end="", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pulses = bus.read()
        bus.write({j: int(pulses[j]) for j in JOINTS}, 0.2)  # writing a position re-enables torque
        print(f"\nHolding at {json.dumps({j: int(pulses[j]) for j in JOINTS})}")
        print("For config.env (gripper set to 200 = open):")
        print('HOME_PULSES="' + ",".join(str(int(pulses[j])) for j in JOINTS[:-1]) + ',200"')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sdk-path", default=None)
    p.add_argument("--port", default="/dev/ttyAMA0")
    p.add_argument("--camera", default="0")
    p.add_argument("--seconds", type=float, default=5.0, help="duration of the servo read timing test")
    p.add_argument("--out", default=None, help="folder for report.json and camera.jpg")
    p.add_argument("--pose", action="store_true")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--link-lengths", type=float, nargs=4, default=[13.0, 13.0, 13.0, 15.0])
    args = p.parse_args(argv)

    bus = ArmBus(args.port, args.sdk_path, args.mock)
    bus.connect()
    try:
        if args.pose:
            pose_mode(bus, args.link_lengths)
            return
        out = Path(args.out or f"kit_check_{time.strftime('%Y%m%d_%H%M%S')}")
        out.mkdir(parents=True, exist_ok=True)
        pulses = bus.read()
        report = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "host": platform.node(), "python": platform.python_version(), "mock": args.mock,
            "servo_ids": SERVO_IDS,
            "positions": {j: pulses[j] for j in JOINTS},
            "tip_from_positions": tip({j: pulses[j] for j in JOINTS if j != "gripper"}, args.link_lengths),
            "read_timing_5_servos": time_reads(bus, args.seconds),
            "battery_mV": read_battery(bus),
        }
        if not args.mock:
            camera = int(args.camera) if args.camera.isdigit() else args.camera
            report["camera"] = grab_camera(camera, out / "camera.jpg")
        (out / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        hz = report["read_timing_5_servos"]["hz"]
        print(f"\nServo reads: {hz} Hz for all five servos. Use FPS <= this in config.env (15 if >= ~20 Hz).")
        if report["battery_mV"] and report["battery_mV"] < 10000:
            print("Battery below 10 V: charge before recording.")
    finally:
        bus.close()


if __name__ == "__main__":
    main()
