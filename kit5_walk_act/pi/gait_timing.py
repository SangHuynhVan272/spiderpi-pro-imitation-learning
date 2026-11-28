#!/usr/bin/env python3
"""Bench measurement of Hiwonder's leg gait calls (kinematics.IK, compiled .so) for the KIT5 walk task.

Answers, on the robot:
  A. Does each gait call block, and for how long (vendor 50 mm step and small 10-20 mm / 5 deg steps)?
  B. Can the arm feedback loop keep reading at ~30 Hz while a gait call runs in a worker thread, with every
     board call serialised by one lock (LockedBoard)?

Takes the servo bus from the KIT5 boot pad (BusClaim, same as the host), moves the arm to HOME and keeps it
there, then walks a few small steps in place-ish (net displacement ~0: each step is followed by its opposite).
Usage on the Pi:  ~/kit5/.venv/bin/python gait_timing.py --sdk-path ~/spiderpi/spiderpi_sdk/common_sdk
"""
import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'lerobot_robot_spiderpi' if (HERE / 'lerobot_robot_spiderpi' / 'lerobot_robot_spiderpi').is_dir() else HERE))  # deployed: plugin project folder
from lerobot_robot_spiderpi.hardware import JOINTS, SERVO_IDS, ArmBus  # noqa: E402

HOME = (499, 470, 60, 240, 111)


class LockedBoard:
    """Board proxy: every method call holds one lock, so two threads never interleave packets on the UART."""

    def __init__(self, board, lock):
        self._board, self._lock = board, lock

    def __getattr__(self, name):
        attr = getattr(self._board, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)
        return call


def timed(label, fn, results):
    start = time.monotonic()
    fn()
    dt = time.monotonic() - start
    results.append({"call": label, "seconds": round(dt, 3)})
    print(f"  {label:<34} returned after {dt:6.3f} s", flush=True)
    return dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sdk-path", default=str(Path("~/spiderpi/spiderpi_sdk/common_sdk").expanduser()))
    p.add_argument("--out", default=str(HERE / "gait_timing.json"))
    p.add_argument("--skip-vendor", action="store_true", help="skip the vendor 50 mm steps")
    args = p.parse_args()

    bus = ArmBus("/dev/ttyAMA0", args.sdk_path)
    bus.connect()  # waits for the boot pad to release the bus
    lock = threading.Lock()
    try:
        try:
            from common import kinematics
        except ImportError:
            import kinematics
        board = LockedBoard(bus.board, lock)
        ik = kinematics.IK(board)
        pos = ik.initial_pos
        print("Arm to HOME", HOME, flush=True)
        with lock:
            bus.board.bus_servo_set_position(1.5, [[SERVO_IDS[j], HOME[i]] for i, j in enumerate(JOINTS)])
        time.sleep(1.7)
        ik.stand(pos, 500)
        time.sleep(0.8)

        results = []
        print("A. Blocking time of single gait calls (arm at HOME, main thread)", flush=True)
        steps = [
            ("go_forward 20mm 80mm/s", lambda: ik.go_forward(pos, 2, 20, 80, 1)),
            ("back 20mm 80mm/s", lambda: ik.back(pos, 2, 20, 80, 1)),
            ("left_move 20mm 80mm/s", lambda: ik.left_move(pos, 2, 20, 80, 1)),
            ("right_move 20mm 80mm/s", lambda: ik.right_move(pos, 2, 20, 80, 1)),
            ("turn_left 5deg 100", lambda: ik.turn_left(pos, 2, 5, 100, 1)),
            ("turn_right 5deg 100", lambda: ik.turn_right(pos, 2, 5, 100, 1)),
            ("go_forward 10mm 80mm/s", lambda: ik.go_forward(pos, 2, 10, 80, 1)),
            ("back 10mm 80mm/s", lambda: ik.back(pos, 2, 10, 80, 1)),
        ]
        if not args.skip_vendor:
            steps += [("go_forward 50mm 80mm/s (vendor)", lambda: ik.go_forward(pos, 2, 50, 80, 1)),
                      ("back 50mm 80mm/s (vendor)", lambda: ik.back(pos, 2, 50, 80, 1))]
        for label, fn in steps:
            timed(label, fn, results)
            time.sleep(0.3)
        timed("stand 500ms", lambda: ik.stand(pos, 500), results)
        time.sleep(0.8)

        print("B. Gait in a worker thread while the main thread reads the arm (target 30 Hz)", flush=True)
        reads, read_ms, stop = [], [], threading.Event()

        def walker():
            for _ in range(3):
                ik.go_forward(pos, 2, 20, 80, 1)
                ik.back(pos, 2, 20, 80, 1)
            ik.stand(pos, 500)
            stop.set()
        worker = threading.Thread(target=walker, daemon=True)
        start = time.monotonic()
        worker.start()
        failures = 0
        while not stop.is_set():
            t = time.monotonic()
            with lock:
                values = bus.read()
            read_ms.append((time.monotonic() - t) * 1000)
            failures += bool(bus.failures)
            reads.append(values)
            time.sleep(max(1 / 30 - (time.monotonic() - t), 0))
        worker.join()
        span = time.monotonic() - start
        drift = {j: round(max(abs(r[j] - HOME[i]) for r in reads), 1) for i, j in enumerate(JOINTS)}
        summary = {"reads": len(reads), "span_s": round(span, 2), "rate_hz": round(len(reads) / span, 1),
                   "read_ms_p50": round(statistics.median(read_ms), 1),
                   "read_ms_max": round(max(read_ms), 1), "scans_with_failure": failures,
                   "arm_max_deviation_from_home": drift}
        print("  ", json.dumps(summary), flush=True)
        Path(args.out).write_text(json.dumps({"single_calls": results, "threaded": summary}, indent=2))
        print("Saved", args.out, flush=True)
    finally:
        try:
            with lock:
                bus.stop()
        finally:
            bus.close()


if __name__ == "__main__":
    main()
