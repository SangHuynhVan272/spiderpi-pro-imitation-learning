"""Carry HOME probe (20/11): which arm pose lets the camera see the black pad at the start AND the target at the stop.

    python tools/carry_home_probe.py OUT_DIR [--chunks 6] [--chunk-s 1.5] [--ip 192.168.149.1]
Needs the walk host running (KIT5_TASK=carry bash scripts/04_start_host.sh --bg). At the start and after each forward
chunk (gait.vx = 1 for chunk_s, then stand), the arm visits every candidate pose (same tip XYZ as the current HOME,
camera tilted toward the horizon; one raised pose) and one frame is saved per pose; AprilTags 36h11 are listed. Gripper
open. The operator holds B on the pad to stop the host at any time. Ends back at the current HOME.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot_robot_spiderpi.config_spiderpi_arm import SpiderPiArmClientConfig
from lerobot_robot_spiderpi.hardware import load_limits
from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
from lerobot_teleoperator_spiderpi.arm_ik import forward, inverse, validate_cartesian_home

JOINTS = ('base', 'shoulder', 'elbow', 'wrist', 'gripper')
DETECTOR = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                                   cv2.aruco.DetectorParameters())


# Tip ~15 cm ahead, raised as the camera tilts up, chosen for >= 60 pulses margin to the calibrated joint limits.
CANDIDATES = {'H1_p75': (15, 11, -75), 'H2_p65': (15, 14, -65), 'H3_p55': (15, 16, -55), 'H4_p45': (15, 19, -45)}


def candidates(home, limits):
    out = {'H0_now': dict(home)}
    for name, (y, z, p) in CANDIDATES.items():
        joints = inverse(0.0, y, z, pitch=p, pitch_range=(p, p))
        if joints is None:
            print(f'{name}: unreachable');
            continue
        pose = {j: int(round(joints[j])) for j in JOINTS[:4]}
        pose['gripper'] = home['gripper']
        try:
            validate_cartesian_home(pose, limits)
        except ValueError as error:
            print(f'{name}: {pose} rejected ({error})')
            continue
        out[name] = pose
    return out


def frame(robot):
    for _ in range(3):
        obs = robot.get_observation()
    image = obs['arm']
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def tags(bgr):
    corners, ids, _ = DETECTOR.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return []
    return [(int(i), int(c[0][:, 0].mean()), int(c[0][:, 1].mean())) for i, c in zip(ids.flatten(), corners)]


def tape_angle(bgr):
    """Dark tape in the lower image half: angle from vertical (deg, + = top of the tape to the right), or None."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    xs = []
    for row in (300, 440):
        band = gray[row - 6:row + 6, 60:580]
        cols = np.nonzero((band < max(60, np.percentile(band, 5) + 10)).any(axis=0))[0]
        if len(cols) < 5 or len(cols) > 120:
            return None
        xs.append(60 + float(np.median(cols)))
    return float(np.degrees(np.arctan2(xs[0] - xs[1], 140)))


def step(robot, home, key, value, seconds):
    action = {f'{j}.pos': float(home[j]) for j in JOINTS}
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        robot.send_action({**action, key: value})
        time.sleep(1 / 15)
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:  # stand still until the legs report no step
        robot.send_action(action)
        obs = robot.get_observation()
        if all(abs(obs.get(k, 0.0)) < 0.25 for k in ('gait.vx', 'gait.vy', 'gait.wz')):
            break
        time.sleep(1 / 15)


def hold(robot, pose, seconds):
    end = time.monotonic() + seconds
    action = {f'{j}.pos': float(pose[j]) for j in JOINTS}
    while time.monotonic() < end:
        robot.send_action(action)
        time.sleep(1 / 15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--ip', default='192.168.149.1')
    ap.add_argument('--home', default='499,470,60,240,111')
    ap.add_argument('--calibration', default=str(Path(__file__).resolve().parents[2] / 'kit5_arm_act/calibration/spiderpi_kit5.json'))
    ap.add_argument('--chunks', type=int, default=6)
    ap.add_argument('--chunk-s', type=float, default=1.5)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    home = dict(zip(JOINTS, (int(v) for v in args.home.split(','))))
    poses = candidates(home, load_limits(args.calibration))
    (out / 'poses.json').write_text(json.dumps({k: dict(p, fk=[round(v, 1) for v in forward(p)]) for k, p in poses.items()},
                                               indent=1))
    print('Candidates:', json.dumps(poses))
    robot = SpiderPiArmClient(SpiderPiArmClientConfig(remote_ip=args.ip, gait=True, cameras={'arm': OpenCVCameraConfig(
        index_or_path=0, width=640, height=480, fps=30)}))
    robot.connect()
    log = []
    turn_sign = 1.0
    try:
        for stop in range(args.chunks + 1):
            if stop:
                print(f'Walk chunk {stop}: forward {args.chunk_s:.1f} s')
                step(robot, home, 'gait.vx', 1.0, args.chunk_s)
                hold(robot, home, 0.8)
                # The legs drift to one side (operator 20/11): straighten on the tape with fine turns (2.5 deg),
                # flipping the sign once if the first correction made it worse.
                for _ in range(4):
                    angle = tape_angle(frame(robot))
                    print(f'  tape angle {angle}')
                    if angle is None or abs(angle) < 4:
                        break
                    step(robot, home, 'gait.wz', -0.5 * turn_sign * np.sign(angle), 0.4)
                    hold(robot, home, 0.6)
                    after = tape_angle(frame(robot))
                    if after is not None and abs(after) > abs(angle) + 1:
                        turn_sign = -turn_sign
                        print('  turn sign flipped')
            for name, pose in poses.items():
                robot.move_to({f'{j}.pos': float(pose[j]) for j in JOINTS}, 1.2)
                hold(robot, pose, 1.6)
                image = frame(robot)
                path = out / f'stop{stop}_{name}.jpg'
                cv2.imwrite(str(path), image)
                found = tags(image)
                log.append(dict(stop=stop, pose=name, tags=found))
                print(f'stop {stop} {name}: tags {found}')
            robot.move_to({f'{j}.pos': float(home[j]) for j in JOINTS}, 1.2)
            hold(robot, home, 1.4)
    finally:
        (out / 'log.json').write_text(json.dumps(log, indent=1))
        robot.disconnect()
    # contact sheet: rows = stops, columns = poses
    names = list(poses)
    rows = []
    for stop in sorted({e['stop'] for e in log}):
        cells = []
        for name in names:
            path = out / f'stop{stop}_{name}.jpg'
            img = cv2.imread(str(path)) if path.exists() else np.zeros((480, 640, 3), np.uint8)
            img = cv2.resize(img, (320, 240))
            cv2.putText(img, f'{stop} {name}', (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
            cells.append(img)
        rows.append(np.hstack(cells))
    cv2.imwrite(str(out / 'sheet.jpg'), np.vstack(rows))
    print('Sheet:', out / 'sheet.jpg')


if __name__ == '__main__':
    sys.exit(main())
