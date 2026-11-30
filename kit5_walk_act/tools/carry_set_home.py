"""Measure and save the carry task's own HOME (20/11): calibration/carry_home.json. The arm task's HOME is not touched.

    python tools/carry_set_home.py --ip <PI_IP> [--goal 499,470,60,240,111] [--robot-id spiderpi_kit5]
Needs a walk host running (bash scripts/04_start_host.sh --bg, arm task HOME). Moves the arm to the goal in 2 s, holds it,
averages real servo feedback over 1 s, refuses if any joint is more than --tolerance pulses off (loaded sag) or the
pose is not a stable XYZ teleop start (arm_ik.validate_cartesian_home), then writes the record in the same format as
03_home.sh (operator-selected real feedback, setup context copied from the arm task's task_home.json) and one camera frame.
"""
import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot_robot_spiderpi.config_spiderpi_arm import SpiderPiArmClientConfig
from lerobot_robot_spiderpi.hardware import load_limits
from lerobot_robot_spiderpi.home import save_home
from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
from lerobot_teleoperator_spiderpi.arm_ik import validate_cartesian_home

JOINTS = ('base', 'shoulder', 'elbow', 'wrist', 'gripper')
KIT = Path(__file__).resolve().parents[1]
MAIN = KIT.parent / 'kit5_arm_act' / 'calibration'  # arm task calibration and HOME (03_calibrate.sh, 03_home.sh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--goal', default='499,470,60,240,111')
    ap.add_argument('--ip', required=True, help='Pi address, the IP part of PI_HOST in config.env')
    ap.add_argument('--robot-id', default='spiderpi_kit5', help='ROBOT_ID in config.env')
    ap.add_argument('--tolerance', type=float, default=20.)
    ap.add_argument('--out', default=str(KIT / 'calibration' / 'carry_home.json'))
    args = ap.parse_args()
    goal = dict(zip(JOINTS, (int(v) for v in args.goal.split(','))))
    limits = load_limits(MAIN / f'{args.robot_id}.json')
    tip = validate_cartesian_home(goal, limits)
    base_record = json.loads((MAIN / 'task_home.json').read_text())
    robot = SpiderPiArmClient(SpiderPiArmClientConfig(remote_ip=args.ip, gait=True, cameras={'arm': OpenCVCameraConfig(
        index_or_path=0, width=640, height=480, fps=30)}))
    robot.connect()
    try:
        action = {f'{j}.pos': float(goal[j]) for j in JOINTS}
        robot.move_to(action, 2.0)
        end = time.monotonic() + 3.0
        while time.monotonic() < end:
            robot.send_action(action)
            time.sleep(1 / 15)
        samples = []
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            robot.send_action(action)
            obs = robot.get_observation()
            samples.append([obs[f'{j}.pos'] for j in JOINTS])
            time.sleep(1 / 15)
        feedback = dict(zip(JOINTS, (float(v) for v in np.mean(samples, axis=0))))
        frame = cv2.cvtColor(np.asarray(obs['arm']), cv2.COLOR_RGB2BGR)
    finally:
        robot.disconnect()
    error = {j: round(feedback[j] - goal[j], 1) for j in JOINTS}
    print('goal', goal, '\nfeedback', {j: round(v, 1) for j, v in feedback.items()}, '\nerror', error)
    if max(abs(e) for e in error.values()) > args.tolerance:
        raise SystemExit(f'Feedback more than {args.tolerance:g} pulses off the goal: not saved')
    with tempfile.TemporaryDirectory() as tmp:
        save_home(tmp, goal, limits=limits, tip=tip, setup_context=base_record['setup_context'],
                  candidate_reference=dict(goal=goal, tolerance_pulses=args.tolerance,
                                           chosen_by='operator goal, tools/carry_set_home.py --goal'),
                  observed_feedback=feedback)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            history = out.parent / 'home_history'
            history.mkdir(exist_ok=True)
            shutil.copy2(out, history / f'{out.name}.{time.time_ns()}')
        shutil.copy2(Path(tmp) / 'task_home.json', out)
    evidence = KIT / 'evidence' / 'carry' / f'carry_home_{time.strftime("%Y%m%d_%H%M%S")}.jpg'
    evidence.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(evidence), frame)
    print('Saved', out, 'and', evidence)


if __name__ == '__main__':
    main()
