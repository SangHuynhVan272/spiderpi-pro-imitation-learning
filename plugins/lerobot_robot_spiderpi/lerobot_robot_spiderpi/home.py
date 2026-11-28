"""Measured task HOME shared by PC setup and Pi controllers. No hardware imports."""
import json
import math
import os
from pathlib import Path
import shutil
import time

JOINTS = ('base', 'shoulder', 'elbow', 'wrist', 'gripper')


def validate_home(value, limits=None):
    if set(value) != set(JOINTS):
        raise ValueError('HOME must contain exactly the five arm joints')
    home = {}
    for joint in JOINTS:
        raw = value[joint]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            raise ValueError('Invalid HOME position: '+joint)
        low, high = limits[joint] if limits else ((200, 700) if joint == 'gripper' else (0, 1000))
        if not low <= raw <= high:
            raise ValueError(f'HOME {joint}={raw} outside {low}..{high}')
        home[joint] = int(round(raw))
    return home


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def candidate_pose(record, limits, *, mock=False, calibration_sha256=None):
    """Validate the observed candidate used for a return move or guarded HOME capture."""
    if record.get('status')!='candidate_only_not_standard' or record.get('mock') is not bool(mock):
        raise ValueError('Candidate source does not match the real/mock session')
    if record.get('gripper_open_confirmed') is not True:
        raise ValueError('Candidate needs observed open-gripper confirmation')
    if record.get('joint_limits')!={j:list(limits[j]) for j in JOINTS}:
        raise ValueError('Candidate joint calibration differs')
    if calibration_sha256 is not None and record.get('calibration_sha256')!=calibration_sha256:
        raise ValueError('Candidate calibration fingerprint differs')
    return validate_home(record['pose'],limits)


MAX_LOAD_OFFSET = 60  # pulses between a commanded HOME goal and the feedback it produces (= goto correction bound)


def candidate_goal(record, limits, observed):
    """Commanded goal that reproduced a candidate's observed feedback after a load-corrected goto.

    HOME is a goal: START, the recorder and the rollout host command these numbers, and loaded joints settle
    below them (KIT5 traces 15/11: shoulder 9-37 pulses). A candidate without a corrected goal falls back to its
    feedback; a guarded capture then verifies after loading that the feedback still matches.
    """
    if record.get('command_goal') is None:
        return dict(observed)
    goal = validate_home(record['command_goal'], limits)
    if max(abs(goal[j]-observed[j]) for j in JOINTS) > MAX_LOAD_OFFSET:
        raise ValueError('Candidate goal is implausibly far from its observed feedback')
    return goal


def save_home(directory, positions, *, limits=None, tip=None, mock=False, setup_context=None,candidate_reference=None,
              observed_feedback=None):
    home = validate_home(positions, limits)
    record = dict(version=1, home=home, temporary=False,
                  source='software_mock' if mock else 'real_servo_feedback_operator_selected', operator_selected=not mock,
                  captured_at_unix=time.time(), tip_model=tip,
                  joint_range_calibration_verified=limits is not None)
    if limits is not None:
        record['joint_limits'] = {j: list(limits[j]) for j in JOINTS}
    if setup_context is not None:
        record['setup_context'] = dict(setup_context)
    if candidate_reference is not None:
        record['candidate_reference'] = candidate_reference
    if observed_feedback is not None:
        # `home` is the commanded goal; this is the feedback it produced after loading, re-read before saving.
        record['observed_feedback'] = {j: int(round(observed_feedback[j])) for j in JOINTS}
    directory = Path(directory)
    for name in ('task_home.json', 'temporary_home.json'):
        path = directory/name
        if path.exists():
            backup = directory/'home_history'/(name+'.'+str(time.time_ns()))
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
        atomic_json(path, record)
    return record
