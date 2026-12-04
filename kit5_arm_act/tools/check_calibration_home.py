"""Check right after 03_calibrate.sh that the fixed HOME fits inside the measured joint ranges.

The host clamps every arm command to the calibrated range, and 03_home.sh refuses a HOME outside it.
A joint not moved to its end during calibration (often the gripper not fully opened) shows up here,
at the calibration step, with what to redo, instead of as a range error at the HOME step.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'plugins/lerobot_robot_spiderpi'))
from lerobot_robot_spiderpi.hardware import JOINTS, load_limits

HINTS = {
    ('gripper', 'low'): 'open the gripper fully',
    ('gripper', 'high'): 'close the gripper fully',
}


def parse_home(text):
    values = [part.strip() for part in text.split(',')]
    if len(values) != len(JOINTS) or not all(v.lstrip('-').isdigit() for v in values):
        raise ValueError(f'HOME_PULSES must be {len(JOINTS)} integers "base,shoulder,elbow,wrist,gripper": {text!r}')
    return dict(zip(JOINTS, map(int, values)))


def problems(limits, home):
    """One line per joint whose HOME pulse lies outside the measured range."""
    lines = []
    for joint in JOINTS:
        low, high = limits[joint]
        value = home[joint]
        if value < low:
            hint = HINTS.get((joint, 'low'), f'move the {joint} further to its low end')
            lines.append(f'{joint}: measured {low}..{high}, HOME needs {value}. During calibration {hint} '
                         f'(MIN must reach {value} or lower).')
        elif value > high:
            hint = HINTS.get((joint, 'high'), f'move the {joint} further to its high end')
            lines.append(f'{joint}: measured {low}..{high}, HOME needs {value}. During calibration {hint} '
                         f'(MAX must reach {value} or higher).')
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('home', help='HOME_PULSES from config.env: base,shoulder,elbow,wrist,gripper')
    args = parser.parse_args(argv)
    try:
        lines = problems(load_limits(args.calibration), parse_home(args.home))
    except (OSError, KeyError, ValueError) as error:
        print(f'[FAIL] Calibration check: {error}', file=sys.stderr)
        return 1
    if lines:
        print(f'[FAIL] HOME {args.home} does not fit the measured ranges in {args.calibration}:', file=sys.stderr)
        for line in lines:
            print('  - '+line, file=sys.stderr)
        print('Run bash kit5_arm_act/scripts/03_calibrate.sh again and move these joints to both ends.', file=sys.stderr)
        return 1
    print(f'[PASS] HOME {args.home} lies inside every measured joint range.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
