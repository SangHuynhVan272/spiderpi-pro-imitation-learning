#!/usr/bin/env python3
"""KIT5 entry point on the robot's Pi: USB pad + camera/arm bridge, keep current legs.

Deploy beside lerobot_robot_spiderpi/ with 01_deploy_pi.sh. PC 05_teleop.sh or
06_record.sh must also run to convert pad input to arm targets and/or record data.
Pass host options such as --sdk-path, --calibration-file, --home, --no-home.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for candidate in (HERE / 'lerobot_robot_spiderpi', HERE.parents[1] / 'plugins/lerobot_robot_spiderpi'):
    if candidate.is_dir():
        sys.path.insert(0, str(candidate))
        break

from lerobot_robot_spiderpi.host import main

if __name__ == '__main__':
    main(['--gamepad', '--no-stand', *sys.argv[1:]])
