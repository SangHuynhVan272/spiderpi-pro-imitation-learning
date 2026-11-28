#!/usr/bin/env python3
"""KIT5 walk task entry point on the Pi (~/kit5walk): pad + camera/arm bridge with the gait channels (--gait).

Same as kit5_arm_act/pi/pad_kit5.py plus --gait; deployed by kit5_walk_act/scripts/01_deploy_pi.sh.
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'lerobot_robot_spiderpi' if (HERE / 'lerobot_robot_spiderpi' / 'lerobot_robot_spiderpi').is_dir() else HERE))  # deployed: plugin project folder

from lerobot_robot_spiderpi.host import main

if __name__ == '__main__':
    main(['--gamepad', '--no-stand', '--gait', *sys.argv[1:]])
