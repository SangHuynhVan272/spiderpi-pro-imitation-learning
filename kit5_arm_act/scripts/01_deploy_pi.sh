#!/usr/bin/env bash
# Clone-only arm deployment: no boot-unit installation or restart.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_pi_test_target kit5_clone
code_only=0
case "${1:-}" in '') ;; --code-only) code_only=1 ;; *) echo 'Usage: 01_deploy_pi.sh [--code-only]' >&2; exit 2 ;; esac
echo "Deploying clone files only to $PI_HOST:~/$PI_DIR"
verify_remote_test_target
ssh "$PI_HOST" "mkdir -p ~/$PI_DIR/calibration"
rsync -a --delete --exclude '__pycache__' --exclude '*.egg-info' "$PLUGINS_DIR/lerobot_robot_spiderpi" "$PI_HOST:$PI_DIR/"
for name in kit_check.py setup_home.py vendor_mode.py rest_robot.py pad_kit5.py pad_test_kit5.py pad_xyz_kit5.py kit5_pad_service.py servo_health.py; do rsync -a "$KIT_DIR/pi/$name" "$PI_HOST:$PI_DIR/"; done
rsync -a "$PLUGINS_DIR/lerobot_teleoperator_spiderpi/lerobot_teleoperator_spiderpi/arm_ik.py" "$PI_HOST:$PI_DIR/"
[[ ! -f "$CALIB_FILE" ]] || rsync -a "$CALIB_FILE" "$PI_HOST:$PI_DIR/calibration/$ROBOT_ID.json"
[[ ! -f "$KIT_DIR/calibration/task_home.json" ]] || rsync -a "$KIT_DIR/calibration/task_home.json" "$PI_HOST:$PI_DIR/task_home.json"
if (( code_only )); then
  echo 'Clone code staged; private venv has not been installed.'
else
  ssh "$PI_HOST" "python3 -m venv --system-site-packages ~/$PI_DIR/.venv"
  ssh "$PI_HOST" "$PI_PYTHON -c 'import zmq' 2>/dev/null || $PI_PYTHON -m pip install 'pyzmq>=26,<28'"
  ssh "$PI_HOST" "$PI_PYTHON -c 'import pygame' 2>/dev/null || $PI_PYTHON -m pip install 'pygame>=2.5.1,<2.7'"
  ssh "$PI_HOST" "$PI_PYTHON -c 'import zmq,cv2,numpy' && echo 'Clone Pi environment OK'"
fi
echo 'Original boot service and files were not changed.'
