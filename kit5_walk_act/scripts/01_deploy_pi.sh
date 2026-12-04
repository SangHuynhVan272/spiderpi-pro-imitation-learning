#!/usr/bin/env bash
# Clone-only deployment: no boot-unit installation or restart.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_pi_test_target kit5walk_clone
code_only=0
case "${1:-}" in '') ;; --code-only) code_only=1 ;; *) echo 'Usage: 01_deploy_pi.sh [--code-only]' >&2; exit 2 ;; esac
require_pi
echo "Deploying clone files only to $PI_HOST:~/$PI_DIR"
verify_remote_test_target
ssh "$PI_HOST" "mkdir -p ~/$PI_DIR/calibration"
rsync -a --delete --exclude '__pycache__' --exclude '*.egg-info' "$PLUGINS_DIR/lerobot_robot_spiderpi" "$PI_HOST:$PI_DIR/"
rsync -a "$KIT_DIR/pi/pad_walk.py" "$KIT_DIR/pi/cam_stream.py" "$KIT_DIR/pi/gait_timing.py" "$KIT_DIR/pi/kit5_walk_pad_service.py" "$REPO_DIR/kit5_arm_act/pi/vendor_mode.py" "$REPO_DIR/kit5_arm_act/pi/pad_test_kit5.py" "$REPO_DIR/kit5_arm_act/pi/rest_robot.py" "$PLUGINS_DIR/lerobot_teleoperator_spiderpi/lerobot_teleoperator_spiderpi/arm_ik.py" "$PI_HOST:$PI_DIR/"
rsync -a "$KIT_DIR/pi/clone_walk_boot.py" "$PI_HOST:$PI_DIR/walk_boot.py"
[[ ! -f "$CALIB_FILE" ]] || rsync -a "$CALIB_FILE" "$PI_HOST:$PI_DIR/calibration/$ROBOT_ID.json"
[[ ! -f "$MAIN_KIT_DIR/calibration/task_home.json" ]] || rsync -a "$MAIN_KIT_DIR/calibration/task_home.json" "$PI_HOST:$PI_DIR/task_home.json"
if [[ -n "${TASK_HOME_FILE:-}" && -f "$TASK_HOME_FILE" ]]; then rsync -a "$TASK_HOME_FILE" "$PI_HOST:$PI_DIR/$PI_HOME_NAME"; fi
if (( code_only )); then
  echo 'Clone code staged; run without --code-only to create its private venv before testing.'
else
  ssh "$PI_HOST" "python3 -m venv --system-site-packages ~/$PI_DIR/.venv"
  ssh "$PI_HOST" "$PI_PYTHON -c 'import zmq' 2>/dev/null || $PI_PYTHON -m pip install 'pyzmq>=26,<28'"
  ssh "$PI_HOST" "$PI_PYTHON -c 'import pygame' 2>/dev/null || $PI_PYTHON -m pip install 'pygame>=2.5.1,<2.7'"
  ssh "$PI_HOST" "$PI_PYTHON -c 'import zmq,cv2,numpy,pygame' && echo 'Clone Pi environment OK'"
fi
echo 'Original runtime, calibration cache and boot service were not deployed or restarted.'
