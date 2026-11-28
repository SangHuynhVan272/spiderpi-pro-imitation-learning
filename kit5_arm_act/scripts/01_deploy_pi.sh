#!/usr/bin/env bash
# Copy our robot-side code to the Pi and install its only extra dependency (pyzmq). Re-run after code changes.
# The Pi keeps the Hiwonder image and SDK untouched; LeRobot/PyTorch are NOT installed on the Pi.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

echo "Deploying to $PI_HOST:~/$PI_DIR"
[[ "$PI_DIR" =~ ^[A-Za-z0-9_-]+$ && "$PI_DIR" != spiderpi && "$PI_DIR" != spiderpi_software && "$PI_DIR" != hiwonder-toolbox ]] \
  || { echo 'PI_DIR must be a separate project folder (e.g. kit5).' >&2; exit 1; }
ssh "$PI_HOST" "mkdir -p ~/$PI_DIR; python3 -m venv --system-site-packages ~/$PI_DIR/.venv"
rsync -av --delete --exclude '__pycache__' --exclude '*.egg-info' \
  "$PLUGINS_DIR/lerobot_robot_spiderpi" "$PI_HOST:$PI_DIR/"
rsync -av "$KIT_DIR/pi/kit_check.py" "$KIT_DIR/pi/setup_home.py" "$KIT_DIR/pi/vendor_mode.py" "$KIT_DIR/pi/rest_robot.py" "$KIT_DIR/pi/pad_kit5.py" "$KIT_DIR/pi/pad_test_kit5.py" "$KIT_DIR/pi/pad_xyz_kit5.py" "$KIT_DIR/pi/kit5_pad_service.py" "$KIT_DIR/pi/kit5-pad.service" "$KIT_DIR/pi/servo_health.py" \
  "$PLUGINS_DIR/lerobot_teleoperator_spiderpi/lerobot_teleoperator_spiderpi/arm_ik.py" "$PI_HOST:$PI_DIR/"
ssh "$PI_HOST" "$PI_PYTHON -c 'import zmq' 2>/dev/null || $PI_PYTHON -m pip install 'pyzmq>=26,<28'"
ssh "$PI_HOST" "$PI_PYTHON -c 'import pygame' 2>/dev/null || $PI_PYTHON -m pip install 'pygame>=2.5.1,<2.7'"
ssh "$PI_HOST" "$PI_PYTHON -c 'import zmq, cv2, numpy; print(\"Pi OK: pyzmq\", zmq.__version__, \"opencv\", cv2.__version__)'"
# A running boot pad keeps the old code until restarted (no stand-up on restart: once per boot).
ssh "$PI_HOST" "systemctl is-active --quiet kit5-pad.service && { sudo -n systemctl restart kit5-pad.service && echo 'kit5-pad restarted with the new code' || echo 'kit5-pad keeps the old code until the next reboot (sudo needs a password)'; } || true"
echo "Next: 01_vendor_mode.sh --kit5; probe/check; 03_calibrate.sh then 03_home.sh --set for measured HOME."
