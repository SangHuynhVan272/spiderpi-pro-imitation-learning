#!/usr/bin/env bash
# Copy the walk-task robot code to ~/kit5walk on the Pi. Never touches ~/kit5 (arm task) or kit5-pad.service.
# Reuses the arm task's Pi venv (PI_PYTHON) read only. task_home.json is copied from ~/kit5 (same HOME).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_pi
[[ "$PI_DIR" == kit5walk ]] || { echo "PI_DIR must be kit5walk (got $PI_DIR)" >&2; exit 1; }
echo "Deploying the walk task to $PI_HOST:~/$PI_DIR"
ssh "$PI_HOST" "mkdir -p ~/$PI_DIR"
rsync -a --delete --exclude '__pycache__' --exclude '*.egg-info' "$PLUGINS_DIR/lerobot_robot_spiderpi" "$PI_HOST:$PI_DIR/"
rsync -a "$KIT_DIR/pi/pad_walk.py" "$KIT_DIR/pi/cam_stream.py" "$KIT_DIR/pi/gait_timing.py" \
  "$KIT_DIR/pi/kit5_walk_pad_service.py" "$KIT_DIR/pi/kit5-walk-pad.service" "$KIT_DIR/pi/walk_boot.py" \
  "$REPO_DIR/kit5_arm_act/pi/vendor_mode.py" "$REPO_DIR/kit5_arm_act/pi/pad_test_kit5.py" "$REPO_DIR/kit5_arm_act/pi/rest_robot.py" \
  "$PLUGINS_DIR/lerobot_teleoperator_spiderpi/lerobot_teleoperator_spiderpi/arm_ik.py" "$PI_HOST:$PI_DIR/"
ssh "$PI_HOST" "cp -p ~/kit5/task_home.json ~/$PI_DIR/task_home.json && $PI_PYTHON -c 'import zmq, cv2, numpy, pygame' && echo 'Pi OK: ~/$PI_DIR ready'"
# Carry (KIT5_TASK=carry): its own measured HOME (carry.env TASK_HOME_FILE) next to it; task_home.json stays the arm task's HOME.
if [[ -n "${TASK_HOME_FILE:-}" ]]; then
  [[ -f "$TASK_HOME_FILE" ]] || { echo "Missing $TASK_HOME_FILE (tools/carry_set_home.py)" >&2; exit 1; }
  rsync -a "$TASK_HOME_FILE" "$PI_HOST:$PI_DIR/$PI_HOME_NAME" && echo "HOME $PI_HOME_NAME copied to ~/$PI_DIR"
fi
# A running walk boot pad keeps the old code until restarted (no re-stand: the once-per-boot flag is shared).
ssh "$PI_HOST" "systemctl is-active --quiet kit5-walk-pad.service && { sudo -n systemctl restart kit5-walk-pad.service && echo 'kit5-walk-pad restarted with the new code' || echo 'kit5-walk-pad keeps the old code until reboot (sudo needs a password)'; } || true"
