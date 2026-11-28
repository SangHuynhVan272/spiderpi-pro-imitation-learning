#!/usr/bin/env bash
# First hardware session (feasibility gate): find the SDK, list vendor services, read servos 21-25, time the reads,
# grab a camera frame, read the battery. The report and camera image are copied to evidence/01_setup/.
# Usage: bash scripts/02_kit_check.sh            full check (arm does not move)
#        bash scripts/02_kit_check.sh --pose     torque OFF: move the arm by hand, prints pulses + gripper-tip xyz
#                                                (to choose the look-down start pose and the workspace box)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

if [[ -z "$SDK_PATH" ]]; then
  echo "SDK_PATH is empty; searching the Pi for ros_robot_controller_sdk.py ..."
  ssh "$PI_HOST" "find / -name ros_robot_controller_sdk.py -not -path '*/proc/*' 2>/dev/null | head -5"
  echo "Put the folder that CONTAINS 'common/' into SDK_PATH in config.env (e.g. .../common_sdk), then re-run."
  exit 1
fi
if host_running; then
  echo 'KIT5 host is using UART/camera. Run 04_start_host.sh --stop before kit_check.' >&2
  exit 1
fi

echo "== Programs that may hold the servo bus (stop them before using our host) =="
ssh "$PI_HOST" "ps aux | grep -iE 'spiderpi|joystick|rpc|hiwonder' | grep -v grep || true; \
  systemctl list-units --type=service 2>/dev/null | grep -iE 'spider|hiwonder|joystick' || true"

if [[ "${1:-}" == "--pose" ]]; then
  vendor_stopped
  echo "Hold the arm: torque will be released. Ctrl+C to stop (torque is re-enabled at the current pose)."
  ssh -t "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON kit_check.py --sdk-path '$SDK_PATH' --port $SERIAL_PORT --pose"
  exit 0
fi

out="kit_check_$(stamp)"
vendor_stopped
ssh -t "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON kit_check.py --sdk-path '$SDK_PATH' --port $SERIAL_PORT \
  --camera $CAMERA_INDEX --out $out"
mkdir -p "$KIT_DIR/evidence/01_setup"
rsync -av "$PI_HOST:$PI_DIR/$out/" "$KIT_DIR/evidence/01_setup/$out/"
echo "Report: $KIT_DIR/evidence/01_setup/$out/report.json"
