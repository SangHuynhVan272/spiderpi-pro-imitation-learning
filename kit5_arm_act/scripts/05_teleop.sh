#!/usr/bin/env bash
# Rubric step 2: drive the arm from the PC. Starts the host on the Pi first if it is not running.
# Gamepad (default): left stick = gripper tip forward/back + sideways, right stick up/down = tip up/down,
#   R1/R2 = open/close, hold L1 = slow, START = back to the look-down start pose.
# Usage: bash scripts/05_teleop.sh              gamepad (TELEOP_TYPE in config.env)
#        bash scripts/05_teleop.sh --scripted   fixed waypoints, for the "calibrated motion" video (step 1)
#        bash scripts/05_teleop.sh --probe      print the gamepad's axis/button numbers (no robot needed)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

case "${1:-}" in
  --probe)
    if [[ "$PAD_LOCATION" == pi ]]; then
      vendor_stopped  # the boot pad program would turn these presses into motion
      ssh -t "$PI_HOST" "cd ~/$PI_DIR/lerobot_robot_spiderpi && $PI_PYTHON -m lerobot_robot_spiderpi.probe_gamepad --output ~/$PI_DIR/pad_probe.jsonl"
      scp -q "$PI_HOST:$PI_DIR/pad_probe.jsonl" "$KIT_DIR/evidence/01_setup/pad_probe_$(stamp).jsonl"
      exit 0
    fi
    exec "$PY" -m lerobot_teleoperator_spiderpi.probe_gamepad ;;
  --scripted) TF=(--teleop.type=spiderpi_scripted) ; [[ -f "$CALIB_FILE" ]] && TF+=(--teleop.limits_file="$CALIB_FILE") ;;
  *) mapfile -t TF < <(teleop_flags) ;;
esac
[[ "${1:-}" == --probe ]] || ensure_host
# Rerun live viewer only with a desktop display: without one (SSH session) the viewer fails and logging blocks the
# recorder, so the pad seems dead (found 30/11/2026).
DISPLAY_DATA=true
if [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
  DISPLAY_DATA=false; echo 'No desktop display (SSH session?): live viewer off; the robot and recording work as usual.'
fi
logged teleop lr teleoperate "${ROBOT_FLAGS[@]}" "${TF[@]}" --fps="$FPS" --display_data="$DISPLAY_DATA"
