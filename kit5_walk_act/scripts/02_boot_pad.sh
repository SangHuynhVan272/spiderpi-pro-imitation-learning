#!/usr/bin/env bash
# Choose the robot's boot pad. --walk: install/enable kit5-walk-pad.service (MODE: walk 1 beep, XYZ 2, vendor legs 3,
# joints 4); kit5-pad.service (arm task) is disabled, its unit file kept. --arm: back to kit5-pad.service.
# --status: which one is enabled/running. Run 01_deploy_pi.sh first. sudo on the Pi may ask for the password.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_pi
tty=(); [[ -t 0 ]] && tty=(-t)
# KIT5_TASK=carry adds --carry (carry.env BOOT_PAD_EXTRA): boot in XYZ (2 beeps), START -> HOME keeping the gripper ->
# WALK (1 beep), R1 in WALK opens the gripper. Without it the walk boot pad is installed.
ARGS="--mode-button ${MODE_BUTTON:-auto} --legs ${LEGS_MODE:-stand} --cool-arm ${COOL_ARM:-hold} --thermal-mode ${THERMAL_MODE:-off} ${GAIT_FLAGS[*]} ${BOOT_PAD_EXTRA:-}"
case "${1:-}" in
  --walk) ssh "${tty[@]}" "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON walk_boot.py install --args '$ARGS'" ;;
  --arm) ssh "${tty[@]}" "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON walk_boot.py arm" ;;
  --status) ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON walk_boot.py status" ;;
  *) sed -n '2,4p' "$0"; exit 1 ;;
esac
