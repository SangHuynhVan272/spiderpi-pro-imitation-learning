#!/usr/bin/env bash
# Interactive pad test in the clone runtime; never installs an autostart service.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
case "${1:-}" in
  --status) ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON walk_boot.py status" ;;
  --walk)
    require_pi
    require_measured_setup
    vendor_stopped
    kitpad_pause
    finish_pad_test() {
      local rc=$?
      trap - EXIT
      if ! kitpad_resume; then echo '[FAIL] Boot-pad resume failed; check --status before continuing.' >&2; (( rc != 0 )) || rc=1; fi
      exit "$rc"
    }
    trap finish_pad_test EXIT
    echo 'Clone pad test: keep this terminal open. Ctrl+C ends the test and restores the previous boot pad.'
    ssh -t "$PI_HOST" "cd ~/$PI_DIR && exec $PI_PYTHON kit5_walk_pad_service.py --sdk-path '$SDK_PATH' --port '$SERIAL_PORT' --calibration-file ~/$PI_DIR/calibration/$ROBOT_ID.json --mode-button ${MODE_BUTTON:-auto} --legs ${LEGS_MODE:-stand} --cool-arm ${COOL_ARM:-hold} --thermal-mode ${THERMAL_MODE:-off} ${GAIT_FLAGS[*]} ${BOOT_PAD_EXTRA:-}" ;;
  *) echo 'Usage: 02_boot_pad.sh --walk (interactive clone pad test) | --status. No boot service is replaced.' >&2; exit 2 ;;
esac
