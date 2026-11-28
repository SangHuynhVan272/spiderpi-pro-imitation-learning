#!/usr/bin/env bash
# Which program owns the pad and servo bus on the Pi.
#   --boot-kit5   NORMAL STATE for the course: the robot boots into the KIT5 pad (kit5-pad.service, restarts after
#                 crashes): legs stand up once per boot, arm folds; MODE cycles XYZ as in recording (1 beep) / legs
#                 (2) / arm joints (3). Works without a PC or cable. Hiwonder joystick/spiderpi services are disabled,
#                 not removed. PC sessions (05_teleop, 06_record, 09_eval_trial, 03_home, --health) take the servo bus
#                 over and give it back by themselves, without sudo. MODE_BUTTON in config.env (12).
#   --boot-vendor rollback only: Hiwonder's factory boot programs (joystick.service, spiderpi.service).
#   --kit5        pause a running Hiwonder pad program for a PC session (only needed after --boot-vendor;
#                 06_record / 05_teleop / 03_home / 04_pad_xyz do this automatically).
#   --vendor      restore what was running before --kit5 (or reboot).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
case "${1:---status}" in
  --kit5) MODE=pause ;;
  --pause-kitpad|--resume-kitpad)
    REASON="${2:-home}"
    [[ "$REASON" == home || "$REASON" == rest ]] || { echo 'Pause reason must be home or rest.' >&2; exit 1; }
    MODE="${1#--} --pause-reason $REASON" ;;
  --vendor)
    if host_running; then bash "$KIT_DIR/scripts/04_start_host.sh" --stop; fi
    MODE=restore ;;
  --boot-kit5|--boot-vendor)
    if host_running; then bash "$KIT_DIR/scripts/04_start_host.sh" --stop; fi
    MODE="${1#--}"
    [[ "$MODE" != boot-kit5 ]] || MODE="boot-kit5 --mode-button ${MODE_BUTTON:-auto} --legs ${LEGS_MODE:-stand} --cool-arm ${COOL_ARM:-hold} --thermal-mode ${THERMAL_MODE:-off}" ;;
  --status) MODE=status ;;
  *) echo 'Usage: 01_vendor_mode.sh --kit5 | --vendor | --boot-kit5 | --boot-vendor | --status | --pause-kitpad | --resume-kitpad' >&2; exit 1 ;;
esac
ssh -t "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON vendor_mode.py $MODE"
