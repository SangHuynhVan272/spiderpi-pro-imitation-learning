#!/usr/bin/env bash
# Clone controller handoff only. --kit5 temporarily pauses vendor controllers;
# --vendor restores their recorded activity. No startup service installation is allowed.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
case "${1:---status}" in
  --boot-kit5|--boot-vendor)
    echo 'Clone test mode cannot replace the original startup services.' >&2; exit 2 ;;
esac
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
