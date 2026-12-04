#!/usr/bin/env bash
# Rubric step 1: measure the safe range of each arm joint by hand on the Pi, then copy the file to calibration/.
# HOLD THE ARM before pressing Enter: torque is released and the arm will drop.
# The terminal shows a live table (MIN / POS / MAX / RANGE per servo 21-25), like lerobot-calibrate on SO-101.
# Usage: bash scripts/03_calibrate.sh          measure and REPLACE calibration/$ROBOT_ID.json (used by host/teleop)
#        bash scripts/03_calibrate.sh --film   video only: runs a copy of the code from a temporary folder on the Pi,
#                                              never touches ~/$PI_DIR, the running host or calibration/; the measured
#                                              ranges go to evidence/01_setup/calibration_film_<time>.json only
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
STAMP="$(stamp)"

if [[ "${1:-}" == "--film" ]]; then
  if host_running; then
    echo "A KIT5 host is running on the Pi. --film does not stop it: finish that work first, then run again." >&2
    exit 1
  fi
  TMP="/tmp/kit5_calib_film_$STAMP"
  ssh "$PI_HOST" "mkdir -p $TMP"
  rsync -a --exclude '__pycache__' "$PLUGINS_DIR/lerobot_robot_spiderpi/lerobot_robot_spiderpi" "$PI_HOST:$TMP/"
  vendor_stopped
  # The boot pad (kit5-pad) hands the servo bus over by itself and takes it back when this program exits.
  ssh -t "$PI_HOST" "cd $TMP && $PI_PYTHON -m lerobot_robot_spiderpi.host --calibrate \
    --sdk-path '$SDK_PATH' --port $SERIAL_PORT --calibration-file $TMP/calibration_film.json" || status=$?
  mkdir -p "$KIT_DIR/evidence/01_setup"
  if scp -q "$PI_HOST:$TMP/calibration_film.json" "$KIT_DIR/evidence/01_setup/calibration_film_$STAMP.json" 2>/dev/null; then
    echo "Video calibration saved to evidence/01_setup/calibration_film_$STAMP.json"
  fi
  ssh "$PI_HOST" "rm -rf $TMP"
  echo "The calibration in use ($CALIB_FILE) and the code in ~/$PI_DIR on the Pi were NOT changed."
  exit "${status:-0}"
fi

REMOTE_CAL="~/$PI_DIR/calibration/$ROBOT_ID.json"
if host_running; then echo "Stopping the running host (calibration needs the servo bus)"; bash "$KIT_DIR/scripts/04_start_host.sh" --stop; fi
vendor_stopped
ssh -t "$PI_HOST" "cd ~/$PI_DIR/lerobot_robot_spiderpi && $PI_PYTHON -m lerobot_robot_spiderpi.host --calibrate \
  --sdk-path '$SDK_PATH' --port $SERIAL_PORT --calibration-file $REMOTE_CAL"
scp "$PI_HOST:$REMOTE_CAL" "$CALIB_FILE"
mkdir -p "$KIT_DIR/evidence/01_setup"
cp "$CALIB_FILE" "$KIT_DIR/evidence/01_setup/calibration_$STAMP.json"
cat "$CALIB_FILE"
"$PY" "$KIT_DIR/tools/check_calibration_home.py" "$CALIB_FILE" "$HOME_PULSES"
echo "Saved $CALIB_FILE. Next: film the calibrated motion with: bash scripts/05_teleop.sh --scripted"
