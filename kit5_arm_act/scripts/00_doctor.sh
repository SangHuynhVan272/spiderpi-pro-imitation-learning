#!/usr/bin/env bash
# PC imports/configuration only, works with the robot switched off.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PY" "$KIT_DIR/tools/capture_doctor.py" --calibration "$CALIB_FILE" \
  --home-verified "${HOME_VERIFIED:-false}" --pad-location "$PAD_LOCATION" \
  --home-file="$KIT_DIR/calibration/task_home.json" \
  --output "$KIT_DIR/evidence/01_setup/pc_capture_readiness.json"
