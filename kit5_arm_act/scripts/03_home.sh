#!/usr/bin/env bash
# PC entry: camera over SSH loopback tunnel, release arm only, Enter saves all five measured HOME positions.
# --set (default): hold arm, Enter releases 21-24, place arm, Enter saves/holds; legs untouched.
# --capture: save current held pose without torque release. --camera: preview only. --view: reopen viewer.
# --capture --candidate FILE: pause KitPad before host handoff, guard all five positions, resume after verified sync.
# --default [B,S,E,W,G]: drive the arm to the fixed HOME (default 499,470,60,240,111, the pose of the reference
#   dataset), check the real feedback and camera view, Enter saves it; no torque release, no hand placement.
DEFAULT_HOME="499,470,60,240,111"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
MODE="${1:---set}"
[[ "$MODE" != --relax ]] || MODE=--set
case "$MODE" in
  --view) exec xdg-open "http://127.0.0.1:${HOME_VIEW_PORT:-8085}/" ;;
  --set|--capture|--camera|--default) ;;
  *) echo 'Usage: 03_home.sh --default [B,S,E,W,G] | --set [--release-gripper] | --capture [--candidate FILE] | --camera | --view' >&2; exit 1 ;;
esac
EXTRA=""
PI_MODE="${MODE#--}"
if (( $# )); then shift; fi
if [[ "$MODE" == --default ]]; then
  goal="${1:-$DEFAULT_HOME}"; (( $# )) && shift
  [[ "$goal" =~ ^[0-9]+(,[0-9]+){4}$ ]] || { echo 'HOME: 5 pulses base,shoulder,elbow,wrist,gripper, e.g. 499,470,60,240,111' >&2; exit 1; }
  [[ -f "$CALIB_FILE" ]] || { echo "Missing $CALIB_FILE: run 03_calibrate.sh first." >&2; exit 1; }
  PI_MODE=goto EXTRA="--goal $goal --home-tolerance-pulses ${HOME_TOLERANCE_PULSES:-20}"
fi
CANDIDATE=""
while (( $# )); do
  case "$1" in
    --release-gripper) [[ "$MODE" == --set ]] || { echo '--release-gripper requires --set' >&2; exit 1; }; EXTRA='--release-gripper'; shift ;;
    --candidate) CANDIDATE="${2:?candidate JSON path}"; shift 2 ;;
    *) echo "Unknown HOME option: $1" >&2; exit 1 ;;
  esac
done
APPLY_ARGS=()
WEB_PORT="${HOME_VIEW_PORT:-8085}"
[[ "$WEB_PORT" =~ ^[0-9]+$ ]] || { echo 'Invalid HOME_VIEW_PORT' >&2; exit 1; }
[[ "${SETUP_ID:-factory_stand}" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo 'SETUP_ID must contain only letters, numbers, underscore, dot or dash.' >&2; exit 1; }
if [[ -n "$CANDIDATE" ]]; then
  [[ "$MODE" == --capture ]] || { echo '--candidate requires --capture' >&2; exit 1; }
  "$PY" - "$CANDIDATE" "$CALIB_FILE" <<'PY'
import json,sys
from pathlib import Path
from lerobot_robot_spiderpi.home import candidate_pose, candidate_goal
from lerobot_robot_spiderpi.hardware import load_limits
from lerobot_robot_spiderpi.setup_contract import digest
from lerobot_teleoperator_spiderpi.arm_ik import validate_cartesian_home
limits=load_limits(sys.argv[2]);record=json.loads(Path(sys.argv[1]).read_text())
pose=candidate_pose(record,limits,calibration_sha256=digest(json.loads(Path(sys.argv[2]).read_text())))
goal=candidate_goal(record,limits,pose)  # HOME = this goal; START/recorder command it
validate_cartesian_home(goal,limits)
if 'command_goal' not in record:
    print('Candidate has no load-corrected goal (use capture_candidate_NNNN.json written by goto); '
          'capture will hold its feedback and verify after loading.',file=sys.stderr)
PY
  scp -q "$CANDIDATE" "$PI_HOST:$PI_DIR/home_candidate_capture.json"
  EXTRA+=' --candidate-file ~/'"$PI_DIR"'/home_candidate_capture.json'
  EXTRA+=" --home-tolerance-pulses ${HOME_TOLERANCE_PULSES:-20}"
  APPLY_ARGS=(--candidate "$CANDIDATE")
fi

VIEW_PID=""; PAD_PAUSED=0; CAPTURE_OK=0
cleanup() {
  local rc=$?
  [[ -z "$VIEW_PID" ]] || kill "$VIEW_PID" 2>/dev/null || true
  if (( PAD_PAUSED )); then
    if (( CAPTURE_OK )) || [[ "$MODE" == --camera ]]; then
      bash "$KIT_DIR/scripts/01_vendor_mode.sh" --resume-kitpad || { echo 'HOME step ended; KitPad resume failed. Inspect status before Pad control.' >&2; rc=1; }
    else
      echo 'HOME capture did not finish. KitPad stays paused; retry capture or explicitly use 01_vendor_mode.sh --resume-kitpad.' >&2
    fi
  fi
  exit "$rc"  # a `return` from an EXIT trap keeps the original status and would hide a failed KitPad resume
}
trap cleanup EXIT
bash "$KIT_DIR/scripts/01_vendor_mode.sh" --kit5
# Pause BEFORE the host exits: boot KitPad must never see a free UART and
# react to a stick/idle timeout using the old HOME during candidate capture.
bash "$KIT_DIR/scripts/01_vendor_mode.sh" --pause-kitpad
PAD_PAUSED=1
if host_running; then
  echo 'Stopping KIT5 controller before opening UART/camera.'
  bash "$KIT_DIR/scripts/04_start_host.sh" --stop
fi
open_view() {
  "$PY" - "$WEB_PORT" <<'PY'
import sys,time,urllib.request
for _ in range(50):
    try:
        with urllib.request.urlopen('http://127.0.0.1:'+sys.argv[1]+'/state',timeout=.5) as response:
            if response.status==200:break
    except OSError:time.sleep(.2)
else:sys.exit(1)
PY
  if command -v xdg-open >/dev/null; then xdg-open "http://127.0.0.1:$WEB_PORT/" >/dev/null 2>&1; fi
}
if [[ "${KIT5_HOME_OPEN_VIEW:-1}" == 1 ]]; then open_view & VIEW_PID=$!; fi
echo "Camera viewer on PC: http://127.0.0.1:$WEB_PORT/"
REMOTE_CAL="~/.cache/huggingface/lerobot/calibration/robots/spiderpi_arm/$ROBOT_ID.json"
ssh -t -o ExitOnForwardFailure=yes -L "127.0.0.1:$WEB_PORT:127.0.0.1:$WEB_PORT" "$PI_HOST" \
  "cd ~/$PI_DIR && exec $PI_PYTHON setup_home.py --mode $PI_MODE --sdk-path '$SDK_PATH' --serial-port '$SERIAL_PORT' --camera '$CAMERA_INDEX' --web-port $WEB_PORT --calibration-file $REMOTE_CAL --legs ${LEGS_MODE:-stand} --setup-id ${SETUP_ID:-factory_stand} $EXTRA"
if [[ "$MODE" != --camera ]]; then
  mkdir -p "$KIT_DIR/calibration"
  scp -q "$PI_HOST:$PI_DIR/task_home.json" "$KIT_DIR/calibration/task_home_from_pi.json"
  "$PY" "$KIT_DIR/tools/apply_home.py" "$KIT_DIR/calibration/task_home_from_pi.json" --kit "$KIT_DIR" "${APPLY_ARGS[@]}"
  CAPTURE_OK=1
  echo 'Measured HOME saved on Pi and PC. START and recorder use this HOME. No data recorded.'
  if [[ ! -f "$CALIB_FILE" ]]; then echo 'Joint-range calibration is still missing: run 03_calibrate.sh before recording, then check HOME again.'; fi
fi
