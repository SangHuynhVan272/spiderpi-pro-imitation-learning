# Sourced by every script: strict mode, paths, config.env, shared LeRobot flags.
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$KIT_DIR/.." && pwd)"
PLUGINS_DIR="$REPO_DIR/plugins"

if [[ ! -f "$KIT_DIR/config.env" ]]; then
  echo "Missing $KIT_DIR/config.env. Run: cp $KIT_DIR/config.env.example $KIT_DIR/config.env and edit it." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$KIT_DIR/config.env"
source "$REPO_DIR/tools/pi_test_target.sh"
require_pi_test_target kit5_clone
# One-off runs without editing config.env, e.g. a short pipeline check:
#   KIT5_POLICY_NAME=act_spiderpi_smoke KIT5_TRAIN_STEPS=2000 bash scripts/08_train.sh local
POLICY_NAME="${KIT5_POLICY_NAME:-$POLICY_NAME}"
TRAIN_STEPS="${KIT5_TRAIN_STEPS:-$TRAIN_STEPS}"
# Pilot data kept apart from the real dataset (never mix FPS or setups in one dataset), e.g.
#   KIT5_DATASET_NAME=spiderpi_pilot_20261115 bash scripts/06_record.sh 5   (same variable for 07_dataset.sh)
DATASET_NAME="${KIT5_DATASET_NAME:-$DATASET_NAME}"
# shellcheck disable=SC1091
source "$KIT_DIR/scripts/_lerobot.sh"
PY="${LEROBOT_PY:-python}"
[[ "$PY" != */* ]] || export PATH="$(dirname "$PY"):$PATH"
PAD_LOCATION="${PAD_LOCATION:-pi}"
PAD_PROFILE="${PAD_PROFILE:-auto}"

DATASET_REPO="local/$DATASET_NAME"
DATASET_ROOT="$KIT_DIR/data/$DATASET_NAME"
CALIB_FILE="$KIT_DIR/calibration/$ROBOT_ID.json"
PI_IP="${PI_HOST#*@}"
mkdir -p "$KIT_DIR/data" "$KIT_DIR/calibration" "$KIT_DIR/outputs" "$KIT_DIR/logs"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$KIT_DIR/outputs/lerobot_cache}"

ROBOT_FLAGS=(
  --robot.type=spiderpi_arm_client
  --robot.remote_ip="$PI_IP"
  --robot.id="$ROBOT_ID"
  --robot.cameras="{arm: {type: opencv, index_or_path: $CAMERA_INDEX, width: 640, height: 480, fps: ${CAMERA_FPS:-30}}}"
)

# HOME_PULSES "b,s,e,w,g" -> "{base: b, shoulder: s, elbow: e, wrist: w, gripper: g}" for --teleop.start_pulses
home_dict() {
  local IFS=, p
  read -r -a p <<< "$HOME_PULSES"
  [[ ${#p[@]} -eq 5 ]] || { echo "HOME_PULSES needs 5 values (base,shoulder,elbow,wrist,gripper)" >&2; exit 1; }
  echo "{base: ${p[0]}, shoulder: ${p[1]}, elbow: ${p[2]}, wrist: ${p[3]}, gripper: ${p[4]}}"
}

teleop_flags() {
  local flags=(--teleop.type="$TELEOP_TYPE")
  if [[ "$TELEOP_TYPE" == "spiderpi_gamepad" ]]; then
    flags+=(--teleop.home="$(home_dict)" --teleop.start_pulses="$(home_dict)" --teleop.button_profile="$PAD_PROFILE")
    if [[ "$PAD_LOCATION" == pi ]]; then flags+=(--teleop.remote_ip="$PI_IP"); fi
  fi
  if [[ -f "$CALIB_FILE" ]]; then
    flags+=(--teleop.limits_file="$CALIB_FILE")
  else
    echo "Missing $CALIB_FILE; run 03_calibrate.sh before teleop/record." >&2
    return 1
  fi
  flags+=("${TELEOP_EXTRA[@]}")
  printf '%s\n' "${flags[@]}"
}

stamp() { date +%Y%m%d_%H%M%S; }

# --- Robot-side host on the Pi ---
HOST_LOG="~/$PI_DIR/host.log"
require_measured_setup() {
  [[ -f "$CALIB_FILE" ]] || { echo "Missing $CALIB_FILE; run 03_calibrate.sh first." >&2; return 1; }
  [[ "${HOME_VERIFIED:-false}" == true ]] || { echo 'Run 03_home.sh --set (or --capture) to save measured HOME on Pi and PC.' >&2; return 1; }
  "$PY" - "$CALIB_FILE" "$KIT_DIR/calibration/task_home.json" "$HOME_PULSES" <<'PY'
import json,sys
from lerobot_robot_spiderpi.home import JOINTS,validate_home
from lerobot_robot_spiderpi.hardware import load_limits
with open(sys.argv[2]) as stream: record=json.load(stream)
if not record.get('operator_selected') or record.get('source')!='real_servo_feedback_operator_selected':
    raise SystemExit('HOME has not been measured/selected on the real robot. Run 03_home.sh --set.')
home=validate_home(record['home'],load_limits(sys.argv[1]))
if ','.join(str(home[j]) for j in JOINTS)!=sys.argv[3]:
    raise SystemExit('config.env and measured task_home.json differ. Run 03_home.sh --capture to sync.')
PY
}
prepare_expected_setup() {
  require_measured_setup
  EXPECTED_SETUP_FILE="$KIT_DIR/outputs/current_setup_${ROBOT_ID}.json"
  "$PY" -m lerobot_robot_spiderpi.setup_contract current \
    --home-file "$KIT_DIR/calibration/task_home.json" --calibration-file "$CALIB_FILE" \
    --home "$HOME_PULSES" --verified "${HOME_VERIFIED:-false}" --setup-id "${SETUP_ID:-factory_stand_v1}" \
    --legs "${LEGS_MODE:-stand}" --camera "$CAMERA_INDEX" --fps "$FPS" --task "$TASK" \
    --thermal-mode "${THERMAL_MODE:-off}" --camera-fps "${CAMERA_FPS:-30}" \
    --move-time-s "${MOVE_TIME_S:-0.1}" --max-relative-target "${MAX_RELATIVE_TARGET:-40}" \
    --grip-squeeze "${GRIP_SQUEEZE:-25}" --home-tolerance-pulses "${HOME_TOLERANCE_PULSES:-20}" \
    --output "$EXPECTED_SETUP_FILE" >/dev/null
  local flag
  for flag in "${ROBOT_FLAGS[@]}"; do [[ "$flag" != --robot.expected_setup_file=* ]] || return 0; done
  ROBOT_FLAGS+=(--robot.expected_setup_file="$EXPECTED_SETUP_FILE")
}
# Pause the boot pad controller (Hiwonder or kit5-pad) if it holds the pad/servo bus. Reboot or
# 01_vendor_mode.sh --vendor gives the pad back afterwards.
vendor_stopped() {
  ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON vendor_mode.py check 2>/dev/null" && return 0
  # Only reached when the robot booted into the Hiwonder programs (--boot-vendor): with --boot-kit5 (normal state)
  # check passes and the KIT5 boot pad hands over the bus itself, no sudo.
  echo "Pausing the Hiwonder pad program on the Pi for this KIT5 session (back after reboot or 01_vendor_mode.sh --vendor)."
  local tty=(); [[ -t 0 ]] && tty=(-t)  # sudo on the Pi may ask for the password
  ssh "${tty[@]}" "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON vendor_mode.py pause && $PI_PYTHON vendor_mode.py check"
}
host_command() {
  local cal="~/$PI_DIR/calibration/$ROBOT_ID.json"
  local thermal_mode="${THERMAL_MODE:-off}" heat_flags=""
  case "$thermal_mode" in
    off|monitor) ;;
    guard)
      heat_flags="--temp-warn-c ${TEMP_WARN_C:-65} --temp-rest-c ${TEMP_REST_C:-75} --temp-stop-c ${TEMP_STOP_C:-82} --resume-arm-c ${RESUME_ARM_C:-50} --resume-leg-c ${RESUME_LEG_C:-55}" ;;
    *) echo 'THERMAL_MODE must be off, monitor or guard' >&2; return 1 ;;
  esac
  local entry="cd lerobot_robot_spiderpi && exec $PI_PYTHON -m lerobot_robot_spiderpi.host"
  [[ "$PAD_LOCATION" != pi ]] || entry="exec $PI_PYTHON pad_kit5.py"
  echo "cd ~/$PI_DIR && $PI_PYTHON vendor_mode.py check && $entry --sdk-path '$SDK_PATH'" \
    "--port $SERIAL_PORT --calibration-file $cal --cameras arm=$CAMERA_INDEX --home $HOME_PULSES --home-file ~/$PI_DIR/task_home.json" \
    "--thermal-mode $thermal_mode $heat_flags" \
    "--cool-arm ${COOL_ARM:-hold} --sit-lift-mm ${SIT_LIFT_MM:-70}" \
    "--fps ${CAMERA_FPS:-30} --move-time-s ${MOVE_TIME_S:-0.1} --max-relative-target ${MAX_RELATIVE_TARGET:-40}" \
    "--rest-pose ${REST_POSE:-home} --grip-squeeze ${GRIP_SQUEEZE:-25} --legs ${LEGS_MODE:-stand} ${HOST_EXTRA:-}"
}
# "[l]erobot" so the pattern does not match the remote shell that carries this very command line.
HOST_PATTERN="^$PI_PYTHON (.*lerobot_robot_spiderpi[.]host|pad_kit5[.]py|pad_test_kit5[.]py|pad_xyz_kit5[.]py|setup_home[.]py)"
host_running() { ssh "$PI_HOST" "pgrep -u \$(id -u) -f '$HOST_PATTERN' >/dev/null"; }

# Start the host in the background and wait until it is ready (keep leg posture, arm at measured task pose).
start_host_bg() {
  [[ " $* " == *" --mock "* ]] || prepare_expected_setup
  vendor_stopped
  if ssh "$PI_HOST" "pgrep -u \$(id -u) -f '[p]ad_test_kit5.py|[p]ad_xyz_kit5.py|[s]etup_home.py' >/dev/null"; then
    echo 'Pad controller or HOME/camera setup is running. Finish it or stop with 04_start_host.sh --stop before the calibrated host.' >&2
    return 1
  fi
  if host_running; then
    # B or a pad dropout latches the host (no more targets). A new session needs a fresh host, not this one.
    if ssh "$PI_HOST" "grep -q 'restart the KIT5 host' $HOST_LOG 2>/dev/null"; then
      echo "Host on $PI_HOST stopped accepting targets (B pressed or pad lost); restarting it."
      bash "$KIT_DIR/scripts/04_start_host.sh" --stop
    else
      if [[ " $* " != *" --mock "* ]]; then
        local signature
        signature="$("$PY" -c 'import sys; from lerobot_robot_spiderpi.setup_contract import read_manifest,digest; print(digest(read_manifest(sys.argv[1])["contract"]["runtime"]))' "$EXPECTED_SETUP_FILE")"
        ssh "$PI_HOST" "grep -q 'SETUP_SIGNATURE $signature' $HOST_LOG" || {
          echo 'Existing host has another HOME/stance/configuration (or old code). Stop it before starting this session.' >&2; return 1;
        }
      fi
      echo "Host already running on $PI_HOST with the expected setup"; return 0
    fi
  fi
  echo "Starting the host on $PI_HOST: keep current legs; move arm to measured HOME_PULSES."
  # Keep the previous host log (KIT5 15/11: restarting after an unexplained stop deleted the evidence); 20 kept.
  ssh "$PI_HOST" "if [ -f $HOST_LOG ]; then mv -f $HOST_LOG $HOST_LOG.\$(date +%Y%m%d_%H%M%S); fi; ls -1t $HOST_LOG.* 2>/dev/null | tail -n +21 | xargs -r rm -f; nohup bash -c \"$(host_command) $*\" > $HOST_LOG 2>&1 < /dev/null &"
  # The KIT5 boot pad hands the servo bus over by itself (no sudo); if it is cooling the robot down, the host waits
  # until the robot stood up again (up to 15 min) instead of failing after 60 s.
  local waited=0 said=""
  while (( waited < 900 )); do
    if ssh "$PI_HOST" "grep -q 'host ready' $HOST_LOG 2>/dev/null"; then
      echo "Host ready. The boot pad takes the robot back when the host stops (04_start_host.sh --stop, B, or no PC for 2 min)."
      return 0
    fi
    if ! host_running; then break; fi
    if ssh "$PI_HOST" "grep -q 'boot pad is cooling' $HOST_LOG 2>/dev/null"; then
      [[ -n "$said" ]] || { echo "KitPad is cooling the arm; waiting until all arm servos are <= ${RESUME_ARM_C:-50} C before HOME and host start."; said=1; }
      if (( waited % 10 == 0 )); then
        ssh "$PI_HOST" "journalctl -u kit5-pad.service -n 1 --no-pager -o cat 2>/dev/null" || true
      fi
    elif (( waited >= 60 )); then break
    fi
    sleep 1; waited=$(( waited + 1 ))
  done
  echo "Host did not start. Last lines of $HOST_LOG:" >&2
  ssh "$PI_HOST" "tail -n 20 $HOST_LOG" >&2 || true
  exit 1
}
ensure_host() { start_host_bg; }

# Run a command and keep a copy of its output in logs/ (evidence for the progress reports).
logged() {
  local name="$1"; shift
  local log="$KIT_DIR/logs/$(stamp)_$name.log"
  echo "+ $*" | tee "$log"
  local statuses=()
  if "$@" 2>&1 | tee -a "$log"; then
    statuses=("${PIPESTATUS[@]}")
  else
    statuses=("${PIPESTATUS[@]}")
  fi
  echo "Log: $log"
  if (( statuses[0] != 0 )); then return "${statuses[0]}"; fi
  return "${statuses[1]}"
}
