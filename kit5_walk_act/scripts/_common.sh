# KIT5 walk task: copy of kit5_arm_act/scripts/_common.sh. Reads the arm task's config.env and calibration from the
# main checkout (read only), then walk.env overrides (Pi folder, dataset, gait). Uses this worktree's plugins.
set -euo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$KIT_DIR/.." && pwd)"
PLUGINS_DIR="$REPO_DIR/plugins"
MAIN_KIT_DIR="${KIT5_MAIN_KIT_DIR:-$REPO_DIR/kit5_arm_act}"
[[ "$MAIN_KIT_DIR" == "$REPO_DIR/kit5_arm_act" ]] || {
  echo 'Clone scripts require the arm config/calibration inside this clone.' >&2; exit 2;
}

[[ -f "$MAIN_KIT_DIR/config.env" ]] || { echo "Missing $MAIN_KIT_DIR/config.env (arm task config)." >&2; exit 1; }
# shellcheck disable=SC1091
source "$MAIN_KIT_DIR/config.env"
# shellcheck disable=SC1091
source "$KIT_DIR/walk.env"
source "$REPO_DIR/tools/pi_test_target.sh"
require_pi_test_target kit5walk_clone
# Carry task (20/11): KIT5_TASK=carry adds carry.env on top (own dataset, task string, pad flow, policy).
KIT5_TASK="${KIT5_TASK:-walk}"
case "$KIT5_TASK" in
  walk) ;;
  # shellcheck disable=SC1091
  carry) source "$KIT_DIR/carry.env" ;;
  *) echo "KIT5_TASK must be walk or carry (got $KIT5_TASK)" >&2; exit 1 ;;
esac
KIT_TASK="${KIT_TASK:-walk}"
TASK_FLOW="${TASK_FLOW:-walk}"
RECORDING_PLAN="${RECORDING_PLAN:-eval/recording_plan_walk_v1.csv}"
# The plugins are installed (editable) from the main checkout; the walk code lives in this worktree.
export PYTHONPATH="$PLUGINS_DIR/lerobot_robot_spiderpi:$PLUGINS_DIR/lerobot_teleoperator_spiderpi${PYTHONPATH:+:$PYTHONPATH}"
# One-off runs without editing config.env, e.g. a short pipeline check:
#   KIT5_POLICY_NAME=act_spiderpi_smoke KIT5_TRAIN_STEPS=2000 bash scripts/08_train.sh local
POLICY_NAME="${KIT5_POLICY_NAME:-$POLICY_NAME}"
TRAIN_STEPS="${KIT5_TRAIN_STEPS:-$TRAIN_STEPS}"
# Pilot data kept apart from the real dataset (never mix FPS or setups in one dataset), e.g.
#   KIT5_DATASET_NAME=spiderpi_pilot_20261115 bash scripts/06_record.sh 5   (same variable for 07_dataset.sh)
DATASET_NAME="${KIT5_DATASET_NAME:-$DATASET_NAME}"
case "$TASK_FLOW:$DATASET_NAME" in
  carry:spiderpi_carry_v2) RECORDING_PLAN="eval/recording_plan_carry_v2.csv" ;;
  carry:spiderpi_carry_v2_pilot) RECORDING_PLAN="eval/recording_plan_carry_v2_pilot.csv" ;;
  carry:spiderpi_carry_v3_pilotA) RECORDING_PLAN="eval/recording_plan_carry_v3_pilotA.csv" ;;  # 22/11 grasp style test
  carry:spiderpi_carry_v3_pilotB) RECORDING_PLAN="eval/recording_plan_carry_v3_pilotB.csv" ;;
  carry:spiderpi_carry_v3A) RECORDING_PLAN="eval/recording_plan_carry_v3A.csv" ;;  # 24/11: straight block, grasp style A (as F)
  carry:spiderpi_carry_steptest*) RECORDING_PLAN="eval/recording_plan_carry_steptest.csv" ;;  # 24/11: pad step calibration, not for training
  carry:spiderpi_carry_v4*)  # 24/11: v3A task with the calibrated gait (eval/THU_BU_LECH_20261124.vi.md): stride 51 mm,
    # -2.5 deg drift trim after forward steps 2, 5, 8 (...); recording, eval and the setup contract all use these.
    RECORDING_PLAN="eval/recording_plan_carry_v4.csv"
    GAIT_STRIDE_MM="${KIT5_GAIT_STRIDE_MM:-51}"; GAIT_FORWARD_TRIM_DEG="${KIT5_GAIT_FORWARD_TRIM_DEG:--2.5}"
    GAIT_FORWARD_TRIM_EVERY="${KIT5_GAIT_FORWARD_TRIM_EVERY:-3}"; GAIT_FORWARD_TRIM_FIRST="${KIT5_GAIT_FORWARD_TRIM_FIRST:-2}" ;;
esac
# shellcheck disable=SC1091
source "$KIT_DIR/scripts/_lerobot.sh"
PY="${LEROBOT_PY:-python}"
[[ "$PY" != */* ]] || export PATH="$(dirname "$PY"):$PATH"
PAD_LOCATION="${PAD_LOCATION:-pi}"
PAD_PROFILE="${PAD_PROFILE:-auto}"

# Wi-Fi link test before the camera stream starts (06_record.sh, 11_carry_eval.sh robot/demo; full test in
# 00_find_pi.sh). KIT5_SKIP_LINK_CHECK=1 skips it.
check_link() {
  if [[ "${KIT5_SKIP_LINK_CHECK:-0}" == 1 ]]; then echo 'Wi-Fi link check skipped (KIT5_SKIP_LINK_CHECK=1).'; return 0; fi
  python3 "$REPO_DIR/tools/wifi_link_check.py" "$PI_HOST" --seconds 4 --quick || {
    echo 'Fix the Wi-Fi link, then run the same command again (to start anyway, put KIT5_SKIP_LINK_CHECK=1 before it).' >&2
    return 1
  }
}

DATASET_REPO="local/$DATASET_NAME"
DATASET_ROOT="$KIT_DIR/data/$DATASET_NAME"
CALIB_FILE="$MAIN_KIT_DIR/calibration/$ROBOT_ID.json"   # arm calibration and HOME: shared with the arm task
# HOME: the arm task's measured HOME (main checkout, read only), unless the task has its own (carry.env, 20/11).
HOME_FILE="${TASK_HOME_FILE:-$MAIN_KIT_DIR/calibration/task_home.json}"
PI_HOME_NAME="${PI_HOME_NAME:-task_home.json}"  # the same HOME record on the Pi, in ~/$PI_DIR
PI_IP="${PI_HOST#*@}"
mkdir -p "$KIT_DIR/data" "$KIT_DIR/outputs" "$KIT_DIR/logs"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$KIT_DIR/outputs/lerobot_cache}"

ROBOT_FLAGS=(
  --robot.type=spiderpi_arm_client
  --robot.remote_ip="$PI_IP"
  --robot.id="$ROBOT_ID"
  --robot.cameras="{arm: {type: opencv, index_or_path: $CAMERA_INDEX, width: 640, height: 480, fps: ${CAMERA_FPS:-30}}}"
  --robot.gait=true
)
# Evaluation only: allow older host frames before the client stops the run (default 0.5 s). Set per run, e.g.
# KIT5_MAX_OBS_AGE_S=1.5 (carry v2 eval 22/11: two runs ended on 0.6 / 1.1 s old frames, USB dock unstable).
if [[ -n "${KIT5_MAX_OBS_AGE_S:-}" ]]; then ROBOT_FLAGS+=(--robot.max_observation_age_s="$KIT5_MAX_OBS_AGE_S"); fi
# Same values on the host (--gait-*) and in the setup contract.
GAIT_FLAGS=(--gait-stride-mm "$GAIT_STRIDE_MM" --gait-side-mm "$GAIT_SIDE_MM" --gait-turn-deg "$GAIT_TURN_DEG"
  --gait-fine-fraction "$GAIT_FINE_FRACTION" --gait-speed "$GAIT_SPEED" --gait-turn-speed "$GAIT_TURN_SPEED")
if [[ "${GAIT_FORWARD_TRIM_DEG:-0}" != 0 ]]; then  # only when on: hosts and contracts without the trim stay as before
  GAIT_FLAGS+=(--gait-forward-trim-deg "$GAIT_FORWARD_TRIM_DEG" --gait-forward-trim-every "$GAIT_FORWARD_TRIM_EVERY")
  [[ "${GAIT_FORWARD_TRIM_FIRST:-0}" == 0 ]] || GAIT_FLAGS+=(--gait-forward-trim-first "$GAIT_FORWARD_TRIM_FIRST")
fi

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
    flags+=(--teleop.gait=true --teleop.mode_button="${MODE_BUTTON:-12}" --teleop.start_mode=legs)
    # carry: every episode opens in ARM; START = HOME keeping the gripper -> LEGS; R1 in LEGS = open (teleop.py)
    if [[ "$TASK_FLOW" == carry ]]; then flags+=(--teleop.task_flow=carry); fi
    # carry: no manual wrist tilt, as on the boot pad: right stick = Z only, Y/A unused; the reach schedule still
    # sets the pitch. TELEOP_EXTRA below can override.
    if [[ "$TASK_FLOW" == carry ]]; then
      flags+=(--teleop.pitch_speed=0 --teleop.tilt_up_button=-1 --teleop.tilt_down_button=-1)
    fi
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
  "$PY" - "$CALIB_FILE" "$HOME_FILE" "$HOME_PULSES" <<'PY'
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
  EXPECTED_SETUP_FILE="$KIT_DIR/outputs/current_setup_${ROBOT_ID}_${KIT_TASK}.json"  # walk / carry
  "$PY" -m lerobot_robot_spiderpi.setup_contract current --gait "${GAIT_FLAGS[@]}" \
    --home-file "$HOME_FILE" --calibration-file "$CALIB_FILE" \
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
# Walk sessions own the pad completely: whichever boot pad runs (kit5-walk-pad or the arm task's kit5-pad) is stopped
# for the session and started again after it (pi/walk_boot.py pause / resume; unit files unchanged). So whatever mode
# the boot pad was left in, the PC never waits for a hand-over that may not come.
# The Wi-Fi link to the robot hotspot can drop now and then: bring the HW-54001210 profile up again instead of
# hanging on the first ssh.
# 28/11: on the Pi's own Wi-Fi hotspot the Pi has no Internet, so no NTP: after a reboot its clock was 6.6 h behind
# (logs' obs_host_age_ms and Pi log times wrong; the 1.5 s frame guard is offset-safe). Set it from the PC when off > 2 s.
sync_pi_clock() {
  # Test sessions do not change the Pi system clock or other original system settings.
  return 0
}
warn_wifi_powersave() {
  local dev ps con
  dev=$(ip route get "${PI_HOST#*@}" 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -1)
  [[ -n "$dev" && -d "/sys/class/net/$dev/wireless" ]] || return 0
  # Keep this optional diagnostic from aborting deploy/host startup under set -euo pipefail.
  ps=$("$(command -v iw || echo /usr/sbin/iw)" dev "$dev" get power_save 2>/dev/null | awk '{print $NF}') || ps=unknown
  case "$ps" in
    off) return 0 ;;
    on) ;;
    *) echo "WARNING: Wi-Fi power saving on $dev could not be checked; continuing. If 'iw' is missing, install it with: sudo apt install iw" >&2; return 0 ;;
  esac
  con=$(nmcli -g GENERAL.CONNECTION dev show "$dev" 2>/dev/null) || con="$dev"
  echo "WARNING: Wi-Fi power saving is ON on $dev ($con); the link can stall and stop the session. Fix, then retry:" >&2
  echo "  nmcli con modify \"$con\" 802-11-wireless.powersave 2 && nmcli con up \"$con\"" >&2
}
require_pi() {
  local i
  for i in $(seq 1 12); do
    ssh -o ConnectTimeout=3 -o BatchMode=yes "$PI_HOST" true 2>/dev/null && { sync_pi_clock; warn_wifi_powersave; return 0; }
    if (( i == 1 )); then
      echo "Pi $PI_HOST not reachable; reconnecting to the robot hotspot HW-54001210 and waiting (up to ~40 s)..." >&2
      nmcli connection up HW-54001210 >/dev/null 2>&1 || true
    fi
    sleep 2
  done
  echo "Pi $PI_HOST still not reachable: check the robot is on (Pi boots ~40 s) and the PC is on the robot hotspot HW-54001210, then retry." >&2
  exit 1
}
kitpad_pause() {
  local tty=(); [[ -t 0 ]] && tty=(-t)  # sudo on the Pi may ask for the password
  ssh "${tty[@]}" "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON walk_boot.py pause"
}
kitpad_resume() {
  if host_running; then echo '[FAIL] Walk host still running: boot pad stays paused.' >&2; return 1; fi
  local tty=(); [[ -t 0 ]] && tty=(-t)
  ssh "${tty[@]}" "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON walk_boot.py resume"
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
  [[ "$PAD_LOCATION" != pi ]] || entry="exec $PI_PYTHON pad_walk.py"
  echo "cd ~/$PI_DIR && $PI_PYTHON vendor_mode.py check && $entry --sdk-path '$SDK_PATH'" \
    "--port $SERIAL_PORT --calibration-file $cal --cameras arm=$CAMERA_INDEX --home $HOME_PULSES --home-file ~/$PI_DIR/$PI_HOME_NAME" \
    "--thermal-mode $thermal_mode $heat_flags" \
    "--cool-arm ${COOL_ARM:-hold} --sit-lift-mm ${SIT_LIFT_MM:-70}" \
    "--fps ${CAMERA_FPS:-30} --move-time-s ${MOVE_TIME_S:-0.1} --max-relative-target ${MAX_RELATIVE_TARGET:-40}" \
    "--rest-pose ${REST_POSE:-home} --grip-squeeze ${GRIP_SQUEEZE:-25} --legs ${LEGS_MODE:-stand} ${GAIT_FLAGS[*]} ${HOST_EXTRA:-}"
}
# "[l]erobot" so the pattern does not match the remote shell that carries this very command line.
HOST_PATTERN="^$PI_PYTHON (.*lerobot_robot_spiderpi[.]host|pad_walk[.]py|setup_home[.]py)"
host_running() { ssh "$PI_HOST" "pgrep -u \$(id -u) -f '$HOST_PATTERN' >/dev/null"; }

# Start the host in the background and wait until it is ready (keep leg posture, arm at measured task pose).
start_host_bg() {
  require_pi
  [[ " $* " == *" --mock "* ]] || prepare_expected_setup
  vendor_stopped
  [[ " $* " == *" --mock "* ]] || kitpad_pause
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
  rotate_host_logs
  ssh "$PI_HOST" "nohup bash -c \"$(host_command) $*\" > $HOST_LOG 2>&1 < /dev/null &"
  # The KIT5 boot pad hands the servo bus over by itself (no sudo); if it is cooling the robot down, the host waits
  # until the robot stood up again (up to 15 min) instead of failing after 60 s.
  local waited=0 said=""
  while (( waited < 900 )); do
    if ssh "$PI_HOST" "grep -q 'host ready' $HOST_LOG 2>/dev/null"; then
      echo "Host ready. End this session with B or 04_start_host.sh --stop; cleanup restores the previous boot pad."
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

# Run rotation in bash: Pi login shells such as zsh reject an empty host.log.* glob.
rotate_host_logs() {
  ssh "$PI_HOST" "bash -s -- '$PI_DIR'" <<'REMOTE'
set -euo pipefail
folder="$HOME/$1"
if [[ -f "$folder/host.log" ]]; then
  mv -f "$folder/host.log" "$folder/host.log.$(date +%Y%m%d_%H%M%S)"
fi
find "$folder" -maxdepth 1 -type f -name 'host.log.*' -printf '%f\n' |
  sort -r | tail -n +21 | while IFS= read -r name; do rm -f "$folder/$name"; done
REMOTE
}

# Run a command and keep a copy of its output in logs/ (evidence for the progress reports).
logged() {
  local name="$1"; shift
  local log="$KIT_DIR/logs/$(stamp)_$name.log"
  echo "+ $*" | tee "$log"
  # A viewer spawned by the command can inherit stdout and outlive it. With command | tee,
  # that keeps the pipe open and delays the EXIT trap that stops the host/resumes the pad.
  # Write directly to the log; follow it separately so cleanup waits only for the command.
  local follower parent_pid=$BASHPID status=0
  tail -n +2 --follow=descriptor --sleep-interval=0.1 --pid="$parent_pid" "$log" &
  follower=$!
  "$@" >> "$log" 2>&1 || status=$?
  sleep 0.2  # let the follower flush the final lines before stopping it
  kill "$follower" 2>/dev/null || true
  wait "$follower" 2>/dev/null || true
  echo "Log: $log"
  return "$status"
}
