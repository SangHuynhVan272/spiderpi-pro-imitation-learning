#!/usr/bin/env bash
# Walk task (copy of kit5_arm_act/scripts/06_record.sh): one continuous episode walk -> stop -> grasp -> release.
# Every episode starts in LEGS mode (2 beeps on MODE); MODE switches legs <-> arm during the episode (arm = 1 beep).
# Legs mode: left stick / D-pad = forward, back, side steps; L2 / R2 = turn; hold L1 = fine steps. Arm stays at HOME.
# Arm mode: as in the arm task. The first stick / D-pad / R1 R2 / L2 / Y A motion in READY starts recording.
# Arm-task notes below; walk changes: READY waits for START (arm checked at HOME), not a stick touch (AUTO_START=false):
#   READY: the first stick/D-pad/R1/R2/Y/A motion starts recording (beep); SELECT also starts it
#   SELECT during capture: SAVING -> SAVED -> HOME -> READY next episode
#   X (left face button): DISCARDING -> DISCARDED -> HOME -> READY same episode
#   B: stop and discard unfinished attempt. Saved episodes remain. Terminal PC shows each transition.
#   READY idle > READY_IDLE_REST_S: arm to the rest pose (RESTING); first motion -> HOME, 1 s, beep, record.
#   THERMAL_MODE=off (default): no KIT5 thermal gates/cooling. The legacy COOLING flow is guard-only.
# Carry task (KIT5_TASK=carry, carry.env, README section 6): each episode opens in ARM mode; grasp (sticks + R2),
#   START = arm HOME keeping the gripper, then LEGS automatically (1 beep, recorded); D-pad walk; R1 = open; SELECT.
# Usage: bash scripts/06_record.sh [NUM_EPISODES]        (carry: KIT5_TASK=carry bash scripts/06_record.sh [N])
#   The first run creates data/<DATASET_NAME>; later runs append (--resume) to the same dataset.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
# One recorder at a time: two clients on one host split its frames and acknowledgements and both stop (19/11).
if pgrep -u "$(id -u)" -f '[l]erobot_teleoperator_spiderpi.record' >/dev/null; then
  echo 'Another recording is already running (other terminal tab?). Use that one, or stop it with B first.' >&2; exit 1
fi
if [[ "$TASK_FLOW" == carry && "$DATASET_NAME" == spiderpi_walk* ]]; then
  echo "Carry recording must not go into the walk dataset $DATASET_NAME (use spiderpi_carry_<name>)." >&2; exit 1
fi
if [[ "$TASK_FLOW" != carry && "$DATASET_NAME" == spiderpi_carry* ]]; then
  echo "Dataset $DATASET_NAME is a carry dataset: run with KIT5_TASK=carry." >&2; exit 1
fi
echo "Task: $KIT5_TASK ($TASK_FLOW flow) -> dataset $DATASET_NAME; task string: $TASK"
NUM="${1:-$EPISODES_PER_SESSION}"
[[ "$NUM" =~ ^[1-9][0-9]*$ ]] || { echo 'Episode count must be a positive integer.' >&2; exit 1; }
prepare_expected_setup
# A session that stopped with an error leaves KIT5_CAPTURE_ERROR.json; say what to do instead of only refusing.
if [[ -f "$DATASET_ROOT/KIT5_CAPTURE_ERROR.json" ]]; then
  saved=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_episodes"])' "$DATASET_ROOT/meta/info.json" \
    2>/dev/null || echo 0)
  echo "[FAIL] The last session into $DATASET_NAME stopped with an error ($DATASET_ROOT/KIT5_CAPTURE_ERROR.json):" >&2
  cat "$DATASET_ROOT/KIT5_CAPTURE_ERROR.json" >&2; echo >&2
  if [[ "$saved" == 0 ]]; then
    echo "No episode was saved in it. Fix the cause (README section 14), then delete the folder and record again:" >&2
    echo "  rm -rf \"$DATASET_ROOT\"" >&2
  else
    echo "Episodes 0-$(( saved - 1 )) were saved before the error; the episode in progress was not." >&2
    echo "Check them (section 7), then remove KIT5_CAPTURE_ERROR.json to continue, or record under a new name." >&2
  fi
  exit 1
fi
"$PY" -m lerobot_robot_spiderpi.setup_contract check-dataset "$DATASET_ROOT" --expected "$EXPECTED_SETUP_FILE"
check_link  # before the host streams the camera: a weak link would make the pad lag, then stop the session

RESUME=()
if [[ -d "$DATASET_ROOT/meta" ]]; then
  RESUME=(--resume=true)
  echo "Appending to existing dataset $DATASET_ROOT"
fi
count_episodes() {  # total episodes in the dataset so far (0 before the first session)
  "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_episodes"])' "$DATASET_ROOT/meta/info.json" \
    2>/dev/null || echo 0
}
# Recording uses full servo writes, as for all recorded data. A rollout host (--write-changed-joints) left running
# after an eval would otherwise be reused here because its setup signature is the same.
if host_running && ssh "$PI_HOST" "grep -q 'Servo writes: changed joints only' $HOST_LOG 2>/dev/null"; then
  echo 'Stopping the rollout host (changed-joint writes) before recording.'
  bash "$KIT_DIR/scripts/04_start_host.sh" --stop
fi
# Install cleanup before starting the host: a startup error can also leave the boot pad paused.
mkdir -p "$KIT_DIR/logs"
SESSION_MARK="$KIT_DIR/logs/.record_session_start"; touch "$SESSION_MARK"  # logs newer than this belong to this session
cleanup_recording() {
  local rc=$? host_log stop_ok=1
  trap - EXIT
  if (( rc != 0 )); then echo "[FAIL] Recording exited with code $rc. Inspect recorder and Pi host logs below." >&2; fi
  if ! bash "$KIT_DIR/scripts/04_start_host.sh" --stop; then
    stop_ok=0
    echo '[FAIL] Host cleanup or boot-pad resume failed. Check 02_boot_pad.sh --status before using the pad.' >&2
    (( rc != 0 )) || rc=1
  fi
  if (( rc != 0 )); then
    # Only this session's copy: an older log would point at the wrong cause.
    host_log=$(find "$KIT_DIR/logs" -maxdepth 1 -name '*_host.log' -newer "$SESSION_MARK" -printf '%T@ %p\n' 2>/dev/null |
      sort -rn | head -n 1 | cut -d ' ' -f 2-) || host_log=''
    if [[ -n "$host_log" ]]; then
      echo "Pi host log: $host_log" >&2; tail -n 25 "$host_log" >&2
      if grep -qE 'Position feedback incomplete|No position feedback' "$host_log"; then
        echo '[HINT] The Pi host stopped because the arm servos stopped answering (servo bus or power), not the network.' >&2
        echo '       Power the robot off and on, charge the battery, run 02_kit_check.sh, then record again (README section 14).' >&2
      fi
    elif (( ! stop_ok )); then
      echo '[HINT] The Pi could not be reached, so its host log was not copied: the PC lost the network link.' >&2
      echo '       Check the Wi-Fi (nmcli con up HW-54001210, 00_find_pi.sh), then 04_start_host.sh --stop (README section 14).' >&2
    fi
  fi
  rm -f "$SESSION_MARK"
  exit "$rc"
}
trap cleanup_recording EXIT
ensure_host
FIRST=$(count_episodes)
mapfile -t TF < <(teleop_flags)
PLAN_FLAG=()  # carry: READY shows this episode's plan row (block colour / yaw / offset, robot start)
[[ "$TASK_FLOW" != carry ]] || PLAN_FLAG=(--plan_file="$KIT_DIR/$RECORDING_PLAN")
if [[ "$TASK_FLOW" == carry ]]; then
  echo "Session: $NUM episodes at $FPS Hz. READY: START records in ARM; grasp R2 -> START (HOME, block kept, LEGS) -> D-pad -> R1 -> SELECT."
else
  echo "Session: $NUM episodes at $FPS Hz. READY: robot at the start, press START (arm HOME) to record; SELECT saves."
fi
bash "$KIT_DIR/scripts/plan.sh" "$FIRST" "$NUM"   # block cell and start pose per episode
[[ "$EPISODE_TIME_S" != 0 ]] || echo 'No per-episode time limit. SELECT saves; X discards; START = arm HOME; hold B 0.5 s to stop.'
# Rerun live viewer only with a desktop display: without one (SSH session) the viewer fails and logging blocks the
# recorder, so the pad seems dead (found 30/11/2026). KIT5_DISPLAY_DATA=false turns it off anyway (less PC load).
DISPLAY_DATA="${KIT5_DISPLAY_DATA:-true}"
if [[ "$DISPLAY_DATA" == true && -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
  DISPLAY_DATA=false; echo 'No desktop display (SSH session?): live viewer off; the robot and recording work as usual.'
fi
# PC encodes in background during capture; finishing queues/video/data/metadata can still take time at save.
logged record "$PY" -u -m lerobot_teleoperator_spiderpi.record "${ROBOT_FLAGS[@]}" "${TF[@]}" --display_data="$DISPLAY_DATA" \
  --setup_contract_file="$EXPECTED_SETUP_FILE" \
  --status_path="$KIT_DIR/outputs/recording_state.json" --home_tolerance_pulses="${HOME_TOLERANCE_PULSES:-20}" \
  --auto_start="${AUTO_START:-true}" --ready_idle_rest_s="${READY_IDLE_REST_S:-15}" --rest_pose="${REST_POSE:-home}" \
  --dataset.repo_id="$DATASET_REPO" --dataset.root="$DATASET_ROOT" --dataset.push_to_hub=false \
  --dataset.fps="$FPS" --dataset.num_episodes="$NUM" \
  --dataset.episode_time_s="$EPISODE_TIME_S" --dataset.reset_time_s="$RESET_TIME_S" \
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 \
  --dataset.rgb_encoder.vcodec=h264 --dataset.rgb_encoder.video_backend=pyav \
  --dataset.single_task="$TASK" "${PLAN_FLAG[@]}" "${RESUME[@]}"
LAST=$(( $(count_episodes) - 1 ))
if (( LAST < FIRST )); then echo 'Stopped before any new episode was saved.'; exit 0; fi
mkdir -p "$KIT_DIR/evidence/03_recording"
echo "$(date '+%F %T'),$(( LAST - FIRST + 1 )),$FPS,$FIRST,$LAST" >> "$KIT_DIR/evidence/03_recording/sessions.csv"
echo "Saved episodes $FIRST-$LAST (dataset now has $(( LAST + 1 )))."
"$PY" "$KIT_DIR/tools/check_walk_dataset.py" "$DATASET_ROOT" "$EXPECTED_SETUP_FILE" "$KIT_DIR/$RECORDING_PLAN"
