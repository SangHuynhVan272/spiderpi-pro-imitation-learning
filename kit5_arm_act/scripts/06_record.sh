#!/usr/bin/env bash
# Rubric step 3: record demonstrations into a local LeRobotDataset. Starts the host on the Pi if needed.
# Everything from the gamepad, no keyboard (one SELECT per episode, AUTO_START=true):
#   READY: the first stick/D-pad/R1/R2/Y/A motion starts recording (beep); SELECT also starts it
#   SELECT during capture: SAVING -> SAVED -> HOME -> READY next episode
#   X (left face button): DISCARDING -> DISCARDED -> HOME -> READY same episode
#   B: stop and discard unfinished attempt. Saved episodes remain. Terminal PC shows each transition.
#   READY idle > READY_IDLE_REST_S: arm to the rest pose (RESTING); first motion -> HOME, 1 s, beep, record.
#   THERMAL_MODE=off (default): no KIT5 thermal gates/cooling. The legacy COOLING flow is guard-only.
# Usage: bash scripts/06_record.sh [NUM_EPISODES]
#   The first run creates data/<DATASET_NAME>; later runs append (--resume) to the same dataset.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
NUM="${1:-$EPISODES_PER_SESSION}"
[[ "$NUM" =~ ^[1-9][0-9]*$ ]] || { echo 'Episode count must be a positive integer.' >&2; exit 1; }
prepare_expected_setup
"$PY" -m lerobot_robot_spiderpi.setup_contract check-dataset "$DATASET_ROOT" --expected "$EXPECTED_SETUP_FILE"

RESUME=()
if [[ -d "$DATASET_ROOT/meta" ]]; then
  RESUME=(--resume=true)
  echo "Appending to existing dataset $DATASET_ROOT"
fi
count_episodes() {  # total episodes in the dataset so far (0 before the first session)
  "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_episodes"])' "$DATASET_ROOT/meta/info.json" \
    2>/dev/null || echo 0
}
ensure_host
FIRST=$(count_episodes)
mapfile -t TF < <(teleop_flags)
echo "Session: $NUM episodes at $FPS Hz. Wait for READY; move the stick to start, SELECT saves, X discards."
[[ "$EPISODE_TIME_S" != 0 ]] || echo 'No per-episode time limit. SELECT saves; X/START discards; hold B 0.5 s to stop.'
# PC encodes in background during capture; finishing queues/video/data/metadata can still take time at save.
logged record "$PY" -u -m lerobot_teleoperator_spiderpi.record "${ROBOT_FLAGS[@]}" "${TF[@]}" --display_data=true \
  --setup_contract_file="$EXPECTED_SETUP_FILE" \
  --status_path="$KIT_DIR/outputs/recording_state.json" --home_tolerance_pulses="${HOME_TOLERANCE_PULSES:-20}" \
  --auto_start="${AUTO_START:-true}" --ready_idle_rest_s="${READY_IDLE_REST_S:-15}" --rest_pose="${REST_POSE:-home}" \
  --dataset.repo_id="$DATASET_REPO" --dataset.root="$DATASET_ROOT" --dataset.push_to_hub=false \
  --dataset.fps="$FPS" --dataset.num_episodes="$NUM" \
  --dataset.episode_time_s="$EPISODE_TIME_S" --dataset.reset_time_s="$RESET_TIME_S" \
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 \
  --dataset.rgb_encoder.vcodec=h264 --dataset.rgb_encoder.video_backend=pyav \
  --dataset.single_task="$TASK" "${RESUME[@]}"
LAST=$(( $(count_episodes) - 1 ))
if (( LAST < FIRST )); then echo 'Stopped before any new episode was saved.'; exit 0; fi
mkdir -p "$KIT_DIR/evidence/03_recording"
echo "$(date '+%F %T'),$(( LAST - FIRST + 1 )),$FPS,$FIRST,$LAST" >> "$KIT_DIR/evidence/03_recording/sessions.csv"
echo "Saved episodes $FIRST-$LAST (dataset now has $(( LAST + 1 ))). Check them: bash scripts/07_dataset.sh info"
