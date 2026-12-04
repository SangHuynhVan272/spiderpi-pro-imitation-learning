#!/usr/bin/env bash
# Rubric step 6 and the final demo: ONE robot trial of a planned candidate on a planned layout, then log it.
# Usage: bash scripts/09_eval_trial.sh CANDIDATE LAYOUT [--repeat N] [NOTE], e.g. A M1 --repeat 2
#        bash scripts/09_eval_trial.sh next [pilot|main]          next planned trial (AB/BA order per layout)
#        bash scripts/09_eval_trial.sh plan                       the whole plan
#        bash scripts/09_eval_trial.sh label TRIAL_ID [VIDEO]     fill the phase fields after the trial (offline)
#        bash scripts/09_eval_trial.sh pending                    trials still to label
#        bash scripts/09_eval_trial.sh summary                    S/N per set, candidate variant and number of objects
# The checkpoint, its SHA-256, policy overrides and timeout come from EVAL_CANDIDATES in config.env
# (ROLLOUT_EXTRA in config.env is not used here), so two variants never share a row. Set the scene of the layout
# (cup EMPTY) before starting. The plan/model/data must share the current HOME, stance, camera and calibration.
# The trial clock starts at the first policy action the host accepts; loading and HOME are setup time
# (eval/rollout_trial.py writes logs/<stamp>_trial_<candidate>_<layout>.json). The rollout exit code is logged and
# returned: a crash, a lost host or a COOLING stop is a logged trial, never silently passed. Nothing is asked
# during or right after the run: label the phases later with `label` (tools/trial_log.py).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
TRIALS="${KIT5_EVAL_TRIALS_CSV:-${EVAL_TRIALS:-$KIT_DIR/evidence/06_evaluation/trials_v1.csv}}"
[[ "$TRIALS" == /* ]] || TRIALS="$KIT_DIR/$TRIALS"
PLAN_FILES=()
EVAL_PLAN="${KIT5_EVAL_CANDIDATES:-${EVAL_CANDIDATES:-$KIT_DIR/eval/candidates_v1.json}}"
EVAL_SCENES="${KIT5_EVAL_LAYOUTS:-${EVAL_LAYOUTS:-$KIT_DIR/eval/layouts_v1.csv}}"
[[ "$EVAL_PLAN" == /* ]] || EVAL_PLAN="$KIT_DIR/$EVAL_PLAN"
[[ "$EVAL_SCENES" == /* ]] || EVAL_SCENES="$KIT_DIR/$EVAL_SCENES"
PLAN_FILES+=(--candidates "$EVAL_PLAN" --layouts "$EVAL_SCENES")
PLAN="$KIT_DIR/eval/plan.py"
case "${1:-}" in
  summary|pending) exec "$PY" "$KIT_DIR/tools/trial_log.py" "$1" "$TRIALS" ;;
  label) exec "$PY" "$KIT_DIR/tools/trial_log.py" label "$TRIALS" "${2:?trial id}" ${3:+--video "$3"} ;;
  next) exec "$PY" "$PLAN" next "$TRIALS" ${2:+--set "$2"} "${PLAN_FILES[@]}" ;;
  plan) exec "$PY" "$PLAN" show "${PLAN_FILES[@]}" ;;
  ""|-h|--help) sed -n '2,15p' "$0"; exit 1 ;;
esac
CANDIDATE="$1"
LAYOUT="${2:?layout id from eval/layouts_v1.csv, e.g. P1 or L03}"
shift 2
REPEAT=1; NOTE=""
while (( $# )); do
  case "$1" in
    --repeat) REPEAT="${2:?repeat number}";shift 2 ;;
    *) NOTE+="${NOTE:+ }$1";shift ;;
  esac
done
[[ "$REPEAT" =~ ^[1-9][0-9]*$ ]] || { echo 'Repeat must be a positive integer.' >&2;exit 1; }
PLAN_SH="$("$PY" "$PLAN" trial "$CANDIDATE" "$LAYOUT" --bash --repeat "$REPEAT" "${PLAN_FILES[@]}")"  # checks the SHA-256 and the filled layout
eval "$PLAN_SH"
[[ "$FPS" == "$PLAN_FPS" ]] || { echo "config.env FPS=$FPS but the plan was recorded/trained at $PLAN_FPS Hz" >&2; exit 1; }
prepare_expected_setup
SETUP_SHA="$("$PY" -c 'import sys; from lerobot_robot_spiderpi.setup_contract import read_manifest; print(read_manifest(sys.argv[1])["sha256"])' "$EXPECTED_SETUP_FILE")"
NOTE="${NOTE:+$NOTE; }setup_sha256=$SETUP_SHA;dataset=$DATASET_NAME"
"$PY" -m lerobot_robot_spiderpi.setup_contract check-model "$CKPT" --expected "$EXPECTED_SETUP_FILE" \
  --plan "$EVAL_PLAN" --candidate "$CANDIDATE"
SET="$LAYOUT_SET"; [[ "$ROLE" == main ]] || SET="$ROLE"
[[ -t 0 ]] || { echo 'Open this trial in an interactive terminal; the operator must press Enter before motion.' >&2; exit 1; }
read -r -p "Scene set as listed above, cup empty, area clear? Enter = start, Ctrl-C = cancel " _

# Every trial starts from the measured HOME like the recorded episodes: a fresh host moves the arm there.
if host_running; then bash "$KIT_DIR/scripts/04_start_host.sh" --stop >/dev/null; fi
ensure_host
# Same control loop for every candidate: the rollout-only pipelined client does not block each 15 Hz tick on the
# host's 30 Hz loop (newest frame younger than 50 ms, acknowledgement checked on the next calls). Stale/silent host,
# COOLING and B still stop the run; the host step limit and squeeze are unchanged. Recording never uses it.
CLIENT_FLAGS=(--robot.pipelined=true)
# Optional end-of-task stop (eval/task_done.py): KIT5_STOP_WHEN_DONE=1 ends the run after grasp -> cup -> release
# instead of letting the policy reach again until the timeout. Off by default; recorded in the trial notes.
TRIAL_FLAGS=()
if [[ "${KIT5_STOP_WHEN_DONE:-0}" == 1 ]]; then TRIAL_FLAGS+=(--stop-when-done); NOTE="${NOTE:+$NOTE; }stop_when_done=1"; fi
# Optional start pose off HOME (eval/start_pose.py), servo pulses: KIT5_START_OFFSET="base=+50,wrist=-30".
if [[ -n "${KIT5_START_OFFSET:-}" ]]; then
  TRIAL_FLAGS+=(--start-offset "$KIT5_START_OFFSET"); NOTE="${NOTE:+$NOTE; }start_offset=$KIT5_START_OFFSET"
fi
NAME="trial_${CANDIDATE}_${LAYOUT}_r${REPETITION}"
TIMING="$KIT_DIR/logs/$(stamp)_$NAME.json"
echo "Trial: candidate $CANDIDATE on $LAYOUT ($SET, $N_OBJECTS object(s)), timeout ${TIMEOUT_S}s, overrides: ${OVERRIDES[*]}."
[[ "${KIT5_STOP_WHEN_DONE:-0}" == 1 ]] && echo "End-of-task stop ON: the run ends 1 s after the block is released at the cup."
[[ -n "${KIT5_START_OFFSET:-}" ]] && echo "Start pose: HOME + $KIT5_START_OFFSET (timed move after HOME, before the policy starts)."
echo "B held 0.5 s stops the robot: an intervention before the block is still 2 s in the cup, the normal end after."
if logged "$NAME" "$PY" "$KIT_DIR/eval/rollout_trial.py" --out "$TIMING" "${TRIAL_FLAGS[@]}" -- --strategy.type=base \
  --policy.path="$CKPT" "${ROBOT_FLAGS[@]}" "${CLIENT_FLAGS[@]}" --task="$TASK" --fps="$FPS" --duration="$TIMEOUT_S" \
  --device="$ROLLOUT_DEVICE" --display_data=true "${OVERRIDES[@]}"; then RC=0; else RC=$?; fi
[[ $RC -eq 0 ]] || echo "Rollout exited with code $RC (logged in the trial row)." >&2
# The Pi host log (loop timing, temperatures, COOLING) is kept next to the trial for evidence.
ssh "$PI_HOST" "cat $HOST_LOG" > "${TIMING%.json}_host.log" 2>/dev/null || echo "Could not copy $HOST_LOG from the Pi" >&2
ROLLOUT_LOG="$(ls -t "$KIT_DIR"/logs/*_"$NAME".log 2>/dev/null | head -n 1)"
"$PY" "$KIT_DIR/tools/trial_log.py" add "$TRIALS" --candidate "$CANDIDATE" --checkpoint "$CKPT" --sha "$SHA" \
  --overrides="${OVERRIDES[*]}" --layout "$LAYOUT" --n-objects "$N_OBJECTS" --priority-object "$PRIORITY_OBJECT" \
  --repetition "$REPETITION" \
  --set "$SET" --exit-code "$RC" --timing "$TIMING" --rollout-log "$ROLLOUT_LOG" ${NOTE:+--notes "$NOTE"}
"$PY" "$PLAN" next "$TRIALS" "${PLAN_FILES[@]}" || true
exit "$RC"
