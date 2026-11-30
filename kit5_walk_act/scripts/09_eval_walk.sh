#!/usr/bin/env bash
# Walk and carry evaluation: the walk policy drives the legs and the arm from the start box.
# Usage: bash scripts/09_eval_walk.sh [STEP]        run the trials still missing in the plan, in order (resumable)
#        bash scripts/09_eval_walk.sh summary       success count and one line per trial (every checkpoint/variant)
#        KIT5_EVAL_VARIANT=chunk15 bash scripts/09_eval_walk.sh 050000   no temporal ensembling (see below)
#        bash scripts/09_eval_walk.sh stop TRACE    stop pose of one trial trace (offline)
# STEP = checkpoint folder (default KIT5_EVAL_STEP or "last"), e.g. 045000. Plan: eval/layouts_walk.csv;
# results: evidence/06_eval/trials_walk.csv (+ one trace folder per trial with frames every 4 ticks; KIT5_EVAL_DIR
# puts the trace folders elsewhere, e.g. a demo session folder).
# The arm task's eval/rollout_trial.py wraps lerobot-rollout unchanged (observes only); the host is the walk host
# (--gait) from ~/kit5walk, restarted before every trial so the arm starts at HOME and the legs in the stance.
# Hold B 0.5 s to stop the robot (counts as an intervention). The boot pad is paused during the session and
# resumed at the end, also on Ctrl-C.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
# 25/11 drift probe: policy rollout host writes only the servos whose goal changed (recording keeps full writes).
[[ "${KIT5_HOST_WRITE_CHANGED:-0}" != 1 ]] || HOST_EXTRA="${HOST_EXTRA:-} --write-changed-joints"
DEFAULT_LAYOUTS="$KIT_DIR/eval/layouts_walk.csv"
[[ "$KIT5_TASK" != carry ]] || DEFAULT_LAYOUTS="$KIT_DIR/eval/layouts_carry.csv"
LAYOUTS="${KIT5_EVAL_LAYOUTS:-$DEFAULT_LAYOUTS}"
START_HINT="${KIT5_EVAL_START_HINT:-(~60 cm before the station)}"
# KIT5_EVAL_QUICK=1 (11_carry_eval.sh demo): short English trial screen (scripts/_demo_ui.sh), two questions per
# trial, rollout output only in the log file. KIT5_EVAL_NO_SUMMARY=1: no summary at the end (the session prints its own).
QUICK="${KIT5_EVAL_QUICK:-0}"
[[ "$QUICK" != 1 ]] || source "$KIT_DIR/scripts/_demo_ui.sh"
LOGTOOL="$KIT_DIR/tools/walk_trial_log.py"
case "${1:-}" in
  summary) for f in "$KIT_DIR"/evidence/06_eval/trials_walk_v*.csv; do echo "== $(basename "$f")"; "$PY" "$LOGTOOL" summary "$f"; done
           exit 0 ;;
  stop) exec "$PY" "$LOGTOOL" stop "${2:?trace folder}" ;;
  -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
esac
ONLY=""  # --only LAYOUT: run that one layout (if not logged yet) and stop; used by scripts/11_carry_eval.sh
if [[ "${2:-}" == --only ]]; then ONLY="${3:?layout id}"; fi
STEP="${1:-${KIT5_EVAL_STEP:-last}}"
CKPT="$KIT_DIR/outputs/train/$POLICY_NAME/checkpoints/$STEP/pretrained_model"
[[ -f "$CKPT/model.safetensors" ]] || { echo "No checkpoint at $CKPT (run 08_train.sh fetch first)" >&2; exit 1; }
DEFAULT_CARRY_GUARD=0
case "$POLICY_NAME" in
  act_spiderpi_carry_*|diffusion_spiderpi_carry_*) DEFAULT_CARRY_GUARD=1 ;;
esac
CARRY_GUARD="${KIT5_CARRY_GUARD:-$DEFAULT_CARRY_GUARD}"
CARRY_RETAIN_FINAL_TURN="${KIT5_CARRY_RETAIN_FINAL_TURN:-0}"
CARRY_STOP_REFERENCE="${KIT5_CARRY_STOP_REFERENCE:-}"
CARRY_START_REGION="${KIT5_CARRY_START_REGION:-}"
if [[ "$CARRY_GUARD" == 1 ]]; then
  [[ "$KIT5_TASK" == carry ]] || { echo 'Carry guard requires KIT5_TASK=carry' >&2; exit 1; }
elif [[ "$CARRY_GUARD" != 0 || "$CARRY_RETAIN_FINAL_TURN" != 0 || -n "$CARRY_STOP_REFERENCE$CARRY_START_REGION" ]]; then
  echo 'Set KIT5_CARRY_GUARD=1 to use carry vision settings.' >&2
  exit 1
fi
if [[ -n "$CARRY_START_REGION" ]]; then
  read -r -a START_REGION <<< "$CARRY_START_REGION"
  "$PY" - "${START_REGION[@]}" <<'PY'
import sys
left, top, right, bottom = map(float, sys.argv[1:])
if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
    raise SystemExit("Expected normalized carry region in left, top, right, bottom order")
PY
fi
TIMEOUT_S="${KIT5_EVAL_TIMEOUT_S:-120}"
# How the chunk is executed (KIT5_EVAL_VARIANT): te = temporal ensembling every tick (default);
# chunkN = no ensembling, N actions of each chunk executed before the next inference (e.g. chunk15 = 1 s).
# Ensembling averages gait predictions (fine 0.5 vs stand 0 -> ~0.2 < the 0.25 stop threshold): W01 19/11 stopped.
read -r POLICY_KIND DEFAULT_VARIANT < <("$PY" -c '
import json, sys
from pathlib import Path
c = json.loads(Path(sys.argv[1]).read_text())
n = c.get("num_inference_steps") or c.get("num_train_timesteps", 100)
print(c["type"], f"ddim{n}" if c["type"] == "diffusion" else "te")
' "$CKPT/config.json")
VARIANT="${KIT5_EVAL_VARIANT:-$DEFAULT_VARIANT}"
case "$POLICY_KIND:$VARIANT" in
  act:te) OVERRIDES=(--policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01) ;;
  act:grasp-first)
    [[ "$CARRY_GUARD" == 1 ]] || { echo 'grasp-first requires KIT5_CARRY_GUARD=1' >&2; exit 1; }
    OVERRIDES=(--policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01) ;;
  act:chunk[0-9]*) OVERRIDES=(--policy.n_action_steps="${VARIANT#chunk}") ;;
  act:tegrasp[0-9]*)  # grasp with temporal ensembling, walk/stop/release with an N-step queue (guard phase)
    [[ "$CARRY_GUARD" == 1 ]] || { echo 'tegraspN requires KIT5_CARRY_GUARD=1' >&2; exit 1; }
    OVERRIDES=(--policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01) ;;
  diffusion:ddim[0-9]*)
    "$PY" -c '
import json, sys
from pathlib import Path
c = json.loads(Path(sys.argv[1]).read_text())
if c["noise_scheduler_type"] != "DDIM" or not (sys.argv[2].isdigit() and 1 <= int(sys.argv[2]) <= c["num_train_timesteps"]):
    sys.exit("Diffusion rollout needs a DDIM checkpoint and a valid number of denoising steps")
' "$CKPT/config.json" "${VARIANT#ddim}"
    OVERRIDES=(--policy.num_inference_steps="${VARIANT#ddim}") ;;
  *) echo "Unsupported rollout variant $VARIANT for $POLICY_KIND" >&2; exit 1 ;;
esac
SUFFIX=""; [[ "$VARIANT" == te ]] || SUFFIX="_$VARIANT"  # one results file per variant (each runs the 10 layouts)
CONTROL_SUFFIX=""
if [[ "$CARRY_GUARD" == 1 ]]; then
  CONTROL_SUFFIX="_guard"
  if [[ -n "$CARRY_STOP_REFERENCE" ]]; then
    REF_HASH="$(sha256sum "$CARRY_STOP_REFERENCE" | cut -d' ' -f1)"
    CONTROL_SUFFIX="_tag${REF_HASH:0:12}"
  fi
  # _finalturn: a fine 2.5 deg final turn; _finalturnpol: the turn size the policy asks (data: always 10 deg)
  if [[ "$CARRY_RETAIN_FINAL_TURN" == 1 ]]; then
    [[ "${KIT5_CARRY_FINAL_TURN_FINE:-0}" == 1 ]] && CONTROL_SUFFIX+="_finalturn" || CONTROL_SUFFIX+="_finalturnpol"
  fi
  [[ "${KIT5_CARRY_GRASP_ALIGN:-0}" != 1 ]] || CONTROL_SUFFIX+="_align"
  [[ "${KIT5_CARRY_WRITE_DEADBAND:-0}" == 0 ]] || CONTROL_SUFFIX+="_db${KIT5_CARRY_WRITE_DEADBAND}"
  [[ "${KIT5_HOST_WRITE_CHANGED:-0}" != 1 ]] || CONTROL_SUFFIX+="_wchg"
  SUFFIX+="$CONTROL_SUFFIX"
fi
SET="$(basename "$LAYOUTS" .csv)"; SET="${SET#layouts_walk_}"; SET="${SET#layouts_}"; [[ "$SET" == v1 ]] && SET="" || SET="_$SET"
TRIALS="${KIT5_WALK_TRIALS_CSV:-$KIT_DIR/evidence/06_eval/trials_${POLICY_NAME#act_spiderpi_}_${STEP}${SUFFIX}${SET}.csv}"  # one file per checkpoint + variant
[[ -t 0 ]] || { echo 'Run this in an interactive terminal: the operator presses Enter before motion.' >&2; exit 1; }

prepare_expected_setup
"$PY" -m lerobot_robot_spiderpi.setup_contract check-model "$CKPT" --expected "$EXPECTED_SETUP_FILE" >/dev/null
if [[ -n "$CARRY_STOP_REFERENCE" ]]; then
  "$PY" - "$KIT_DIR/tools" "$EXPECTED_SETUP_FILE" "$CARRY_STOP_REFERENCE" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from carry_guard import TagStopReference
from lerobot_robot_spiderpi.setup_contract import read_manifest

TagStopReference(sys.argv[3], read_manifest(sys.argv[2])["contract"])
PY
fi
SHA="$(sha256sum "$CKPT/model.safetensors" | cut -d' ' -f1)"
# Models trained with the gait state masked to 0 (tools/mask_gait_state.py): feed them the same 0.
ZERO_GAIT=0
grep -q nogaitstate "$CKPT/train_config.json" && ZERO_GAIT=1
if [[ "$QUICK" == 1 ]]; then require_pi 2>&1 | fold -s -w 64 >&2; else require_pi; fi  # pipefail: exits on failure
ROLLOUT="$KIT_DIR/tools/walk_rollout.py"  # rollout_trial.py + the 3 gait channels (see its docstring)
export KIT5_TRACE_IMAGE_EVERY="${KIT5_TRACE_IMAGE_EVERY:-4}"  # ~0.27 s at 15 Hz: enough to catch the stop frame
EVAL_DIR="${KIT5_EVAL_DIR:-$KIT_DIR/evidence/06_eval}"
mkdir -p "$KIT_DIR/evidence/06_eval" "$EVAL_DIR"
KEEP_PAD_PAUSED=0
cleanup() {
  [[ "$QUICK" != 1 ]] || du_timer_stop
  if [[ "$KEEP_PAD_PAUSED" == 1 ]]; then
    host_running && bash "$KIT_DIR/scripts/04_start_host.sh" --stop --keep-pad-paused >/dev/null 2>&1
    echo 'Gripper may hold the block: boot pad paused until cleared.'
    return
  fi
  host_running && bash "$KIT_DIR/scripts/04_start_host.sh" --stop >/dev/null 2>&1
  if [[ "$QUICK" == 1 ]]; then kitpad_resume >/dev/null 2>&1 || true; else kitpad_resume || true; fi
}
trap cleanup EXIT

declare -A COLOR=([blue]="BLUE" [green]="GREEN" [red]="RED" [any]="RED or GREEN (your choice)")
[[ "$QUICK" == 1 ]] || echo "Model: $POLICY_NAME step $STEP, gait state zeroed: $ZERO_GAIT (sha ${SHA:0:12}), variant ${VARIANT}${CONTROL_SUFFIX} (${OVERRIDES[*]}), timeout ${TIMEOUT_S}s"
next_layout() {
  if [[ -n "$ONLY" ]]; then
    awk -F, -v l="$ONLY" 'NR>1 && $1==l {f=1} END{exit !f}' "$LAYOUTS" || { echo "No layout $ONLY in $LAYOUTS" >&2; return 1; }
    [[ -f "$TRIALS" ]] && awk -F, -v l="$ONLY" '$2==l {f=1} END{exit !f}' "$TRIALS" && return 1  # already logged
    echo "$ONLY"  # the loop ends once the trial is logged (or q)
  else
    "$PY" "$LOGTOOL" next "$TRIALS" "$LAYOUTS"
  fi
}
while L="$(next_layout)"; do
  IFS=, read -r _ START HEADING CELL BLOCK COL < <(awk -F, -v l="$L" '$1==l' "$LAYOUTS")
  if [[ "$QUICK" == 1 ]]; then
    du_banner
    du_wait_start || break
  else
  echo
  echo "=================================================================="
  awk -F, -v l="$L" -v t="$TRIALS" 'BEGIN{while((getline r < t)>0){split(r,a,",");done[a[2]]=1}}
    NR>1{m=($1==l)?">> ":(done[$1]?"ok ":"   "); printf "%s%-4s %-10s %-18s %-4s %-11s %s\n",m,$1,$2,$3,$4,$5,$6}' "$LAYOUTS"
  echo "------------------------------------------------------------------"
  echo " TRIAL $L   Start: $START $START_HINT, robot heading: $HEADING"
  echo "           Block: ${COLOR[$COL]:-$COL} at $CELL, $BLOCK"
  echo "=================================================================="
  read -rp "Robot and block placed, cup empty? Enter = run (q = quit): " a; [[ "$a" == q ]] && break
  fi

  NAME="walk_${POLICY_NAME}_${STEP}_${VARIANT}${CONTROL_SUFFIX}_${L}"
  STAMP="$(stamp)"
  TIMING="$KIT_DIR/logs/${STAMP}_$NAME.json"
  TRACE="$EVAL_DIR/${STAMP}_$NAME"
  RUN_LOG="$KIT_DIR/logs/${STAMP}_$NAME.log"
  # fresh walk host = arm at HOME, legs in the stance, gait at rest
  if [[ "$QUICK" == 1 ]]; then
    echo 'Preparing robot (arm to HOME)...'
    echo "START $DU_START_CLOCK (trial $L)" >>"$RUN_LOG"
    set +e  # not "if ! ( ... )": errexit must stay on inside the subshell
    ( set -e; host_running && bash "$KIT_DIR/scripts/04_start_host.sh" --stop; ensure_host ) >>"$RUN_LOG" 2>&1
    HOST_RC=$?
    set -e
    if [[ $HOST_RC -ne 0 ]]; then
      echo "Robot not ready. Log: logs/${STAMP}_*.log"
      tail -n 8 "$RUN_LOG" | cut -c1-64
      break
    fi
  else
    host_running && bash "$KIT_DIR/scripts/04_start_host.sh" --stop >/dev/null 2>&1
    ensure_host
  fi
  FLAGS=(--out "$TIMING" --trace-dir "$TRACE")
  if [[ "$CARRY_GUARD" == 1 ]]; then
    FLAGS+=(--carry-setup "$EXPECTED_SETUP_FILE")
    [[ -z "$CARRY_STOP_REFERENCE" ]] || FLAGS+=(--carry-stop-reference "$CARRY_STOP_REFERENCE")
    [[ -z "$CARRY_START_REGION" ]] || FLAGS+=(--carry-start-region "${START_REGION[@]}")
    [[ "$VARIANT" != grasp-first ]] || FLAGS+=(--carry-grasp-first)
    [[ "$VARIANT" != tegrasp* ]] || FLAGS+=(--carry-te-grasp "${VARIANT#tegrasp}")
    [[ -z "${KIT5_CARRY_RELEASE_FALLBACK_S:-}" ]] || FLAGS+=(--carry-release-fallback-s "$KIT5_CARRY_RELEASE_FALLBACK_S")
    [[ "${KIT5_CARRY_GRASP_LATCH:-0}" != 1 ]] || FLAGS+=(--carry-grasp-latch)
    [[ "${KIT5_CARRY_GRASP_ALIGN:-0}" != 1 ]] || FLAGS+=(--carry-grasp-align)
    [[ -z "${KIT5_CARRY_GRASP_ATTEMPTS:-}" ]] || FLAGS+=(--carry-grasp-attempts "$KIT5_CARRY_GRASP_ATTEMPTS")
    [[ "${KIT5_CARRY_WRITE_DEADBAND:-0}" == 0 ]] || FLAGS+=(--carry-write-deadband "$KIT5_CARRY_WRITE_DEADBAND")
    [[ "$CARRY_RETAIN_FINAL_TURN" != 1 ]] || FLAGS+=(--carry-retain-final-turn)
    [[ "$CARRY_RETAIN_FINAL_TURN" != 1 || "${KIT5_CARRY_FINAL_TURN_FINE:-0}" != 1 ]] || FLAGS+=(--carry-final-turn-fine)
    KEEP_PAD_PAUSED=1
  elif [[ "${KIT5_STOP_WHEN_DONE:-1}" == 1 ]]; then
    FLAGS+=(--stop-when-done)
  fi
  (( ZERO_GAIT )) && FLAGS+=(--zero-gait-state)
  ROLLOUT_CMD=("$PY" "$ROLLOUT" "${FLAGS[@]}" -- --strategy.type=base --policy.path="$CKPT" \
    "${ROBOT_FLAGS[@]}" --robot.pipelined=true --task="$TASK" --fps="$FPS" --duration="$TIMEOUT_S" \
    --device="${ROLLOUT_DEVICE:-cuda}" --display_data=false "${OVERRIDES[@]}")
  if [[ "$QUICK" == 1 ]]; then
    # Foreground (Ctrl-C still reaches it; bash makes async children ignore SIGINT); only the timer runs behind.
    echo "+ ${ROLLOUT_CMD[*]}" >>"$RUN_LOG"
    du_timer_start
    if "${ROLLOUT_CMD[@]}" >>"$RUN_LOG" 2>&1 </dev/null; then RC=0; else RC=$?; fi
    du_stop
    echo "STOP $DU_STOP_CLOCK (exit code $RC)" >>"$RUN_LOG"
    [[ $RC -eq 0 ]] || echo "Rollout exit code $RC. Log: logs/${STAMP}_*.log"
  else
    echo "Hold B 0.5 s to stop the robot (counts as an intervention). Standing still > 5 s before the station = stall: hold B."
    echo "Do not touch the robot or the block during the trial."
    if logged "$NAME" "${ROLLOUT_CMD[@]}"; then RC=0; else RC=$?; fi
    [[ $RC -eq 0 ]] || echo "Rollout exit code $RC (saved in the result row)." >&2
  fi
  if [[ "$CARRY_GUARD" == 1 ]] && "$PY" -c '
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
guard = json.loads(path.read_text()).get("carry_guard", {}) if path.is_file() else {}
sys.exit(0 if guard.get("may_hold_block") is False else 1)
' "$TIMING"; then
    KEEP_PAD_PAUSED=0
  fi
  ssh "$PI_HOST" "cat $HOST_LOG" > "${TIMING%.json}_host.log" 2>/dev/null || true

  if [[ "$QUICK" == 1 ]]; then
    du_ask
    LOG_FLAGS=()
    [[ "$KIT5_TASK" != carry ]] || LOG_FLAGS+=(--carry)
    "$PY" "$LOGTOOL" add "$TRIALS" "${LOG_FLAGS[@]}" --layouts "$LAYOUTS" --layout "$L" --checkpoint "$CKPT" \
      --sha "$SHA" --overrides="${OVERRIDES[*]}" --exit-code "$RC" --timing "$TIMING" --trace "$TRACE" \
      --success "$DU_SUCCESS" --color "$DU_COLOR" \
      --notes "model=$POLICY_NAME; step=$STEP; variant=${VARIANT}${CONTROL_SUFFIX}; start=$DU_START_CLOCK; ${DU_NOTE}" >/dev/null
    [[ "$KEEP_PAD_PAUSED" == 0 ]] || break
    continue
  fi
  # One answer per trial. Success = the block ends in the cup with no touch or intervention by the operator
  # (holding B to stop the robot makes the trial a fail).
  while read -rp "Result? t = success (block in the cup, no intervention), f = fail: " res; do
    [[ "$res" == t || "$res" == f ]] && break; done
  if [[ "$COL" == any ]]; then  # block colour left to the operator (demo): record the one actually used
    while read -rp "Block colour used? r = red, g = green: " c; do [[ "$c" == r || "$c" == g ]] && break; done
    LOG_COLOR=(--color "$([[ "$c" == r ]] && echo red || echo green)")
  else
    LOG_COLOR=()
  fi
  FAIL=""; INT=0
  LOG_FLAGS=()
  [[ "$KIT5_TASK" != carry ]] || LOG_FLAGS+=(--carry)
  "$PY" "$LOGTOOL" add "$TRIALS" "${LOG_FLAGS[@]}" --layouts "$LAYOUTS" --layout "$L" --checkpoint "$CKPT" --sha "$SHA" \
    --overrides="${OVERRIDES[*]}" --exit-code "$RC" "${LOG_COLOR[@]}" --timing "$TIMING" --trace "$TRACE" \
    --success "$([[ "$res" == t ]] && echo 1 || echo 0)" --failure "$FAIL" --intervention "$INT" \
    --notes "model=$POLICY_NAME; step=$STEP; variant=${VARIANT}${CONTROL_SUFFIX}"
  [[ "$KEEP_PAD_PAUSED" == 0 ]] || break
done
[[ "${KIT5_EVAL_NO_SUMMARY:-0}" == 1 ]] || { echo; "$PY" "$LOGTOOL" summary "$TRIALS"; }
