#!/usr/bin/env bash
# Walk evaluation (PLAN_WALK.vi.md section 6): the walk policy drives the legs and the arm from the start box.
# Usage: bash scripts/09_eval_walk.sh [STEP]        run the trials still missing in the plan, in order (resumable)
#        bash scripts/09_eval_walk.sh summary       success, stop error, failure modes (every checkpoint/variant)
#        KIT5_EVAL_VARIANT=chunk15 bash scripts/09_eval_walk.sh 050000   no temporal ensembling (see below)
#        bash scripts/09_eval_walk.sh stop TRACE    stop pose of one trial trace (offline)
# STEP = checkpoint folder (default KIT5_EVAL_STEP or "last"), e.g. 045000. Plan: eval/layouts_walk_v1.csv;
# results: evidence/06_eval/trials_walk_v1.csv (+ one trace folder per trial with frames every 4 ticks).
# The arm task's eval/rollout_trial.py wraps lerobot-rollout unchanged (observes only); the host is the walk host
# (--gait) from ~/kit5walk, restarted before every trial so the arm starts at HOME and the legs in the stance.
# Hold B 0.5 s to stop the robot (counts as an intervention). The boot pad is paused during the session and
# resumed at the end, also on Ctrl-C.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
# 25/11 drift probe: policy rollout host writes only the servos whose goal changed (recording keeps full writes).
[[ "${KIT5_HOST_WRITE_CHANGED:-0}" != 1 ]] || HOST_EXTRA="${HOST_EXTRA:-} --write-changed-joints"
DEFAULT_LAYOUTS="$KIT_DIR/eval/layouts_walk_v1.csv"
[[ "$KIT5_TASK" != carry ]] || DEFAULT_LAYOUTS="$KIT_DIR/eval/layouts_walk_carry_v1.csv"
LAYOUTS="${KIT5_EVAL_LAYOUTS:-$DEFAULT_LAYOUTS}"
START_HINT="${KIT5_EVAL_START_HINT:-(~60 cm truoc tram)}"
LOGTOOL="$KIT_DIR/tools/walk_trial_log.py"
EVAL_DIR="${KIT5_EVAL_DIR:-$KIT_DIR/evidence/06_eval}"  # trace folders (video demo: its session folder)
# KIT5_EVAL_QUICK=1 (15_eval_carry_v4.sh video, 30/11): short English screen for a recorded demo; two questions per
# trial; rollout output only in the log file. KIT5_EVAL_NO_SUMMARY=1: no summary at the end (the session prints its own).
QUICK="${KIT5_EVAL_QUICK:-0}"
[[ "$QUICK" != 1 ]] || source "$KIT_DIR/scripts/_video_ui.sh"
case "${1:-}" in
  summary) for f in "$KIT_DIR"/evidence/06_eval/trials_walk_v*.csv; do echo "== $(basename "$f")"; "$PY" "$LOGTOOL" summary "$f"; done
           exit 0 ;;
  stop) exec "$PY" "$LOGTOOL" stop "${2:?trace folder}" ;;
  -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
esac
ONLY=""  # --only LAYOUT: run that one layout (if not logged yet) and stop; used by scripts/10_eval_pair.sh
if [[ "${2:-}" == --only ]]; then ONLY="${3:?layout id}"; fi
STEP="${1:-${KIT5_EVAL_STEP:-last}}"
CKPT="$KIT_DIR/outputs/train/$POLICY_NAME/checkpoints/$STEP/pretrained_model"
[[ -f "$CKPT/model.safetensors" ]] || { echo "No checkpoint at $CKPT (run 08_train.sh fetch first)" >&2; exit 1; }
DEFAULT_CARRY_GUARD=0
case "$POLICY_NAME" in
  act_spiderpi_carry_v2|act_spiderpi_carry_v2_styleB|act_spiderpi_carry_v3A|act_spiderpi_carry_v4|act_spiderpi_carry_fulltime|diffusion_spiderpi_carry_v1) DEFAULT_CARRY_GUARD=1 ;;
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
# How the chunk is executed (KIT5_EVAL_VARIANT): te = temporal ensembling every tick, as model F (default);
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
  act:tegrasp[0-9]*)  # 22/11: grasp with F's temporal ensembling, walk/stop/release with an N-step queue (guard phase)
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
  # _finalturn: the 25/11 fine 2.5 deg turn; _finalturnpol: the turn size the policy asked (26/11, data: always 10 deg)
  if [[ "$CARRY_RETAIN_FINAL_TURN" == 1 ]]; then
    [[ "${KIT5_CARRY_FINAL_TURN_FINE:-0}" == 1 ]] && CONTROL_SUFFIX+="_finalturn" || CONTROL_SUFFIX+="_finalturnpol"
  fi
  [[ "${KIT5_CARRY_GRASP_ALIGN:-0}" != 1 ]] || CONTROL_SUFFIX+="_align2"
  [[ "${KIT5_CARRY_WRITE_DEADBAND:-0}" == 0 ]] || CONTROL_SUFFIX+="_db${KIT5_CARRY_WRITE_DEADBAND}"
  [[ "${KIT5_HOST_WRITE_CHANGED:-0}" != 1 ]] || CONTROL_SUFFIX+="_wchg"
  SUFFIX+="$CONTROL_SUFFIX"
fi
SET="$(basename "$LAYOUTS" .csv)"; SET="${SET#layouts_walk_}"; [[ "$SET" == v1 ]] && SET="" || SET="_$SET"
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
# v2 models were trained with the gait state masked to 0 (tools/mask_gait_state.py): feed them the same 0.
ZERO_GAIT=0
grep -q nogaitstate "$CKPT/train_config.json" && ZERO_GAIT=1
if [[ "$QUICK" == 1 ]]; then require_pi 2>&1 | fold -s -w 64 >&2; else require_pi; fi  # pipefail: exits on failure
ROLLOUT="$KIT_DIR/tools/walk_rollout.py"  # rollout_trial.py + the 3 gait channels (see its docstring)
export KIT5_TRACE_IMAGE_EVERY="${KIT5_TRACE_IMAGE_EVERY:-4}"  # ~0.27 s at 15 Hz: enough to catch the stop frame
mkdir -p "$KIT_DIR/evidence/06_eval" "$EVAL_DIR"
KEEP_PAD_PAUSED=0
cleanup() {
  [[ "$QUICK" != 1 ]] || vu_timer_stop
  if [[ "$KEEP_PAD_PAUSED" == 1 ]]; then
    host_running && bash "$KIT_DIR/scripts/04_start_host.sh" --stop --keep-pad-paused >/dev/null 2>&1
    echo 'Gripper may hold the block: pad paused until cleared.'
    return
  fi
  host_running && bash "$KIT_DIR/scripts/04_start_host.sh" --stop >/dev/null 2>&1
  if [[ "$QUICK" == 1 ]]; then kitpad_resume >/dev/null 2>&1 || true; else kitpad_resume || true; fi
}
trap cleanup EXIT

declare -A COLOR=([blue]="XANH DUONG" [green]="XANH LA" [red]="DO" [any]="DO hoac XANH LA (tuy chon)")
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
    vu_banner "$COL"
    vu_wait_start || break
  else
  echo
  echo "=================================================================="
  awk -F, -v l="$L" -v t="$TRIALS" 'BEGIN{while((getline r < t)>0){split(r,a,",");done[a[2]]=1}}
    NR>1{m=($1==l)?">> ":(done[$1]?"ok ":"   "); printf "%s%-4s %-10s %-18s %-4s %-11s %s\n",m,$1,$2,$3,$4,$5,$6}' "$LAYOUTS"
  echo "------------------------------------------------------------------"
  echo " LUOT $L   Xuat phat: $START $START_HINT, mui robot: $HEADING"
  echo "           Khoi: ${COLOR[$COL]:-$COL} o $CELL, $BLOCK"
  echo "=================================================================="
  read -rp "Dat robot va khoi xong, coc rong, Enter = chay (q = dung): " a; [[ "$a" == q ]] && break
  fi

  NAME="walk_${POLICY_NAME}_${STEP}_${VARIANT}${CONTROL_SUFFIX}_${L}"
  STAMP="$(stamp)"
  TIMING="$KIT_DIR/logs/${STAMP}_$NAME.json"
  TRACE="$EVAL_DIR/${STAMP}_$NAME"
  RUN_LOG="$KIT_DIR/logs/${STAMP}_$NAME.log"
  # fresh walk host = arm at HOME, legs in the stance, gait at rest
  if [[ "$QUICK" == 1 ]]; then
    echo 'Preparing robot (arm to HOME)...'
    echo "▶ START  $VU_START_CLOCK  (trial $L, beep epoch $VU_T0, for syncing with the cameras)" >>"$RUN_LOG"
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
    vu_timer_start
    if "${ROLLOUT_CMD[@]}" >>"$RUN_LOG" 2>&1 </dev/null; then RC=0; else RC=$?; fi
    vu_stop
    echo "■ STOP   $VU_STOP_CLOCK  (exit code $RC)" >>"$RUN_LOG"
    [[ $RC -eq 0 ]] || echo "Rollout exit code $RC. Log: logs/${STAMP}_*.log"
  else
  echo "Giu B 0,5 s de dung robot (tinh la can thiep). Dung im > 5 s khi chua toi tram = ket thuc luot (stall): giu B."
  echo "Khong cham robot hay khoi trong luot."
  if logged "$NAME" "${ROLLOUT_CMD[@]}"; then RC=0; else RC=$?; fi
  [[ $RC -eq 0 ]] || echo "Rollout exit code $RC (ghi vao dong ket qua)." >&2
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
    vu_ask "$COL"
    LOG_FLAGS=()
    [[ "$KIT5_TASK" != carry ]] || LOG_FLAGS+=(--carry)
    "$PY" "$LOGTOOL" add "$TRIALS" "${LOG_FLAGS[@]}" --layouts "$LAYOUTS" --layout "$L" --checkpoint "$CKPT" \
      --sha "$SHA" --overrides="${OVERRIDES[*]}" --exit-code "$RC" --timing "$TIMING" --trace "$TRACE" \
      --success "$VU_SUCCESS" --color "$VU_COLOR" \
      --notes "model=$POLICY_NAME; step=$STEP; variant=${VARIANT}${CONTROL_SUFFIX}; video demo; start=$VU_START_CLOCK; beep=$VU_T0; ${VU_NOTE}" >/dev/null
    [[ "$KEEP_PAD_PAUSED" == 0 ]] || break
    continue
  fi
  # three-part score (main session 19/11): reached the station, grasp held, block in the cup
  while read -rp "Robot toi tram? [c/k]: " REACH; do [[ "$REACH" == c || "$REACH" == k ]] && break; done
  read -rp "Diem dung cach vach dung bao nhieu cm (do thuoc; am = thieu, duong = qua; Enter bo qua): " RULER
  while read -rp "Kep giu duoc khoi? [c/k/-] (- = chua kep): " HELD; do [[ "$HELD" =~ ^[ck-]$ ]] && break; done
  while read -rp "Ket qua? t = thanh cong (khoi trong coc, khong can thiep), h = hong: " res; do
    [[ "$res" == t || "$res" == h ]] && break; done
  FAIL=""; INT=0
  if [[ "$res" == h ]]; then
    echo "  1 = khong dung / di qua / va coc / lech khoi bang"
    echo "  2 = dung lech qua, khong gap duoc"
    echo "  3 = dung yen > 5 s (stall: chua toi tram, hoac toi tram ma khong sang tay)"
    echo "  4 = gap truot"
    echo "  5 = roi khoi khi nhac / chuyen"
    echo "  6 = tha ngoai coc / khong tha"
    echo "  7 = khac"
    while read -rp "Hong o dau? [1-7]: " FAIL; do [[ "$FAIL" =~ ^[1-7]$ ]] && break; done
    read -rp "Co bam B / can thiep khong? [c/k] (B de dung stall khong tinh can thiep): " b; [[ "$b" == c ]] && INT=1
  fi
  read -rp "So lan kep (0 neu chua kep): " GRASPS
  read -rp "Ghi chu (Enter neu khong co): " NOTE
  LOG_FLAGS=()
  [[ "$KIT5_TASK" != carry ]] || LOG_FLAGS+=(--carry)
  "$PY" "$LOGTOOL" add "$TRIALS" "${LOG_FLAGS[@]}" --layouts "$LAYOUTS" --layout "$L" --checkpoint "$CKPT" --sha "$SHA" \
    --overrides="${OVERRIDES[*]}" --exit-code "$RC" --timing "$TIMING" --trace "$TRACE" \
    --success "$([[ "$res" == t ]] && echo 1 || echo 0)" --failure "$FAIL" --grasp-attempts "${GRASPS:-}" \
    --intervention "$INT" --stop-ruler-cm "${RULER:-}" --reached "$([[ "$REACH" == c ]] && echo 1 || echo 0)" \
    --grasp-held "$(case "$HELD" in c) echo 1;; k) echo 0;; *) echo;; esac)" \
    --notes "model=$POLICY_NAME; step=$STEP; variant=${VARIANT}${CONTROL_SUFFIX}; ${NOTE}"
  [[ "$KEEP_PAD_PAUSED" == 0 ]] || break
done
[[ "${KIT5_EVAL_NO_SUMMARY:-0}" == 1 ]] && exit 0
echo
"$PY" "$LOGTOOL" summary "$TRIALS"
