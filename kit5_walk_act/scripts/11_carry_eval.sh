#!/usr/bin/env bash
# Carry task, robot side (README section 11): check the checkpoint chosen by 10_carry_pipeline.sh select,
# then run it on the robot with the evaluated settings: tegrasp5, carry guard (grasp latch, HOME, walk gating, final
# turn, 4 s release fallback), arm write deadband and changed-servo writes on the host.
set -euo pipefail

mode="${1:-verify}"
case "$mode" in
  --help|-h)
    printf '%s\n' 'verify                      Check the selected checkpoint and HOME on the PC.' \
      'offline DIR                 Score the selected checkpoint again on the validation episodes.' \
      'demo [--N] [--dry]          N trials (default 1), red or green block as you like, then a dated summary;' \
      '                            logged to evidence/06_eval/demo_YYYYMMDD_HHMMSS/ (one folder per session).' \
      '                            --dry: same screen and questions with a short timer, robot not used.' \
      'robot [RED|GREEN] [chunk1|chunk5|chunk10|tegrasp5]  Fixed layouts of eval/layouts_carry.csv; default tegrasp5.'
    exit 0 ;;
  verify|offline|robot|demo) shift || true ;;
  *) echo 'Use verify, offline DIR, demo [--N] or robot [RED|GREEN] [chunk1|chunk5|chunk10|tegrasp5].' >&2; exit 2 ;;
esac

export KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_eval  # any spiderpi_carry_* name: carry gait (_common.sh)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
# Default: the last selection written by 10_carry_pipeline.sh select (its path is in latest_carry_selection.txt).
# Another run: KIT5_CARRY_SELECTION=evidence/07_offline/<run>_select/selection.json
latest="$KIT_DIR/evidence/07_offline/latest_carry_selection.txt"
selection="${KIT5_CARRY_SELECTION:-}"
if [[ -z "$selection" && -f "$latest" ]]; then selection="$KIT_DIR/$(head -n 1 "$latest")"; fi
[[ -n "$selection" && -f "$selection" ]] || {
  echo "No checkpoint selection (${selection:-$latest}): run 10_carry_pipeline.sh train and select first." >&2; exit 1; }
[[ "$mode" == demo ]] || printf '%s\n' "Selection: ${selection#"$KIT_DIR/"}"
read -r policy step variant weights dataset split < <("$PY" - "$selection" <<'PY'
import json, re, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text())
best = data['best']
values = (data['policy_name'], best['step'], best['variant'], best['sha256'], data['dataset'], data['split'])
patterns = (r'act_spiderpi_[A-Za-z0-9_]+', r'[0-9]+', r'te|chunk[1-9][0-9]*|tegrasp[1-9][0-9]*', r'[0-9a-f]{64}',
            r'spiderpi_carry_[A-Za-z0-9_]+', r'split_[A-Za-z0-9_]+\.csv')
if not all(re.fullmatch(pattern, value) for pattern, value in zip(patterns, values, strict=True)):
    raise SystemExit('Invalid carry checkpoint selection')
print(*values)
PY
)
run="$KIT_DIR/outputs/train/$policy"
checkpoint="$run/checkpoints/$step/pretrained_model"
prepare_expected_setup
"$PY" -m lerobot_robot_spiderpi.setup_contract check-model "$checkpoint" --expected "$EXPECTED_SETUP_FILE" >/dev/null
[[ "$(sha256sum "$checkpoint/model.safetensors" | cut -d ' ' -f 1)" == "$weights" ]] || {
  echo 'Checkpoint differs from the offline selection (sha256).' >&2
  exit 1
}
[[ "$mode" == demo ]] || printf '%s\n' "Checkpoint $policy / $step, offline mode $variant."

case "$mode" in
  verify) [[ $# == 0 ]] ;;
  offline)
    [[ $# == 1 ]] || { echo 'Give a folder for the offline results.' >&2; exit 2; }
    exec "$PY" "$KIT_DIR/tools/compare_carry_checkpoints.py" "$run" "$KIT_DIR/data/$dataset" \
      --input "$KIT_DIR/evidence/05_training/${policy}_input.json" \
      --split "$KIT_DIR/evidence/04_dataset/$split" --out "$1" --step "$step" --variants "$variant" ;;
  robot|demo)
    trials=1; dry=0
    if [[ "$mode" == demo ]]; then
      while [[ $# -gt 0 ]]; do
        if [[ "$1" == --dry ]]; then dry=1
        elif [[ "$1" =~ ^-{0,2}([1-9][0-9]?)$ ]]; then trials="${BASH_REMATCH[1]}"
        else echo 'demo [--N] [--dry] with N from 1 to 99, e.g. demo --10' >&2; exit 2
        fi
        shift
      done
    fi
    [[ $# -le 2 ]] || exit 2
    if [[ $# -ge 1 && ! "$1" =~ ^(RED|GREEN)$ ]]; then
      echo 'Layout: RED or GREEN (straight block in the centre of the square).' >&2
      exit 2
    fi
    variant=tegrasp5  # chunk10 alone never closed the gripper; TE for the grasp, then a 5-step queue, completed the task.
    if [[ $# -eq 2 ]]; then
      case "$2" in
        chunk1|chunk5|chunk10|tegrasp5) ;;
        *) echo 'Inference mode: chunk1, chunk5, chunk10 or tegrasp5.' >&2; exit 2 ;;
      esac
      variant="$2"
    fi
    [[ "$mode" == demo ]] || printf '%s\n' "Robot: inference mode $variant."
    [[ "$mode" == demo && "$dry" == 1 ]] || check_link  # once per session, before the camera stream starts
    export KIT5_MAX_OBS_AGE_S="${KIT5_MAX_OBS_AGE_S:-1.5}"
    # Carry guard settings (tools/carry_guard.py). Each was added after a failed robot trial; the guide's section 12
    # lists what is learned and what is a rule. Change one only as a named ablation (the result file name shows it).
    export KIT5_CARRY_RELEASE_FALLBACK_S="${KIT5_CARRY_RELEASE_FALLBACK_S-4}"  # open the gripper 4 s after the stop
    export KIT5_CARRY_GRASP_LATCH="${KIT5_CARRY_GRASP_LATCH-1}"  # keep the gripper closed once it has closed
    export KIT5_CARRY_RETAIN_FINAL_TURN="${KIT5_CARRY_RETAIN_FINAL_TURN:-1}"
    # The final turn has the size the policy asks: every recorded final turn is a normal 10 deg step
    # (KIT5_CARRY_FINAL_TURN_FINE=1: a fine 2.5 deg turn instead).
    export KIT5_CARRY_FINAL_TURN_FINE="${KIT5_CARRY_FINAL_TURN_FINE-0}"
    # Grasp align (off): raise the arm to the recorded view, wait until it stops, then close, up to 3 attempts. With the
    # two host settings below every grasp succeeded without it.
    export KIT5_CARRY_GRASP_ALIGN="${KIT5_CARRY_GRASP_ALIGN-0}"
    export KIT5_CARRY_GRASP_ATTEMPTS="${KIT5_CARRY_GRASP_ATTEMPTS-3}"
    # ACT jitter rewrote the loaded arm servos far more often than teleoperation, and the shoulder sagged lower than in
    # the data. Hold arm commands until they move 2 pulses (KIT5_CARRY_WRITE_DEADBAND=0: off).
    export KIT5_CARRY_WRITE_DEADBAND="${KIT5_CARRY_WRITE_DEADBAND-2}"
    # The host writes only the servos whose goal changed, so a gripper ramp does not restart the shoulder
    # (needs 01_deploy_pi.sh once; KIT5_HOST_WRITE_CHANGED=0: off).
    export KIT5_HOST_WRITE_CHANGED="${KIT5_HOST_WRITE_CHANGED-1}"
    export KIT5_POLICY_NAME="$policy" KIT5_EVAL_VARIANT="$variant" KIT5_CARRY_GUARD=1
    export KIT5_CARRY_STOP_REFERENCE='' KIT5_EVAL_START_HINT='(start line of the carry track)'
    export KIT5_CARRY_START_REGION='0.26 0 0.71 0.47'
    export KIT5_EVAL_LAYOUTS="$KIT_DIR/eval/layouts_carry.csv"
    if [[ "$mode" == demo ]]; then
      # Demo session: N trials in a row, same robot settings as above. The policy only sees the camera, so the block
      # may be red or green; the colour actually used is asked after each trial. Every session gets its own dated
      # folder (trials.csv, one trace folder per trial, summary.txt). Short English screen: scripts/_demo_ui.sh.
      session="${KIT5_DEMO_DIR:-$KIT_DIR/evidence/06_eval/demo_$([[ $dry == 0 ]] || echo dry_)$(date +%Y%m%d_%H%M%S)}"
      mkdir -p "$session"
      layouts="$session/layouts.csv" log="$session/trials.csv"
      echo 'layout,start,heading,cell,block,color' > "$layouts"
      for ((i = 1; i <= trials; i++)); do
        printf 'D%02d,centre,straight,centre of 5x5 cell,straight,any\n' "$i" >> "$layouts"
      done
      LOGTOOL=("$PY" "$KIT_DIR/tools/walk_trial_log.py")
      source "$KIT_DIR/scripts/_demo_ui.sh"
      [[ -t 0 ]] || { echo 'Run this in an interactive terminal.' >&2; exit 1; }
      trap du_timer_stop EXIT
      echo
      echo 'SpiderPi Pro · Carry task demo'
      echo "Policy: ACT, checkpoint $step"
      echo "Session: $(basename "$session")$([[ $dry == 0 ]] || echo '  (dry run, no robot)')"
      echo "Trials planned: $trials"
      export KIT5_EVAL_QUICK=1 KIT5_EVAL_NO_SUMMARY=1 KIT5_DEMO_TOTAL="$trials"
      # The robot trial screen comes from 09_eval_walk.sh (reference _video_ui.sh), which numbers trials with
      # KIT5_VIDEO_*; without them every banner read "TRIAL 01 / 01".
      export KIT5_VIDEO_TOTAL="$trials" KIT5_VIDEO_GROUP=demo
      export KIT5_EVAL_LAYOUTS="$layouts" KIT5_WALK_TRIALS_CSV="$log" KIT5_EVAL_DIR="$session"
      for ((i = 1; i <= trials; i++)); do
        id="$(printf 'D%02d' "$i")"
        export KIT5_DEMO_INDEX="$i" KIT5_VIDEO_INDEX="$i"
        if [[ "$dry" == 1 ]]; then  # rehearsal: same screen and questions, a short timer instead of the robot
          du_banner
          if du_wait_start; then
            echo 'Preparing robot (arm to HOME)...'
            du_timer_start
            sleep "${KIT5_DEMO_DRY_S:-4}"
            du_stop
            du_ask
            "${LOGTOOL[@]}" add "$log" --layouts "$layouts" --layout "$id" --success "$DU_SUCCESS" \
              --color "$DU_COLOR" --active-s "$DU_ELAPSED" --notes "dry run; start=$DU_START_CLOCK; $DU_NOTE" >/dev/null
          fi
        else
          bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" --only "$id" || true
        fi
        "${LOGTOOL[@]}" progress "$log" "$id" || { echo "Stopped before $id."; break; }  # q: no trial logged
      done
      "${LOGTOOL[@]}" tally "$log" --planned "$trials" --out "$session/summary.txt"
      echo
      echo "Saved: ${session#"$KIT_DIR"/}"
      exit 0
    fi
    if [[ $# -ge 1 ]]; then  # one layout: each run goes to the next file _r1, _r2 ... (09 skips a logged layout)
      if [[ -z "${KIT5_WALK_TRIALS_CSV:-}" ]]; then
        ablation=""  # non-default settings are part of the file name
        [[ "$KIT5_CARRY_GRASP_LATCH" == 1 ]] || ablation+=_nolatch
        [[ "$KIT5_CARRY_RETAIN_FINAL_TURN" == 1 ]] || ablation+=_noturn
        [[ "$KIT5_CARRY_FINAL_TURN_FINE" != 1 ]] || ablation+=_fineturn
        [[ "$KIT5_CARRY_GRASP_ALIGN" != 1 ]] || ablation+=_align
        [[ "$KIT5_CARRY_WRITE_DEADBAND" == 2 ]] || ablation+="_db${KIT5_CARRY_WRITE_DEADBAND}"
        [[ "$KIT5_HOST_WRITE_CHANGED" == 1 ]] || ablation+=_fullwrite
        k=1
        while csv="$KIT_DIR/evidence/06_eval/trials_${policy#act_spiderpi_}_${step}_${variant}${ablation}_r${k}.csv"
              [[ -f "$csv" ]] && awk -F, -v l="$1" '$2==l {f=1} END{exit !f}' "$csv"; do k=$((k + 1)); done
        export KIT5_WALK_TRIALS_CSV="$csv"
        printf '%s\n' "Run ${k} of $1 -> $(basename "$csv")"
      fi
      exec bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" --only "$1"
    fi
    exec bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" ;;
esac
