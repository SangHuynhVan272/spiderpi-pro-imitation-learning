#!/usr/bin/env bash
# 24/11 carry v4 (act_spiderpi_carry_v4): 39 luot sach, buoc 51 mm + bu -2.5 do sau buoc 2, 5, 8 (spiderpi_carry_v4);
# Robot: tegrasp5 da dat V201 voi 025000 ngay 25/11, khoa gap va luat tha du phong 4 s.
set -euo pipefail

mode="${1:-verify}"
case "$mode" in
  --help|-h)
    printf '%s\n' 'verify                      Kiem tra checkpoint va HOME tren PC.' \
      'offline DIR                 Cham lai checkpoint tren 5 luot validation.' \
      'robot [V201|V202] [chunk1|chunk5|chunk10|tegrasp5]  Mac dinh tegrasp5, Enter truoc khi robot di.' \
      'demo [--N] [--dry] [--resume DIR]  N free demo trials (1-99, default 1), same screen as video, no fixed plan.' \
      'video [--dry] [--resume DIR] [CASES.csv]  Recorded demo session (English screen), cases eval/video_demo_cases.csv.'
    exit 0 ;;
  verify|offline|robot) shift || true ;;
  video|demo)
    # 30/11: one recorded session for report day (10 standard + 10 variation trials, two questions each, summary).
    # Same robot settings as robot/demo. --dry: no Pi, host or rollout (rehearse the recording). --resume DIR: continue
    # a session folder evidence/06_eval/video_*/ with the cases not logged yet.
    # 30/11: demo = the same session screen without a fixed plan: N trials (demo --10), the operator places any block
    # and answers true/false and the colour actually used (the 28/11 one-trial demo logged to demo_trials.csv, kept).
    shift
    video_dry=0; video_resume=""; video_cases=""; demo_n=1
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --dry) video_dry=1 ;;
        --resume) video_resume="${2:?--resume needs a session folder}"; shift ;;
        *)
          if [[ "$mode" == demo && "$1" =~ ^-{0,2}([1-9][0-9]?)$ ]]; then
            demo_n="${BASH_REMATCH[1]}"
          elif [[ "$mode" == video && "$1" != -* ]]; then
            [[ -z "$video_cases" ]] || { echo 'Only one case list.' >&2; exit 2; }; video_cases="$1"
          else
            echo "Unknown option $1 (video [--dry] [--resume DIR] [CASES.csv] | demo [--N] [--dry] [--resume DIR])." >&2
            exit 2
          fi ;;
      esac
      shift
    done
    if [[ -n "$video_resume" && -n "$video_cases" ]]; then
      echo 'With --resume the case list is the one in the session folder.' >&2; exit 2
    fi ;;
  *) echo 'Dung verify, offline DIR, demo, video hoac robot [V201|V202] [chunk1|chunk5|chunk10|tegrasp5].' >&2; exit 2 ;;
esac

export KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_v4  # v4 gait (host + setup contract); _common.sh
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
# 26/11: KIT5_CARRY_SELECTION=evidence/07_offline/<run>_select/selection.json runs a retrained model
# (16_carry_v4_pipeline.sh select); default: the 24/11 model.
selection="${KIT5_CARRY_SELECTION:-$KIT_DIR/evidence/07_offline/carry_v4/selection.json}"
[[ -f "$selection" ]] || { echo 'Chua co ket qua chon checkpoint carry v4 (train xong chay offline truoc).' >&2; exit 1; }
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
  echo 'Checkpoint khac ket qua offline.' >&2
  exit 1
}
[[ "$mode" == video || "$mode" == demo ]] || printf '%s\n' "Checkpoint $policy / $step, offline mode $variant."

case "$mode" in
  verify) [[ $# == 0 ]] ;;
  offline)
    [[ $# == 1 ]] || { echo 'Truyen thu muc de luu ket qua offline.' >&2; exit 2; }
    exec "$PY" "$KIT_DIR/tools/compare_carry_checkpoints.py" "$run" "$KIT_DIR/data/$dataset" \
      --input "$KIT_DIR/evidence/05_training/${policy}_input.json" \
      --split "$KIT_DIR/evidence/04_dataset/$split" --out "$1" --step "$step" --variants "$variant" ;;
  robot|demo|video)
    [[ "$mode" == robot || $# == 0 ]] || { echo 'Too many arguments.' >&2; exit 2; }
    [[ $# -le 2 ]] || exit 2
    if [[ $# -ge 1 && ! "$1" =~ ^V20[12]$ ]]; then
      echo 'Khoi thang: chon V201 (do) hoac V202 (xanh la).' >&2
      exit 2
    fi
    variant=tegrasp5  # On V201, chunk10 never closed; TE grasp and chunk5 after HOME completed the task.
    if [[ $# -eq 2 ]]; then
      case "$2" in
        chunk1|chunk5|chunk10|tegrasp5) ;;
        *) echo 'Kieu chay: chunk1, chunk5, chunk10 hoac tegrasp5.' >&2; exit 2 ;;
      esac
      variant="$2"
    fi
    [[ "$mode" == video || "$mode" == demo ]] || printf '%s\n' "Robot: kieu chay $variant."
    export KIT5_MAX_OBS_AGE_S="${KIT5_MAX_OBS_AGE_S:-1.5}"
    export KIT5_CARRY_RELEASE_FALLBACK_S="${KIT5_CARRY_RELEASE_FALLBACK_S-4}"  # 24/11 after run 1 (no release)
    export KIT5_CARRY_GRASP_LATCH="${KIT5_CARRY_GRASP_LATCH-1}"  # 24/11 after run 3 (lift before the close)
    export KIT5_CARRY_RETAIN_FINAL_TURN="${KIT5_CARRY_RETAIN_FINAL_TURN:-1}"
    # 26/11: the retained final turn had always been a fine 2.5 deg step; every recorded final turn is a normal 10 deg
    # step and the policy asks for one. Now the turn has the size the policy asks (KIT5_CARRY_FINAL_TURN_FINE=1: old).
    export KIT5_CARRY_FINAL_TURN_FINE="${KIT5_CARRY_FINAL_TURN_FINE-0}"
    # 25/11 grasp audit: robot closes started ~20 shoulder pulses lower than every recorded close; align raises the
    # arm to the recorded view, waits for it to stop, then closes. Up to 3 attempts.
    # 26/11: off by default. With the host fix below, 4/4 and then 10/10 grasps needed no align (evaluated setup);
    # KIT5_CARRY_GRASP_ALIGN=1 runs it as an ablation (result files get _align2).
    export KIT5_CARRY_GRASP_ALIGN="${KIT5_CARRY_GRASP_ALIGN-0}"
    export KIT5_CARRY_GRASP_ATTEMPTS="${KIT5_CARRY_GRASP_ATTEMPTS-3}"
    # 25/11 drift probe: ACT jitter rewrote the loaded servos 3.5x per 6 still ticks (teleop 0.6x) and the shoulder
    # sagged more than in the data. Hold arm commands until they move 2 pulses (KIT5_CARRY_WRITE_DEADBAND=0: off).
    export KIT5_CARRY_WRITE_DEADBAND="${KIT5_CARRY_WRITE_DEADBAND-2}"
    # Same probe: ACT ramps the gripper ~9 pulses/tick before a close and every full write also restarted the shoulder.
    # The host writes only the servos whose goal changed (needs 01_deploy_pi.sh once; KIT5_HOST_WRITE_CHANGED=0: off).
    export KIT5_HOST_WRITE_CHANGED="${KIT5_HOST_WRITE_CHANGED-1}"
    export KIT5_POLICY_NAME="$policy" KIT5_EVAL_VARIANT="$variant" KIT5_CARRY_GUARD=1
    export KIT5_CARRY_STOP_REFERENCE='' KIT5_EVAL_START_HINT='(vach xuat phat cua line v2)'
    export KIT5_CARRY_START_REGION='0.26 0 0.71 0.47'
    export KIT5_EVAL_LAYOUTS="$KIT_DIR/eval/layouts_walk_carry_v2_shortline.csv"
    if [[ "$mode" == video || "$mode" == demo ]]; then
      VD=("$PY" "$KIT_DIR/tools/video_demo.py")
      if [[ -n "$video_resume" ]]; then
        session="$(cd "$video_resume" && pwd)"
        [[ -f "$session/cases.csv" ]] || { echo "No cases.csv in $session." >&2; exit 2; }
      else
        if [[ "$mode" == video ]]; then
          video_cases="${video_cases:-$KIT_DIR/eval/video_demo_cases.csv}"
          "${VD[@]}" list "$video_cases" /dev/null >/dev/null  # validates the case list before a folder is made
        fi
        session="$KIT_DIR/evidence/06_eval/${mode}_$([[ $video_dry == 0 ]] || echo dry_)$(stamp)"
        mkdir -p "$session"
        if [[ "$mode" == video ]]; then
          cp "$video_cases" "$session/cases.csv"
        else  # free demo: D01..DN, any block, no condition
          { echo 'id,group,color,condition'; for ((k = 1; k <= demo_n; k++)); do printf 'D%02d,demo,any,-\n' "$k"; done; } \
            > "$session/cases.csv"
        fi
      fi
      trials="$session/trials.csv"
      "${VD[@]}" layouts "$session/cases.csv" "$session/layouts.csv"
      # Read the case lists first (mapfile): stdin stays the terminal for the operator's answers.
      mapfile -t all_cases < <("${VD[@]}" list "$session/cases.csv" /dev/null)
      mapfile -t todo < <("${VD[@]}" list "$session/cases.csv" "$trials")
      declare -A case_index=()
      n_std=0; n_var=0
      for i in "${!all_cases[@]}"; do
        IFS=$'\t' read -r id group _ _ <<< "${all_cases[$i]}"
        case_index[$id]=$((i + 1))
        case "$group" in standard) n_std=$((n_std + 1)) ;; variation) n_var=$((n_var + 1)) ;; esac
      done
      total=${#all_cases[@]}
      source "$KIT_DIR/scripts/_video_ui.sh"
      echo
      echo 'SpiderPi Pro · Carry task demo'
      echo "Policy: ACT, checkpoint $step · trained on 39 demonstrations"
      echo "Session: $(basename "$session")$([[ $video_dry == 0 ]] || echo '   (dry run: robot not used)')"
      if (( n_std + n_var )); then echo "Trials planned: $total ($n_std standard, $n_var variation)"
      else echo "Trials planned: $total"; fi
      (( ${#todo[@]} == total )) || echo "Resuming: $((total - ${#todo[@]})) done, ${#todo[@]} to go."
      [[ -t 0 ]] || { echo 'Run this in an interactive terminal.' >&2; exit 1; }
      trap vu_timer_stop EXIT
      for line in "${todo[@]}"; do
        IFS=$'\t' read -r id group color condition <<< "$line"
        export KIT5_EVAL_QUICK=1 KIT5_EVAL_NO_SUMMARY=1 KIT5_VIDEO_INDEX="${case_index[$id]}" KIT5_VIDEO_TOTAL="$total"
        export KIT5_VIDEO_GROUP="$group" KIT5_VIDEO_CONDITION="$condition" KIT5_EVAL_LAYOUTS="$session/layouts.csv"
        export KIT5_WALK_TRIALS_CSV="$trials" KIT5_EVAL_DIR="$session"
        if [[ "$video_dry" == 1 ]]; then
          # Rehearsal: same screen and questions, a short timer instead of the robot.
          vu_banner "$color"
          if vu_wait_start; then
            echo 'Preparing robot (arm to HOME)...'
            vu_timer_start
            sleep "${KIT5_VIDEO_DRY_S:-4}"
            vu_stop
            vu_ask "$color"
            "$PY" "$KIT_DIR/tools/walk_trial_log.py" add "$trials" --layouts "$session/layouts.csv" --layout "$id" \
              --success "$VU_SUCCESS" --color "$VU_COLOR" --active-s "$VU_ELAPSED" --notes "dry run; start=$VU_START_CLOCK; beep=$VU_T0; ${VU_NOTE}" >/dev/null
          fi
        else
          bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" --only "$id" || true
        fi
        if ! "${VD[@]}" progress "$trials" "$id"; then
          echo "Stopped before $id."
          break
        fi
        if [[ "$mode" == demo && "$video_dry" == 0 ]]; then  # demo trials also go to the cumulative demo log
          "${VD[@]}" append-demo "$trials" "$id" "$KIT_DIR/evidence/06_eval/demo_trials.csv" "$(basename "$session")"
        fi
      done
      "${VD[@]}" summary "$session/cases.csv" "$trials" --out "$session/summary.txt"
      echo
      echo "Saved: ${session#"$KIT_DIR"/}"
      exit 0
    fi
    if [[ $# -ge 1 ]]; then  # 24/11: with a variant argument too, run only that layout (was: all layouts)
      # 24/11 after run 3: repeats of a layout with the grasp latch go to _latch_r1, _r2 ... (first file without it)
      if [[ "$KIT5_CARRY_GRASP_LATCH" == 1 && -z "${KIT5_WALK_TRIALS_CSV:-}" ]]; then
        correction=""
        if [[ "$KIT5_CARRY_RETAIN_FINAL_TURN" == 1 ]]; then
          [[ "$KIT5_CARRY_FINAL_TURN_FINE" == 1 ]] && correction=_finalturn || correction=_finalturnpol
        fi
        [[ "$KIT5_CARRY_GRASP_ALIGN" != 1 ]] || correction+=_align2
        [[ "$KIT5_CARRY_WRITE_DEADBAND" == 0 ]] || correction+="_db${KIT5_CARRY_WRITE_DEADBAND}"
        [[ "$KIT5_HOST_WRITE_CHANGED" != 1 ]] || correction+=_wchg
        k=1
        while csv="$KIT_DIR/evidence/06_eval/trials_${policy#act_spiderpi_}_${step}_${variant}_guard_latch${correction}_r${k}_carry_v2_shortline.csv"
              [[ -f "$csv" ]] && awk -F, -v l="$1" '$2==l {f=1} END{exit !f}' "$csv"; do k=$((k + 1)); done
        export KIT5_WALK_TRIALS_CSV="$csv"
        printf '%s\n' "Khoa gap bat; lan lap ${k} cho $1 -> $(basename "$csv")"
      fi
      exec bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" --only "$1"
    fi
    exec bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" ;;
esac
