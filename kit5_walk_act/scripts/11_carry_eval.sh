#!/usr/bin/env bash
# Carry task, robot side (docs/CARRY_GUIDE.md, section 11): check the checkpoint chosen by 10_carry_pipeline.sh select,
# then run it on the robot with the evaluated settings: tegrasp5, carry guard (grasp latch, HOME, walk gating, final
# turn, 4 s release fallback), arm write deadband and changed-servo writes on the host.
set -euo pipefail

mode="${1:-verify}"
case "$mode" in
  --help|-h)
    printf '%s\n' 'verify                      Check the selected checkpoint and HOME on the PC.' \
      'offline DIR                 Score the selected checkpoint again on the validation episodes.' \
      'demo                        One trial, red or green block as you like; logged to evidence/06_eval/demo_trials.csv.' \
      'robot [RED|GREEN] [chunk1|chunk5|chunk10|tegrasp5]  Fixed layouts of eval/layouts_carry.csv; default tegrasp5.'
    exit 0 ;;
  verify|offline|robot|demo) shift || true ;;
  *) echo 'Use verify, offline DIR, demo or robot [RED|GREEN] [chunk1|chunk5|chunk10|tegrasp5].' >&2; exit 2 ;;
esac

export KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_eval  # any spiderpi_carry_* name: carry gait (_common.sh)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
# Default: the selection written by 10_carry_pipeline.sh select for its default policy act_spiderpi_carry.
# Another run: KIT5_CARRY_SELECTION=evidence/07_offline/<run>_select/selection.json
selection="${KIT5_CARRY_SELECTION:-$KIT_DIR/evidence/07_offline/carry_select/selection.json}"
[[ -f "$selection" ]] || { echo "No checkpoint selection at $selection: run 10_carry_pipeline.sh train and select first." >&2; exit 1; }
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
printf '%s\n' "Checkpoint $policy / $step, offline mode $variant."

case "$mode" in
  verify) [[ $# == 0 ]] ;;
  offline)
    [[ $# == 1 ]] || { echo 'Give a folder for the offline results.' >&2; exit 2; }
    exec "$PY" "$KIT_DIR/tools/compare_carry_checkpoints.py" "$run" "$KIT_DIR/data/$dataset" \
      --input "$KIT_DIR/evidence/05_training/${policy}_input.json" \
      --split "$KIT_DIR/evidence/04_dataset/$split" --out "$1" --step "$step" --variants "$variant" ;;
  robot|demo)
    [[ "$mode" == robot || $# == 0 ]] || { echo 'demo takes no arguments.' >&2; exit 2; }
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
    printf '%s\n' "Robot: inference mode $variant."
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
      # One trial for demos and teaching, without layout codes. Same robot settings as above; the policy only sees the
      # camera, so the block may be red or green. Each trial gets the next id DEMO01, DEMO02 ... in its own file (not
      # mixed with evaluation trials); the colour actually used is asked after the trial.
      csv="${KIT5_WALK_TRIALS_CSV:-$KIT_DIR/evidence/06_eval/demo_trials.csv}"
      id="$("$PY" - "$csv" <<'PY'
import csv, sys
from pathlib import Path
path = Path(sys.argv[1])
rows = list(csv.DictReader(path.open())) if path.is_file() else []
print(f"DEMO{1 + sum(r.get('layout', '').startswith('DEMO') for r in rows):02d}")
PY
)"
      mkdir -p "$KIT_DIR/logs" "$(dirname "$csv")"
      layouts="$KIT_DIR/logs/demo_layout.csv"
      printf '%s\n' 'layout,start,heading,cell,block,color' "$id,centre,straight,centre of 5x5 cell,straight,any" > "$layouts"
      export KIT5_EVAL_LAYOUTS="$layouts" KIT5_WALK_TRIALS_CSV="$csv"
      printf '%s\n' "Demo $id -> $csv"
      bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" --only "$id"
      grep -q ",$id," "$csv" 2>/dev/null || exit 0  # stopped with q before the trial: nothing logged
      while read -rp "Block colour used? [r = red, g = green]: " c; do [[ "$c" == r || "$c" == g ]] && break; done
      "$PY" - "$csv" "$id" "$([[ "$c" == r ]] && echo red || echo green)" <<'PY'
import csv, sys
path, layout, color = sys.argv[1:4]
with open(path, newline='') as f:
    reader = csv.DictReader(f)
    fields, rows = reader.fieldnames, list(reader)
for row in rows:
    if row['layout'] == layout:
        row['color'] = color
with open(path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
PY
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
