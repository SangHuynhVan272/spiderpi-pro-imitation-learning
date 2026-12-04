#!/usr/bin/env bash
# 22/11 carry v2 kieu B (act_spiderpi_carry_v2_styleB): 41 luot kieu B, guard da sua ramp HOME, chay tegraspN.
set -euo pipefail

mode="${1:-verify}"
case "$mode" in
  --help|-h)
    printf '%s\n' 'verify                      Kiem tra checkpoint va HOME tren PC.' \
      'offline DIR                 Cham lai checkpoint tren 5 luot validation.' \
      'robot [V201..V212] [chunk5|tegrasp5]  Mo phien thu phan cung, Enter truoc khi robot di.'
    exit 0 ;;
  verify|offline|robot) shift || true ;;
  *) echo 'Dung verify, offline DIR hoac robot [V201..V212] [chunk5|tegrasp5].' >&2; exit 2 ;;
esac

export KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_v2
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
selection="$KIT_DIR/evidence/07_offline/carry_v2_styleB/selection.json"
[[ -f "$selection" ]] || { echo 'Chua co ket qua chon checkpoint kieu B.' >&2; exit 1; }
read -r policy step variant weights dataset split < <("$PY" - "$selection" <<'PY'
import json, re, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text())
best = data['best']
values = (data['policy_name'], best['step'], best['variant'], best['sha256'], data['dataset'], data['split'])
patterns = (r'act_spiderpi_[A-Za-z0-9_]+', r'[0-9]+', r'te|chunk[1-9][0-9]*|tegrasp[1-9][0-9]*', r'[0-9a-f]{64}',
            r'spiderpi_carry_[a-z0-9_]+', r'split_[A-Za-z0-9_]+\.csv')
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
printf '%s\n' "Checkpoint $policy / $step, mode $variant."

case "$mode" in
  verify) [[ $# == 0 ]] ;;
  offline)
    [[ $# == 1 ]] || { echo 'Truyen thu muc de luu ket qua offline.' >&2; exit 2; }
    exec "$PY" "$KIT_DIR/tools/compare_carry_checkpoints.py" "$run" "$KIT_DIR/data/$dataset" \
      --input "$KIT_DIR/evidence/05_training/${policy}_input.json" \
      --split "$KIT_DIR/evidence/04_dataset/$split" --out "$1" --step "$step" --variants "$variant" ;;
  robot)
    [[ $# -le 2 ]] || exit 2
    if [[ $# -ge 1 && ! "$1" =~ ^V20[1-9]$|^V21[0-2]$ ]]; then
      echo 'Chon ma luot V201 den V212.' >&2
      exit 2
    fi
    # Paired test (22/11): offline best chunk5 vs F's grasp execution tegrasp5 on the same layouts. Offline replay
    # cannot rank temporal ensembling (F: offline TE ~ chunk, robot TE 11/12 vs chunk 5/12).
    if [[ $# -eq 2 ]]; then
      [[ "$2" == chunk5 || "$2" == tegrasp5 ]] || { echo 'Kieu chay: chunk5 hoac tegrasp5.' >&2; exit 2; }
      variant="$2"
    fi
    printf '%s\n' "Robot: kieu chay $variant."
    export KIT5_MAX_OBS_AGE_S="${KIT5_MAX_OBS_AGE_S:-1.5}"
    export KIT5_POLICY_NAME="$policy" KIT5_EVAL_VARIANT="$variant" KIT5_CARRY_GUARD=1
    export KIT5_CARRY_STOP_REFERENCE='' KIT5_EVAL_START_HINT='(vach xuat phat cua line v2)'
    export KIT5_CARRY_START_REGION='0.26 0 0.71 0.47'
    export KIT5_EVAL_LAYOUTS="$KIT_DIR/eval/layouts_walk_carry_v2_shortline.csv"
    if [[ $# -ge 1 ]]; then  # 24/11: with a variant argument too, run only that layout (was: all layouts)
      exec bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" --only "$1"
    fi
    exec bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" ;;
esac
