#!/usr/bin/env bash
# 26/11 carry v4 pipeline in three commands: build the training dataset from a recording, train ACT, score every
# checkpoint offline. The robot run stays in 15_eval_carry_v4.sh.
#   bash scripts/16_carry_v4_pipeline.sh build                 relabel + mask the recorded episodes
#   bash scripts/16_carry_v4_pipeline.sh train [local|start] [POLICY]   08_train.sh with the v4 settings
#   bash scripts/16_carry_v4_pipeline.sh select [POLICY]       all checkpoints x 6 inference variants on the val split
# Your own recording (06_record.sh with KIT5_DATASET_NAME=spiderpi_carry_<name>): set KIT5_CARRY_RAW=spiderpi_carry_<name>
# for every command. All its episodes are used; LeRobot holds out the last 20 % for validation unless
# KIT5_VAL_HOLD_OUT=1,7,... names them. Without KIT5_CARRY_RAW the commands rebuild the team's 24/11 model data.
set -euo pipefail

export KIT5_TASK=carry KIT5_DATASET_NAME=spiderpi_carry_v4  # v4 gait and setup contract (_common.sh)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

V4_KEEP="0,1,2,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,26,27,28,30,31,33,37,39,40,43,44,45,46,47,48,49"
RAW="${KIT5_CARRY_RAW:-spiderpi_carry_v4}"
TRAIN_NAME="${KIT5_CARRY_TRAIN_NAME:-${RAW}_intent_nogaitstate}"
if [[ "$RAW" == spiderpi_carry_v4 ]]; then  # team data: the 24/11 model's episodes and validation split (internal)
  KEEP="${KIT5_CARRY_KEEP-$V4_KEEP}" VAL="${KIT5_VAL_HOLD_OUT-6,14,24,31,35}"
else  # any other recording: all episodes, LeRobot's default split unless KIT5_VAL_HOLD_OUT is set
  KEEP="${KIT5_CARRY_KEEP-}" VAL="${KIT5_VAL_HOLD_OUT-}"
fi
VARIANTS="te,chunk1,chunk5,chunk10,chunk20,tegrasp5"  # the 24/11 selection's candidates
DEFAULT_POLICY="act_spiderpi_carry_v4_repro"

valid_name() { [[ "$1" =~ ^[A-Za-z0-9_]+$ ]] || { echo "Invalid name: $1" >&2; exit 2; }; }
valid_name "$RAW"; valid_name "$TRAIN_NAME"
for list in "$KEEP" "$VAL"; do
  [[ -z "$list" || "$list" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'Episode lists: 0,1,2,...' >&2; exit 2; }
done
# 09_eval_walk.sh zeroes the gait state at inference only when the dataset name says so; 15_eval_carry_v4.sh accepts
# only spiderpi_carry_* datasets in a selection.
[[ "$TRAIN_NAME" == spiderpi_carry_*_nogaitstate ]] || {
  echo 'KIT5_CARRY_TRAIN_NAME must look like spiderpi_carry_<name>_nogaitstate.' >&2; exit 2; }

mode="${1:-}"; shift || true
case "$mode" in
  build)
    [[ $# == 0 ]] || exit 2
    src="$KIT_DIR/data/$RAW" intent="$KIT_DIR/data/${TRAIN_NAME%_nogaitstate}" out="$KIT_DIR/data/$TRAIN_NAME"
    [[ -f "$src/meta/info.json" && -f "$src/KIT5_SETUP.json" ]] || { echo "No recorded dataset at $src" >&2; exit 1; }
    for d in "$intent" "$out"; do
      [[ ! -e "$d" ]] || { echo "$d exists: set KIT5_CARRY_TRAIN_NAME to a new name." >&2; exit 1; }
    done
    episodes=(); [[ -z "$KEEP" ]] || episodes=(--episodes "$KEEP")
    "$PY" "$KIT_DIR/tools/relabel_carry.py" "$src" "$intent" "$src/KIT5_SETUP.json" --keep-wait-s 1.0 "${episodes[@]}"
    "$PY" "$KIT_DIR/tools/mask_gait_state.py" "$intent" "$out"
    printf '%s\n' "Training dataset: $out" "Next: bash scripts/16_carry_v4_pipeline.sh train" ;;
  train)
    [[ $# -le 2 ]] || exit 2
    where="${1:-local}" policy="${2:-$DEFAULT_POLICY}"
    [[ "$where" == local || "$where" == start ]] || { echo 'train local (this PC) or train start (pai).' >&2; exit 2; }
    valid_name "$policy"; [[ "$policy" == act_spiderpi_* ]] || { echo 'POLICY must start with act_spiderpi_.' >&2; exit 2; }
    [[ -f "$KIT_DIR/data/$TRAIN_NAME/meta/info.json" ]] || { echo "Run build first (no data/$TRAIN_NAME)." >&2; exit 1; }
    # carry.env: 40 000 steps; config.env: batch 8; 08_train.sh: ACT chunk 100, 20 action steps, seed 1000.
    export KIT5_DATASET_ROOT="$KIT_DIR/data/$TRAIN_NAME" KIT5_POLICY_NAME="$policy" KIT5_VAL_HOLD_OUT="$VAL"
    exec bash "$KIT_DIR/scripts/08_train.sh" "$where" ;;
  select)
    [[ $# -le 1 ]] || exit 2
    policy="${1:-$DEFAULT_POLICY}"; valid_name "$policy"
    run="$KIT_DIR/outputs/train/$policy" input="$KIT_DIR/evidence/05_training/${policy}_input.json"
    split="$KIT_DIR/evidence/04_dataset/split_$policy.csv" out="$KIT_DIR/evidence/07_offline/${policy#act_spiderpi_}_select"
    for f in "$run/checkpoints" "$input" "$split"; do
      [[ -e "$f" ]] || { echo "Missing $f (train, and fetch it when trained on pai)." >&2; exit 1; }
    done
    dataset="$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["dataset_name"])' "$input")"
    valid_name "$dataset"
    "$PY" "$KIT_DIR/tools/compare_carry_checkpoints.py" "$run" "$KIT_DIR/data/$dataset" --input "$input" \
      --split "$split" --out "$out" --variants "$VARIANTS" --device "${KIT5_SELECT_DEVICE:-cuda}"
    printf '%s\n' "Selection: $out/selection.json" \
      "Robot: KIT5_CARRY_SELECTION=$out/selection.json bash scripts/15_eval_carry_v4.sh robot V201" ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
