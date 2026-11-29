#!/usr/bin/env bash
# Carry training pipeline in three commands (docs/CARRY_GUIDE.md): build the training dataset from a recording, train ACT,
# score every checkpoint offline. The robot run stays in 11_carry_eval.sh.
#   bash scripts/10_carry_pipeline.sh build                 relabel + mask the recorded episodes
#   bash scripts/10_carry_pipeline.sh train [local|start] [POLICY]   08_train.sh with the carry settings
#   bash scripts/10_carry_pipeline.sh status | fetch        follow / copy back a train start run (GPU server)
#   bash scripts/10_carry_pipeline.sh select [POLICY]       all checkpoints x 6 inference variants on the val split
# Set KIT5_CARRY_RAW=spiderpi_carry_<name> (the KIT5_DATASET_NAME you recorded with) for every command. All its
# episodes are used; LeRobot holds out the last 20 % for validation unless KIT5_VAL_HOLD_OUT=1,7,... names them
# (episode numbers of the training dataset).
# Each train gets its own run name with the date and time, act_spiderpi_carry_YYYYMMDD_HHMM (or POLICY), so runs of
# one day never collide. status, fetch and select use the last run started here unless POLICY is given.
set -euo pipefail

RAW="${KIT5_CARRY_RAW:-}"
[[ -n "$RAW" ]] || { echo 'Set KIT5_CARRY_RAW=spiderpi_carry_<name>, the dataset you recorded (docs/CARRY_GUIDE.md).' >&2; exit 2; }
[[ "$RAW" =~ ^spiderpi_carry_[A-Za-z0-9_]+$ ]] || { echo "KIT5_CARRY_RAW must look like spiderpi_carry_<name> (got $RAW)." >&2; exit 2; }
export KIT5_TASK=carry KIT5_DATASET_NAME="$RAW"  # carry gait and setup contract (_common.sh)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

TRAIN_NAME="${KIT5_CARRY_TRAIN_NAME:-${RAW}_intent_nogaitstate}"
VAL="${KIT5_VAL_HOLD_OUT:-}"  # empty: LeRobot's default split (EVAL_SPLIT in config.env)
VARIANTS="te,chunk1,chunk5,chunk10,chunk20,tegrasp5"
LATEST="$KIT_DIR/outputs/train/latest_carry_run.txt"  # name of the last run started by train
LATEST_SELECTION="$KIT_DIR/evidence/07_offline/latest_carry_selection.txt"  # read by 11_carry_eval.sh
last_run() {
  [[ -f "$LATEST" ]] || { echo "No carry run yet: bash scripts/10_carry_pipeline.sh train" >&2; exit 1; }
  head -n 1 "$LATEST"
}

valid_name() { [[ "$1" =~ ^[A-Za-z0-9_]+$ ]] || { echo "Invalid name: $1" >&2; exit 2; }; }
valid_name "$TRAIN_NAME"
[[ -z "$VAL" || "$VAL" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'KIT5_VAL_HOLD_OUT: episode list such as 1,7,12' >&2; exit 2; }
# 09_eval_walk.sh zeroes the gait state at inference only when the dataset name says so; 11_carry_eval.sh accepts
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
    "$PY" "$KIT_DIR/tools/relabel_carry.py" "$src" "$intent" "$src/KIT5_SETUP.json" --keep-wait-s 1.0
    "$PY" "$KIT_DIR/tools/mask_gait_state.py" "$intent" "$out"
    printf '%s\n' "Training dataset: $out" "Next: KIT5_CARRY_RAW=$RAW bash scripts/10_carry_pipeline.sh train" ;;
  train)
    [[ $# -le 2 ]] || exit 2
    where="${1:-local}" policy="${2:-act_spiderpi_carry_$(date +%Y%m%d_%H%M)}"
    [[ "$where" == local || "$where" == start ]] || { echo 'train local (this PC) or train start (GPU server TRAIN_HOST).' >&2; exit 2; }
    valid_name "$policy"; [[ "$policy" == act_spiderpi_* ]] || { echo 'POLICY must start with act_spiderpi_.' >&2; exit 2; }
    [[ -f "$KIT_DIR/data/$TRAIN_NAME/meta/info.json" ]] || { echo "Run build first (no data/$TRAIN_NAME)." >&2; exit 1; }
    # carry.env: 40 000 steps; config.env: batch 8; 08_train.sh: ACT chunk 100, 20 action steps, seed 1000.
    [[ ! -e "$KIT_DIR/outputs/train/$policy" ]] || { echo "outputs/train/$policy exists: give another POLICY." >&2; exit 1; }
    mkdir -p "$(dirname "$LATEST")"
    echo "$policy" > "$LATEST"
    printf '%s\n' "Run: $policy (outputs/train/$policy)"
    export KIT5_DATASET_ROOT="$KIT_DIR/data/$TRAIN_NAME" KIT5_POLICY_NAME="$policy" KIT5_VAL_HOLD_OUT="$VAL"
    exec bash "$KIT_DIR/scripts/08_train.sh" "$where" ;;
  status|fetch)
    [[ $# -le 1 ]] || exit 2
    policy="${1:-$(last_run)}"; valid_name "$policy"
    export KIT5_POLICY_NAME="$policy"
    exec bash "$KIT_DIR/scripts/08_train.sh" "$mode" ;;
  select)
    [[ $# -le 1 ]] || exit 2
    policy="${1:-$(last_run)}"; valid_name "$policy"
    run="$KIT_DIR/outputs/train/$policy" input="$KIT_DIR/evidence/05_training/${policy}_input.json"
    split="$KIT_DIR/evidence/04_dataset/split_$policy.csv" out="$KIT_DIR/evidence/07_offline/${policy#act_spiderpi_}_select"
    for f in "$run/checkpoints" "$input" "$split"; do
      [[ -e "$f" ]] || { echo "Missing $f (train first; after train start: bash scripts/10_carry_pipeline.sh fetch $policy)" >&2; exit 1; }
    done
    dataset="$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["dataset_name"])' "$input")"
    valid_name "$dataset"
    "$PY" "$KIT_DIR/tools/compare_carry_checkpoints.py" "$run" "$KIT_DIR/data/$dataset" --input "$input" \
      --split "$split" --out "$out" --variants "$VARIANTS" --device "${KIT5_SELECT_DEVICE:-cuda}"
    mkdir -p "$(dirname "$LATEST_SELECTION")"
    echo "${out#"$KIT_DIR/"}/selection.json" > "$LATEST_SELECTION"
    printf '%s\n' "Selection: $out/selection.json (now the default of 11_carry_eval.sh)" \
      "Robot: bash scripts/11_carry_eval.sh verify, then bash scripts/11_carry_eval.sh demo" ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
