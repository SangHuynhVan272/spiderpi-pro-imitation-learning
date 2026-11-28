#!/usr/bin/env bash
# Walk/carry task (copy of kit5_arm_act/scripts/08_train.sh): train ACT on the GPU server (TRAIN_HOST, folder TRAIN_DIR from walk.env).
# Usage: bash scripts/08_train.sh start      copy dataset to TRAIN_HOST and start training in the background
#        bash scripts/08_train.sh status     last lines of the training log + GPU use
#        bash scripts/08_train.sh fetch      copy checkpoints/logs back to outputs/train/<POLICY_NAME>
#        bash scripts/08_train.sh local      train on this PC instead (needs an NVIDIA GPU)
#        Extra LeRobot flags after start/local are passed on, e.g. local --log_freq=50 --eval_steps=100.
#        KIT5_TRAIN_POLICY_TYPE=diffusion selects the Diffusion Policy training config instead of ACT.
#        KIT5_DATASET_ROOT=/path/to/dataset trains on another LeRobot dataset (e.g. a software fixture)
#        without editing DATASET_NAME in config.env; use it with a throwaway KIT5_POLICY_NAME.
#        KIT5_EXCLUDE_EPISODES=2,7 (or EXCLUDE_EPISODES in config.env) leaves failed episodes out of train and val.
# Before training, the split is saved to evidence/04_dataset/split_<POLICY_NAME>.csv (tools/split_report.py).
# Only the chosen free GPU is used (TRAIN_GPU), on CPU cores 0-1 with low priority: other jobs share this server.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
# Train on the processed dataset (TRAIN_DATASET or KIT5_DATASET_ROOT), not the raw recording.
[[ -n "${KIT5_DATASET_ROOT:-}" || -z "${TRAIN_DATASET:-}" ]] || KIT5_DATASET_ROOT="$KIT_DIR/data/$TRAIN_DATASET"
if [[ -n "${KIT5_DATASET_ROOT:-}" ]]; then
  DATASET_ROOT="$(cd "$KIT5_DATASET_ROOT" && pwd)"
  DATASET_NAME="$(basename "$DATASET_ROOT")"
  DATASET_REPO="local/$DATASET_NAME"
fi
EXCLUDE_EPISODES="${KIT5_EXCLUDE_EPISODES:-${EXCLUDE_EPISODES:-}}"
MODE="${1:-}"; shift || true
RUN="outputs/train/$POLICY_NAME"
SPLIT_CSV="$KIT_DIR/evidence/04_dataset/split_$POLICY_NAME.csv"
INPUT_JSON="$KIT_DIR/evidence/05_training/${POLICY_NAME}_input.json"
if [[ "$MODE" == start || "$MODE" == local ]]; then
  [[ -f "$DATASET_ROOT/meta/info.json" ]] || {
    echo "No LeRobot dataset at $DATASET_ROOT (meta/info.json missing)." >&2
    exit 1
  }
  [[ ! -f "$DATASET_ROOT/KIT5_CAPTURE_ERROR.json" ]] || {
    echo "Dataset has an unresolved recording/save error. Inspect $DATASET_ROOT/KIT5_CAPTURE_ERROR.json before training." >&2
    exit 1
  }
fi
prepare_training_input() {
  local legacy=()
  [[ "${KIT5_ALLOW_LEGACY_DATASET:-0}" != 1 ]] || legacy=(--allow-legacy)
  "$PY" -m lerobot_robot_spiderpi.setup_contract prepare-train "$DATASET_ROOT" --output "$INPUT_JSON" "${legacy[@]}"
}

# Fix the train/validation split and save it (LeRobot does not record which episodes it held out).
# VAL_HOLD_OUT empty: LeRobot default, last EVAL_SPLIT of the episodes. Set it (e.g. to an earlier run's split CSV) to keep
# the same validation episodes, so correction episodes recorded last go to training.
make_split() {
  local split_root="${TRAIN_DATA_ROOT:-$DATASET_ROOT}"
  local hold=()
  local policy_type="${KIT5_TRAIN_POLICY_TYPE:-act}"
  local policy_init=(--policy.type="$policy_type")
  local policy_horizon=()
  if [[ "$policy_type" == act ]]; then
    policy_horizon=(--policy.chunk_size="${ACT_CHUNK_SIZE:-100}" --policy.n_action_steps="${ACT_ACTION_STEPS:-20}")
  fi
  local arg
  for arg in "$@"; do
    if [[ "$arg" == --policy.path || "$arg" == --policy.path=* ]]; then
      policy_init=()
      break
    fi
  done
  [[ -n "${VAL_HOLD_OUT:-}" ]] && hold=(--hold-out "$VAL_HOLD_OUT")
  [[ -n "${EXCLUDE_EPISODES:-}" ]] && hold+=(--exclude "$EXCLUDE_EPISODES")
  eval "$("$PY" "$REPO_DIR/kit5_arm_act/tools/split_report.py" "$split_root" --repo-id "$DATASET_REPO" \
    --eval-split "$EVAL_SPLIT" "${hold[@]}" --csv "$SPLIT_CSV" --bash)"
  TRAIN_ARGS=(--dataset.repo_id="$DATASET_REPO" --dataset.eval_split="$EVAL_SPLIT_USED" --eval_steps=1000
    "${policy_init[@]}" --policy.push_to_hub=false --wandb.enable=false
    "${policy_horizon[@]}"
    --steps="$TRAIN_STEPS" --batch_size="$TRAIN_BATCH" --save_freq=5000 --job_name="$POLICY_NAME" "$@")
  [[ -n "$EPISODES_ARG" ]] && TRAIN_ARGS+=(--dataset.episodes="$EPISODES_ARG")
  return 0
}

# Loss curves: plot_training.py needs matplotlib for the PNG; the recorder venv has none, the system python3 may.
plot_curves() {
  # (_common.sh puts the venv first on PATH, so plain "python3" is the venv one: try the system one by path.)
  local py="$PY" candidate
  for candidate in "$PY" /usr/bin/python3; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'import matplotlib' 2>/dev/null; then py="$candidate"; break; fi
  done
  "$py" "$REPO_DIR/kit5_arm_act/tools/plot_training.py" "$1" "$2" || true
}

case "$MODE" in
  start)
    ssh "$TRAIN_HOST" "mkdir -p $TRAIN_DIR/data $TRAIN_DIR/outputs/train"
    ssh "$TRAIN_HOST" "test ! -e $TRAIN_DIR/$RUN" || { echo "$TRAIN_DIR/$RUN exists: change POLICY_NAME" >&2; exit 1; }
    SNAPSHOT_NAME="${DATASET_NAME}__${POLICY_NAME}"
    ssh "$TRAIN_HOST" "test ! -e $TRAIN_DIR/data/$SNAPSHOT_NAME" || { echo 'Remote training snapshot exists; choose a new POLICY_NAME.' >&2; exit 1; }
    prepare_training_input
    rsync -av "$DATASET_ROOT/" "$TRAIN_HOST:$TRAIN_DIR/data/$SNAPSHOT_NAME/"
    "$PY" -m lerobot_robot_spiderpi.setup_contract verify-input "$DATASET_ROOT" --input "$INPUT_JSON"
    ssh "$TRAIN_HOST" "nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv"
    make_split "$@"
    "$PY" -m lerobot_robot_spiderpi.setup_contract verify-input "$DATASET_ROOT" --input "$INPUT_JSON"
    scp "$SPLIT_CSV" "$TRAIN_HOST:$TRAIN_DIR/outputs/train/${POLICY_NAME}_split.csv"
    scp "$INPUT_JSON" "$TRAIN_HOST:$TRAIN_DIR/outputs/train/${POLICY_NAME}_input.json"
    ssh "$TRAIN_HOST" "cd $TRAIN_DIR && CUDA_VISIBLE_DEVICES=$TRAIN_GPU nohup taskset -c ${KIT5_TRAIN_CPUS:-0,1} nice -n 19 \
      $TRAIN_PY -m lerobot.scripts.lerobot_train ${TRAIN_ARGS[*]@Q} --dataset.root=data/$SNAPSHOT_NAME \
      --policy.device=cuda --output_dir=$RUN > $RUN.log 2>&1 &"
    echo "Started. Follow with: bash scripts/08_train.sh status" ;;
  status)
    ssh "$TRAIN_HOST" "tail -n 15 $TRAIN_DIR/$RUN.log; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv" ;;
  fetch)
    mkdir -p "$KIT_DIR/$RUN" "$KIT_DIR/evidence/05_training"
    # -L: checkpoints/last is a symlink on the server; this disk (NTFS) cannot hold symlinks, so copy it as a folder.
    rsync -avL "$TRAIN_HOST:$TRAIN_DIR/$RUN/" "$KIT_DIR/$RUN/"
    rsync -av "$TRAIN_HOST:$TRAIN_DIR/$RUN.log" "$KIT_DIR/evidence/05_training/$POLICY_NAME.log"
    rsync -av "$TRAIN_HOST:$TRAIN_DIR/outputs/train/${POLICY_NAME}_input.json" "$INPUT_JSON"
    "$PY" -m lerobot_robot_spiderpi.setup_contract bind-run "$KIT_DIR/$RUN" --input "$INPUT_JSON"
    cp "$KIT_DIR/$RUN/checkpoints/last/pretrained_model/train_config.json" \
      "$KIT_DIR/evidence/05_training/${POLICY_NAME}_train_config.json" 2>/dev/null || true
    plot_curves "$KIT_DIR/evidence/05_training/$POLICY_NAME.log" "$KIT_DIR/evidence/05_training/${POLICY_NAME}_curves.png"
    echo "Checkpoint: $KIT_DIR/$RUN/checkpoints/last/pretrained_model" ;;
  local)
    # LeRobot links checkpoints/last with a symlink, which this repo's NTFS disk refuses (the run dies at the first
    # save). Train on a Linux disk (KIT5_TRAIN_LOCAL_DIR), then copy the run here with the links resolved.
    WORK="${KIT5_TRAIN_LOCAL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/kit5/train}/$POLICY_NAME"
    for d in "$WORK" "$KIT_DIR/$RUN"; do
      [[ ! -e "$d" ]] || { echo "$d exists: change POLICY_NAME (or delete the old run)" >&2; exit 1; }
    done
    "$PY" -c 'import accelerate' 2>/dev/null || {
      echo "lerobot-train needs accelerate: uv pip install --python $PY 'accelerate>=1.14,<2'" >&2; exit 1; }
    mkdir -p "$(dirname "$WORK")"
    prepare_training_input
    TRAIN_DATA_ROOT="$DATASET_ROOT"
    if [[ -f "$DATASET_ROOT/KIT5_SETUP.json" ]]; then
      TRAIN_DATA_ROOT="${WORK}.dataset"
      [[ ! -e "$TRAIN_DATA_ROOT" ]] || { echo 'Training snapshot exists: choose another POLICY_NAME.' >&2; exit 1; }
      rsync -a "$DATASET_ROOT/" "$TRAIN_DATA_ROOT/"
      "$PY" -m lerobot_robot_spiderpi.setup_contract verify-input "$TRAIN_DATA_ROOT" --input "$INPUT_JSON"
    fi
    cd "$KIT_DIR"
    make_split "$@"
    logged "train_$POLICY_NAME" lr train "${TRAIN_ARGS[@]}" --dataset.root="$TRAIN_DATA_ROOT" \
      --policy.device="${KIT5_TRAIN_DEVICE:-cuda}" --output_dir="$WORK"
    "$PY" -m lerobot_robot_spiderpi.setup_contract verify-input "$TRAIN_DATA_ROOT" --input "$INPUT_JSON"
    mkdir -p "$KIT_DIR/$RUN"
    rsync -aL "$WORK/" "$KIT_DIR/$RUN/"
    "$PY" -m lerobot_robot_spiderpi.setup_contract bind-run "$KIT_DIR/$RUN" --input "$INPUT_JSON"
    LOG="$(ls -t "$KIT_DIR"/logs/*_"train_$POLICY_NAME".log | head -n 1)"
    cp "$LOG" "$KIT_DIR/$RUN/train.log"
    plot_curves "$KIT_DIR/$RUN/train.log" "$KIT_DIR/$RUN/curves.png"
    echo "Checkpoint: $KIT_DIR/$RUN/checkpoints/last/pretrained_model (work copy with symlinks: $WORK)" ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
