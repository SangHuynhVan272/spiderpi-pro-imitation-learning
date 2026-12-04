#!/usr/bin/env bash
# Rubric step 4: inspect and clean the dataset.
# Usage: bash scripts/07_dataset.sh info               episodes, frames, fps, features (also saved to evidence/04_dataset)
#        bash scripts/07_dataset.sh check              full numeric/video/episode/setup integrity before training
#        bash scripts/07_dataset.sh view EPISODE        camera + joint/action plots in rerun
#        bash scripts/07_dataset.sh delete "[3, 7]" "reason"   remove bad episodes (writes data/<name>_clean_<time>)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
mkdir -p "$KIT_DIR/evidence/04_dataset"

case "${1:-info}" in
  check)
    "$PY" -m lerobot_robot_spiderpi.setup_contract prepare-train "$DATASET_ROOT" \
      --output "$KIT_DIR/evidence/04_dataset/quality_${DATASET_NAME}_$(stamp).json" ;;
  info)
    "$PY" "$KIT_DIR/tools/dataset_report.py" "$DATASET_ROOT" --repo-id "$DATASET_REPO" \
      | tee "$KIT_DIR/evidence/04_dataset/report_$(stamp).txt" ;;
  view)
    lr dataset-viz --repo-id "$DATASET_REPO" --root "$DATASET_ROOT" --episode-index "${2:-0}" ;;
  delete)
    [[ -n "${2:-}" && -n "${3:-}" ]] || { echo "Usage: delete \"[3, 7]\" \"reason\"" >&2; exit 1; }
    new="${DATASET_NAME}_clean_$(stamp)"
    lr edit-dataset --repo_id "$DATASET_REPO" --root "$DATASET_ROOT" \
      --new_repo_id "local/$new" --new_root "$KIT_DIR/data/$new" \
      --operation.type delete_episodes --operation.episode_indices "$2"
    if [[ -f "$DATASET_ROOT/KIT5_SETUP.json" ]]; then
      "$PY" - "$DATASET_ROOT/KIT5_SETUP.json" "$KIT_DIR/data/$new/KIT5_SETUP.json" <<'PY'
import sys
from lerobot_robot_spiderpi.setup_contract import read_manifest
from lerobot_robot_spiderpi.home import atomic_json
atomic_json(sys.argv[2],read_manifest(sys.argv[1]))
PY
    fi
    echo "$(date '+%F %T'),$DATASET_NAME,$2,$3,$new" >> "$KIT_DIR/evidence/04_dataset/rejected_episodes.csv"
    echo "Clean copy: data/$new. Set DATASET_NAME=\"$new\" in config.env to train on it." ;;
  *) echo "Use info, check, view or delete; unknown command $1" >&2; exit 1 ;;
esac
