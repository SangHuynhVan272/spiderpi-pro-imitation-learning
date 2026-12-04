#!/usr/bin/env bash
# Register a bound checkpoint for the new standing evaluation, never an unbound historical model.
# Usage: bash scripts/10_register_model.sh A /path/pretrained_model --n-action-steps 20
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
CID="${1:?candidate id (e.g. A)}";CKPT="${2:?checkpoint pretrained_model directory}";shift 2
prepare_expected_setup
"$PY" "$KIT_DIR/tools/policy_preflight.py" "$CKPT" "$DATASET_ROOT" \
  --output "$KIT_DIR/evidence/05_training/preflight_${POLICY_NAME}_${CID}.json"
PLAN="${EVAL_CANDIDATES:-eval/candidates_stand_v1.json}"
[[ "$PLAN" == /* ]] || PLAN="$KIT_DIR/$PLAN"
"$PY" -m lerobot_robot_spiderpi.setup_contract register "$CKPT" --expected "$EXPECTED_SETUP_FILE" \
  --output "$PLAN" --candidate "$CID" "$@"
echo "Registered. Set actual scene cells in ${EVAL_LAYOUTS:-eval/layouts_stand_v1.csv} before any robot trial."
