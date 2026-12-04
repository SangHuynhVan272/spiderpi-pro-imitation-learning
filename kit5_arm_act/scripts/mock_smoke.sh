#!/usr/bin/env bash
# Whole pipeline WITHOUT the robot: record 3 scripted episodes with a software arm, dataset report,
# 20 ACT steps on CPU, 6 s rollout. Proves the PC install works. Output is software-only, never evidence.
# Usage: bash scripts/mock_smoke.sh          (PC with the conda env from 00_setup_pc.sh activated)
set -euo pipefail
KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$KIT_DIR/outputs/mock_smoke_$(date +%Y%m%d_%H%M%S)"
CAM="{arm: {type: opencv, index_or_path: 0, width: 320, height: 240, fps: 15}}"
ROBOT=(--robot.type=spiderpi_arm --robot.mock=true --robot.id=kit5_mock --robot.cameras="$CAM")
mkdir -p "$OUT"
source "$KIT_DIR/scripts/_lerobot.sh"
PY="${LEROBOT_PY:-python}"

lr record "${ROBOT[@]}" --teleop.type=spiderpi_scripted \
  --dataset.repo_id=local/mock_smoke --dataset.root="$OUT/data" --dataset.push_to_hub=false \
  --dataset.fps=15 --dataset.num_episodes=3 --dataset.episode_time_s=8 --dataset.reset_time_s=1 \
  --dataset.single_task="Pick the block and place it in the tray" --display_data=false --play_sounds=false
"$PY" "$KIT_DIR/tools/dataset_report.py" "$OUT/data" --repo-id local/mock_smoke
lr train --dataset.repo_id=local/mock_smoke --dataset.root="$OUT/data" --policy.type=act \
  --policy.device=cpu --policy.push_to_hub=false --wandb.enable=false --output_dir="$OUT/train" \
  --steps=20 --batch_size=4 --save_freq=20
lr rollout --strategy.type=base --policy.path="$OUT/train/checkpoints/last/pretrained_model" \
  "${ROBOT[@]}" --task="Pick the block and place it in the tray" --duration=6 --fps=15 --device=cpu \
  --play_sounds=false
echo "Mock pipeline OK: $OUT (software check only, not a demonstration or trial)"
