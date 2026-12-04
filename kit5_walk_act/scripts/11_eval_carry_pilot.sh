#!/usr/bin/env bash
# Run the selected carry candidate on one layout. The normal runner asks the operator before motion.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
layouts="$script_dir/../eval/layouts_walk_carry_v1.csv"
layout="${1:-C01}"

if [[ "$layout" == -h || "$layout" == --help ]]; then
  printf '%s\n' 'Dùng bash 11_eval_carry_pilot.sh [C01..C10]. Mặc định C01.'
  exit 0
fi
if (( $# > 1 )) || ! awk -F, -v layout="$layout" 'NR>1 && $1==layout {found=1} END {exit !found}' "$layouts"; then
  printf '%s\n' 'Chọn một layout hợp lệ từ C01 đến C10.' >&2
  exit 2
fi

export KIT5_TASK=carry KIT5_POLICY_NAME=act_spiderpi_carry_v1
export KIT5_CARRY_GUARD=1 KIT5_EVAL_VARIANT=grasp-first KIT5_EVAL_LAYOUTS="$layouts"
exec bash "$script_dir/09_eval_walk.sh" 040000 --only "$layout"
