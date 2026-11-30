#!/usr/bin/env bash
# plan.sh [FIRST] [COUNT]: block cell and start pose for the next episodes (RECORDING_PLAN: the walk plan or, with
# KIT5_TASK=carry, eval/recording_plan_carry.csv). FIRST defaults to the episodes already saved in the dataset.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
FIRST="${1:-$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_episodes"])' "$DATASET_ROOT/meta/info.json" 2>/dev/null || echo 0)}"
COUNT="${2:-10}"
"$PY" - "$KIT_DIR/$RECORDING_PLAN" "$FIRST" "$COUNT" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]))); first, count = int(sys.argv[2]), int(sys.argv[3])
if 'prompt' in rows[0]:  # carry plan: one line per episode, as READY shows it
    for r in rows[first:first + count]:
        print(f"Episode {int(r['episode']) + 1:3d}: {r['prompt']}")
    if first + count > len(rows): print(f'(end of plan: {len(rows)} episodes)')
    raise SystemExit
side = lambda v: 'centre' if v == 0 else (f'left {-v} cm' if v < 0 else f'right {v} cm')
print('Ep.   Cell Colour      Block     Start (~60 cm)      Robot heading')
for r in rows[first:first + count]:
    n = int(r['episode']) + 1
    yaw = r['start_yaw_deg'] if r['start_yaw_deg'] not in ('free', '') else 'free'
    print(f"{n:4d}  {r['cell']:<4} {r['color']:<11} {r['block']:<9} {side(int(r['start_lateral_cm'])):<19} {yaw}")
if first + count > len(rows): print('(end of plan, 60 episodes: continue from the top)')
PY
