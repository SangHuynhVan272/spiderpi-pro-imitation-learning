#!/usr/bin/env bash
# plan.sh [FIRST] [COUNT]: block cell and start pose for the next episodes (RECORDING_PLAN: walk v1 or, with
# KIT5_TASK=carry, eval/recording_plan_carry_v1.csv). FIRST defaults to the episodes already saved in the dataset.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
FIRST="${1:-$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_episodes"])' "$DATASET_ROOT/meta/info.json" 2>/dev/null || echo 0)}"
COUNT="${2:-10}"
"$PY" - "$KIT_DIR/$RECORDING_PLAN" "$FIRST" "$COUNT" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]))); first, count = int(sys.argv[2]), int(sys.argv[3])
if 'prompt' in rows[0]:  # carry plan (tools/make_carry_plan.py): one line per episode, as READY shows it
    for r in rows[first:first + count]:
        print(f"Luot {int(r['episode']) + 1:3d}: {r['prompt']}")
    if first + count > len(rows): print(f'(het lich {len(rows)} luot)')
    raise SystemExit
side = lambda v: 'giua' if v == 0 else (f'trai {-v} cm' if v < 0 else f'phai {v} cm')
print('Luot  O    Mau         Khoi      Xuat phat (~60 cm)  Mui robot')
for r in rows[first:first + count]:
    n = int(r['episode']) + 1
    yaw = r['start_yaw_deg'] if r['start_yaw_deg'] not in ('free', '') else 'tuy y'
    print(f"{n:4d}  {r['cell']:<4} {r['color']:<11} {r['block']:<9} {side(int(r['start_lateral_cm'])):<19} {yaw}")
if first + count > len(rows): print('(het lich 60 luot: tiep tuc xoay vong tu dau)')
PY
