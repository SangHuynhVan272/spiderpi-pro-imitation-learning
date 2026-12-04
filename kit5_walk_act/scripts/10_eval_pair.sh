#!/usr/bin/env bash
# Paired robot evaluation of two walk models on the same layouts (eval/PLAN_EVAL_V3.vi.md).
# Usage: bash scripts/10_eval_pair.sh plan          the trial order
#        bash scripts/10_eval_pair.sh first         P01 only, both models (the go/no-go trial)
#        bash scripts/10_eval_pair.sh all           every layout still missing, both models (resumable)
#        bash scripts/10_eval_pair.sh summary       results of both models side by side
# Models: A = v3a 040000 (walk only), B = v3b 050000 (with F). Order alternates per layout (P01 A,B; P02 B,A; ...)
# so neither model always runs on a cooler robot or a fresher operator. Each trial is one 09_eval_walk.sh --only
# call: same scoring questions, same trace, one results file per model (evidence/06_eval/trials_<model>_<step>_v3_paired.csv).
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
LAYOUTS="$KIT_DIR/eval/layouts_walk_v3_paired.csv"
A=(act_spiderpi_walk_v3a "${KIT5_PAIR_STEP_A:-040000}")
B=(act_spiderpi_walk_v3b "${KIT5_PAIR_STEP_B:-050000}")
mapfile -t IDS < <(tail -n +2 "$LAYOUTS" | cut -d, -f1)

order() {  # layout index -> "A B" or "B A"
  (( $1 % 2 == 0 )) && echo "A B" || echo "B A"
}
model() { [[ "$1" == A ]] && echo "${A[*]}" || echo "${B[*]}"; }
trials_file() { echo "$KIT_DIR/evidence/06_eval/trials_${1#act_spiderpi_}_${2}_v3_paired.csv"; }
logged() { [[ -f "$(trials_file "$1" "$2")" ]] && awk -F, -v l="$3" '$2==l {f=1} END{exit !f}' "$(trials_file "$1" "$2")"; }

run_layout() {  # $1 = index in IDS
  local L="${IDS[$1]}" m name step
  for m in $(order "$1"); do
    read -r name step <<<"$(model "$m")"
    if logged "$name" "$step" "$L"; then echo "$L $m ($name $step): da xong"; continue; fi
    echo; echo "############ $L: model $m = $name $step ############"
    KIT5_POLICY_NAME="$name" KIT5_EVAL_LAYOUTS="$LAYOUTS" bash "$KIT_DIR/scripts/09_eval_walk.sh" "$step" --only "$L" || return 1
    logged "$name" "$step" "$L" || { echo "Luot $L $m chua duoc ghi: dung." >&2; return 1; }
  done
}

case "${1:-plan}" in
  plan)
    for i in "${!IDS[@]}"; do
      line="$(awk -F, -v l="${IDS[$i]}" '$1==l' "$LAYOUTS")"
      printf "%-4s %-28s -> %s\n" "${IDS[$i]}" "$(cut -d, -f2-6 <<<"$line" | tr , ' ')" "$(order "$i")"
    done
    echo "A = ${A[*]}, B = ${B[*]}" ;;
  first) run_layout 0 ;;
  all) for i in "${!IDS[@]}"; do run_layout "$i" || exit 1; done ;;
  summary)
    for m in A B; do read -r name step <<<"$(model "$m")"; f="$(trials_file "$name" "$step")"
      echo "== $m: $name $step"; [[ -f "$f" ]] && "$PY" "$KIT_DIR/tools/walk_trial_log.py" summary "$f" || echo "(chua co luot)"; done ;;
  *) sed -n '2,9p' "$0"; exit 1 ;;
esac
