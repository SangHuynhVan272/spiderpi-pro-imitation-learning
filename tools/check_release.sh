#!/usr/bin/env bash
# One software/package check; no SSH or robot motion.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${LEROBOT_PY:-python}"
command -v "$PY" >/dev/null || PY=python3
OUT="$ROOT/evidence/release_checks/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
run_check() {
  local label="$1"; shift
  if "$@" >"$OUT/$label.log" 2>&1; then
    echo "[PASS] $label"
    [[ "$label" != tests ]] || tail -n 1 "$OUT/$label.log"
  else
    echo "[FAIL] $label — $OUT/$label.log" >&2
    tail -n 30 "$OUT/$label.log" >&2
    exit 1
  fi
}
echo "Checking software/package (no robot): $PY"
echo "Detailed logs: $OUT"
run_check tests "$PY" -m pytest -q
run_check shell_syntax "$PY" -c 'from pathlib import Path; import subprocess; files=[*Path("kit5_arm_act/scripts").glob("*.sh"),*Path("kit5_walk_act/scripts").glob("*.sh"),*Path("tools").glob("*.sh")]; [subprocess.run(["bash","-n",str(p)],check=True) for p in files]; print(len(files),"shell files checked")'
run_check reference "$PY" tools/check_reference.py
run_check public "$PY" tools/check_public.py
run_check whitespace git diff --check
echo '[NOT CHECKED] Robot collection stability and model success rate.'
