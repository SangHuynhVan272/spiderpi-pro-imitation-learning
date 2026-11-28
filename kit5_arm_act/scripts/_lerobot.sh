# lr <command> [args]: run a LeRobot CLI (record, train, rollout, teleoperate, dataset-viz, edit-dataset).
# Default: the lerobot-<command> entry point of the active env. On a shared machine where the plugins live in a
# separate venv, set LEROBOT_PY=/path/to/venv/bin/python to run "python -m lerobot.scripts.lerobot_<command>".
lr() {
  local cmd="$1"; shift
  if [[ -n "${LEROBOT_PY:-}" ]]; then
    "$LEROBOT_PY" -m "lerobot.scripts.lerobot_${cmd//-/_}" "$@"
  else
    "lerobot-$cmd" "$@"
  fi
}
