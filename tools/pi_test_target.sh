# Sourced by clone scripts before any SSH, copy, venv or service operation.
require_pi_test_target() {
  local expected="$1"
  [[ "$expected" == kit5_clone || "$expected" == kit5walk_clone ]] || return 2
  [[ "${PI_DIR:-}" == "$expected" ]] || {
    echo "Refusing deploy/control outside clone target $expected (PI_DIR=${PI_DIR:-unset})." >&2
    return 2
  }
  [[ "${PI_PYTHON:-}" == "/home/pi/$expected/.venv/bin/python" ]] || {
    echo "PI_PYTHON must use the private clone venv /home/pi/$expected/.venv/bin/python." >&2
    return 2
  }
  [[ "${ROBOT_ID:-}" =~ ^[A-Za-z0-9_-]+$ ]] || {
    echo 'ROBOT_ID must not contain path separators or shell characters.' >&2
    return 2
  }
}

# Refuse an old alias/symlink that would redirect a private deployment into the original runtime.
verify_remote_test_target() {
  ssh "$PI_HOST" "for entry in ~/$PI_DIR ~/$PI_DIR/.venv ~/$PI_DIR/calibration ~/$PI_DIR/lerobot_robot_spiderpi; do
    if [ -L \"\$entry\" ]; then echo \"Refusing clone deployment through symlink: \$entry\" >&2; exit 2; fi
  done"
}
