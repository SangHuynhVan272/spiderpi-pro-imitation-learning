#!/usr/bin/env bash
# Standalone manual XYZ; never starts a recorder or changes the saved temporary HOME.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
case "${1:---bg}" in
  --stop) exec bash "$KIT_DIR/scripts/04_start_host.sh" --stop ;;
  --status)
    ssh "$PI_HOST" "cat ~/$PI_DIR/pad_test_state.json; tail -n 8 ~/$PI_DIR/pad_xyz.log" ;;
  --bg)
    if host_running; then echo 'A KIT5 controller is active. Stop it with 04_pad_xyz.sh --stop first.' >&2; exit 1; fi
    vendor_stopped
    ssh "$PI_HOST" "test -f ~/$PI_DIR/task_home.json || test -f ~/$PI_DIR/temporary_home.json"
    echo 'Starting manual XYZ: keep legs/HOME; D-pad/sticks, optional L1 slow, R1/R2/START/B. No recording.'
    ssh "$PI_HOST" "rm -f ~/$PI_DIR/pad_test_state.json; nohup $PI_PYTHON ~/$PI_DIR/pad_xyz_kit5.py --linear-speed ${XYZ_SPEED:-6} --control-hz 50 > ~/$PI_DIR/pad_xyz.log 2>&1 < /dev/null &"
    for _ in $(seq 10); do
      if ssh "$PI_HOST" "test -f ~/$PI_DIR/pad_test_state.json && grep -Eq '\"phase\": \"(ready|waiting_neutral|jogging)\"' ~/$PI_DIR/pad_test_state.json"; then
        echo 'XYZ ready or waiting for centred sticks/released buttons. Use --status for timing.'
        exit 0
      fi
      sleep 1
    done
    ssh "$PI_HOST" "tail -n 20 ~/$PI_DIR/pad_xyz.log" >&2
    exit 1 ;;
  *) echo 'Usage: 04_pad_xyz.sh --bg | --status | --stop' >&2; exit 1 ;;
esac
