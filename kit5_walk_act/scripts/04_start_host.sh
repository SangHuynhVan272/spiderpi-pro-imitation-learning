#!/usr/bin/env bash
# Walk task host (copy of kit5_arm_act/scripts/04_start_host.sh): arm to HOME, legs walk on gait channels.
# Every 5 s it logs loop rate/latency evidence.
# Usage: bash scripts/04_start_host.sh            foreground, this terminal shows the log (Ctrl+C stops)
#        bash scripts/04_start_host.sh --bg       background; 05_teleop.sh / 06_record.sh do this automatically
#        bash scripts/04_start_host.sh --stop     stop the background host and copy its log to logs/
#        bash scripts/04_start_host.sh --status   running or not, last log lines
#        add --mock to the first two: software arm + synthetic camera on the Pi (no servo motion)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
MODE=fg MOCK="" KEEP_PAD_PAUSED=0
for arg in "$@"; do
  case "$arg" in
    --bg) MODE=bg ;; --stop) MODE=stop ;; --status) MODE=status ;; --mock) MOCK="--mock" ;;
    --keep-pad-paused) KEEP_PAD_PAUSED=1 ;;
    *) echo "Unknown option $arg" >&2; exit 1 ;;
  esac
done

case "$MODE" in
  fg)
    [[ -n "$MOCK" ]] || require_measured_setup
    vendor_stopped
    host_running && { echo "Host already running in the background. Stop it first: bash scripts/04_start_host.sh --stop" >&2; exit 1; }
    echo "Robot on the taped spot, nothing around the legs, Hiwonder app/gamepad service stopped."
    echo "Leg posture stays unchanged. The arm will move to measured HOME_PULSES."
    ssh -t "$PI_HOST" "$(host_command) $MOCK" 2>&1 | tee "$KIT_DIR/logs/$(stamp)_host.log" ;;
  bg) start_host_bg "$MOCK" ;;
  stop)
    ssh "$PI_HOST" "pkill -INT -u \$(id -u) -f '$HOST_PATTERN' || true"
    for _ in $(seq 10); do host_running || break; sleep 1; done
    if host_running; then echo "No clean exit after 10 s, sending SIGTERM"; ssh "$PI_HOST" "pkill -TERM -u \$(id -u) -f '$HOST_PATTERN' || true"; sleep 2; fi
    host_running && { echo "Host still running on $PI_HOST" >&2; exit 1; }
    scp -q "$PI_HOST:$HOST_LOG" "$KIT_DIR/logs/$(stamp)_host.log" 2>/dev/null && echo "Host log copied to logs/"
    echo "Host stopped. The servos keep their last position; let the robot sit down before switching it off."
    if [[ "$KEEP_PAD_PAUSED" == 0 ]]; then kitpad_resume; fi ;;
  status)
    if host_running; then echo "Host running"; else echo "Host not running"; fi
    ssh "$PI_HOST" "tail -n 5 $HOST_LOG 2>/dev/null" || true ;;
esac
