#!/usr/bin/env bash
# Walk task rest / wake (copy of kit5_arm_act/scripts/00_rest_robot.sh for the walk boot pad): all 23 servos torque
# off while the operator supports body and arm, then the vendor stance back. The walk boot pad is stopped for the rest
# (walk_boot.py pause) so it never retakes the bus, and started again after wake. Uses the arm task's rest_robot.py.
# Usage: bash scripts/00_rest.sh rest | wake | status
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
require_pi
MODE="${1:-status}"
case "$MODE" in rest|wake|status) ;; *) echo 'Usage: 00_rest.sh rest | wake | status' >&2; exit 1 ;; esac
if [[ "$MODE" == status ]]; then ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON rest_robot.py status"; exit 0; fi
if pgrep -u "$(id -u)" -f '[l]erobot_teleoperator_spiderpi.record' >/dev/null; then
  echo 'Recorder still running: hold B 0.5 s, wait for the shell prompt, then retry.' >&2; exit 1
fi
if [[ "$MODE" == rest ]]; then
  read -r -p 'Support the BODY and the ARM; the legs will go limp. Enter when supported: ' _
else
  read -r -p 'Support the BODY and the ARM, clear space around the legs; the robot returns to the vendor stance. Enter when ready: ' _
fi
if host_running; then bash "$KIT_DIR/scripts/04_start_host.sh" --stop; fi
if [[ "$MODE" == rest ]]; then
  kitpad_pause   # walk boot pad off during the rest (it would retake the bus)
  # rest_robot.py (arm task) requires its rest-pause marker; with kit5-pad already disabled this only writes the marker.
  ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON vendor_mode.py pause-kitpad --pause-reason rest"
fi
if ssh "$PI_HOST" "pgrep -f '[l]erobot_robot_spiderpi.host|[p]ad_kit5.py|[p]ad_walk.py|[s]etup_home.py|[r]est_robot.py|[k]it5_walk_pad_service.py|[k]it5_pad_service.py' >/dev/null"; then
  echo 'Another servo program is still running; no rest/wake command was sent.' >&2; exit 1
fi
ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON rest_robot.py $MODE --supported --sdk-path '$SDK_PATH' --port $SERIAL_PORT"
if [[ "$MODE" == wake ]]; then
  ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON vendor_mode.py resume-kitpad --pause-reason rest"  # marker only: kit5-pad stays off
  kitpad_resume
  echo 'All 23 servos have torque again and the walk boot pad runs. Put the robot on the start line, then: KIT5_TASK=carry bash scripts/06_record.sh N'
else
  echo 'Torque is OFF on all 23 servos; the boot pad is paused. You can lower the body and arm onto a support to rest.'
  echo 'Continue: bash scripts/00_rest.sh wake'
fi
