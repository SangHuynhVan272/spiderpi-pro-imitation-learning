#!/usr/bin/env bash
# Explicit rest/wake; no HOME/dataset changes. Stop the recorder with B before running this command.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
MODE="${1:-status}"
case "$MODE" in rest|wake|status) ;; *) echo 'Usage: 00_rest_robot.sh rest | wake | status' >&2; exit 1 ;; esac
if [[ "$MODE" == status ]]; then
  ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON rest_robot.py status"
  exit 0
fi
if pgrep -u "$(id -u)" -f '[l]erobot_teleoperator_spiderpi.record' >/dev/null; then
  echo 'Recorder is still active. SELECT and wait for SAVED, then hold B 0.5 s; wait for STOPPED and the shell prompt.' >&2
  exit 1
fi
ssh "$PI_HOST" "test -f ~/$PI_DIR/rest_robot.py" || {
  echo 'Deploy the updated code first: bash scripts/01_deploy_pi.sh' >&2; exit 1;
}
if [[ "$MODE" == rest ]]; then
  read -r -p 'Support the BODY and the ARM; the legs will go limp and the robot does not sit down by itself. Enter when supported: ' _
else
  read -r -p 'Support the BODY and the ARM, clear space around the legs; the robot returns to the vendor stance. Enter when ready: ' _
fi
# Pause KitPad BEFORE stopping the host: it must not reclaim the bus during rest.
bash "$KIT_DIR/scripts/01_vendor_mode.sh" --pause-kitpad rest
bash "$KIT_DIR/scripts/01_vendor_mode.sh" --kit5
if host_running; then bash "$KIT_DIR/scripts/04_start_host.sh" --stop; fi
if ssh "$PI_HOST" "pgrep -u \$(id -u) -f '[l]erobot_robot_spiderpi.host|[p]ad_kit5.py|[p]ad_xyz_kit5.py|[p]ad_test_kit5.py|[s]etup_home.py|[r]est_robot.py' >/dev/null"; then
  echo 'Another servo program is still running. KitPad stays paused; no rest/wake command was sent.' >&2
  exit 1
fi
ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON rest_robot.py $MODE --supported --sdk-path '$SDK_PATH' --port $SERIAL_PORT"
if [[ "$MODE" == wake ]]; then
  bash "$KIT_DIR/scripts/01_vendor_mode.sh" --resume-kitpad rest
  echo 'All 23 servos read back with torque ON. Put the robot on the start line; START or the recorder moves the arm to the saved HOME.'
else
  echo 'All 23 servos read back with torque OFF; the KIT5 pad is paused. You can lower the body and arm onto a support to rest.'
  echo 'Continue: bash kit5_arm_act/scripts/00_start_session.sh --wake'
fi
