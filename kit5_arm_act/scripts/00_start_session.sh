#!/usr/bin/env bash
# Start of a robot session (after power-on, robot standing): network, find the Pi, deploy the code, pause the
# boot pad program and read servo health (battery, temperatures). Read-only for the servos: nothing moves.
# Usage: bash scripts/00_start_session.sh            full start
#        bash scripts/00_start_session.sh --health   only the servo health check (e.g. while the arm rests)
#        bash scripts/00_start_session.sh --rest     stop the host, release arm torque (support the arm!) to cool it.
# THERMAL_MODE=off (current default): health telemetry never gates startup by temperature.
# --rest is an explicit operator command, not automatic cooling.
# --rest-all / --wake: persistent all-23-servo rest and supported factory stand; no power cycle/HOME reset.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

health() {
  if host_running; then echo 'KIT5 host holds the servo bus; 04_start_host.sh --status shows temperatures instead.'; return 0; fi
  vendor_stopped
  ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON servo_health.py --thermal-mode ${THERMAL_MODE:-off} --sdk-path '$SDK_PATH' --port $SERIAL_PORT"
}

rest() {
  if host_running; then bash "$KIT_DIR/scripts/04_start_host.sh" --stop; fi
  vendor_stopped
  read -r -p "SUPPORT THE ARM (it goes limp), then press Enter to release servos 21-25... " _
  ssh "$PI_HOST" "cd ~/$PI_DIR && $PI_PYTHON servo_health.py --thermal-mode ${THERMAL_MODE:-off} --relax --sdk-path '$SDK_PATH' --port $SERIAL_PORT" || true
  echo "Lay the arm on the table/body. Check cooling with: bash scripts/00_start_session.sh --health"
}

if [[ "${1:-}" == --health ]]; then health; exit $?; fi
if [[ "${1:-}" == --rest ]]; then rest; exit 0; fi
case "${1:-}" in
  --rest-all) bash "$KIT_DIR/scripts/00_rest_robot.sh" rest; exit $? ;;
  --wake) bash "$KIT_DIR/scripts/00_rest_robot.sh" wake; exit $? ;;
  --rest-status) bash "$KIT_DIR/scripts/00_rest_robot.sh" status; exit $? ;;
esac

echo "== 1/4 USB network =="
nmcli connection up kit5-pi-direct || echo "(could not bring the profile up; 00_find_pi.sh prints what to do)"
sleep 3
echo "== 2/4 Find the Pi =="
bash "$KIT_DIR/scripts/00_find_pi.sh" || exit 1
source "$KIT_DIR/scripts/_common.sh"   # PI_HOST may have changed
echo "== 3/4 Deploy =="
bash "$KIT_DIR/scripts/01_deploy_pi.sh" | tail -2
echo "== 4/4 Servo health (pausing the boot pad program can take ~90 s the first time) =="
health
