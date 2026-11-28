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
  read -r -p 'Kê/đỡ THÂN và CÁNH TAY; chân sẽ mềm, robot không tự ngồi. Enter khi đã đỡ an toàn: ' _
else
  read -r -p 'Đỡ THÂN và CÁNH TAY, để trống vùng chân; robot sẽ về tư thế chân hãng. Enter khi sẵn sàng: ' _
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
  echo 'Đã đọc kiểm tra lực bật cả 23 servo. Đặt chân đúng vạch; START hoặc chương trình thu sẽ về HOME đã lưu.'
else
  echo 'Đã đọc kiểm tra lực TẮT cả 23 servo; KitPad tạm dừng. Có thể hạ thân/tay lên mặt đỡ để nghỉ.'
  echo 'Tiếp tục: bash scripts/00_start_session.sh --wake, rồi bash scripts/06_record.sh SO_LUOT_THU_THEM'
fi
