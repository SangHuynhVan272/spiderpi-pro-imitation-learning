#!/usr/bin/env bash
# Check the robot's Pi on its Wi-Fi hotspot: SSH, the PC's Wi-Fi power saving and the arm camera; update config.env.
# Servos sit on the Pi's internal UART (/dev/ttyAMA0, never changes) and the pad receiver can use any Pi USB port.
# What can change: the camera's /dev/video number on the Pi.
# Last: a Wi-Fi link test under camera-like load (tools/wifi_link_check.py); exit 1 if the link is too weak.
# Usage: bash scripts/00_find_pi.sh                 check the hotspot address 192.168.149.1, update PI_HOST / CAMERA_INDEX
#        bash scripts/00_find_pi.sh 192.168.149.1   the same with an explicit address
#        bash scripts/00_find_pi.sh --check         report only, do not change config.env
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
PI_USER="${PI_HOST%@*}"; [[ "$PI_USER" != "$PI_HOST" ]] || PI_USER=pi
WRITE=1 GIVEN=""
for arg in "$@"; do
  case "$arg" in
    --check) WRITE=0 ;;
    [0-9]*.[0-9]*.[0-9]*.[0-9]*) GIVEN="$arg" ;;
    *) echo "Usage: 00_find_pi.sh [IP] [--check]" >&2; exit 1 ;;
  esac
done

IP="${GIVEN:-192.168.149.1}"  # the robot hotspot (README section 2)
echo "Pi address: $IP"

# 01/12: a PC ran 'nmcli con modify ... powersave 2' while already connected; NetworkManager applies it only on the
# next connection, so power saving stayed on, the rtw88 USB dongle stalled ("firmware failed to leave lps state")
# and recording stopped with "No action acknowledgement from Pi". Check the live state of the card, not the profile.
WIFI_DEV=$(ip route get "$IP" 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -1)
if [[ -n "$WIFI_DEV" && -d "/sys/class/net/$WIFI_DEV/wireless" ]]; then
  echo "== PC Wi-Fi =="
  IW=$(command -v iw || echo /usr/sbin/iw)
  # This is an optional diagnostic: missing iw or an unsupported query must not abort setup.
  ps=$("$IW" dev "$WIFI_DEV" get power_save 2>/dev/null | awk '{print $NF}') || ps=unknown
  con=$(nmcli -g GENERAL.CONNECTION dev show "$WIFI_DEV" 2>/dev/null) || con="$WIFI_DEV"
  case "$ps" in
    off) echo "$WIFI_DEV ($con): power saving off" ;;
    on)
      echo "WARNING: $WIFI_DEV ($con) has Wi-Fi power saving ON: recording can stop with 'No action acknowledgement'." >&2
      echo "Turn it off and reconnect (the setting applies only to a new connection):" >&2
      echo "  nmcli con modify \"$con\" 802-11-wireless.powersave 2" >&2
      echo "  nmcli con up \"$con\"" >&2 ;;
    *) echo "WARNING: $WIFI_DEV ($con): Wi-Fi power saving could not be checked; continuing. If 'iw' is missing, install it with: sudo apt install iw" >&2 ;;
  esac
fi

echo "== SSH =="
if ! timeout 4 bash -c "exec 3<>/dev/tcp/$IP/22" 2>/dev/null; then
  echo "No answer from $IP port 22: Pi off/booting, wrong address, or the PC is not on the robot hotspot HW-54001210." >&2
  exit 1
fi
# accept-new: a DHCP address change must not stop the check; a CHANGED key for a known address still fails.
if ! info=$(ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new "$PI_USER@$IP" \
      'echo "$(hostname) | $(tr -d "\0" < /proc/device-tree/model) | Python $(python3 -V 2>&1 | cut -d" " -f2)"'); then
  echo "SSH to $PI_USER@$IP failed. First time on this PC: ssh-copy-id $PI_USER@$IP (password from the Hiwonder manual)." >&2
  exit 1
fi
echo "$info"
ssh -o BatchMode=yes "$PI_USER@$IP" "test -x '$PI_PYTHON'" && echo "KIT5 Python: $PI_PYTHON" \
  || echo "KIT5 code not deployed yet on this Pi: run 01_deploy_pi.sh"

echo "== Pi clock =="
# Clone setup reports clock drift without changing Pi system settings.
pi_now=$(ssh -o BatchMode=yes "$PI_USER@$IP" 'date +%s'); pc_now=$(date +%s)
if [[ "$pi_now" =~ ^[0-9]+$ ]]; then
  echo "Pi clock offset: $((pc_now - pi_now)) s (report only)."
fi

echo "== Cameras on the Pi =="
# USB (uvcvideo) cameras only; Pi 5 also lists internal ISP/codec nodes. index 0 = the capture node of a camera.
CAMS=$(ssh -o BatchMode=yes "$PI_USER@$IP" 'for d in /sys/class/video4linux/video*; do
    n=${d##*video}; drv=$(basename "$(readlink -f "$d/device/driver" 2>/dev/null)")
    [ "$drv" = uvcvideo ] && [ "$(cat "$d/index" 2>/dev/null)" = 0 ] && echo "$n|$(cat "$d/name")|$(readlink -f "$d/device" | sed "s#.*/usb[0-9]*/##")"
  done' || true)
if [[ -z "$CAMS" ]]; then
  echo "No USB camera found on the Pi. Check the arm camera cable." >&2
  CAM=""
else
  while IFS='|' read -r n name port; do echo "/dev/video$n: $name (USB ${port%%/*})"; done <<< "$CAMS"
  CAM=$(head -1 <<< "$CAMS" | cut -d'|' -f1)
  [[ $(wc -l <<< "$CAMS") -eq 1 ]] || { echo "Several cameras: keeping CAMERA_INDEX=$CAMERA_INDEX; set it by hand if wrong."; CAM=""; }
fi

echo "== config.env =="
changes=()
[[ "$PI_HOST" == "$PI_USER@$IP" ]] || changes+=("PI_HOST=\"$PI_USER@$IP\"")
[[ -z "$CAM" || "$CAMERA_INDEX" == "$CAM" ]] || changes+=("CAMERA_INDEX=\"$CAM\"")
if [[ ${#changes[@]} -eq 0 ]]; then
  echo "Up to date: PI_HOST=$PI_HOST CAMERA_INDEX=$CAMERA_INDEX"
elif [[ $WRITE -eq 0 ]]; then
  echo "Would set: ${changes[*]} (run without --check to write)"
else
  for line in "${changes[@]}"; do
    key="${line%%=*}"
    if grep -q "^$key=" "$KIT_DIR/config.env"; then
      sed -i "s|^$key=\"[^\"]*\"|$line|" "$KIT_DIR/config.env"
    else
      echo "$line" >> "$KIT_DIR/config.env"
    fi
    echo "Set $line"
  done
  PI_HOST="$PI_USER@$IP"
  if host_running 2>/dev/null; then echo "Note: a KIT5 host is already running on the Pi."; fi
fi

echo "== Wi-Fi link to the robot =="
# The camera stream (~20 Mbit/s) starts only when recording or evaluating; a weak adapter passes every step before.
python3 "$REPO_DIR/tools/wifi_link_check.py" "$PI_USER@$IP"
