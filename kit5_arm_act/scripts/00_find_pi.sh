#!/usr/bin/env bash
# Find the robot's Pi on this PC's network, check SSH and the arm camera, and update config.env.
# Like SO-101's find-port step, but for this kit: servos sit on the Pi's internal UART (/dev/ttyAMA0, never changes)
# and the pad receiver can use any Pi USB port. What can change: the Pi's DHCP address, the PC's USB Ethernet
# adapter/profile (another adapter or PC) and the camera's /dev/video number on the Pi.
# Usage: bash scripts/00_find_pi.sh            Wi-Fi (PI_MAC empty): check the address in PI_HOST (robot hotspot
#                                              192.168.149.1); cable (PI_MAC set): find the Pi by MAC. Then update
#                                              PI_HOST / CAMERA_INDEX if needed
#        bash scripts/00_find_pi.sh <PI_IP> check this address instead
#        bash scripts/00_find_pi.sh --check    report only, do not change config.env
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
PI_MAC="${PI_MAC:-}"   # Pi 5 Ethernet MAC from config.env (empty: pass the Pi IP instead)
PI_USER="${PI_HOST%@*}"; [[ "$PI_USER" != "$PI_HOST" ]] || PI_USER=pi
WRITE=1 GIVEN=""
for arg in "$@"; do
  case "$arg" in
    --check) WRITE=0 ;;
    [0-9]*.[0-9]*.[0-9]*.[0-9]*) GIVEN="$arg" ;;
    *) echo "Usage: 00_find_pi.sh [IP] [--check]" >&2; exit 1 ;;
  esac
done
mac="${PI_MAC,,}"
# No MAC (Wi-Fi): check the address already in PI_HOST, by default the robot hotspot 192.168.149.1.
[[ -n "$mac" || -n "$GIVEN" || ! "${PI_HOST#*@}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || GIVEN="${PI_HOST#*@}"
[[ -n "$mac" || -n "$GIVEN" ]] || { echo "Set PI_HOST (Wi-Fi) or PI_MAC (cable) in config.env, or pass the Pi IP: bash scripts/00_find_pi.sh <PI_IP>" >&2; exit 1; }

USB_IFS=""
[[ -n "$GIVEN" ]] || { echo "== PC network (cable) =="; USB_IFS=$(ip -br link | awk '$1 ~ /^enx/ {print $1}'); }
if [[ -z "$GIVEN" && -z "$USB_IFS" ]]; then
  echo "No USB Ethernet adapter (enx...) on this PC. Plug the USB Ethernet cable/adapter, or pass the Pi's Wi-Fi IP."
fi
for ifc in $USB_IFS; do
  addr=$(ip -4 -br addr show "$ifc" | awk '{print $3}')
  state=$(ip -br link show "$ifc" | awk '{print $2}')
  echo "$ifc: link $state, IPv4 ${addr:-none}"
  if [[ -z "$addr" ]]; then
    if nmcli -t -f NAME connection show 2>/dev/null | grep -qx kit5-pi-direct; then
      echo "  Profile kit5-pi-direct exists but is down: nmcli connection up kit5-pi-direct"
      echo "  Make it come back by itself, on its own 10.42.1.x network (once):"
      echo "  nmcli connection modify kit5-pi-direct ipv4.addresses 10.42.1.1/24 connection.autoconnect yes"
    else
      echo "  No kit5-pi-direct profile on this PC (another PC or adapter). Create it once (10.42.1.x, apart from NetworkManager's default 10.42.0.x):"
      echo "  nmcli connection add type ethernet ifname $ifc con-name kit5-pi-direct ipv4.method shared ipv4.addresses 10.42.1.1/24 ipv4.never-default yes ipv6.method ignore connection.autoconnect yes"
      echo "  nmcli connection up kit5-pi-direct"
    fi
  fi
done

find_by_mac() { ip neigh | awk -v m="$mac" 'tolower($5) == m && $NF != "FAILED" {print $1; exit}'; }
IP="$GIVEN"
if [[ -z "$IP" ]]; then
  IP=$(find_by_mac)
  if [[ -z "$IP" ]]; then
    # Only NetworkManager "shared" subnets (10.42.x.1/24) are swept: never scan the school network.
    for net in $(ip -4 -o addr | awk '$4 ~ /^10\.42\.[0-9]+\.1\/24$/ {split($4, a, "."); print a[1]"."a[2]"."a[3]}'); do
      echo "Searching $net.0/24 for the Pi ($PI_MAC) ..."
      # TCP to port 22, not ping: ping needs cap_net_raw, which some PCs do not grant (2026-11-15:
      # "ping: socket: Operation not permitted", so the old sweep never filled the ARP table).
      for i in $(seq 2 254); do (timeout 1 bash -c "exec 3<>/dev/tcp/$net.$i/22" >/dev/null 2>&1 &) ; done
      sleep 2
    done
    IP=$(find_by_mac)
  fi
fi
if [[ -z "$IP" ]]; then
  echo "Pi with MAC $PI_MAC not found. Check: robot powered on (Pi booted ~40 s), cable in the Pi's Ethernet port," >&2
  echo "USB profile up (see above). On lab Wi-Fi, pass its IP: bash scripts/00_find_pi.sh <IP>" >&2
  exit 1
fi
echo "Pi address: $IP"

# 01/12: a PC ran 'nmcli con modify ... powersave 2' while already connected; NetworkManager applies it only on the
# next connection, so power saving stayed on, the rtw88 USB dongle stalled ("firmware failed to leave lps state")
# and recording stopped with "No action acknowledgement from Pi". Check the live state of the card, not the profile.
WIFI_DEV=$(ip route get "$IP" 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p' | head -1)
if [[ -n "$WIFI_DEV" && -d "/sys/class/net/$WIFI_DEV/wireless" ]]; then
  echo "== PC Wi-Fi =="
  IW=$(command -v iw || echo /usr/sbin/iw)
  ps=$("$IW" dev "$WIFI_DEV" get power_save 2>/dev/null | awk '{print $NF}')
  con=$(nmcli -g GENERAL.CONNECTION dev show "$WIFI_DEV" 2>/dev/null)
  case "$ps" in
    off) echo "$WIFI_DEV ($con): power saving off" ;;
    on)
      echo "WARNING: $WIFI_DEV ($con) has Wi-Fi power saving ON: recording can stop with 'No action acknowledgement'." >&2
      echo "Turn it off and reconnect (the setting applies only to a new connection):" >&2
      echo "  nmcli con modify \"$con\" 802-11-wireless.powersave 2" >&2
      echo "  nmcli con up \"$con\"" >&2 ;;
    *) echo "$WIFI_DEV ($con): power saving unknown (install 'iw' to check)" ;;
  esac
fi

echo "== SSH =="
if ! timeout 4 bash -c "exec 3<>/dev/tcp/$IP/22" 2>/dev/null; then
  echo "No answer from $IP port 22: Pi off/booting, wrong address, or cable/profile down." >&2
  exit 1
fi
# accept-new: a DHCP address change must not stop the check; a CHANGED key for a known address still fails.
if ! info=$(ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new "$PI_USER@$IP" \
      'echo "$(hostname) | $(tr -d "\0" < /proc/device-tree/model) | Python $(python3 -V 2>&1 | cut -d" " -f2)"'); then
  echo "SSH to $PI_USER@$IP failed. First time on this PC: ssh-copy-id $PI_USER@$IP (Pi password, default 'raspberrypi')." >&2
  exit 1
fi
echo "$info"
ssh -o BatchMode=yes "$PI_USER@$IP" "test -x '$PI_PYTHON'" && echo "KIT5 Python: $PI_PYTHON" \
  || echo "KIT5 code not deployed yet on this Pi: run 01_deploy_pi.sh"

echo "== Pi clock =="
# 28/11: on the Pi's own Wi-Fi hotspot the Pi has no Internet, so no NTP; after a reboot its clock was 6.6 h behind.
# Set it from the PC when it is off by more than 2 s (needs passwordless sudo on the Pi; skipped with --check).
pi_now=$(ssh -o BatchMode=yes "$PI_USER@$IP" 'date +%s'); pc_now=$(date +%s)
if [[ "$pi_now" =~ ^[0-9]+$ ]] && (( pi_now - pc_now > 2 || pc_now - pi_now > 2 )); then
  if [[ "$WRITE" == 0 ]]; then
    echo "Pi clock off by $((pc_now - pi_now)) s (run without --check to set it from the PC)"
  elif ssh -o BatchMode=yes "$PI_USER@$IP" "sudo -n date -u -s @$(date +%s) >/dev/null"; then
    echo "Pi clock was off by $((pc_now - pi_now)) s; set from the PC"
  else
    echo "Pi clock off by $((pc_now - pi_now)) s; sudo on the Pi needs a password; from the PC: ssh -t $PI_USER@$IP \"sudo date -u -s @\$(date +%s)\""
  fi
else
  echo "Pi clock within 2 s of the PC"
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
