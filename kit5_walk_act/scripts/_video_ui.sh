# Terminal UI for the recorded carry demo (15_eval_carry_v4.sh video and 09_eval_walk.sh with KIT5_EVAL_QUICK=1).
# Every line is short and English, at most 64 columns: the terminal is screen-recorded at half of a 1080p
# frame beside the phone camera and spliced into the robot video.
# Sourced; uses KIT5_VIDEO_INDEX / TOTAL / GROUP / CONDITION from the session loop.

VU_TIMER_PID=""

# Short beep at START so the screen recording and the camera can be synced on the audio track. KIT5_VIDEO_BEEP=0: off.
vu_beep() {
  [[ "${KIT5_VIDEO_BEEP:-1}" != 0 ]] || return 0
  local oga=/usr/share/sounds/freedesktop/stereo/bell.oga
  if command -v canberra-gtk-play >/dev/null; then
    canberra-gtk-play -i bell >/dev/null 2>&1 &
  elif [[ -f "$oga" ]] && command -v pw-play >/dev/null; then
    pw-play "$oga" >/dev/null 2>&1 &
  elif [[ -f "$oga" ]] && command -v paplay >/dev/null; then
    paplay "$oga" >/dev/null 2>&1 &
  else
    printf '\a'
  fi
}

# vu_banner COLOR: TRIAL 03 / 20   STANDARD / Block: RED   Condition: nominal layout
vu_banner() {
  local color="${1:-any}" group="${KIT5_VIDEO_GROUP:-}"
  echo
  echo "────────────────────────────────────────────────────"
  printf ' TRIAL %02d / %02d   %s\n' "$((10#${KIT5_VIDEO_INDEX:-1}))" "$((10#${KIT5_VIDEO_TOTAL:-1}))" "${group^^}"
  # Free demo (color any, condition -): no plan to show.
  if [[ "$color" != any || "${KIT5_VIDEO_CONDITION:--}" != - ]]; then
    printf ' Block: %s   Condition: %s\n' "${color^^}" "${KIT5_VIDEO_CONDITION:--}"
  fi
  echo "────────────────────────────────────────────────────"
}

# Returns 1 when the operator types q. On Enter: START line, beep, VU_T0 set.
vu_wait_start() {
  local a
  read -rp 'Place robot, block and cup. Press Enter to start (q = quit): ' a || return 1
  [[ "$a" != q ]] || return 1
  VU_T0="$(date +%s.%N)"
  VU_START_CLOCK="$(date +%H:%M:%S)"
  echo "▶ START  $(date +%F)  $VU_START_CLOCK"
  vu_beep
}

# Background timer on one line. It only prints: the rollout itself stays in the foreground (Ctrl-C reaches it).
vu_timer_start() {
  local hint="${1:-(hold B 0.5 s on the pad to stop)}"
  (
    trap 'exit 0' TERM
    s=0
    while :; do
      printf '\r● Running %d:%02d   %s ' "$((s / 60))" "$((s % 60))" "$hint"
      sleep 1
      s=$((s + 1))
    done
  ) &
  VU_TIMER_PID=$!
}

vu_timer_stop() {
  [[ -n "$VU_TIMER_PID" ]] || return 0
  kill "$VU_TIMER_PID" 2>/dev/null || true
  wait "$VU_TIMER_PID" 2>/dev/null || true
  VU_TIMER_PID=""
  printf '\r\033[K'
}

# Prints STOP; VU_ELAPSED = seconds since START (one decimal).
vu_stop() {
  vu_timer_stop
  VU_ELAPSED="$(awk -v a="$VU_T0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b - a}')"
  VU_STOP_CLOCK="$(date +%H:%M:%S)"
  echo "■ STOP   $VU_STOP_CLOCK"
}

# vu_ask PLANNED_COLOR -> VU_SUCCESS (1/0), VU_COLOR (red/green), VU_NOTE
vu_ask() {
  local planned="${1:-any}" r c prompt
  prompt="Block colour? [Enter = $planned (planned), r = red, g = green]: "
  [[ "$planned" == red || "$planned" == green ]] || prompt='Block colour? [r = red / g = green]: '  # free demo
  while read -rp 'Success? Block in the cup, no help [t = true / f = false]: ' r; do
    [[ "$r" == t || "$r" == f ]] && break
  done
  while read -rp "$prompt" c; do
    case "$c" in
      '') [[ "$planned" == red || "$planned" == green ]] && { VU_COLOR="$planned"; break; } ;;
      r) VU_COLOR=red; break ;;
      g) VU_COLOR=green; break ;;
    esac
  done
  VU_SUCCESS=0; VU_NOTE=""
  if [[ "$r" == t ]]; then
    VU_SUCCESS=1
  else
    read -rp 'What went wrong? (one line, Enter to skip): ' VU_NOTE || true
  fi
  VU_NOTE="${VU_NOTE//,/;}"
}
