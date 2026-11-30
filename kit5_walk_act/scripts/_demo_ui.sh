# Trial screen for 11_carry_eval.sh demo (sourced by it and by 09_eval_walk.sh with KIT5_EVAL_QUICK=1).
# Short English lines, at most 64 columns, so the terminal can be screen-recorded beside the robot video.
# Uses KIT5_DEMO_INDEX and KIT5_DEMO_TOTAL from the session loop.

DU_TIMER_PID=""

# Short beep at START, to sync a screen recording with a camera on the audio track. KIT5_DEMO_BEEP=0: off.
du_beep() {
  [[ "${KIT5_DEMO_BEEP:-1}" != 0 ]] || return 0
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

# TRIAL 02 / 03   DEMO
du_banner() {
  echo
  echo "────────────────────────────────────────────────────"
  printf ' TRIAL %02d / %02d   DEMO\n' "$((10#${KIT5_DEMO_INDEX:-1}))" "$((10#${KIT5_DEMO_TOTAL:-1}))"
  echo "────────────────────────────────────────────────────"
}

# Returns 1 when the operator types q. On Enter: START line with the date and time, beep, DU_T0 set.
du_wait_start() {
  local a
  read -rp 'Place robot, block and cup. Enter = start (q = quit): ' a || return 1
  [[ "$a" != q ]] || return 1
  DU_T0="$(date +%s.%N)"
  DU_START_CLOCK="$(date '+%F %H:%M:%S')"
  echo "▶ START  $DU_START_CLOCK"
  du_beep
}

# Timer on one line in the background. It only prints: the rollout stays in the foreground (Ctrl-C reaches it).
du_timer_start() {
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
  DU_TIMER_PID=$!
}

du_timer_stop() {
  [[ -n "$DU_TIMER_PID" ]] || return 0
  kill "$DU_TIMER_PID" 2>/dev/null || true
  wait "$DU_TIMER_PID" 2>/dev/null || true
  DU_TIMER_PID=""
  printf '\r\033[K'
}

# Prints STOP; DU_ELAPSED = seconds since START (one decimal).
du_stop() {
  du_timer_stop
  DU_ELAPSED="$(awk -v a="$DU_T0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b - a}')"
  DU_STOP_CLOCK="$(date +%H:%M:%S)"
  echo "■ STOP   $DU_STOP_CLOCK"
}

# Two questions, then an optional note on a failure -> DU_SUCCESS (1/0), DU_COLOR (red/green), DU_NOTE.
du_ask() {
  local r c
  while read -rp 'Success? Block in the cup, no help [t/f]: ' r; do
    [[ "$r" == t || "$r" == f ]] && break
  done
  while read -rp 'Block colour? [r = red / g = green]: ' c; do
    case "$c" in
      r) DU_COLOR=red; break ;;
      g) DU_COLOR=green; break ;;
    esac
  done
  DU_SUCCESS=0; DU_NOTE=""
  if [[ "$r" == t ]]; then
    DU_SUCCESS=1
  else
    read -rp 'What went wrong? (one line, Enter = skip): ' DU_NOTE || true
  fi
  DU_NOTE="${DU_NOTE//,/;}"
}
