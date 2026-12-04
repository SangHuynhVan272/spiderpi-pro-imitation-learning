#!/usr/bin/env bash
# mark_start.sh: while cam_stream.py runs on the Pi, each Enter writes "N <Pi epoch time>" to marks.txt in the
# newest frames folder (Pi clock, so it lines up with the saved frames). The camera keeps running. q + Enter quits.
PI=${PI:-pi@192.168.149.1}
DIR=$(ssh "$PI" 'ls -td ~/kit5walk/frames/*/ | head -1') || exit 1
echo "Frames folder on the Pi: $DIR"
n=0
while true; do
  read -rp "Dat robot o diem xuat phat, Enter = BAT DAU lan $((n+1)) (q = thoat): " a
  [[ "$a" == q ]] && break
  n=$((n+1))
  t=$(ssh "$PI" "t=\$(date +%s.%N); echo \"$n \$t\" >> ${DIR}marks.txt; echo \$t")
  echo "  >>> Lan $n bat dau luc $(date -d @"${t%.*}" +%H:%M:%S) (gio Pi). Di toi tram, xong thi Enter cho lan sau."
done
echo "Da ghi $n lan vao ${DIR}marks.txt"
