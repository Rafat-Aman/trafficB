#!/bin/bash
# Add the new checks (V6 no helmet, V4 wrong way) to the four videos already analysed, on the GPU pod, then save
# to the Global volume and STOP the pod at once (no waiting for a laptop fetch: fetch later with a short pod start).
#   tmux new-session -d -s job "bash /root/app/tools/pod_job_v4v6.sh"
# Per video: unpack its cache from the volume, replay ONLY the helmet consumer (decode + motorbike crops, no
# detection), stage helmet, rules (adds V4 and merges V6), render events only (stills + clips), report.
. /root/.pod_profile
cd /root/app
VOL=/workspace/data; mkdir -p /root/data/full /root/logs
video_for() {  # cache name -> video path on the volume
  case $1 in
    v1) echo $VOL/Dataset02/20261116_141252.mp4 ;;
    v2) echo $VOL/Dataset02/20261116_143408.mp4 ;;
    *)  ls $VOL/videos/*/$1.mp4 2>/dev/null | head -1 ;;
  esac
}
one() {
  local n=$1 V L=/root/logs/v4v6_$1.log C=/root/data/full/$1
  V=$(video_for $n); echo "##### $n start $(date -u +%T) video $V" > $L
  [ -s "$V" ] || { echo "##### $n SKIPPED: no video" >> $L; return; }
  [ -d $C ] || tar -C /root/data/full -xf $VOL/results/$n.tar >> $L 2>&1
  python tools/field_test.py replay --out $C --video "$V" --only-consumers helmet >> $L 2>&1; echo "=== replay exit $?" >> $L
  for s in helmet rules; do
    python tools/field_test.py stage $s --out $C --opt "video=$V" >> $L 2>&1; echo "=== exit $? ($s)" >> $L
  done
  python tools/field_test.py stage render --out $C --opt "video=$V" --opt only=events >> $L 2>&1; echo "=== exit $? (render events)" >> $L
  python tools/field_test.py stage report --out $C >> $L 2>&1; echo "=== exit $? (report)" >> $L
  bash /root/save_to_volume.sh $n >> $L 2>&1
  echo "##### $n finished $(date -u +%T)" >> $L
}
one v1 & one 20261106_103754 & wait
one v2 & one 20261106_111532 & wait
date -u '+%F %T' > /root/data/full/JOB_DONE; cp /root/logs/v4v6_*.log $VOL/results/logs/ 2>/dev/null
runpodctl stop pod "$RUNPOD_POD_ID"
