#!/bin/bash
# Runs ON the GPU pod (inside tmux, from a frozen copy of the code): harvest + every stage for both Dataset02 videos,
# the two videos in parallel (the GPU and its memory are far from full; the CPU is the limit and there are 16 cores).
# Results: /root/data/full/{v1,v2} (fast local disk), packed onto the persistent volume by /root/save_to_volume.sh.
# When everything is done it waits up to 45 minutes for the laptop to fetch the results (tools/pod_fetch.sh), saves to
# the volume once more and stops the pod, so an unattended run cannot keep billing.
. /root/.pod_profile
cd "$(dirname "$0")/.."
OCR=surveillance.fieldtest.ocr_v4:PlateOCRv4
mkdir -p /root/data/full /root/logs
run_video() {   # name, video, detector size
  local n=$1 v=$2 sz=$3 C=/root/data/full/$1 L=/root/logs/$1.log
  echo "##### $n started $(date -u '+%F %T')" >> $L
  if [ ! -f $C/.harvest_done ]; then
    python tools/field_test.py harvest --video $v --out $C --imgsz $sz --step 1 >> $L 2>&1 && touch $C/.harvest_done
    echo "=== harvest exit $?" >> $L
  fi
  for s in background roadmarks roadrules plates indicators rules; do
    echo "=== $(date -u '+%T') stage $s" >> $L
    python tools/field_test.py stage $s --out $C --opt video=$v --opt ocr=$OCR >> $L 2>&1; echo "=== exit $? ($s)" >> $L
  done
  bash /root/save_to_volume.sh $n >> $L 2>&1
  echo "=== $(date -u '+%T') stage render (annotated video at half frame rate + event stills and clips)" >> $L
  python tools/field_test.py stage render --out $C --opt video=$v --opt step=2 >> $L 2>&1; echo "=== exit $? (render)" >> $L
  python tools/field_test.py stage report --out $C >> $L 2>&1; echo "=== exit $? (report)" >> $L
  bash /root/save_to_volume.sh $n >> $L 2>&1
  echo "##### $n finished $(date -u '+%F %T')" >> $L
}
run_video v2 /root/data/Dataset02/20261116_143408.mp4 1280 &
run_video v1 /root/data/Dataset02/20261116_141252.mp4 2560 &
wait
date -u '+%F %T' > /root/data/full/JOB_DONE
for i in $(seq 1 90); do [ -f /root/data/full/FETCHED ] && break; sleep 30; done
bash /root/save_to_volume.sh v1; bash /root/save_to_volume.sh v2
runpodctl stop pod "$RUNPOD_POD_ID"
