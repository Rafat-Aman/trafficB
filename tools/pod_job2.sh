#!/bin/bash
# Field-test session 3 (planned 2026-11-17). Runs ON the GPU pod inside tmux, after tools/pod_setup.sh:
#   tmux new-session -d -s job "bash /root/app/tools/pod_job2.sh"
# - video 1 in full (fresh harvest with the tracker-reset fix, every stage with the team OCR, annotated video, report);
# - video 2: the harvest from 2026-11-17 (v2.tar on the volume) gets roadmarks / roadrules / rules again (line and
#   arrow fixes), a fresh annotated video (renderer fixes) and a new report. Plates and indicators are kept.
# Both run in parallel. Then it waits up to 45 min for the laptop to fetch (bash tools/pod_fetch.sh), saves to the
# volume and stops the pod. Logs: /root/logs/v1.log, /root/logs/v2.log.
. /root/.pod_profile
cd /root/app
OCR=surveillance.fieldtest.ocr_v4:PlateOCRv4
V1=/root/data/Dataset02/20261116_141252.mp4
V2=/root/data/Dataset02/20261116_143408.mp4
stage() {  # cache video log name...
  local C=$1 V=$2 L=$3; shift 3
  for s in "$@"; do
    echo "=== $(date -u '+%T') stage $s" >> $L
    python tools/field_test.py stage $s --out $C --opt video=$V --opt ocr=$OCR >> $L 2>&1; echo "=== exit $? ($s)" >> $L
  done
}
video1() {
  local C=/root/data/full/v1 L=/root/logs/v1.log
  echo "##### v1 started $(date -u '+%F %T')" > $L
  if [ ! -s $V1 ]; then
    # no video file (Drive quota): redo the analysis of the first 837 s harvested on 2026-11-16 (v1.tar on the
    # volume) with the fixed line detector; no annotated video without the file
    echo "=== video 1 not on the pod (Drive quota?): re-analysing the partial cache from the volume" >> $L
    [ -d $C ] || tar -C /root/data/full -xf /workspace/data/results/v1.tar >> $L 2>&1
    [ -d $C ] || { echo "##### v1 SKIPPED: no video and no cache" >> $L; return; }
    stage $C $V1 $L roadmarks roadrules rules report
    bash /root/save_to_volume.sh v1 >> $L 2>&1
    echo "##### v1 (partial cache) finished $(date -u '+%F %T')" >> $L
    return
  fi
  if [ ! -f $C/.harvest_done ]; then
    rm -rf $C
    python tools/field_test.py harvest --video $V1 --out $C --imgsz 2560 --step 1 >> $L 2>&1 && touch $C/.harvest_done
    echo "=== harvest exit $? $(date -u '+%T')" >> $L
  fi
  stage $C $V1 $L background roadmarks roadrules plates indicators rules
  bash /root/save_to_volume.sh v1 >> $L 2>&1
  stage $C $V1 $L render report
  bash /root/save_to_volume.sh v1 >> $L 2>&1
  echo "##### v1 finished $(date -u '+%F %T')" >> $L
}
video2() {
  local C=/root/data/full/v2 L=/root/logs/v2.log
  echo "##### v2 started $(date -u '+%F %T')" > $L
  [ -d $C ] || tar -C /root/data/full -xf /workspace/data/results/v2.tar >> $L 2>&1
  if [ ! -s $V2 ] || [ ! -d $C ]; then echo "##### v2 SKIPPED: video or cache missing" >> $L; return; fi
  rm -rf $C/render
  stage $C $V2 $L roadmarks roadrules rules render report
  bash /root/save_to_volume.sh v2 >> $L 2>&1
  echo "##### v2 finished $(date -u '+%F %T')" >> $L
}
video1 & video2 & wait
date -u '+%F %T' > /root/data/full/JOB_DONE
for i in $(seq 1 90); do [ -f /root/data/full/FETCHED ] && break; sleep 30; done
bash /root/save_to_volume.sh v1 v2
runpodctl stop pod "$RUNPOD_POD_ID"
