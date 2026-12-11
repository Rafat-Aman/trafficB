#!/bin/bash
# Runs ON the GPU pod, after tools/pod_setup.sh (venv, stop timer, models) and with the code in /root/app:
# the corridor run for dataset11december (Kuril -> Shewra -> Kurmitola, 2026-12-11). docs/CORRIDOR.md.
#
#   SKIP_DATASET02=1 bash /root/app/tools/pod_setup.sh 3      # once: venv + a 3-hour hard stop timer
#   setsid nohup bash /root/app/tools/pod_corridor.sh > /root/logs/corridor.log 2>&1 < /dev/null &
#
# 1. fetch the 7 original recordings from the shared Drive folder (sizes checked; ~22 GB)
# 2. three lanes in parallel, one per camera (the CPU decodes, the GPU detects; 3 lanes keep both busy):
#    harvest (detection + BoT-SORT + plates + corridor consumer, one decode pass) -> plate stage (OCR v4) -> ReID
# 3. pack what the laptop needs (no raw crops, no plate samples) into /workspace/corridor/pack/<stem>/
# 4. write JOB_DONE, wait up to 45 min for the laptop to fetch (it touches FETCHED), then stop the pod.
# Everything lives on /workspace (the pod's own volume disk), so a stop does not lose it.
set -u
. /root/.pod_profile
cd "$(dirname "$0")/.."
W=/workspace/corridor
DATA=$W/videos
OUT=$W/caches
PACK=$W/pack
LOGS=/root/logs
REFS=/root/app/dataset11december/corridor/refs
OCR=surveillance.fieldtest.ocr_v4:PlateOCRv4
IMGSZ=1920          # every recording at the same object scale: 4K halved, 8K quartered
mkdir -p "$DATA" "$OUT" "$PACK" "$LOGS"
stamp() { date -u '+%F %T UTC'; }

echo "##### corridor job started $(stamp)"
pip install -q gdown >/dev/null 2>&1
if ! python tools/corridor.py fetch --dest "$DATA" >> $LOGS/fetch.log 2>&1; then
  echo "fetch FAILED $(stamp): see $LOGS/fetch.log"; tail -20 $LOGS/fetch.log; exit 1
fi
echo "videos ready $(stamp)"; du -sh "$DATA"

pack() {   # stem
  local C=$OUT/$1 P=$PACK/$1
  mkdir -p "$P/corridor" "$P/plates"
  cp "$C/meta.json" "$P/" 2>/dev/null
  gzip -c "$C/tracks.jsonl" > "$P/tracks.jsonl.gz"
  for f in stab.jsonl ref.png background.jpg proxy.mp4 proxy.json corridor.json reid.npz track_info.json embed.json; do
    cp "$C/corridor/$f" "$P/corridor/" 2>/dev/null
  done
  cp -r "$C/corridor/thumbs" "$P/corridor/" 2>/dev/null
  cp "$C/corridor/crops/index.jsonl" "$P/corridor/crops_index.jsonl" 2>/dev/null
  cp "$C/plates/plates.json" "$P/plates/" 2>/dev/null
  mkdir -p "$P/plates/best"; cp "$C"/plates/best/*_raw.png "$C"/plates/best/*_final.png "$P/plates/best/" 2>/dev/null
  cp "$C"/*.json "$P/" 2>/dev/null
}

run_one() {   # stem camera-folder step
  local s=$1 cam=$2 st=$3 C=$OUT/$1 L=$LOGS/$1.log
  local v; v=$(ls "$DATA/$cam/$s".* 2>/dev/null | head -1)
  [ -n "$v" ] || { echo "MISSING video $cam/$s" | tee -a $L; return 1; }
  echo "##### $s started $(stamp)" >> $L
  if [ ! -f $C/.harvest_done ]; then
    python tools/corridor.py harvest --video "$v" --out $C --imgsz $IMGSZ --step $st --refs $REFS >> $L 2>&1 \
      && touch $C/.harvest_done
    echo "=== harvest exit $? $(stamp)" >> $L
  fi
  if [ ! -f $C/.plates_done ]; then
    python tools/field_test.py stage plates --out $C --opt video="$v" --opt ocr=$OCR >> $L 2>&1 && touch $C/.plates_done
    echo "=== plates exit $? $(stamp)" >> $L
  fi
  if [ ! -f $C/.embed_done ]; then
    python tools/corridor.py embed --out $C >> $L 2>&1 && touch $C/.embed_done
    echo "=== embed exit $? $(stamp)" >> $L
  fi
  pack $s
  echo "##### $s finished $(stamp)" >> $L
  echo "$s finished $(stamp)"
}
lane() { for spec in "$@"; do run_one $spec; done; }

# longest recording first in each lane; Kurmitola 122716 is 60 fps: every 2nd frame (30 a second, like the others)
lane "A001_12111229_C004 kuril 1" "A001_12111226_C002 kuril 1" "A001_12111244_C005 kuril 1" &
lane "A001_12111225_C001 shewra 1" "A001_12111236_C003 shewra 1" &
lane "20261211_123742 kurmitola 1" "20261211_122716 kurmitola 2" &
wait
stamp > $W/JOB_DONE
echo "##### all done $(stamp)"; du -sh $PACK
for i in $(seq 1 90); do [ -f $W/FETCHED ] && break; sleep 30; done
echo "stopping the pod $(stamp) (fetched: $([ -f $W/FETCHED ] && echo yes || echo NO))"
runpodctl stop pod "$RUNPOD_POD_ID"
