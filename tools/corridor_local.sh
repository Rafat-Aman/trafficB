#!/bin/bash
# The corridor run on THIS laptop's GPU (GTX 1650 Max-Q, 4 GB): the same steps as tools/pod_corridor.sh, one
# recording at a time (the card's memory holds one detector at 1920 px; the CPU feeds it). docs/CORRIDOR.md.
#
#   bash tools/corridor_local.sh                    # all seven recordings, skipping finished steps
#   ONLY="A001_12111229_C004" bash tools/corridor_local.sh
#   IMGSZ=1280 bash tools/corridor_local.sh         # faster, misses more of the far, small vehicles
#
# Per recording: harvest (detection + BoT-SORT + plates + corridor consumer, one decode pass) -> plate stage (OCR v4)
# -> ReID vectors. Results: dataset11december/corridor/results/<stem>/ (a track cache; `tools/corridor.py build`
# reads it). Each step leaves a .done marker, so a run that stops can be started again where it was.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.venvs/dhaka-gpu/bin/python}
D=dataset11december
OUT=$D/corridor/results
REFS=$D/corridor/refs
LOGS=$D/corridor/logs
OCR=surveillance.fieldtest.ocr_v4:PlateOCRv4
IMGSZ=${IMGSZ:-1920}
mkdir -p "$OUT" "$LOGS"
export PYTHONUNBUFFERED=1
export DETECTOR_FP32=1        # GTX 1650: half precision returns no boxes (surveillance/detector.py)
stamp() { date '+%F %T'; }

run_one() {   # stem camera-folder step
  local s=$1 cam=$2 st=$3 C=$OUT/$1 L=$LOGS/$1.log
  if [ -n "${ONLY:-}" ] && [[ ",$ONLY," != *",$s,"* ]]; then return 0; fi
  local v; v=$(ls "$D/$cam/$s".* 2>/dev/null | head -1)
  [ -n "$v" ] || { echo "MISSING video $cam/$s"; return 1; }
  echo "##### $s started $(stamp)" | tee -a "$L"
  if [ ! -f "$C/.harvest_done" ]; then
    "$PY" tools/corridor.py harvest --video "$v" --out "$C" --imgsz "$IMGSZ" --step "$st" --refs "$REFS" >> "$L" 2>&1 \
      && touch "$C/.harvest_done"
    echo "=== harvest exit $? $(stamp)" | tee -a "$L"
  fi
  if [ -f "$C/.harvest_done" ] && [ ! -f "$C/.plates_done" ]; then
    "$PY" tools/field_test.py stage plates --out "$C" --opt video="$v" --opt ocr=$OCR >> "$L" 2>&1 && touch "$C/.plates_done"
    echo "=== plates exit $? $(stamp)" | tee -a "$L"
  fi
  if [ -f "$C/.harvest_done" ] && [ ! -f "$C/.embed_done" ]; then
    "$PY" tools/corridor.py embed --out "$C" >> "$L" 2>&1 && touch "$C/.embed_done"
    echo "=== embed exit $? $(stamp)" | tee -a "$L"
  fi
  echo "##### $s finished $(stamp)" | tee -a "$L"
}

# the three recordings that overlap the longest matched window first (12:29-12:35), so matching can start early.
# 15 processed frames a second everywhere (STEP30=2 on the 30 fps files, twice that on the 60 fps one): on the GTX 1650
# the detector takes ~0.12 s a frame at 1920 px, and a vehicle driving away moves well under a box per 1/15 s.
S=${STEP30:-2}
run_one A001_12111229_C004 kuril $S
run_one A001_12111225_C001 shewra $S
run_one 20261211_122716 kurmitola $((2 * S))
run_one A001_12111236_C003 shewra $S
run_one 20261211_123742 kurmitola $S
run_one A001_12111226_C002 kuril $S
run_one A001_12111244_C005 kuril $S
echo "##### all done $(stamp)"
