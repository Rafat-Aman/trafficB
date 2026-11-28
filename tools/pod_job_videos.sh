#!/bin/bash
# Field test on ANY road videos (generalization run). Runs ON the GPU pod inside tmux, after tools/pod_setup.sh:
#   tmux new-session -d -s job "bash /root/app/tools/pod_job_videos.sh DRIVE_FILE_ID [DRIVE_FILE_ID ...]"
# For each Google Drive file id: take the video from the Global volume if an earlier session kept it, else download
# it (and keep a copy on the volume), then harvest + every stage with the team OCR + annotated video + report.
# Same settings for every video: no per-road tuning. The only choice is the detector input size, from the frame
# size (long side >= 7000 px: 2560, >= 3800: 1920, else 1280), because far vehicles vanish when an 8K frame is
# shrunk to 960-1280. Videos run in parallel. Then JOB_DONE, wait up to 45 min for the laptop to fetch
# (bash tools/pod_fetch.sh), save to the volume and stop the pod.
# Logs: /root/logs/<video name>.log and /root/logs/download.log. Caches: /root/data/full/<video name>.
. /root/.pod_profile
cd /root/app
# The container sees all host cores (nproc 96 on a 9-vCPU A40 pod) but may use only its quota: give each video's
# process an equal share of thread-pool threads instead of letting numpy/torch start one thread per host core.
# RunPod states the quota in RUNPOD_CPU_COUNT (no cgroup cpu.max is visible inside its containers).
Q=${RUNPOD_CPU_COUNT:-}
[ "${Q:-0}" -gt 0 ] 2>/dev/null || Q=$(awk '$1 != "max" { printf "%d", $1 / $2 }' /sys/fs/cgroup/cpu.max 2>/dev/null)
[ "${Q:-0}" -gt 0 ] 2>/dev/null || Q=$(nproc)
T=$(( Q / ($# > 0 ? $# : 1) )); [ "$T" -ge 2 ] || T=2
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T NUMEXPR_NUM_THREADS=$T
echo "$(date -u +%T) cpu quota $Q, $# videos, $T threads each" >> /root/logs/download.log
OCR=surveillance.fieldtest.ocr_v4:PlateOCRv4
VD=/root/data/videos; VOL=/workspace/data/videos
mkdir -p $VD $VOL /root/logs /root/data/full
DL=/root/logs/download.log

video_of() { ls "$1"/*.mp4 "$1"/*.MP4 "$1"/*.mov "$1"/*.MOV 2>/dev/null | head -1; }

get_video() {  # drive_id: leaves the file in $VD/<id>/
  local id=$1 f
  f=$(video_of $VD/$id); [ -n "$f" ] && return 0
  mkdir -p $VD/$id
  if [ -f $VOL/$id/.complete ] && [ -n "$(video_of $VOL/$id)" ]; then
    echo "$(date -u +%T) $id: copying from the volume" >> $DL
    cp "$(video_of $VOL/$id)" $VD/$id/ && return 0
  fi
  echo "$(date -u +%T) $id: downloading from Drive" >> $DL
  gdown -q "$id" -O $VD/$id/ >> $DL 2>&1
  f=$(video_of $VD/$id)
  if [ -z "$f" ]; then echo "$(date -u +%T) $id: DOWNLOAD FAILED (got: $(ls $VD/$id | head -3 | tr '\n' ' '))" >> $DL; return 1; fi
  local safe; safe=$(basename "$f" | tr -c 'A-Za-z0-9_.\n-' '_')   # names become folder names: no spaces
  if [ "$(basename "$f")" != "$safe" ]; then mv "$f" "$VD/$id/$safe"; f="$VD/$id/$safe"; fi
  echo "$(date -u +%T) $id: got $(basename "$f") $(stat -c %s "$f") bytes" >> $DL
  # keep a copy on the volume for later sessions (Drive refuses repeated downloads of big files for a day)
  mkdir -p $VOL/$id
  setsid nohup bash -c "cp '$f' '$VOL/$id/' && touch '$VOL/$id/.complete'" > /dev/null 2>&1 < /dev/null &
  return 0
}

stage() {  # cache video log name...
  local C=$1 V=$2 L=$3; shift 3
  for s in "$@"; do
    echo "=== $(date -u '+%T') stage $s" >> $L
    python tools/field_test.py stage $s --out "$C" --opt "video=$V" --opt ocr=$OCR >> $L 2>&1; echo "=== exit $? ($s)" >> $L
  done
}

process() {  # drive_id
  local id=$1 v name C L size imgsz
  get_video $id || return
  v=$(video_of $VD/$id); name=$(basename "${v%.*}")
  C=/root/data/full/$name; L=/root/logs/$name.log
  size=$(python -c "import cv2,sys; c=cv2.VideoCapture(sys.argv[1]); print(int(c.get(3)), int(c.get(4)), round(c.get(5),3), int(c.get(7)))" "$v")
  set -- $size
  local long=$(( ${1:-0} > ${2:-0} ? ${1:-0} : ${2:-0} ))
  if [ "$long" -ge 7000 ] || [ "$long" -eq 0 ]; then imgsz=2560; elif [ "$long" -ge 3800 ]; then imgsz=1920; else imgsz=1280; fi
  [ "$long" -eq 0 ] && echo "frame size unreadable by OpenCV: assuming 8K, imgsz 2560" >> $L.pre
  echo "##### $name started $(date -u '+%F %T') drive id $id, ${1}x${2} (as stored), ${3} fps, ${4} frames, imgsz $imgsz" > $L
  if [ ! -f $C/.harvest_done ]; then
    rm -rf $C
    python tools/field_test.py harvest --video "$v" --out $C --imgsz $imgsz --step 1 >> $L 2>&1 && touch $C/.harvest_done
    echo "=== harvest exit $? $(date -u '+%T')" >> $L
  fi
  stage $C "$v" $L background roadmarks roadrules plates indicators rules
  bash /root/save_to_volume.sh $name >> $L 2>&1
  stage $C "$v" $L render report
  bash /root/save_to_volume.sh $name >> $L 2>&1
  echo "##### $name finished $(date -u '+%F %T')" >> $L
}

for id in "$@"; do process $id & done
wait
date -u '+%F %T' > /root/data/full/JOB_DONE
for i in $(seq 1 90); do [ -f /root/data/full/FETCHED ] && break; sleep 30; done
names=$(ls /root/data/full | grep -vE '^(JOB_DONE|FETCHED)$')
bash /root/save_to_volume.sh $names
runpodctl stop pod "$RUNPOD_POD_ID"
