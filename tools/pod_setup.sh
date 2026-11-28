#!/bin/bash
# Prepare a fresh RunPod GPU pod for the field test. Runs ON the pod (as root), after `tools/pod.sh code` copied the
# code to /root/app. Idempotent. The pod must have the owner's Global volume mounted at /workspace.
#
#   bash /root/app/tools/pod_setup.sh [HOURS]      HOURS = hard stop timer from now (default 3)
#
# What it does: exports the pod's RUNPOD_* variables for ssh shells, makes a venv with the field-test packages
# (onnxruntime-gpu 1.22: newer builds need CUDA 13 and silently fall back to the CPU), arms a stop timer that really
# stops the pod (the sleep runs in a subshell; `exec -a name sleep N; stop` would replace the shell and never stop),
# keeps the models on the volume, and copies the videos from the volume (or from Drive the first time).
set -u
HOURS="${1:-3}"
tr '\0' '\n' < /proc/1/environ | grep -E '^RUNPOD_' | sed 's/^/export /' > /root/.runpod_env; chmod 600 /root/.runpod_env
. /root/.runpod_env
runpodctl config --apiKey "$RUNPOD_API_KEY" >/dev/null 2>&1
# '^deadman_sleep': only the timer's own command line starts with it. A bare `pgrep -f deadman_sleep` also matched
# the shell that launched this script when that shell's command line mentioned the name, and skipped the timer.
if ! pgrep -f '^deadman_sleep' >/dev/null; then
  setsid nohup bash -c "( exec -a deadman_sleep sleep $((HOURS * 3600)) ); . /root/.runpod_env; runpodctl stop pod \"\$RUNPOD_POD_ID\"" \
    > /root/deadman.log 2>&1 < /dev/null &
  echo "stop timer: the pod stops at $(date -u -d "+${HOURS} hours" '+%H:%M') UTC whatever happens"
fi
[ -d /root/venv ] || python -m venv --system-site-packages /root/venv
printf '. /root/.runpod_env\nexport PYTHONUNBUFFERED=1\n. /root/venv/bin/activate\n' > /root/.pod_profile
. /root/venv/bin/activate
python -c "import ultralytics, onnxruntime" 2>/dev/null || pip install -q ultralytics==8.4.187 lap gdown onnx onnxruntime-gpu==1.22.0 imageio-ffmpeg
mkdir -p /root/data/full /root/data/Dataset02 /root/logs /workspace/data/results /workspace/data/Dataset02 /workspace/data/models
# models: keep a copy on the volume so later sessions need not upload them
for m in bd_vehicles_best.pt models/plate_detector.onnx models/bd_plate_chars.pt models/bd_plate_ocr_v4_best.pt; do
  b=$(basename "$m")
  if [ -s "/root/app/$m" ]; then cp -n "/root/app/$m" /workspace/data/models/ 2>/dev/null
  elif [ -s "/workspace/data/models/$b" ]; then mkdir -p "$(dirname "/root/app/$m")"; cp "/workspace/data/models/$b" "/root/app/$m"; fi
  [ -s "/root/app/$m" ] || echo "MISSING model $m"
done
cp /root/app/tools/save_to_volume.sh /root/save_to_volume.sh 2>/dev/null; chmod +x /root/save_to_volume.sh
# videos: volume first (Drive refuses repeated downloads of the 12 GB file for a day), Drive as a fallback
get_video() {  # file size drive_id...
  local f=$1 size=$2; shift 2
  [ "$(stat -c %s /root/data/Dataset02/$f 2>/dev/null)" = "$size" ] && return 0
  if [ "$(stat -c %s /workspace/data/Dataset02/$f 2>/dev/null)" = "$size" ]; then cp /workspace/data/Dataset02/$f /root/data/Dataset02/ && return 0; fi
  for id in "$@"; do
    gdown -q "$id" -O /root/data/Dataset02/$f >> /root/logs/dl.log 2>&1
    if [ "$(stat -c %s /root/data/Dataset02/$f 2>/dev/null)" = "$size" ]; then
      # keep a copy on the volume for later sessions, in the background so the job can start now
      setsid nohup cp /root/data/Dataset02/$f /workspace/data/Dataset02/$f > /dev/null 2>&1 < /dev/null &
      return 0
    fi
  done
  rm -f /root/data/Dataset02/$f; return 1
}
if [ "${SKIP_DATASET02:-0}" = 1 ]; then
  echo "Dataset02 videos: skipped (SKIP_DATASET02=1; tools/pod_job_videos.sh fetches its own videos)"
else
get_video 20261116_143408.mp4 5147589394 1W81jiRDR_nOwi4Mp1F9hiaQG6QRNO1Qh && echo "video 2: ready" || echo "video 2: NOT AVAILABLE"
get_video 20261116_141252.mp4 12258930645 1ARm6Cx4dr8ukCtIy8lrIi1X4OlB0OXft 1WDgZbPtHenlxTaBaRH2ewC9mNvZ3lswT 1ieplS2v8rO7VH643zMn03car9Pv1et8d \
  && echo "video 1: ready" || echo "video 1: NOT AVAILABLE (Drive quota: see /root/logs/dl.log)"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
echo "setup done $(date -u '+%F %T')"
