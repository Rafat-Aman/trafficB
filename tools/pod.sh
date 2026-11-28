#!/usr/bin/env bash
# Talk to the rented GPU pod used for the field test (tools/field_test.py).
#
#   tools/pod.sh code              copy only the field-test code + its 4 models (fast; use this)
#   tools/pod.sh sync              copy the whole code tree + small models (slow on a 1 MB/s upload)
#   tools/pod.sh run '<command>'   run a shell command on the pod, inside the app folder
#   tools/pod.sh pull <remote> <local>   copy a file/folder from the pod (remote path relative to the app folder
#                                        unless it starts with /)
#   tools/pod.sh push <local> <remote>   copy a file/folder to the pod
#   tools/pod.sh ssh               open a shell
#
# Connection details are NOT in the repo: ~/.config/dhaka-traffic/pod.env (POD_HOST, POD_PORT, POD_APP, POD_DATA)
# and the key ~/.config/dhaka-traffic/runpod_ed25519. The repo sits on a mount that ignores chmod, and ssh
# refuses keys that are world-readable, so they live in the home directory.
set -euo pipefail
CFG="$HOME/.config/dhaka-traffic"
# shellcheck disable=SC1091
. "$CFG/pod.env"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSH_OPTS=(-i "$CFG/runpod_ed25519" -o IdentitiesOnly=yes -o UserKnownHostsFile="$CFG/known_hosts"
          -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$POD_PORT")
DEST="root@$POD_HOST"
remote_path() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s/%s' "$POD_APP" "$1" ;; esac; }

case "${1:-}" in
  sync)
    ssh "${SSH_OPTS[@]}" "$DEST" "mkdir -p '$POD_APP' '$POD_DATA'"
    rsync -az --delete -e "ssh ${SSH_OPTS[*]}" \
      --exclude '.git/' --exclude '.venv/' --exclude '__pycache__/' --exclude '*.pyc' \
      --exclude 'videos/' --exclude 'Dataset02/' --exclude 'groundtruth/' --exclude 'data/' --exclude 'runs/' \
      --exclude 'vendor/' --exclude 'models/vlm/' --exclude '*.mlpackage/' --exclude '*.mp4' --exclude '*.zip' \
      --exclude 'API' --exclude 'ADMIN_PASSWORD' --exclude '.env' --exclude '.claude/' --exclude 'results/' \
      "$ROOT/" "$DEST:$POD_APP/"
    ;;
  code)
    # lean upload (a few MB of code + the 4 models the field test needs, ~83 MB, skipped when already there):
    # the owner's upload is ~1 MB/s, so the full tree (270 MB) takes minutes of paid pod time
    ssh "${SSH_OPTS[@]}" "$DEST" "mkdir -p '$POD_APP' '$POD_DATA'"
    cd "$ROOT" && rsync -azR --exclude '__pycache__/' -e "ssh ${SSH_OPTS[*]}" \
      surveillance violations tools vehicle_tracker.py requirements.txt bd_vehicles_best.pt \
      models/plate_detector.onnx models/bd_plate_chars.pt models/bd_plate_ocr_v4_best.pt models/helmet_cls.pt "$DEST:$POD_APP/"
    ;;
  run)
    shift
    ssh "${SSH_OPTS[@]}" "$DEST" "cd '$POD_APP' && { [ -f /root/.pod_profile ] && . /root/.pod_profile; true; } && $*"
    ;;
  pull)
    mkdir -p "$(dirname "$3")"
    rsync -az -e "ssh ${SSH_OPTS[*]}" "$DEST:$(remote_path "$2")" "$3"
    ;;
  push)
    rsync -az -e "ssh ${SSH_OPTS[*]}" "$2" "$DEST:$(remote_path "$3")"
    ;;
  ssh)
    exec ssh "${SSH_OPTS[@]}" "$DEST"
    ;;
  *)
    sed -n '2,10p' "$0"; exit 2 ;;
esac
