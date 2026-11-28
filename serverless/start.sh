#!/bin/bash
# Boot script of the Runpod Serverless worker. The endpoint's start command is
#   bash -c "curl -fsSL --retry 5 https://trafficbd.me/worker/start.sh -o /start.sh && bash /start.sh"
# on the stock image runpod/pytorch:2.1.0-cu1281-torch280-ubuntu2404 (torch + CUDA inside, no volume).
# Idempotent and quick on a warm container: it installs only what is missing, fetches the current handler.py from the
# site, and starts it. The code + models bundle is NOT fetched here: it arrives with each job (a signed link) and is
# cached per hash by the handler.
set -u
SITE="${SITE_BASE_URL:-https://trafficbd.me}"
HOME_DIR="${WORKER_HOME:-/root/worker}"
export WORKER_HOME="$HOME_DIR"
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1 DEBIAN_FRONTEND=noninteractive
export PYTHONUNBUFFERED=1
mkdir -p "$HOME_DIR" && cd "$HOME_DIR" || exit 1
say() { echo "$(date -u +%T) start.sh: $*"; }

# The package list lives here because the bundle only arrives with a job; serverless/requirements.txt mirrors it.
REQS=(
  "runpod>=1.7,<2"
  "ultralytics==8.4.187"
  "lap"
  "onnx"
  "onnxruntime-gpu==1.22.0"
  "imageio-ffmpeg"
  "gdown"
)

# The Python that already has torch (the image's own), else python3.
PY=""
for cand in python3 python /opt/venv/bin/python /usr/local/bin/python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import torch" >/dev/null 2>&1; then PY="$(command -v "$cand")"; break; fi
done
[ -n "$PY" ] || PY="$(command -v python3 || command -v python)"
[ -n "$PY" ] || { say "no python found"; exit 1; }

# ffmpeg and ffprobe: the pipeline's reader, the probe and the evidence clips use them.
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  say "installing ffmpeg"
  { apt-get update -qq && apt-get install -y -qq --no-install-recommends ffmpeg; } >/dev/null 2>&1 \
    || { sleep 5; apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq --no-install-recommends ffmpeg >/dev/null 2>&1; } \
    || say "WARNING: ffmpeg could not be installed"
fi

# Python packages. The stamp holds a hash of the list, so a changed list reinstalls and an unchanged one does not.
STAMP="$HOME_DIR/.pip-$(printf '%s\n' "${REQS[@]}" | sha256sum | cut -c1-16)"
if [ ! -f "$STAMP" ] || ! "$PY" -c "import runpod, ultralytics, onnxruntime, lap, onnx, imageio_ffmpeg, gdown" >/dev/null 2>&1; then
  say "installing Python packages"
  ok=0
  for attempt in 1 2 3; do
    # Debian-installed packages (cryptography on this image) have no pip RECORD and cannot be upgraded in place:
    # put pip's own copy over them first, then the real list.
    "$PY" -m pip install -q --ignore-installed cryptography >/dev/null 2>&1 || true
    if "$PY" -m pip install -q "${REQS[@]}"; then ok=1; break; fi
    say "pip install failed (attempt $attempt)"; sleep $((attempt * 5))
  done
  [ "$ok" = 1 ] || { say "pip install failed, giving up"; exit 1; }
  rm -f "$HOME_DIR"/.pip-*; touch "$STAMP"
fi

# The handler comes from the site on every start (a failed download keeps the copy from an earlier start).
if curl -fsSL --retry 5 --retry-all-errors "$SITE/worker/handler.py" -o "$HOME_DIR/handler.py.new" \
   && [ -s "$HOME_DIR/handler.py.new" ]; then
  mv -f "$HOME_DIR/handler.py.new" "$HOME_DIR/handler.py"
elif [ -s "$HOME_DIR/handler.py" ]; then
  say "WARNING: could not fetch handler.py, using the earlier copy"
else
  say "cannot fetch handler.py from $SITE"; exit 1
fi
say "starting the handler ($PY)"
exec "$PY" -u "$HOME_DIR/handler.py"
