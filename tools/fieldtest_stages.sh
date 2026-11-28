#!/usr/bin/env bash
# Run every post-harvest stage of the field test on one cache, on this laptop (CPU only, no AI tokens).
#
#   bash tools/fieldtest_stages.sh Dataset02/full/v2 Dataset02/20261116_143408.mp4
#   bash tools/fieldtest_stages.sh Dataset02/full/v1 Dataset02/20261116_141252.mp4
#
# The cache's meta.json still holds the GPU pod's video path, hence the explicit video argument.
# Progress goes to <cache>/stages.log; each stage also writes <cache>/stage_<name>.json. A stage that fails is
# logged and the next one still runs, so one broken part does not hide the others.
# Result to open afterwards: <cache>/report/index.html
set -uo pipefail
CACHE="${1:?cache folder}"; VIDEO="${2:?video file}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
[ -f .env ] && { set -a; . ./.env; set +a; }     # Qwen key for the roadrules stage (it degrades by itself if refused)
LOG="$CACHE/stages.log"
PY=".venv/bin/python"
run() { echo "=== $(date '+%F %T') stage $*" >> "$LOG"; nice -n 10 $PY tools/field_test.py stage "$@" >> "$LOG" 2>&1; echo "=== exit $? ($1)" >> "$LOG"; }
echo "##### started $(date '+%F %T') cache=$CACHE video=$VIDEO" >> "$LOG"
for s in background roadmarks roadrules plates indicators rules; do
  run "$s" --out "$CACHE" --opt "video=$VIDEO"
done
run render --out "$CACHE" --opt "video=$VIDEO" --opt only=events     # evidence stills + clips; the full annotated video is a separate, long pass
run report --out "$CACHE"
echo "##### finished $(date '+%F %T')" >> "$LOG"
