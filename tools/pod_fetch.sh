#!/usr/bin/env bash
# Fetch the field-test results from the GPU pod to this laptop, then let the pod stop. Uses no AI tokens.
#
#   bash tools/pod_fetch.sh             wait for the pod job, download results to Dataset02/results/, stop the pod
#   bash tools/pod_fetch.sh --no-stop   download what exists now and leave the pod running
#
# Only what a person looks at is downloaded (report page, annotated videos, event clips, overlays, plate images,
# JSON): the bulky raw samples stay on the pod and are packed onto its persistent volume (/workspace/data/results),
# which survives stopping or deleting the pod. Open afterwards: Dataset02/results/v2/report/index.html
set -uo pipefail
CFG="$HOME/.config/dhaka-traffic"; . "$CFG/pod.env"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSH_OPTS=(-i "$CFG/runpod_ed25519" -o IdentitiesOnly=yes -o UserKnownHostsFile="$CFG/known_hosts" -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$POD_PORT")
DEST="root@$POD_HOST"; STOP=1; [ "${1:-}" = "--no-stop" ] && STOP=0
DONE="${FETCH_WAIT_FOR:-JOB_DONE}"; MARK="${FETCH_MARK:-FETCHED}"   # other markers: a second job on the same pod
remote() { ssh "${SSH_OPTS[@]}" "$DEST" "$@"; }
remote 'echo ok' >/dev/null 2>&1 || { echo "The pod does not answer: it is stopped. Results are on its volume (/workspace/data/results) and whatever was fetched earlier is in Dataset02/results/."; exit 1; }
if [ "$STOP" = 1 ]; then
  echo "== waiting for the pod job to finish (Ctrl-C, then --no-stop, to fetch what exists now)"
  until remote "[ -f /root/data/full/$DONE ]"; do
    remote 'for n in v2 v1 v1full; do echo "$n: $(grep -E "^===|^#####|harvest\]" /root/logs/$n.log 2>/dev/null | tail -1 | cut -c1-110)"; done'; sleep 60
  done
fi
mkdir -p "$ROOT/Dataset02/results"
for try in 1 2 3 4; do
  rsync -rtz --partial --info=progress2 --exclude 'plates/samples/' --exclude 'indicators/part_*.npz' --exclude 'background/samples/' \
    -e "ssh ${SSH_OPTS[*]}" "$DEST:/root/data/full/" "$ROOT/Dataset02/results/" && { OK=1; break; }; OK=0; echo "retrying ($try)"; sleep 15
done
rsync -rtz -e "ssh ${SSH_OPTS[*]}" "$DEST:/root/logs/" "$ROOT/Dataset02/results/logs/" 2>/dev/null
for v in $(remote 'ls /root/data/full' 2>/dev/null | grep -vE '^(JOB_DONE|FETCHED)$'); do echo "$v: $(du -sh "$ROOT/Dataset02/results/$v" 2>/dev/null | cut -f1), report $( [ -f "$ROOT/Dataset02/results/$v/report/index.html" ] && echo yes || echo NO )"; done
[ "$OK" = 1 ] || { echo "download incomplete; pod left as it is. Run again."; exit 1; }
if [ "$STOP" = 1 ]; then
  remote "touch /root/data/full/$MARK"
  echo "== fetched. The pod now saves to its volume and stops itself within a minute or two."
fi
