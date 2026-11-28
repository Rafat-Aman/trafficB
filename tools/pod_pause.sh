#!/usr/bin/env bash
# Pause the GPU field test: wait for the harvest running on the pod, download every result, check the copy,
# then stop the pod so it costs nothing. Uses no AI tokens; safe to run from a plain terminal.
#
#   bash tools/pod_pause.sh            wait for the harvest to finish, download, verify, stop the pod
#   bash tools/pod_pause.sh --now      do not wait (a harvest still running is cut off; what it wrote so far is kept)
#   bash tools/pod_pause.sh --no-stop  download and verify only, leave the pod running
#   bash tools/pod_pause.sh --snapshot copy what exists right now; nothing on the pod is stopped or touched
#
# The pod has NO persistent disk: everything on it is erased when it stops. That is why this script refuses to stop
# the pod unless the copy on the laptop matches what is on the pod.
# Downloads go to Dataset02/ (git-ignored):
#   Dataset02/full/            the full-video caches (tracks, plate samples, road background, indicator data)
#   Dataset02/pod_dev_cache/   the agents' development caches
#   Dataset02/pod_misc/        fixtures and logs
set -uo pipefail
CFG="$HOME/.config/dhaka-traffic"
# shellcheck disable=SC1091
. "$CFG/pod.env"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSH_OPTS=(-i "$CFG/runpod_ed25519" -o IdentitiesOnly=yes -o UserKnownHostsFile="$CFG/known_hosts"
          -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$POD_PORT")
DEST="root@$POD_HOST"
WAIT=1; STOP=1; KILL=1
for a in "$@"; do
  case "$a" in
    --now) WAIT=0 ;;
    --no-stop) STOP=0 ;;
    --snapshot) WAIT=0; STOP=0; KILL=0 ;;   # copy what exists right now; touch nothing on the pod
    *) echo "unknown option $a"; sed -n '2,8p' "$0"; exit 2 ;;
  esac
done
remote() { ssh "${SSH_OPTS[@]}" "$DEST" "$@"; }
say() { printf '\n== %s\n' "$*"; }

say "checking the pod"
if ! remote 'echo ok' >/dev/null 2>&1; then
  echo "The pod does not answer on $POD_HOST:$POD_PORT. It is already stopped, or its address changed."
  echo "Nothing was downloaded now. Whatever was downloaded earlier is still in Dataset02/full/."
  exit 1
fi

if [ "$WAIT" = 1 ]; then
  say "waiting for the harvest on the pod to finish (Ctrl-C and re-run with --now to skip the wait)"
  while remote 'pgrep -f "field_test.py harvest" >/dev/null'; do
    remote 'for f in /root/logs/full_v2.log /root/logs/full_v1.log; do [ -f $f ] && echo "$(basename $f): $(tail -c 200 $f | tr "\r" "\n" | tail -1)"; done' 2>/dev/null
    sleep 60
  done
elif [ "$KILL" = 1 ]; then
  say "not waiting: stopping any harvest that is still running"
  remote 'tmux kill-session -t full 2>/dev/null; pkill -f "field_test.py harvest" 2>/dev/null; sleep 3; true'
else
  say "snapshot: copying what exists now, nothing on the pod is touched (files still being written will not match)"
fi
remote 'grep -h HARVEST_EXIT /root/logs/full_v2.log /root/logs/full_v1.log 2>/dev/null; true'

pull() {  # remote dir, local dir
  mkdir -p "$2"
  for try in 1 2 3 4; do
    rsync -rtz --partial --info=progress2 -e "ssh ${SSH_OPTS[*]}" "$DEST:$1/" "$2/" && return 0
    echo "copy interrupted, retrying ($try)"; sleep 15
  done
  return 1
}
verify() {  # remote dir, local dir: prints files that differ, returns 0 when identical by name and size
  local diff
  diff=$(rsync -rn --size-only --out-format='%n' -e "ssh ${SSH_OPTS[*]}" "$DEST:$1/" "$2/" | grep -v '/$' || true)
  if [ -n "$diff" ]; then echo "NOT identical yet: $(echo "$diff" | wc -l) file(s), e.g. $(echo "$diff" | head -3 | tr '\n' ' ')"; return 1; fi
  echo "identical: $2 ($(du -sh "$2" | cut -f1), $(find "$2" -type f | wc -l) files)"
}

OK=1
say "downloading"
pull /root/data/full        "$ROOT/Dataset02/full"                  || OK=0
pull /root/data/dev/cache   "$ROOT/Dataset02/pod_dev_cache"         || OK=0
pull /root/data/d           "$ROOT/Dataset02/pod_misc/d"            || OK=0
pull /root/logs             "$ROOT/Dataset02/pod_misc/logs"         || OK=0

say "checking the copy"
verify /root/data/full      "$ROOT/Dataset02/full"                  || OK=0
verify /root/data/dev/cache "$ROOT/Dataset02/pod_dev_cache"         || OK=0
verify /root/data/d         "$ROOT/Dataset02/pod_misc/d"            || OK=0

if [ "$OK" != 1 ]; then
  say "the copy is NOT complete, so the pod was left running. Run this script again."
  exit 1
fi
for v in v2 v1; do
  m="$ROOT/Dataset02/full/$v/meta.json"
  [ -f "$m" ] && echo "$v: $(grep -o '"n_processed": *[0-9]*' "$m") of $(grep -o '"n_frames": *[0-9]*' "$m")" || echo "$v: no meta.json (that video was not harvested)"
done

if [ "$STOP" = 1 ]; then
  say "stopping the pod"
  remote '. /root/.runpod_env; runpodctl stop pod "$RUNPOD_POD_ID"' || true
  sleep 25
  if remote 'echo ok' >/dev/null 2>&1; then
    echo "The pod still answers. Stop it by hand: console.runpod.io -> Pods -> dhaka-fieldtest -> Stop (or Terminate)."
    exit 1
  fi
  echo "The pod is stopped. It has no persistent disk, so open console.runpod.io -> Pods and press Terminate on"
  echo "'dhaka-fieldtest' to remove the entry; check that the page shows no running cost."
else
  say "left the pod running (--no-stop)"
fi
say "done. Results are in Dataset02/full/. Next steps: docs/FIELDTEST.md"
