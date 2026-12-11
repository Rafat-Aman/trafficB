#!/usr/bin/env bash
# Copy the corridor 3D page's data straight to a server over SSH (docs/CORRIDOR.md). With object storage (the Oracle
# setup, deploy/README.md "Oracle Cloud") use instead:  .venv/bin/python tools/corridor_publish.py   (the server pulls
# it from the bucket). Run ON YOUR LAPTOP after `tools/corridor.py build`
# and after ./deploy/push.sh has put the code there:
#
#   ./deploy/push_corridor.sh azureuser@trafficbd.me [dataset11december/corridor/view]
#
# Goes to <server data folder>/corridor/view/ (the server reads it in surveillance/api_corridor.py and serves it to
# signed-in staff only). ~0.6 GB the first time (the three cameras' browser videos); later runs send only changes.
# Left out: the by-eye check page and the accuracy and link files (team-internal).
set -euo pipefail
HOST="${1:-}"
VIEW="${2:-dataset11december/corridor/view}"
DATA_DIR="${DATA_DIR:-dhaka-traffic-data}"
if [[ -z "$HOST" || ! -f "$VIEW/scene.json" || ! -f "$VIEW/vehicles.json" ]]; then
    echo "usage: $0 user@server [view folder with scene.json and vehicles.json]" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
SSH="${PUSH_SSH:-ssh}"
run_ssh() { eval "$SSH \"\$@\""; }      # PUSH_SSH may hold quoted options (a ProxyCommand)
run_ssh "$HOST" "mkdir -p '$DATA_DIR/corridor/view'"
rsync -az --delete --info=progress2 --chmod=D750,F640 -e "$SSH" \
    --exclude=check.html --exclude='accuracy_*.json' --exclude=links.json \
    "$VIEW/" "$HOST:$DATA_DIR/corridor/view/"
echo "corridor data on $HOST:$DATA_DIR/corridor/view/ - open https://trafficbd.me/#/corridor (staff sign-in)"
