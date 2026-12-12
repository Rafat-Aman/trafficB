#!/usr/bin/env bash
# Runs before the dashboard starts (dhaka-traffic.service, ExecStartPre). If the database file is missing and the
# bucket holds a copy of it (db/surveillance.db.gz, written every 15 minutes by dhaka-traffic-dbcopy.timer), restore
# that copy first: a new or rebuilt server comes up with its data, not with an empty database. Does nothing when the
# database exists, or when object storage is not set up.
#
# Fails, so the dashboard does not start and systemd retries, when a copy exists but cannot be restored or the bucket
# cannot be reached: starting on an empty database would create a fresh admin and leave the cases behind.
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${TRAFFIC_DATA_DIR:-$HOME/dhaka-traffic-data}"
[[ -f "$DATA/surveillance.db" ]] && exit 0
[[ -n "${S3_BUCKET:-}" ]] || exit 0
echo "no database at $DATA/surveillance.db: restoring the latest copy from the bucket, if there is one"
exec "$APP/.venv/bin/python" "$APP/tools/objstore_sync.py" db-restore --data "$DATA"
