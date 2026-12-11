#!/usr/bin/env bash
# Runs before the dashboard starts (dhaka-traffic.service, ExecStartPre). If the database file is missing and the
# bucket holds a Litestream copy of it, restore that copy first: a new or rebuilt server comes up with its data, not
# with an empty database. Does nothing when the database exists, or when object storage is not set up.
#
# Fails, so the dashboard does not start and systemd retries, when a copy exists but cannot be restored or the bucket
# cannot be reached: starting on an empty database would create a fresh admin and leave the cases behind.
set -euo pipefail
DATA="${TRAFFIC_DATA_DIR:-$HOME/dhaka-traffic-data}"
DB="$DATA/surveillance.db"
CONF=/etc/dhaka-traffic-litestream.yml
[[ -f "$DB" ]] && exit 0
if [[ -z "${S3_BUCKET:-}" || ! -f "$CONF" ]] || ! command -v litestream >/dev/null; then
    exit 0
fi
echo "no database at $DB: restoring the latest copy from the bucket, if there is one"
litestream restore -config "$CONF" -if-replica-exists -integrity-check quick "$DB"
