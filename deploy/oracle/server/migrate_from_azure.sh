#!/usr/bin/env bash
# Move the live site from the Azure VM to the Oracle server (deploy/README.md "Oracle Cloud"). Run ON THE LAPTOP,
# from the project folder, one step at a time (or "all"):
#
#   export AZURE=azureuser@dhakatraffic.centralindia.cloudapp.azure.com
#   export ORACLE=ubuntu@10.0.1.10                      # the Oracle server as its SSH command reaches it
#   export ORACLE_SSH='ssh -o ProxyCommand=...'         # an ssh-compatible command (deploy/oracle/infra/ssh.sh prints one)
#   export ORACLE_PUBLIC=140.245.1.2                    # the load balancer's public IP
#   export ORACLE_TLS_NAME=140-245-1-2.sslip.io         # a name Oracle's Caddy has a certificate for (setup.sh --also)
#   deploy/oracle/server/migrate_from_azure.sh preflight
#
# Steps, in order; each stops at the first problem and changes nothing it has not announced:
#   preflight    both servers answer; Oracle has the code, venv and service; the S3 key file is complete; the
#                bucket's db/ is empty (a copy from an earlier attempt would clash with the migrated database)
#   maintenance  Azure answers every request with a "moving" page (503) and its dashboard stops: nothing new is written
#   copy         a consistent copy of the database (SQLite's online backup API, like sqlite3 .backup) and the data
#                folder, Azure -> Oracle, streamed through this laptop (nothing is stored here); the settings file
#                too, never printed: TRAFFIC_DATA_DIR set for Oracle, the S3_* settings of ~/.oci/trafficbd-s3.env
#                appended. Oracle's own fresh database is moved aside to <data>/pre-migration-<time>/, not deleted.
#   verify       the row count of every table must match on both sides; then setup.sh runs again on Oracle (now
#                with the S3 settings: database copy, backup and corridor timers) and the dashboard must answer
#   forward      Azure's Caddy sends every request to Oracle while DNS changes (a "moving" page if Oracle does not
#                answer), so nothing is written to the old server; Oracle trusts Azure's address for X-Forwarded-For
#   rollback     Azure serves the site itself again (its saved Caddyfile, its dashboard started). Anything written on
#                Oracle since the copy is NOT brought back; Oracle is left as it is.
#   all          preflight, maintenance, copy, verify, forward
#
# Secrets: the settings file goes server to server through a pipe and is never printed or written on this laptop.
set -euo pipefail
cd "$(dirname "$0")/../../.."

STEP="${1:-}"
: "${AZURE:=azureuser@dhakatraffic.centralindia.cloudapp.azure.com}"
: "${ORACLE_SSH:=ssh}"
S3_ENV="${S3_ENV:-$HOME/.oci/trafficbd-s3.env}"
PY="${PY:-.venv/bin/python}"
AZ_DATA='$HOME/dhaka-traffic-data'
AZ_CADDY_SAVED=/etc/caddy/Caddyfile.pre-oracle

die() { echo "error: $*" >&2; exit 1; }
say() { echo; echo "==> $*"; }
az() { ssh -o BatchMode=yes -o ConnectTimeout=15 "$AZURE" "$@"; }
oc() { eval "$ORACLE_SSH \"\$ORACLE\" \"\$@\""; }     # ORACLE_SSH may hold quoted options (a ProxyCommand)

need_oracle() { [[ -n "${ORACLE:-}" ]] || die "set ORACLE (and ORACLE_SSH): see the top of this script"; }

# All the names the Azure site answers to (main name first), from its Caddyfile.
azure_names() {
    az "f=$AZ_CADDY_SAVED; sudo test -f \$f || f=/etc/caddy/Caddyfile; sudo awk 'NR==1 && \$2==\"{\" {print \$1} /^# main: /{print \$3} /^# redirects: /{for(i=3;i<=NF;i++) print \$i}' \$f" \
        | awk 'NF' | awk '!seen[$0]++' | paste -sd' '
}

table_counts() {   # "table rows" lines for the database at $2 on host function $1
    "$1" "~/dhaka-traffic/.venv/bin/python - \"$2\"" <<'PY'
import sqlite3, sys
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
    print(name, db.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0])
PY
}

preflight() {
    need_oracle
    say "Azure ($AZURE)"
    az 'systemctl is-active dhaka-traffic caddy; test -f $HOME/dhaka-traffic-data/surveillance.db && echo "database present"' \
        || die "Azure does not answer, or its database is missing"
    echo "names: $(azure_names)"
    say "Oracle ($ORACLE)"
    oc 'test -x $HOME/dhaka-traffic/.venv/bin/python && test -f /etc/systemd/system/dhaka-traffic.service && echo "code, venv and service present"; uname -m' \
        || die "Oracle is not ready: push the code and run deploy/setup.sh there first"
    say "S3 settings ($S3_ENV)"
    [[ -f "$S3_ENV" ]] || die "$S3_ENV is missing"
    [[ "$(stat -c %a "$S3_ENV")" == 600 ]] || die "$S3_ENV must be chmod 600"
    for k in S3_ENDPOINT S3_REGION S3_BUCKET S3_ACCESS_KEY_ID S3_SECRET_ACCESS_KEY; do
        grep -qE "^$k=.+" "$S3_ENV" || die "$S3_ENV has no $k"
    done
    echo "all five present (not shown)"
    say "Bucket: database copy under db/"
    "$PY" - "$S3_ENV" <<'PY' || die "the bucket cannot be read with $S3_ENV"
import sys
sys.path.insert(0, ".")
from surveillance import objstore
s3, bucket = objstore.client(objstore.load_env_file(sys.argv[1]))
keys = objstore.list_keys(s3, bucket, "db/")
print(f"{len(keys)} object(s) under db/ (Azure's own 15-minute copy; Oracle continues it after the move)")
PY
}

maintenance() {
    say "Azure: maintenance page, dashboard stopped"
    local names; names="$(azure_names)"
    [[ -n "$names" ]] || die "could not read the site names from Azure's Caddyfile"
    az "sudo test -f $AZ_CADDY_SAVED || sudo cp /etc/caddy/Caddyfile $AZ_CADDY_SAVED"
    az "sudo tee /etc/caddy/Caddyfile >/dev/null" <<EOF
# maintenance: migrate_from_azure.sh (the site's own Caddyfile is saved as $AZ_CADDY_SAVED)
${names// /, } {
	header Retry-After 600
	respond "trafficbd.me is moving to a new server. Please try again in a few minutes." 503
}
EOF
    az 'sudo systemctl reload caddy && sudo systemctl stop dhaka-traffic && echo "maintenance on"'
    # Azure's object-storage timers stop too: its (now frozen) database must never overwrite Oracle's copies
    az 'sudo systemctl disable --now dhaka-traffic-dbcopy.timer dhaka-traffic-backup.timer dhaka-traffic-corridor.timer 2>/dev/null; echo "Azure timers off"'
}

copy() {
    need_oracle
    az 'systemctl is-active --quiet dhaka-traffic' && die "Azure's dashboard is still running: run the maintenance step first"
    say "Azure: consistent database copy"
    az 'set -e; rm -rf $HOME/migrate && mkdir -m 700 $HOME/migrate
        $HOME/dhaka-traffic/.venv/bin/python - $HOME/dhaka-traffic-data/surveillance.db $HOME/migrate/surveillance.db <<PY
import sqlite3, sys
src, dst = sqlite3.connect(sys.argv[1]), sqlite3.connect(sys.argv[2])
src.backup(dst)
ok = dst.execute("PRAGMA integrity_check").fetchone()[0]
print("integrity:", ok)
sys.exit(0 if ok == "ok" else 1)
PY'
    say "Oracle: services stopped, its fresh database moved aside"
    oc 'set -e; for u in dhaka-traffic dhaka-traffic-dbcopy.timer dhaka-traffic-backup.timer dhaka-traffic-corridor.timer; do
            sudo systemctl stop $u 2>/dev/null || true; done
        D=$HOME/dhaka-traffic-data; mkdir -p $D; chmod 700 $D
        A=$D/pre-migration-$(date +%Y%m%d-%H%M%S); mkdir -p $A
        for f in $D/surveillance.db $D/surveillance.db-wal $D/surveillance.db-shm $D/surveillance.db-litestream $D/.objstore_backup.json; do
            if [ -e "$f" ]; then mv "$f" $A/; fi; done
        echo "aside: $A"'
    say "Data folder and database, Azure -> Oracle"
    az 'tar -C $HOME/dhaka-traffic-data --exclude=./surveillance.db --exclude=./surveillance.db-wal --exclude=./surveillance.db-shm \
            --exclude=./surveillance.db-litestream --exclude=./gpu_bundle --exclude=./pre-migration-* -cf - .' \
        | oc 'tar -C $HOME/dhaka-traffic-data -xf - && echo "data folder copied"'
    az 'cat $HOME/migrate/surveillance.db' | oc 'umask 077; cat > $HOME/dhaka-traffic-data/surveillance.db && echo "database copied"'
    say "Settings file, Azure -> Oracle (not shown)"
    local home; home="$(oc 'printf %s "$HOME"')"
    [[ "$home" == /* ]] || die "could not read Oracle's home folder"
    {
        az 'sudo cat /etc/dhaka-traffic.env' | grep -vE '^(S3_[A-Z_]+|TRAFFIC_DATA_DIR)='
        echo "TRAFFIC_DATA_DIR=$home/dhaka-traffic-data"
        echo
        echo "# --- Object storage (S3-compatible bucket; added by migrate_from_azure.sh) -------------------------------------"
        grep -E '^S3_(ENDPOINT|REGION|BUCKET|ACCESS_KEY_ID|SECRET_ACCESS_KEY)=' "$S3_ENV"
    } | oc 'sudo sh -c "umask 077; cat > /etc/dhaka-traffic.env.new; chown root:root /etc/dhaka-traffic.env.new
            if grep -q ^MEDIA_SECRET=. /etc/dhaka-traffic.env.new && grep -q ^S3_SECRET_ACCESS_KEY=. /etc/dhaka-traffic.env.new; then
                mv /etc/dhaka-traffic.env.new /etc/dhaka-traffic.env
            else rm -f /etc/dhaka-traffic.env.new; exit 1; fi" && echo "settings in place"' \
        || die "the settings did not arrive complete (Azure's file unreadable?): Oracle's settings file was left as it was"
    az 'rm -rf $HOME/migrate'
}

verify() {
    need_oracle
    say "Row counts, Azure (the copy's source) and Oracle"
    local a o
    a="$(table_counts az '$HOME/dhaka-traffic-data/surveillance.db')"
    o="$(table_counts oc '$HOME/dhaka-traffic-data/surveillance.db')"
    if [[ "$a" != "$o" ]]; then
        diff <(echo "$a") <(echo "$o") || true
        die "the databases differ: the dashboard on Oracle was not started"
    fi
    echo "$(echo "$a" | wc -l) tables, every row count equal"
    say "Oracle: setup again with the S3 settings (database copy, backup and corridor timers), dashboard start"
    oc 'bash $HOME/dhaka-traffic/deploy/setup.sh'
    oc 'systemctl is-active dhaka-traffic dhaka-traffic-dbcopy.timer; curl -s -o /dev/null -w "dashboard: %{http_code}\n" http://127.0.0.1:8000/api/me'
}

forward() {
    need_oracle
    : "${ORACLE_PUBLIC:?set ORACLE_PUBLIC (the load balancer IP)}" "${ORACLE_TLS_NAME:?set ORACLE_TLS_NAME}"
    say "Oracle: trust the Azure server's address for X-Forwarded-For (visitors forwarded through it)"
    local azure_ip; azure_ip="$(getent ahostsv4 "${AZURE#*@}" | awk 'NR==1{print $1}')"   # its cloudapp name keeps pointing at it
    [[ -n "$azure_ip" ]] || die "could not find Azure's public IP"
    oc "bash \$HOME/dhaka-traffic/deploy/setup.sh --trust-proxy $azure_ip"
    say "Azure: forward everything to Oracle ($ORACLE_PUBLIC, TLS name $ORACLE_TLS_NAME)"
    local names; names="$(azure_names)"
    az "sudo test -f $AZ_CADDY_SAVED || sudo cp /etc/caddy/Caddyfile $AZ_CADDY_SAVED"
    az "sudo tee /etc/caddy/Caddyfile >/dev/null" <<EOF
# forwarding to the Oracle server while DNS changes: migrate_from_azure.sh (undo: migrate_from_azure.sh rollback)
${names// /, } {
	reverse_proxy https://$ORACLE_PUBLIC {
		header_up Host {host}
		transport http {
			tls_server_name $ORACLE_TLS_NAME
		}
		flush_interval -1
	}
	handle_errors {
		header Retry-After 120
		respond "trafficbd.me is moving to a new server. Please try again in a few minutes." 503
	}
}

# plain HTTP, including Let's Encrypt's checks for the Oracle server's certificate, goes there too
http://${names// /, http://} {
	reverse_proxy http://$ORACLE_PUBLIC {
		header_up Host {host}
	}
}
EOF
    az 'sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null && sudo systemctl reload caddy && echo "forwarding on"' \
        || die "Azure's forwarding Caddyfile did not validate; run rollback"
    echo "Now change the DNS records to $ORACLE_PUBLIC. Check: curl -sI https://trafficbd.me | head -3"
}

rollback() {
    say "Azure: serving the site itself again"
    az "sudo test -f $AZ_CADDY_SAVED || exit 3; sudo cp $AZ_CADDY_SAVED /etc/caddy/Caddyfile && sudo systemctl reload caddy && sudo systemctl start dhaka-traffic && (sudo systemctl enable --now dhaka-traffic-dbcopy.timer dhaka-traffic-backup.timer dhaka-traffic-corridor.timer 2>/dev/null || true) && echo 'Azure is serving again'" \
        || die "no saved Caddyfile on Azure ($AZ_CADDY_SAVED): nothing to roll back"
    echo "If DNS already points at Oracle, point it back to Azure. Data written on Oracle since the copy is not on Azure."
}

case "$STEP" in
    preflight|maintenance|copy|verify|forward|rollback) "$STEP" ;;
    all) preflight; maintenance; copy; verify; forward ;;
    *) sed -n '2,32p' "$0"; exit 2 ;;
esac
