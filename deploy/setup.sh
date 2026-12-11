#!/usr/bin/env bash
# One-time setup of a server (Ubuntu 24.04 on x86-64 or arm64, 4 GB RAM or more). Run ON THE SERVER, as the normal
# login user (not root), after deploy/push.sh has copied the code to ~/dhaka-traffic:
#
#   bash ~/dhaka-traffic/deploy/setup.sh trafficbd.me www.trafficbd.me dhakatraffic.centralindia.cloudapp.azure.com
#   bash ~/dhaka-traffic/deploy/setup.sh trafficbd.me www.trafficbd.me --also 140-245-1-2.sslip.io      (Oracle)
#
# The first name is the public host name: Caddy gets an HTTPS certificate for it and PUBLIC_BASE_URL points at it.
# Further names also get a certificate and redirect to the first one, so logins live on one origin.
#   --also NAME         serve NAME as well (not redirected), e.g. a temporary <ip-with-dashes>.sslip.io test name
#                       ("--also none" removes it)
#   --trust-proxy IP    trust X-Forwarded-For from IP, only for a proxy that forwards visitors here (the old server
#                       during a DNS move; "--trust-proxy none" removes it); nobody else may set the visitor's address
# Re-running is safe: packages and the venv are updated, the secrets file is kept, the services are restarted.
# Without names it reuses the ones in the current Caddyfile (options included).
#
# What it sets up:
#   - 4 GB swap file           pip and the first model load briefly need more than a 4 GB VM has
#   - firewall on the machine  ports 80/443 opened where the image rejects them (Oracle's Ubuntu image does)
#   - .venv                    CPU-only PyTorch first (x86-64 and arm64 wheels), so pip does not pull CUDA
#   - /etc/dhaka-traffic.env   MEDIA_SECRET and the first admin password, generated once, root-only (0600)
#   - dhaka-traffic.service    the dashboard on 127.0.0.1:8000 in a systemd sandbox, restarted on failure and at boot
#   - Caddy                    HTTPS on 443 (Let's Encrypt) with security headers, proxying to the dashboard
#   - with S3_* settings in the env file (object storage, deploy/README.md "Oracle Cloud"):
#       Litestream             continuous copy of the database to the bucket; restored first on a fresh server
#       backup timer           hourly copy of evidence, uploads and outbox to the bucket
#       corridor timer         pulls the 3D corridor page's data from the bucket
#
# Data (database, uploaded videos, evidence) lives in ~/dhaka-traffic-data, outside the code folder, so a push can
# never overwrite or delete it.
set -euo pipefail

if [[ $EUID -eq 0 ]]; then
    echo "Run this as your normal login user (it uses sudo where needed), not as root." >&2
    echo "On a DigitalOcean droplet, create one first:  adduser deploy && usermod -aG sudo deploy" >&2
    exit 1
fi

APP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$HOME/dhaka-traffic-data"
ENV_FILE=/etc/dhaka-traffic.env
UNIT=/etc/systemd/system/dhaka-traffic.service
LS_CONF=/etc/dhaka-traffic-litestream.yml
LITESTREAM_VERSION=0.5.20
declare -A LITESTREAM_SHA256=(      # from the release's checksums.txt, pinned here
    [arm64]=95bc5b0701c9cd34a8fe65adb6366443e75f05853a00455b2514b0a95f359de8
    [x86_64]=4dddb8aac23bffde79f3190e800c1a216822a263fd0c712df24cc5ca40c46547
)

DOMAIN="" REDIRECTS="" ALSO="" TRUSTED="" ALSO_SET=0 TRUSTED_SET=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --also) ALSO="$ALSO ${2:?--also needs a host name}"; ALSO_SET=1; shift 2 ;;
        --trust-proxy) TRUSTED="$TRUSTED ${2:?--trust-proxy needs an IP address, or none}"; TRUSTED_SET=1; shift 2 ;;
        -*) echo "unknown option $1" >&2; exit 2 ;;
        *) if [[ -z "$DOMAIN" ]]; then DOMAIN="$1"; else REDIRECTS="$REDIRECTS $1"; fi; shift ;;
    esac
done
# Whatever the command line leaves out comes from the current Caddyfile (names only when no name was given).
if [[ -f /etc/caddy/Caddyfile ]]; then
    if [[ -z "$DOMAIN" ]]; then
        DOMAIN="$(sed -n 's/^# main: //p' /etc/caddy/Caddyfile)"
        [[ -n "$DOMAIN" ]] || DOMAIN="$(awk 'NR==1 && $2=="{" {print $1}' /etc/caddy/Caddyfile)"   # older Caddyfile
        REDIRECTS="$(sed -n 's/^# redirects: //p' /etc/caddy/Caddyfile)"
    fi
    [[ $ALSO_SET == 1 ]] || ALSO="$(sed -n 's/^# also: //p' /etc/caddy/Caddyfile)"
    [[ $TRUSTED_SET == 1 ]] || TRUSTED="$(sed -n 's/^# trusted: //p' /etc/caddy/Caddyfile)"
fi
REDIRECTS="$(echo $REDIRECTS)" ALSO="$(echo ${ALSO//none/})" TRUSTED="$(echo ${TRUSTED//none/})"
if [[ -z "$DOMAIN" ]]; then
    echo "usage: $0 <public host name> [more names to redirect] [--also NAME] [--trust-proxy IP]" >&2
    exit 2
fi
for n in $DOMAIN $REDIRECTS $ALSO; do
    [[ "$n" =~ ^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$ ]] || { echo "not a host name: $n" >&2; exit 2; }
done
for ip in $TRUSTED; do
    [[ "$ip" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}(/[0-9]{1,2})?$ ]] || { echo "not an IPv4 address: $ip" >&2; exit 2; }
done

step() { echo; echo "==> $*"; }
ARCH="$(uname -m)"          # x86_64 or aarch64

step "System packages ($ARCH)"
sudo apt-get update -q
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3-venv python3-pip libgl1 libglib2.0-0 caddy curl \
    openssl ffmpeg sqlite3 unattended-upgrades
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null \
    || { echo "ffmpeg / ffprobe did not install (the site reads upload times and makes evidence clips with them)" >&2; exit 1; }

step "Swap"
if ! swapon --show=NAME --noheadings | grep -q .; then
    sudo fallocate -l 4G /swapfile
    sudo chmod 600 /swapfile
    sudo mkswap /swapfile >/dev/null
    sudo swapon /swapfile
    grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
    echo "4 GB swap file added"
else
    echo "swap already present, left alone"
fi

step "Firewall on the machine"
# Oracle's Ubuntu images ship iptables rules that reject everything but SSH; the cloud's own rules (security lists)
# decide what reaches the machine at all. Open 80/443 before the first REJECT/DROP rule, once, and keep it.
if sudo iptables -S INPUT | grep -qE -- '^-P INPUT (DROP|REJECT)|-j (REJECT|DROP)'; then
    for port in 80 443; do
        if ! sudo iptables -C INPUT -p tcp -m state --state NEW -m tcp --dport "$port" -j ACCEPT 2>/dev/null; then
            pos="$(sudo iptables -L INPUT --line-numbers -n | awk '$2=="REJECT"||$2=="DROP"{print $1; exit}')"
            sudo iptables -I INPUT "${pos:-1}" -p tcp -m state --state NEW -m tcp --dport "$port" -j ACCEPT
            echo "port $port opened"
        fi
    done
    if command -v netfilter-persistent >/dev/null; then sudo netfilter-persistent save >/dev/null 2>&1; fi
else
    echo "the machine's firewall rejects nothing; the cloud firewall decides (ports 80 and 443 must be open there)"
fi

step "Python environment (a few minutes the first time)"
cd "$APP"
[[ -x .venv/bin/python ]] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
# download.pytorch.org/whl/cpu has CPU-only wheels for both x86_64 and aarch64 (manylinux_2_28)
.venv/bin/pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -q -r requirements.txt
chmod +x start.sh tools/*.sh deploy/*.sh 2>/dev/null || true

step "Data folder"
mkdir -p "$DATA" "$HOME/.config" "$HOME/.cache" "$APP/models" "$APP/runs"
chmod 700 "$DATA"

step "Secrets"
ADMIN_PASSWORD_NEW=""
if sudo test -f "$ENV_FILE"; then
    echo "$ENV_FILE exists, kept (edit it with: sudoedit $ENV_FILE)"
else
    ADMIN_PASSWORD_NEW="$(openssl rand -base64 18 | tr -d '/+=' | cut -c1-16)"
    sudo install -m 600 -o root -g root /dev/null "$ENV_FILE"
    sudo tee "$ENV_FILE" >/dev/null <<EOF
# Dashboard settings for this server. Root-only; systemd reads it before starting the service.
# After editing:  sudo systemctl restart dhaka-traffic

# Signs evidence links. Changing it invalidates every link already handed out.
MEDIA_SECRET=$(openssl rand -hex 32)

# Used only when the database has no accounts yet (first start). Change it from the dashboard afterwards.
ADMIN_USER=admin
ADMIN_PASSWORD=$ADMIN_PASSWORD_NEW

# Data outside the code folder, so deploy/push.sh never touches it.
TRAFFIC_DATA_DIR=$DATA

# Links in emails and payment return URLs.
PUBLIC_BASE_URL=https://$DOMAIN

# Caddy sits in front and sets X-Forwarded-For itself (it replaces any value a visitor sends), so the rate limiter
# sees real client addresses.
TRUST_PROXY_HEADER=1

# Driver login codes go to the server log (read them with: journalctl -u dhaka-traffic | grep "login code").
# Never set OTP_DELIVERY=echo or INSECURE_COOKIES=1 here: this server is on the public internet.
OTP_DELIVERY=log

# The local VLM needs more RAM than a small VM has. off = no Explain button; cloud = set a key below.
VLM_BACKEND=off
# VLM_BACKEND=cloud
# ANTHROPIC_API_KEY=
# or an OpenAI-compatible endpoint:
# OPENAI_API_KEY=
# OPENAI_BASE_URL=
# OPENAI_MODEL=

# Mail (optional; without SMTP_HOST emails are written to the data folder's outbox/).
# SMTP_HOST=
# SMTP_PORT=587
# SMTP_USER=
# SMTP_PASSWORD=
# SMTP_FROM=
# SMTP_STARTTLS=1
EOF
    echo "created $ENV_FILE"
fi
# Settings for the GPU analysis service and the sign-in lock. Appended once, to a new file and to an existing one, as
# comments only: fill them in with sudoedit (the keys are secrets and never go in the repository).
if ! sudo grep -q '^# --- GPU analysis service' "$ENV_FILE"; then
    sudo tee -a "$ENV_FILE" >/dev/null <<'EOF'

# --- GPU analysis service (see deploy/README.md) -------------------------------------------------------------------
# runpod = uploads go to the GPU service and the old on-server CPU analysis answers 410. Unset = the old behaviour.
# ANALYSIS_BACKEND=runpod
# RUNPOD_API_KEY=            (secret: a restricted key that may only run this endpoint)
# RUNPOD_ENDPOINT_ID=
# GPU_LINK_SECRET=           (secret: 64 hex characters, e.g. openssl rand -hex 32; signs the worker's download links)
# GPU_JOB_TIMEOUT_MIN=120
# GPU_RULES=V4,V5,V12,V13
# UPLOAD_TTL_DAYS=3          raw upload and run files are deleted this many days after last use; evidence is kept
# Qwen reviews every flagged case before the police see it.
# DASHSCOPE_API_KEY=         (secret)
# QWEN_BASE_URL=
# QWEN_REVIEW_MODEL=qwen3-vl-plus
# VLM_AUTO_ISSUE_MIN_CONF=0.8
# VLM_MAX_REVIEWS_PER_JOB=80
# A citation whose plate has no registered owner goes to this driver account.
# DEMO_CITATION_RECIPIENT=
# Demo phase: 1 = skip plate reading and owner matching; EVERY citation goes to DEMO_CITATION_RECIPIENT.
# DEMO_SKIP_PLATE_MATCH=1

# --- Sign-in lock ---------------------------------------------------------------------------------------------------
# google only = no password or one-time-code sign-in, and no first-start password admin is created.
# LOGIN_METHODS=google
# GOOGLE_CLIENT_ID=
# Comma-separated Google addresses. A listed address always has that role. Anyone else is refused ("invite-only")
# unless SITE_DRIVER_EMAILS is * or unset.
# SITE_ADMIN_EMAILS=
# SITE_POLICE_EMAILS=
# SITE_DRIVER_EMAILS=
EOF
    echo "added the GPU service and sign-in lock settings (commented) to $ENV_FILE"
fi
if ! sudo grep -q '^# --- Object storage' "$ENV_FILE"; then
    sudo tee -a "$ENV_FILE" >/dev/null <<'EOF'

# --- Object storage (S3-compatible bucket; deploy/README.md "Oracle Cloud") -------------------------------------------
# With all five set, setup.sh adds the database copy (Litestream), the hourly backup and the corridor data pull.
# S3_ENDPOINT=https://<namespace>.compat.objectstorage.<region>.oraclecloud.com
# S3_REGION=
# S3_BUCKET=trafficbd-data
# S3_ACCESS_KEY_ID=          (secret)
# S3_SECRET_ACCESS_KEY=      (secret)
# BACKUP_MAX_FILE_MB=300     bigger files (raw uploads) are left out of the hourly backup
# Public landing map: 0 (the default) = OpenStreetMap only, so no Google key is ever handed to visitors. Set a number
# of Google map loads per month only after restricting the browser key to this site in Google Cloud.
# LANDING_GOOGLE_MAP_LOADS=0
EOF
    echo "added the object storage settings (commented) to $ENV_FILE"
fi
# The env file is kept across runs: keep its public URL and data folder in step with this server.
sudo sed -i "s#^PUBLIC_BASE_URL=.*#PUBLIC_BASE_URL=https://$DOMAIN#; s#^TRAFFIC_DATA_DIR=.*#TRAFFIC_DATA_DIR=$DATA#" "$ENV_FILE"

S3_READY=0
if sudo grep -qE '^S3_ENDPOINT=https://.+' "$ENV_FILE" && sudo grep -qE '^S3_REGION=.+' "$ENV_FILE" \
    && sudo grep -qE '^S3_BUCKET=.+' "$ENV_FILE" && sudo grep -qE '^S3_ACCESS_KEY_ID=.+' "$ENV_FILE" \
    && sudo grep -qE '^S3_SECRET_ACCESS_KEY=.+' "$ENV_FILE"; then
    S3_READY=1
fi

# The sandbox every service of the site runs in: no privileges, a read-only system and home except where it writes.
SANDBOX="NoNewPrivileges=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectSystem=strict
ProtectHome=read-only
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectKernelLogs=yes
ProtectControlGroups=yes
ProtectClock=yes
ProtectHostname=yes
RestrictSUIDSGID=yes
RestrictRealtime=yes
RestrictNamespaces=yes
LockPersonality=yes
CapabilityBoundingSet=
AmbientCapabilities=
SystemCallArchitectures=native
RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6 AF_NETLINK
UMask=0077"

if [[ $S3_READY == 1 ]]; then
    step "Database copy to the bucket (Litestream $LITESTREAM_VERSION)"
    deb_arch="$([[ $ARCH == aarch64 ]] && echo arm64 || echo x86_64)"
    if ! litestream version 2>/dev/null | grep -q "$LITESTREAM_VERSION"; then
        tmp="$(mktemp -d)"
        curl -fsSL -o "$tmp/litestream.deb" \
            "https://github.com/benbjohnson/litestream/releases/download/v$LITESTREAM_VERSION/litestream-$LITESTREAM_VERSION-linux-$deb_arch.deb"
        echo "${LITESTREAM_SHA256[$deb_arch]}  $tmp/litestream.deb" | sha256sum -c --quiet \
            || { echo "litestream.deb does not match its pinned checksum: not installed" >&2; rm -rf "$tmp"; exit 1; }
        sudo dpkg -i "$tmp/litestream.deb" >/dev/null
        rm -rf "$tmp"
    fi
    # The package's own unit runs as root from /etc/litestream.yml; ours runs as the app user.
    sudo systemctl disable --now litestream 2>/dev/null || true
    # Credentials come from the env file through the service environment; this file holds none.
    # Request budget (Always Free: 50,000 requests a month): changes ship at most every 5 minutes (so up to 5 minutes
    # of changes can be lost with the server), are compacted every 15 minutes and every hour, and a snapshot is
    # taken daily; files older than 3 days are removed. The database is a few MB, so this stays far under 20 GB.
    sudo tee "$LS_CONF" >/dev/null <<'EOF'
# Continuous copy of the dashboard's database to the bucket (deploy/setup.sh, deploy/README.md "Oracle Cloud").
snapshot:
  interval: 24h
  retention: 72h
levels:
  - interval: 15m
  - interval: 1h
l0-retention: 15m
l0-retention-check-interval: 15m
dbs:
  - path: __DB__
    replica:
      type: s3
      bucket: ${S3_BUCKET}
      path: db
      endpoint: ${S3_ENDPOINT}
      region: ${S3_REGION}
      force-path-style: true
      access-key-id: ${S3_ACCESS_KEY_ID}
      secret-access-key: ${S3_SECRET_ACCESS_KEY}
      sync-interval: 5m
EOF
    sudo sed -i "s#__DB__#$DATA/surveillance.db#" "$LS_CONF"
    sudo chmod 644 "$LS_CONF"
fi

step "Service"
RESTORE=""
[[ $S3_READY == 1 ]] && RESTORE="ExecStartPre=$APP/deploy/db_restore.sh"
sudo tee "$UNIT" >/dev/null <<EOF
[Unit]
Description=Dhaka Traffic Surveillance dashboard
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$APP
EnvironmentFile=$ENV_FILE
$RESTORE
ExecStart=$APP/.venv/bin/python app.py --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5
# Analysis can take every core; keep SSH and Caddy responsive.
Nice=5
# Writes only its data, the model exports next to the weights, and its own caches.
ReadWritePaths=$DATA $APP/models $APP/runs -$HOME/.config -$HOME/.cache
$SANDBOX

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable -q dhaka-traffic
sudo systemctl restart dhaka-traffic

if [[ $S3_READY == 1 ]]; then
    step "Database copy, hourly backup and corridor data timers"
    sudo tee /etc/systemd/system/dhaka-traffic-litestream.service >/dev/null <<EOF
[Unit]
Description=Continuous copy of the dashboard database to object storage (Litestream)
After=network-online.target dhaka-traffic.service
Wants=network-online.target

[Service]
User=$USER
EnvironmentFile=$ENV_FILE
ExecStart=/usr/bin/litestream replicate -config $LS_CONF
Restart=always
RestartSec=10
ReadWritePaths=$DATA
$SANDBOX

[Install]
WantedBy=multi-user.target
EOF
    for job in backup corridor; do
        what="$([[ $job == backup ]] && echo "Hourly backup of the data folder to object storage" \
                                   || echo "Pull the corridor 3D page's data from object storage")"
        cmd="$([[ $job == backup ]] && echo backup || echo corridor-pull)"
        sudo tee "/etc/systemd/system/dhaka-traffic-$job.service" >/dev/null <<EOF
[Unit]
Description=$what
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=$USER
WorkingDirectory=$APP
EnvironmentFile=$ENV_FILE
ExecStart=$APP/.venv/bin/python $APP/tools/objstore_sync.py $cmd
Nice=10
IOSchedulingClass=idle
ReadWritePaths=$DATA
$SANDBOX
EOF
    done
    sudo tee /etc/systemd/system/dhaka-traffic-backup.timer >/dev/null <<'EOF'
[Unit]
Description=Hourly backup of the data folder to object storage

[Timer]
OnCalendar=hourly
RandomizedDelaySec=10m
Persistent=true

[Install]
WantedBy=timers.target
EOF
    sudo tee /etc/systemd/system/dhaka-traffic-corridor.timer >/dev/null <<'EOF'
[Unit]
Description=Pull the corridor 3D page's data from object storage every 6 hours

[Timer]
OnBootSec=5m
OnUnitActiveSec=6h

[Install]
WantedBy=timers.target
EOF
    sudo systemctl daemon-reload
    sudo systemctl enable -q --now dhaka-traffic-litestream dhaka-traffic-backup.timer dhaka-traffic-corridor.timer
    sudo systemctl restart dhaka-traffic-litestream
    sudo systemctl start --no-block dhaka-traffic-corridor
    echo "bucket reachable?  sudo systemctl start dhaka-traffic-backup && journalctl -u dhaka-traffic-backup -n 5"
else
    echo
    echo "No S3_* settings in $ENV_FILE: no database copy, backup or corridor pull (see deploy/README.md \"Oracle Cloud\")."
fi

step "HTTPS (Caddy)"
SITES="$DOMAIN"
for n in $ALSO; do SITES="$SITES, $n"; done
{
    echo "# main: $DOMAIN"
    echo "# redirects: $REDIRECTS"
    echo "# also: $ALSO"
    echo "# trusted: $TRUSTED"
    if [[ -n "$TRUSTED" ]]; then
        # Only these addresses may tell Caddy who the visitor is; from anyone else X-Forwarded-For is replaced.
        printf '{\n\tservers {\n\t\ttrusted_proxies static %s\n\t}\n}\n\n' "$TRUSTED"
    fi
    cat <<EOF
$SITES {
	encode gzip
	header {
		Strict-Transport-Security "max-age=31536000; includeSubDomains"
		X-Content-Type-Options "nosniff"
		?Referrer-Policy "strict-origin-when-cross-origin"
		?X-Frame-Options "SAMEORIGIN"
		# pages of this site may embed each other (the dashboard shows /corridor in a frame); nobody else may
		?Content-Security-Policy "frame-ancestors 'self'"
		?Permissions-Policy "camera=(), microphone=(), geolocation=(), payment=()"
		-Server
	}
	reverse_proxy 127.0.0.1:8000 {
		# live view is an endless MJPEG stream and Explain progress is SSE: pass bytes through as they come
		flush_interval -1
	}
}
EOF
    if [[ -n "$REDIRECTS" ]]; then
        cat <<EOF

${REDIRECTS// /, } {
	redir https://$DOMAIN{uri} permanent
}
EOF
    fi
} | sudo tee /etc/caddy/Caddyfile >/dev/null
sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null 2>&1 \
    || { echo "the new Caddyfile does not validate:" >&2; sudo caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >&2; exit 1; }
sudo systemctl enable -q caddy
sudo systemctl reload caddy 2>/dev/null || sudo systemctl restart caddy

step "Waiting for the dashboard to start (loading PyTorch takes a while)"
code=""
for _ in $(seq 1 90); do
    code="$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/api/me || true)"
    [[ "$code" == "200" ]] && break
    sleep 2
done
if [[ "$code" != "200" ]]; then
    echo "The dashboard did not answer on :8000. Look at:  journalctl -u dhaka-traffic -n 50" >&2
    exit 1
fi

echo
echo "  Done.  https://$DOMAIN${ALSO:+   (also: $ALSO)}"
if [[ -n "$ADMIN_PASSWORD_NEW" ]]; then
    echo "  First login:  admin / $ADMIN_PASSWORD_NEW     (shown once; also in $ENV_FILE)"
fi
echo "  If the HTTPS page does not load yet: ports 80 and 443 must be open in the cloud firewall, and the name must"
echo "  point at this machine (or at its load balancer). Caddy's log:  journalctl -u caddy -n 30"
