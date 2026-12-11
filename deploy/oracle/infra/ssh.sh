#!/usr/bin/env bash
# SSH to the private web VM (trafficbd-web, no public IP) through the OCI Bastion: a port-forwarding session to the VM's
# port 22, used as an ssh ProxyCommand. Addresses come from ~/.oci/trafficbd-state.json (written by create.sh).
#
#   deploy/oracle/infra/ssh.sh                          interactive shell on the VM (user ubuntu)
#   deploy/oracle/infra/ssh.sh 'uname -m; df -h /'      run a command there
#   deploy/oracle/infra/ssh.sh --ssh-config             print a "Host trafficbd-web" block for ~/.ssh/config; then
#                                                       ./deploy/push.sh trafficbd-web   and   ssh trafficbd-web   work
#   rsync -e "$(deploy/oracle/infra/ssh.sh --rsync-e)" ... ubuntu@<vm-ip>:...   (without the config block)
#   deploy/oracle/infra/ssh.sh --proxy %h %p            the ProxyCommand itself (stdout is the SSH stream)
#   deploy/oracle/infra/ssh.sh --update-ip              put this machine's public IP on the bastion's allow list
#
# A session lasts 3 hours; it is reused while it has more than 10 minutes left (its OCID is cached in
# ~/.oci/trafficbd-bastion-session). The bastion only accepts clients from the allowed IP, so when this machine's public
# IP changes the allow list is updated first (that takes ~20 s).
set -euo pipefail

OCI="${OCI:-$HOME/.venvs/oci/bin/oci}"
export SUPPRESS_LABEL_WARNING=True OCI_CLI_SUPPRESS_FILE_PERMISSIONS_WARNING=True
STATE="$HOME/.oci/trafficbd-state.json"
CACHE="$HOME/.oci/trafficbd-bastion-session"
KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

log() { printf 'ssh.sh: %s\n' "$*" >&2; }      # never stdout: in --proxy mode stdout carries the SSH connection
die() { log "$*"; exit 1; }
[[ -f "$STATE" ]] || die "no $STATE: run deploy/oracle/infra/create.sh first"
[[ -f "$KEY" && -f "$KEY.pub" ]] || die "SSH key $KEY(.pub) not found"
st() { jq -r ".$1" "$STATE"; }
BASTION="$(st bastion)"; VM_IP="$(st vm_private_ip)"; REGION="$(st region)"; VM_USER="$(st vm_user)"
BASTION_HOST="host.bastion.$REGION.oci.oraclecloud.com"
q() { local out rc=0; out="$("$OCI" "$@" --raw-output 2>/dev/null)" || rc=$?; [[ "$out" == null ]] && out=""; printf '%s' "$out"; return $rc; }

# This machine's public address comes from a carrier-grade NAT pool (it changes between connections), so the allow list
# is the smallest network that covers several samples of it (never wider than a /24)
client_cidr() {
    local ips; ips="$(for _ in 1 2 3 4 5 6 7 8 9 10; do curl -fsS --max-time 5 https://checkip.amazonaws.com || true; done | tr -d ' ' | sort -u)"
    python3 - $ips <<'PY'
import ipaddress, sys
ips = [ipaddress.ip_address(x) for x in sys.argv[1:] if x.strip()]
if not ips:
    sys.exit("could not read this machine's public IP")
for prefix in range(32, 23, -1):
    net = ipaddress.ip_network(f"{ips[0]}/{prefix}", strict=False)
    if all(ip in net for ip in ips):
        print(net); break
else:
    print(ipaddress.ip_network(f"{ips[0]}/24", strict=False))
PY
}
in_cidr() { python3 -c 'import ipaddress,sys; sys.exit(0 if ipaddress.ip_address(sys.argv[1]) in ipaddress.ip_network(sys.argv[2]) else 1)' "$1" "$2"; }

update_ip() {   # make sure this machine's address pool is on the bastion's allow list
    local ip have want
    ip="$(curl -fsS --max-time 10 https://checkip.amazonaws.com | tr -d '[:space:]')"
    [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "could not read this machine's public IP"
    have="$(q bastion bastion get --bastion-id "$BASTION" --query 'join(`,`, data."client-cidr-block-allow-list")' || true)"
    if [[ -n "$have" && "$have" != *,* ]] && in_cidr "$ip" "$have" && [[ "${1:-}" != force ]]; then return; fi
    want="$(client_cidr)" || die "could not work out this machine's address range"
    if [[ "$have" != "$want" ]]; then
        log "bastion allow list ${have:-none} -> $want"
        "$OCI" bastion bastion update --bastion-id "$BASTION" --client-cidr-list "[\"$want\"]" --force >/dev/null 2>&1 || die "could not update the bastion"
        sleep 20
    fi
}

session() {   # prints a usable session OCID, creating one when needed
    local sid="" state created ttl now left
    [[ -f "$CACHE" ]] && sid="$(cat "$CACHE")"
    if [[ -n "$sid" ]]; then
        read -r state created ttl < <(q bastion session get --session-id "$sid" \
            --query 'join(` `, [data."lifecycle-state", data."time-created", to_string(data."session-ttl-in-seconds")])' || echo "GONE x 0")
        now="$(date +%s)"; left=$(( $(date -d "$created" +%s 2>/dev/null || echo 0) + ttl - now ))
        if [[ "$state" == ACTIVE ]] && (( left > 600 )); then printf '%s' "$sid"; return; fi
    fi
    update_ip
    log "opening a bastion session to $VM_IP:22 (about a minute)"
    sid="$(q bastion session create-port-forwarding --bastion-id "$BASTION" --ssh-public-key-file "$KEY.pub" \
        --target-private-ip "$VM_IP" --target-port 22 --session-ttl 10800 --display-name "ssh-$(date +%Y%m%d-%H%M%S)" \
        --query data.id)" || die "could not create a bastion session"
    for _ in $(seq 1 60); do
        state="$(q bastion session get --session-id "$sid" --query 'data."lifecycle-state"' || true)"
        [[ "$state" == ACTIVE ]] && break
        [[ "$state" == FAILED || "$state" == DELETED ]] && die "bastion session $state"
        sleep 3
    done
    [[ "$state" == ACTIVE ]] || die "bastion session did not become ACTIVE"
    ( umask 077; printf '%s' "$sid" > "$CACHE" )
    printf '%s' "$sid"
}

proxy_cmd() { printf '%q --proxy %%h %%p' "$SELF"; }
SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

case "${1:-}" in
    --proxy)
        [[ $# -eq 3 ]] || die "usage: $0 --proxy <host> <port>"
        sid="$(session)"
        exec ssh -i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 \
            -W "$2:$3" -p 22 "$sid@$BASTION_HOST" ;;
    --update-ip) update_ip force ;;
    --ssh-config)
        cat <<EOF
Host trafficbd-web
    HostName $VM_IP
    User $VM_USER
    IdentityFile $KEY
    IdentitiesOnly yes
    ProxyCommand $(proxy_cmd)
    ServerAliveInterval 30
EOF
        ;;
    # rsync splits -e on spaces and honours quotes but not backslashes
    --rsync-e) printf 'ssh -i %s -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o "ProxyCommand=%s --proxy %%h %%p"\n' "$KEY" "$SELF" ;;
    -h|--help) sed -n '2,20p' "$SELF" ;;
    *)
        session >/dev/null      # open (or reuse) the session here, so its progress shows before ssh starts
        exec ssh "${SSH_OPTS[@]}" -o "ProxyCommand=$(proxy_cmd)" "$VM_USER@$VM_IP" "$@" ;;
esac
