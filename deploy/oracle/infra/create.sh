#!/usr/bin/env bash
# trafficbd.me on Oracle Cloud: network, bastion, web VM, network load balancer, storage bucket, storage-only user,
# alerts and a zero-spend budget. Idempotent: every resource is looked up by name first and created only when it is
# missing; settings that can drift (route rules, NSG rules, bastion allow list, lifecycle rules) are put back to the
# values below. Every create is read back. Design and reasons: deploy/oracle/infra/README.md.
#
#   deploy/oracle/infra/create.sh            create / repair everything
#   ALERT_EMAIL=me@example.com deploy/oracle/infra/create.sh    (default: the email of the CLI's own IAM user)
#
# Needs: the OCI CLI (~/.venvs/oci/bin/oci, or OCI=...), ~/.oci/config with an API key for an administrator, jq, curl.
# Writes (outside the repository, mode 0600):
#   ~/.oci/trafficbd-state.json   OCIDs and addresses (no secrets)
#   ~/.oci/trafficbd-s3.env       the S3-compatible access key for the bucket (S3_ACCESS_KEY_ID / S3_SECRET_ACCESS_KEY)
# Only Always Free resources are created, so nothing here costs money after the trial ends.
set -euo pipefail

OCI="${OCI:-$HOME/.venvs/oci/bin/oci}"
export SUPPRESS_LABEL_WARNING=True OCI_CLI_SUPPRESS_FILE_PERMISSIONS_WARNING=True
CFG="$HOME/.oci/config"
STATE="$HOME/.oci/trafficbd-state.json"
S3ENV="$HOME/.oci/trafficbd-s3.env"
SSH_PUB="${SSH_PUB:-$HOME/.ssh/id_ed25519.pub}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- names (other scripts and the app depend on these)
COMP_NAME=trafficbd
VCN_NAME=trafficbd-vcn;   VCN_CIDR=10.20.0.0/16
PUB_NAME=lb-public;       PUB_CIDR=10.20.0.0/24
PRIV_NAME=app-private;    PRIV_CIDR=10.20.1.0/24
BASTION_NAME=trafficbd-bastion
VM_NAME=trafficbd-web
NLB_NAME=trafficbd-nlb
BUCKET=trafficbd-data
GROUP_NAME=trafficbd-storage
USER_NAME=trafficbd-storage-app
TOPIC_NAME=trafficbd-alerts
BUDGET_NAME=trafficbd-zero-spend
TAGS='{"project":"trafficbd","managed-by":"deploy/oracle/infra"}'

log() { printf '%s  %s\n' "$(TZ=Asia/Dhaka date +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }
need() { command -v "$1" >/dev/null || die "$1 is needed"; }
need jq; need curl; [[ -x "$OCI" ]] || die "OCI CLI not found at $OCI"
[[ -f "$SSH_PUB" ]] || die "SSH public key $SSH_PUB not found"

oci() { "$OCI" "$@"; }
# q <oci args...> --query ...: the raw result, "" when empty / null
q() {   # the CLI's error text (not its warnings) goes to stderr when a call fails
    local out rc=0 err; err="$(mktemp)"
    out="$("$OCI" "$@" --raw-output 2>"$err")" || rc=$?
    (( rc == 0 )) || grep -v -i -e warning -e '^$' "$err" | head -8 >&2 || true
    rm -f "$err"; [[ "$out" == "null" ]] && out=""; printf '%s' "$out"
}
retry() {   # retry <tries> <seconds> cmd...: for "compartment not found yet" and similar just-created races
    local n=$1 s=$2 i; shift 2
    for ((i = 1; i <= n; i++)); do "$@" && return 0; log "  (retry $i/$n in ${s}s)"; sleep "$s"; done
    return 1
}

TEN="$(awk -F= '/^tenancy=/{print $2; exit}' "$CFG")"
ME="$(awk -F= '/^user=/{print $2; exit}' "$CFG")"
REGION="$(awk -F= '/^region=/{print $2; exit}' "$CFG")"
NS="$(q os ns get --query data)"
AD="$(q iam availability-domain list --compartment-id "$TEN" --query 'data[0].name')"
[[ -n "$TEN" && -n "$NS" && -n "$AD" ]] || die "could not read tenancy / namespace / availability domain"
log "tenancy ok, region $REGION, namespace $NS, $AD"

# ======================================================================================== compartment
COMP="$(q iam compartment list --compartment-id "$TEN" --all --lifecycle-state ACTIVE --query "data[?name=='$COMP_NAME'].id | [0]")"
if [[ -z "$COMP" ]]; then
    log "creating compartment $COMP_NAME"
    COMP="$(q iam compartment create --compartment-id "$TEN" --name "$COMP_NAME" --freeform-tags "$TAGS" \
        --description "trafficbd.me web site: network, web VM, load balancer, storage" --wait-for-state ACTIVE --query data.id)"
    sleep 20   # new compartments take a moment to reach the other services
fi
[[ "$(q iam compartment get --compartment-id "$COMP" --query 'data."lifecycle-state"')" == ACTIVE ]] || die "compartment not ACTIVE"
log "compartment $COMP_NAME ACTIVE"

# ======================================================================================== network
VCN="$(q network vcn list --compartment-id "$COMP" --all --query "data[?\"display-name\"=='$VCN_NAME' && \"lifecycle-state\"!='TERMINATED'].id | [0]")"
if [[ -z "$VCN" ]]; then
    log "creating VCN $VCN_NAME $VCN_CIDR"
    VCN="$(retry 5 15 q network vcn create --compartment-id "$COMP" --cidr-blocks "[\"$VCN_CIDR\"]" --display-name "$VCN_NAME" \
        --dns-label trafficbd --freeform-tags "$TAGS" --wait-for-state AVAILABLE --query data.id)"
fi
[[ "$(q network vcn get --vcn-id "$VCN" --query 'data."cidr-block"')" == "$VCN_CIDR" ]] || die "VCN read-back failed"
log "VCN $VCN_NAME AVAILABLE ($VCN_CIDR)"

IGW="$(q network internet-gateway list --compartment-id "$COMP" --vcn-id "$VCN" --all --query "data[?\"display-name\"=='trafficbd-igw'].id | [0]")"
[[ -n "$IGW" ]] || { log "creating internet gateway"; IGW="$(q network internet-gateway create --compartment-id "$COMP" --vcn-id "$VCN" \
    --is-enabled true --display-name trafficbd-igw --freeform-tags "$TAGS" --wait-for-state AVAILABLE --query data.id)"; }
[[ "$(q network internet-gateway get --ig-id "$IGW" --query 'data."is-enabled"')" == true ]] || die "IGW read-back failed"
log "internet gateway ok"

NAT="$(q network nat-gateway list --compartment-id "$COMP" --vcn-id "$VCN" --all --query "data[?\"display-name\"=='trafficbd-nat'].id | [0]")"
[[ -n "$NAT" ]] || { log "creating NAT gateway"; NAT="$(q network nat-gateway create --compartment-id "$COMP" --vcn-id "$VCN" \
    --display-name trafficbd-nat --freeform-tags "$TAGS" --wait-for-state AVAILABLE --query data.id)"; }
[[ "$(q network nat-gateway get --nat-gateway-id "$NAT" --query 'data."lifecycle-state"')" == AVAILABLE ]] || die "NAT read-back failed"
log "NAT gateway ok ($(q network nat-gateway get --nat-gateway-id "$NAT" --query 'data."nat-ip"'))"

SVC="$(q network service list --all --query "data[?starts_with(\"cidr-block\", 'all-') && ends_with(\"cidr-block\", '-services-in-oracle-services-network')] | [0].id")"
SVC_CIDR="$(q network service get --service-id "$SVC" --query 'data."cidr-block"')"
SGW="$(q network service-gateway list --compartment-id "$COMP" --vcn-id "$VCN" --all --query "data[?\"display-name\"=='trafficbd-sgw'].id | [0]")"
[[ -n "$SGW" ]] || { log "creating service gateway ($SVC_CIDR)"; SGW="$(q network service-gateway create --compartment-id "$COMP" --vcn-id "$VCN" \
    --services "[{\"serviceId\":\"$SVC\"}]" --display-name trafficbd-sgw --freeform-tags "$TAGS" --wait-for-state AVAILABLE --query data.id)"; }
[[ "$(q network service-gateway get --service-gateway-id "$SGW" --query 'data."lifecycle-state"')" == AVAILABLE ]] || die "SGW read-back failed"
log "service gateway ok ($SVC_CIDR)"

# route tables (rules are put back every run)
route_table() {   # route_table <name> <rules-json>
    local name=$1 rules=$2 id
    id="$(q network route-table list --compartment-id "$COMP" --vcn-id "$VCN" --all --query "data[?\"display-name\"=='$name'].id | [0]")"
    if [[ -z "$id" ]]; then
        log "creating route table $name"
        id="$(q network route-table create --compartment-id "$COMP" --vcn-id "$VCN" --display-name "$name" --route-rules "$rules" \
            --freeform-tags "$TAGS" --wait-for-state AVAILABLE --query data.id)"
    else
        local have want
        have="$(oci network route-table get --rt-id "$id" | jq -cS '[.data."route-rules"[] | {destination, destinationType: ."destination-type", networkEntityId: ."network-entity-id"}] | sort_by(.destination)')"
        want="$(jq -cS 'sort_by(.destination)' <<<"$rules")"
        if [[ "$have" != "$want" ]]; then log "resetting rules of $name"; oci network route-table update --rt-id "$id" --route-rules "$rules" --force --wait-for-state AVAILABLE >/dev/null; fi
    fi
    printf '%s' "$id"
}
RT_PUB="$(route_table rt-public "[{\"destination\":\"0.0.0.0/0\",\"destinationType\":\"CIDR_BLOCK\",\"networkEntityId\":\"$IGW\"}]")"
RT_PRIV="$(route_table rt-private "[{\"destination\":\"0.0.0.0/0\",\"destinationType\":\"CIDR_BLOCK\",\"networkEntityId\":\"$NAT\"},{\"destination\":\"$SVC_CIDR\",\"destinationType\":\"SERVICE_CIDR_BLOCK\",\"networkEntityId\":\"$SGW\"}]")"
log "route tables ok: rt-public 0/0->IGW; rt-private 0/0->NAT, $SVC_CIDR->SGW"

# security lists: no TCP/UDP ingress at all (the NSGs below carry the real rules), only the ICMP that path-MTU discovery
# needs; all egress (stateful)
SL_INGRESS='[{"protocol":"1","source":"0.0.0.0/0","icmpOptions":{"type":3,"code":4},"isStateless":false},{"protocol":"1","source":"'"$VCN_CIDR"'","icmpOptions":{"type":3},"isStateless":false}]'
SL_EGRESS='[{"protocol":"all","destination":"0.0.0.0/0","isStateless":false}]'
security_list() {   # security_list <name>
    local name=$1 id
    id="$(q network security-list list --compartment-id "$COMP" --vcn-id "$VCN" --all --query "data[?\"display-name\"=='$name'].id | [0]")"
    if [[ -z "$id" ]]; then
        log "creating security list $name"
        id="$(q network security-list create --compartment-id "$COMP" --vcn-id "$VCN" --display-name "$name" --freeform-tags "$TAGS" \
            --ingress-security-rules "$SL_INGRESS" --egress-security-rules "$SL_EGRESS" --wait-for-state AVAILABLE --query data.id)"
    else
        oci network security-list update --security-list-id "$id" --ingress-security-rules "$SL_INGRESS" \
            --egress-security-rules "$SL_EGRESS" --force --wait-for-state AVAILABLE >/dev/null
    fi
    printf '%s' "$id"
}
SL_PUB="$(security_list sl-public)"; SL_PRIV="$(security_list sl-private)"
[[ "$(q network security-list get --security-list-id "$SL_PRIV" --query 'length(data."ingress-security-rules"[?protocol==`"6"` || protocol==`"17"`])')" == 0 ]] || die "security list has TCP/UDP ingress"
log "security lists ok (ICMP path-MTU only)"
# the VCN's own default security list (no subnet uses it) gets the same rules, so no future subnet inherits the
# "SSH from anywhere" rule Oracle puts in every new default list
DSL="$(q network vcn get --vcn-id "$VCN" --query 'data."default-security-list-id"')"
oci network security-list update --security-list-id "$DSL" --ingress-security-rules "$SL_INGRESS" \
    --egress-security-rules "$SL_EGRESS" --force --wait-for-state AVAILABLE >/dev/null

subnet() {   # subnet <name> <cidr> <dns-label> <route-table> <security-list> <prohibit-public-ip true|false>
    local id
    id="$(q network subnet list --compartment-id "$COMP" --vcn-id "$VCN" --all --query "data[?\"display-name\"=='$1' && \"lifecycle-state\"!='TERMINATED'].id | [0]")"
    if [[ -z "$id" ]]; then
        log "creating subnet $1 $2"
        local extra=()
        [[ $6 == true ]] && extra=(--prohibit-public-ip-on-vnic true --prohibit-internet-ingress true)
        id="$(q network subnet create --compartment-id "$COMP" --vcn-id "$VCN" --display-name "$1" --cidr-block "$2" --dns-label "$3" \
            --route-table-id "$4" --security-list-ids "[\"$5\"]" "${extra[@]}" --freeform-tags "$TAGS" --wait-for-state AVAILABLE --query data.id)"
    fi
    printf '%s' "$id"
}
SUB_PUB="$(subnet "$PUB_NAME" "$PUB_CIDR" lbpub "$RT_PUB" "$SL_PUB" false)"
SUB_PRIV="$(subnet "$PRIV_NAME" "$PRIV_CIDR" app "$RT_PRIV" "$SL_PRIV" true)"
[[ "$(q network subnet get --subnet-id "$SUB_PRIV" --query 'data."prohibit-public-ip-on-vnic"')" == true ]] || die "app-private allows public IPs"
log "subnets ok: $PUB_NAME $PUB_CIDR, $PRIV_NAME $PRIV_CIDR (no public IPs)"

nsg() {   # nsg <name>
    local id
    id="$(q network nsg list --compartment-id "$COMP" --vcn-id "$VCN" --all --query "data[?\"display-name\"=='$1' && \"lifecycle-state\"!='TERMINATED'].id | [0]")"
    [[ -n "$id" ]] || { log "creating NSG $1"; id="$(q network nsg create --compartment-id "$COMP" --vcn-id "$VCN" --display-name "$1" \
        --freeform-tags "$TAGS" --wait-for-state AVAILABLE --query data.id)"; }
    printf '%s' "$id"
}
NSG_LB="$(nsg nsg-lb)"; NSG_APP="$(nsg nsg-app)"
nsg_rules() {   # nsg_rules <nsg-id> <rules-json>: make the NSG hold exactly these rules
    local id=$1 want=$2 have canon='[.[] | {direction, protocol, source: (.source // null), destination: (.destination // null), tcp: (."tcp-options"."destination-port-range" // ."tcpOptions".destinationPortRange // null)}] | sort_by(.direction, .protocol, .source, .destination, (.tcp.min // 0))'
    local raw; raw="$(oci network nsg rules list --nsg-id "$id" --all)"; [[ -n "$raw" ]] || raw='{"data":[]}'   # empty NSG: no output
    have="$(jq -cS ".data // [] | $canon" <<<"$raw")"
    if [[ "$have" != "$(jq -cS "$canon" <<<"$want")" ]]; then
        local old; old="$(jq -c '[.data // [] | .[].id]' <<<"$raw")"
        if [[ "$old" != "[]" ]]; then oci network nsg rules remove --nsg-id "$id" --security-rule-ids "$old" >/dev/null; fi
        oci network nsg rules add --nsg-id "$id" --security-rules "$want" >/dev/null
        log "  rules of $(q network nsg get --nsg-id "$id" --query 'data."display-name"') set"
    fi
}
tcp_in() { printf '{"direction":"INGRESS","protocol":"6","source":"%s","sourceType":"%s","isStateless":false,"description":"%s","tcpOptions":{"destinationPortRange":{"min":%s,"max":%s}}}' "$1" "$2" "$3" "$4" "$4"; }
tcp_out() { printf '{"direction":"EGRESS","protocol":"6","destination":"%s","destinationType":"%s","isStateless":false,"description":"%s","tcpOptions":{"destinationPortRange":{"min":%s,"max":%s}}}' "$1" "$2" "$3" "$4" "$4"; }

# ======================================================================================== bastion
# this machine's public address comes from a carrier-grade NAT pool and changes between connections, so the bastion
# allows the smallest network covering several samples of it (never wider than a /24); a session still needs our SSH key
CLIENT_CIDR="$(for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do curl -fsS --max-time 5 https://checkip.amazonaws.com || true; done | tr -d ' ' | sort -u | python3 -c '
import ipaddress, sys
ips = [ipaddress.ip_address(x.strip()) for x in sys.stdin if x.strip()]
if not ips: sys.exit(1)
for prefix in range(32, 23, -1):
    net = ipaddress.ip_network(f"{ips[0]}/{prefix}", strict=False)
    if all(ip in net for ip in ips): print(net); break
else: print(ipaddress.ip_network(f"{ips[0]}/24", strict=False))')" || die "could not read this machine's public IP"
BASTION="$(q bastion bastion list --compartment-id "$COMP" --all --query "data[?name=='$BASTION_NAME' && \"lifecycle-state\"!='DELETED'].id | [0]")"
if [[ -z "$BASTION" ]]; then
    log "creating bastion $BASTION_NAME (allow $CLIENT_CIDR)"
    retry 3 20 oci bastion bastion create --bastion-type STANDARD --compartment-id "$COMP" --target-subnet-id "$SUB_PRIV" \
        --name "$BASTION_NAME" --client-cidr-list "[\"$CLIENT_CIDR\"]" --max-session-ttl 10800 --freeform-tags "$TAGS" >/dev/null
    for _ in $(seq 1 60); do
        BASTION="$(q bastion bastion list --compartment-id "$COMP" --all --query "data[?name=='$BASTION_NAME' && \"lifecycle-state\"!='DELETED'].id | [0]")"
        [[ -n "$BASTION" && "$(q bastion bastion get --bastion-id "$BASTION" --query 'data."lifecycle-state"')" == ACTIVE ]] && break
        sleep 10
    done
fi
[[ "$(q bastion bastion get --bastion-id "$BASTION" --query 'data."lifecycle-state"')" == ACTIVE ]] || die "bastion not ACTIVE"
# a wider existing range that still covers this machine's is kept (an earlier run may have seen more of the pool)
HAVE_CIDR="$(q bastion bastion get --bastion-id "$BASTION" --query 'join(`,`, data."client-cidr-block-allow-list")')"
covers() { python3 -c 'import ipaddress,sys; a=ipaddress.ip_network(sys.argv[1]); b=ipaddress.ip_network(sys.argv[2]); sys.exit(0 if b.subnet_of(a) else 1)' "$1" "$2" 2>/dev/null; }
if [[ -z "$HAVE_CIDR" || "$HAVE_CIDR" == *,* ]] || ! covers "$HAVE_CIDR" "$CLIENT_CIDR"; then
    log "bastion allow list ${HAVE_CIDR:-none} -> $CLIENT_CIDR"
    oci bastion bastion update --bastion-id "$BASTION" --client-cidr-list "[\"$CLIENT_CIDR\"]" --force >/dev/null; sleep 15
    HAVE_CIDR="$CLIENT_CIDR"
fi
BASTION_IP="$(q bastion bastion get --bastion-id "$BASTION" --query 'data."private-endpoint-ip-address"')"
log "bastion ACTIVE, private endpoint $BASTION_IP, clients $HAVE_CIDR"

# NSG rules: the load balancer takes 80/443 from anywhere and sends them to the app NSG; the app takes 80/443 from
# anywhere (the NLB keeps the client's source address; the VM has no public IP, so only the NLB reaches it) and SSH only
# from the bastion's private endpoint
nsg_rules "$NSG_LB" "[$(tcp_in 0.0.0.0/0 CIDR_BLOCK 'web clients' 80),$(tcp_in 0.0.0.0/0 CIDR_BLOCK 'web clients' 443),$(tcp_out "$NSG_APP" NETWORK_SECURITY_GROUP 'to web VM' 80),$(tcp_out "$NSG_APP" NETWORK_SECURITY_GROUP 'to web VM' 443)]"
nsg_rules "$NSG_APP" "[$(tcp_in 0.0.0.0/0 CIDR_BLOCK 'web via NLB (source preserved)' 80),$(tcp_in 0.0.0.0/0 CIDR_BLOCK 'web via NLB (source preserved)' 443),$(tcp_in "$BASTION_IP/32" CIDR_BLOCK 'SSH from the bastion only' 22),{\"direction\":\"EGRESS\",\"protocol\":\"all\",\"destination\":\"0.0.0.0/0\",\"destinationType\":\"CIDR_BLOCK\",\"isStateless\":false,\"description\":\"updates, APIs, object storage\"}]"
log "NSGs ok: nsg-lb 80/443 in; nsg-app 80/443 in, 22 from $BASTION_IP/32 only"

# SKIP_VM=1: everything except the web VM and the load balancer in front of it (Arm capacity is often short in this
# region; run again without it, e.g. from deploy/oracle/infra/wait_for_vm.sh, once a VM can be had)
if [[ "${SKIP_VM:-0}" == 1 ]]; then
    VM=""; VM_IP=""; NLB=""; NLB_IP=""; RIP=""
    log "SKIP_VM=1: web VM and load balancer skipped"
else
# ======================================================================================== web VM
VM="$(q compute instance list --compartment-id "$COMP" --all --query "data[?\"display-name\"=='$VM_NAME' && \"lifecycle-state\"!='TERMINATED' && \"lifecycle-state\"!='TERMINATING'].id | [0]")"
if [[ -z "$VM" ]]; then
    IMG="$(q compute image list --compartment-id "$TEN" --operating-system "Canonical Ubuntu" --operating-system-version 24.04 \
        --shape VM.Standard.A1.Flex --sort-by TIMECREATED --sort-order DESC --all --query 'data[0].id')"
    [[ -n "$IMG" ]] || die "no Ubuntu 24.04 aarch64 image"
    log "launching $VM_NAME on $(q compute image get --image-id "$IMG" --query 'data."display-name"')"
    tries=0; deadline=$(( $(date +%s) + ${CAPACITY_WAIT_S:-2700} ))
    while :; do
        for shape in '{"ocpus":2,"memoryInGBs":12}' '{"ocpus":1,"memoryInGBs":6}' '{"ocpus":4,"memoryInGBs":24}'; do
            tries=$((tries + 1))
            errf="$(mktemp)"; rc=0
            VM="$("$OCI" compute instance launch --no-retry --compartment-id "$COMP" --availability-domain "$AD" --display-name "$VM_NAME" \
                --shape VM.Standard.A1.Flex --shape-config "$shape" --image-id "$IMG" --boot-volume-size-in-gbs 60 \
                --subnet-id "$SUB_PRIV" --assign-public-ip false --nsg-ids "[\"$NSG_APP\"]" --hostname-label web \
                --ssh-authorized-keys-file "$SSH_PUB" --user-data-file "$HERE/cloud-init.yaml" \
                --agent-config '{"isMonitoringDisabled":false,"isManagementDisabled":false,"pluginsConfig":[{"name":"Bastion","desiredState":"ENABLED"},{"name":"Compute Instance Monitoring","desiredState":"ENABLED"}]}' \
                --instance-options '{"areLegacyImdsEndpointsDisabled":true}' --freeform-tags "$TAGS" \
                --wait-for-state RUNNING --max-wait-seconds 1200 --query data.id --raw-output 2>"$errf")" || rc=$?
            if (( rc == 0 )) && [[ -n "$VM" ]]; then rm -f "$errf"; log "  launched with $shape"; break 2; fi
            # a launch that was accepted but did not reach RUNNING in time must be adopted, not launched again
            VM="$(q compute instance list --compartment-id "$COMP" --all --query "data[?\"display-name\"=='$VM_NAME' && \"lifecycle-state\"!='TERMINATED' && \"lifecycle-state\"!='TERMINATING'].id | [0]")"
            if [[ -n "$VM" ]]; then rm -f "$errf"; log "  instance exists ($shape), waiting for RUNNING"
                oci compute instance get --instance-id "$VM" --wait-for-state RUNNING --max-wait-seconds 1200 >/dev/null; break 2; fi
            if grep -qi "capacity" "$errf"; then log "  out of host capacity for $shape (try $tries)"; rm -f "$errf"; sleep 60
            elif grep -qi -e TooManyRequests -e '"status": 429' "$errf"; then
                # the tenancy's API rate limit (A1 launches are throttled hard): wait it out, do not hammer
                log "  rate-limited by Oracle (429) on try $tries; waiting 3 minutes"; rm -f "$errf"; sleep 180
            else grep -E '"(code|message|status)"' "$errf" >&2 || tail -6 "$errf" >&2; rm -f "$errf"; die "launch failed (not a capacity or rate-limit error)"; fi
            (( $(date +%s) < deadline )) || die "no A1 VM after ${CAPACITY_WAIT_S:-2700}s; nothing paid was tried"
        done
        (( $(date +%s) < deadline )) || die "no A1 capacity after ${CAPACITY_WAIT_S:-2700}s; nothing paid was tried"
    done
fi
[[ "$(q compute instance get --instance-id "$VM" --query 'data."lifecycle-state"')" == RUNNING ]] || die "VM not RUNNING"
VNIC="$(q compute vnic-attachment list --compartment-id "$COMP" --instance-id "$VM" --all --query 'data[0]."vnic-id"')"
VM_IP="$(q network vnic get --vnic-id "$VNIC" --query 'data."private-ip"')"
[[ -z "$(q network vnic get --vnic-id "$VNIC" --query 'data."public-ip"')" ]] || die "VM has a public IP"
log "VM $VM_NAME RUNNING: $(q compute instance get --instance-id "$VM" --query 'join(`/`, [to_string(data."shape-config".ocpus), to_string(data."shape-config"."memory-in-gbs")])') OCPU/GB, private $VM_IP, no public IP"

# ======================================================================================== network load balancer
RIP="$(q network public-ip list --scope REGION --lifetime RESERVED --compartment-id "$COMP" --all --query "data[?\"display-name\"=='trafficbd-nlb-ip'].id | [0]")"
[[ -n "$RIP" ]] || { log "reserving a public IP for the NLB"; RIP="$(q network public-ip create --compartment-id "$COMP" --lifetime RESERVED \
    --display-name trafficbd-nlb-ip --freeform-tags "$TAGS" --wait-for-state AVAILABLE --query data.id)"; }
NLB_IP="$(q network public-ip get --public-ip-id "$RIP" --query 'data."ip-address"')"
NLB="$(q nlb network-load-balancer list --compartment-id "$COMP" --all --query "data.items[?\"display-name\"=='$NLB_NAME' && \"lifecycle-state\"!='DELETED'].id | [0]")"
if [[ -z "$NLB" ]]; then
    log "creating NLB $NLB_NAME on $NLB_IP"
    oci nlb network-load-balancer create --compartment-id "$COMP" --display-name "$NLB_NAME" --subnet-id "$SUB_PUB" --is-private false \
        --network-security-group-ids "[\"$NSG_LB\"]" --reserved-ips "[{\"id\":\"$RIP\"}]" --freeform-tags "$TAGS" >/dev/null
    for _ in $(seq 1 90); do
        NLB="$(q nlb network-load-balancer list --compartment-id "$COMP" --all --query "data.items[?\"display-name\"=='$NLB_NAME' && \"lifecycle-state\"!='DELETED'].id | [0]")"
        [[ -n "$NLB" && "$(q nlb network-load-balancer get --network-load-balancer-id "$NLB" --query 'data."lifecycle-state"')" == ACTIVE ]] && break
        sleep 10
    done
fi
[[ "$(q nlb network-load-balancer get --network-load-balancer-id "$NLB" --query 'data."lifecycle-state"')" == ACTIVE ]] || die "NLB not ACTIVE"
nlb_wait() { for _ in $(seq 1 60); do [[ "$(q nlb network-load-balancer get --network-load-balancer-id "$NLB" --query 'data."lifecycle-state"')" == ACTIVE ]] && return 0; sleep 5; done; return 1; }
for port in 80 443; do
    bs=$([[ $port == 80 ]] && echo bs-http || echo bs-https); ln=$([[ $port == 80 ]] && echo http || echo https)
    if [[ -z "$(q nlb backend-set get --network-load-balancer-id "$NLB" --backend-set-name "$bs" --query data.name)" ]]; then
        log "creating backend set $bs (port $port, source IP preserved, TCP health check on 443)"
        nlb_wait; oci nlb backend-set create --network-load-balancer-id "$NLB" --name "$bs" --policy FIVE_TUPLE --is-preserve-source true \
            --health-checker '{"protocol":"TCP","port":443,"intervalInMillis":10000,"timeoutInMillis":3000,"retries":3}' \
            --backends "[{\"ipAddress\":\"$VM_IP\",\"port\":$port,\"weight\":1}]" --wait-for-state SUCCEEDED --wait-for-state FAILED >/dev/null
    fi
    [[ "$(q nlb backend-set get --network-load-balancer-id "$NLB" --backend-set-name "$bs" --query 'data.backends[0]."ip-address"')" == "$VM_IP" ]] || die "$bs backend read-back failed"
    if [[ -z "$(q nlb listener get --network-load-balancer-id "$NLB" --listener-name "$ln" --query data.name)" ]]; then
        log "creating listener $ln TCP $port -> $bs"
        nlb_wait; oci nlb listener create --network-load-balancer-id "$NLB" --name "$ln" --default-backend-set-name "$bs" --port "$port" \
            --protocol TCP --wait-for-state SUCCEEDED --wait-for-state FAILED >/dev/null
    fi
    [[ "$(q nlb listener get --network-load-balancer-id "$NLB" --listener-name "$ln" --query 'data.port')" == "$port" ]] || die "listener $ln read-back failed"
done
log "NLB ACTIVE on $NLB_IP: TCP 80 -> $VM_IP:80, TCP 443 -> $VM_IP:443 (backends turn healthy once the site listens on 443)"

fi

# ======================================================================================== object storage
if [[ -z "$(q os bucket get --bucket-name "$BUCKET" --query data.name)" ]]; then
    log "creating bucket $BUCKET (private, versioned)"
    oci os bucket create --compartment-id "$COMP" --name "$BUCKET" --public-access-type NoPublicAccess --versioning Enabled \
        --storage-tier Standard --freeform-tags "$TAGS" >/dev/null
fi
bk="$(oci os bucket get --bucket-name "$BUCKET")"
[[ "$(jq -r '.data."public-access-type"' <<<"$bk")" == NoPublicAccess && "$(jq -r '.data.versioning' <<<"$bk")" == Enabled \
   && "$(jq -r '.data."compartment-id"' <<<"$bk")" == "$COMP" ]] || die "bucket read-back failed"
# lifecycle rules run as the Object Storage service, which needs this permission in the compartment
policy() {   # policy <name> <description> <statements-json>
    local id; id="$(q iam policy list --compartment-id "$COMP" --all --query "data[?name=='$1'].id | [0]")"
    if [[ -z "$id" ]]; then
        log "creating policy $1"
        id="$(retry 3 15 q iam policy create --compartment-id "$COMP" --name "$1" --description "$2" --statements "$3" --freeform-tags "$TAGS" --query data.id)"
    elif [[ "$(oci iam policy get --policy-id "$id" | jq -cS '.data.statements | sort')" != "$(jq -cS 'sort' <<<"$3")" ]]; then
        log "resetting statements of policy $1"
        oci iam policy update --policy-id "$id" --statements "$3" --version-date "" --description "$2" --force >/dev/null   # the CLI wants both
    fi
    printf '%s' "$id"
}
POL_OS="$(policy trafficbd-objectstorage-lifecycle "Lets Object Storage run the lifecycle rules of bucket $BUCKET" \
    "[\"Allow service objectstorage-$REGION to manage object-family in compartment $COMP_NAME\"]")"
sleep 5
LIFECYCLE='[{"name":"delete-old-versions","action":"DELETE","target":"previous-object-versions","timeAmount":30,"timeUnit":"DAYS","isEnabled":true},{"name":"abort-stale-multipart","action":"ABORT","target":"multipart-uploads","timeAmount":1,"timeUnit":"DAYS","isEnabled":true}]'
have_lc="$(oci os object-lifecycle-policy get --bucket-name "$BUCKET" 2>/dev/null | jq -cS '[.data.items[] | {name, action, target, timeAmount: ."time-amount", timeUnit: ."time-unit", isEnabled: ."is-enabled"}] | sort_by(.name)' || echo '[]')"
if [[ "$have_lc" != "$(jq -cS 'sort_by(.name)' <<<"$LIFECYCLE")" ]]; then
    log "setting lifecycle rules"
    retry 4 20 oci os object-lifecycle-policy put --bucket-name "$BUCKET" --items "$LIFECYCLE" --force >/dev/null
fi
[[ "$(q os object-lifecycle-policy get --bucket-name "$BUCKET" --query 'length(data.items)')" == 2 ]] || die "lifecycle read-back failed"
log "bucket $BUCKET ok: private, versioned, old versions deleted after 30 days, stale multipart uploads after 1 day"

# ======================================================================================== storage-only user + S3 key
GROUP="$(q iam group list --compartment-id "$TEN" --all --query "data[?name=='$GROUP_NAME'].id | [0]")"
[[ -n "$GROUP" ]] || { log "creating group $GROUP_NAME"; GROUP="$(q iam group create --compartment-id "$TEN" --name "$GROUP_NAME" \
    --description "trafficbd.me web server: S3-compatible access to bucket $BUCKET only" --freeform-tags "$TAGS" --query data.id)"; }
SUSER="$(q iam user list --compartment-id "$TEN" --all --query "data[?name=='$USER_NAME'].id | [0]")"
[[ -n "$SUSER" ]] || { log "creating user $USER_NAME"; SUSER="$(q iam user create --compartment-id "$TEN" --name "$USER_NAME" \
    --description "Service user for the trafficbd.me web server: S3-compatible access to bucket $BUCKET only. No console, no API keys." \
    --freeform-tags "$TAGS" --query data.id)"; }
[[ -n "$GROUP" && -n "$SUSER" ]] || die "group / user creation failed"
oci iam user update-user-capabilities --user-id "$SUSER" --can-use-api-keys false --can-use-auth-tokens false \
    --can-use-console-password false --can-use-customer-secret-keys true --can-use-smtp-credentials false \
    --can-use-db-credentials false --can-use-o-auth2-client-credentials false >/dev/null
[[ -n "$(q iam user list-groups --compartment-id "$TEN" --user-id "$SUSER" --all --query "data[?id=='$GROUP'].id | [0]" 2>/dev/null || true)" ]] || \
    [[ -n "$(q iam group list-users --group-id "$GROUP" --all --query "data[?id=='$SUSER'].id | [0]" 2>/dev/null || true)" ]] || \
    { log "adding $USER_NAME to $GROUP_NAME"; oci iam group add-user --group-id "$GROUP" --user-id "$SUSER" >/dev/null; }
caps="$(oci iam user get --user-id "$SUSER" | jq -c '.data.capabilities | [."can-use-api-keys", ."can-use-console-password", ."can-use-auth-tokens", ."can-use-customer-secret-keys"]')"
[[ "$caps" == '[false,false,false,true]' ]] || die "user capabilities read-back: $caps"
nkeys="$(q iam user api-key list --user-id "$SUSER" --query 'length(data)')"   # the CLI prints nothing for an empty list
[[ "${nkeys:-0}" == 0 ]] || die "$USER_NAME has $nkeys API signing key(s)"
# objects only, and no OBJECT_VERSION_DELETE: a deletion leaves a delete marker, the versions stay for 30 days
POL_ST="$(policy trafficbd-storage-policy "Group $GROUP_NAME: bucket $BUCKET only, no version deletes" \
    "[\"Allow group $GROUP_NAME to read buckets in compartment $COMP_NAME where target.bucket.name='$BUCKET'\",\"Allow group $GROUP_NAME to {OBJECT_INSPECT, OBJECT_READ, OBJECT_CREATE, OBJECT_OVERWRITE, OBJECT_DELETE} in compartment $COMP_NAME where target.bucket.name='$BUCKET'\"]")"
log "user $USER_NAME ok: in $GROUP_NAME, customer secret keys only, policy limited to bucket $BUCKET"

# the S3 key: kept only in $S3ENV (0600); a new one is made only when that file is missing or its key no longer exists
KEYID=""
[[ -f "$S3ENV" ]] && KEYID="$(sed -n 's/^S3_ACCESS_KEY_ID=//p' "$S3ENV")"
if [[ -z "$KEYID" || -z "$(q iam customer-secret-key list --user-id "$SUSER" --query "data[?id=='$KEYID' && \"lifecycle-state\"=='ACTIVE'].id | [0]")" ]]; then
    # at most two keys per user: drop stale ones (this user is ours alone) before making the new one
    for old in $(q iam customer-secret-key list --user-id "$SUSER" --query 'join(` `, data[].id)'); do
        log "deleting stale S3 key ${old:0:8}…"; oci iam customer-secret-key delete --user-id "$SUSER" --customer-secret-key-id "$old" --force >/dev/null
    done
    log "creating the S3 access key (written to $S3ENV only)"
    ( umask 077
      oci iam customer-secret-key create --user-id "$SUSER" --display-name "trafficbd-web $(date +%F)" \
        | jq -r --arg ns "$NS" --arg region "$REGION" --arg bucket "$BUCKET" '"# trafficbd.me web server: S3-compatible access to bucket \($bucket) only (deploy/oracle/infra/create.sh)\nS3_ENDPOINT=https://\($ns).compat.objectstorage.\($region).oraclecloud.com\nS3_REGION=\($region)\nS3_BUCKET=\($bucket)\nS3_ACCESS_KEY_ID=\(.data.id)\nS3_SECRET_ACCESS_KEY=\(.data.key)"' \
        > "$S3ENV.tmp" && mv "$S3ENV.tmp" "$S3ENV" )
    chmod 600 "$S3ENV"
    KEYID="$(sed -n 's/^S3_ACCESS_KEY_ID=//p' "$S3ENV")"
fi
[[ -n "$KEYID" && "$(stat -c %a "$S3ENV")" == 600 && -n "$(sed -n 's/^S3_SECRET_ACCESS_KEY=\(.\{20,\}\)$/x/p' "$S3ENV")" ]] || die "S3 env file read-back failed"
log "S3 key ${KEYID:0:8}… ACTIVE, secret in $S3ENV (0600)"

# ======================================================================================== alerts
EMAIL="${ALERT_EMAIL:-$(q iam user get --user-id "$ME" --query data.email)}"
[[ "$EMAIL" == *@* ]] || die "no alert email"
TOPIC="$(q ons topic list --compartment-id "$COMP" --all --query "data[?name=='$TOPIC_NAME'].\"topic-id\" | [0]")"
[[ -n "$TOPIC" ]] || { log "creating notification topic $TOPIC_NAME"; TOPIC="$(retry 3 15 q ons topic create --compartment-id "$COMP" --name "$TOPIC_NAME" \
    --description "trafficbd.me: site down or unhealthy" --freeform-tags "$TAGS" --query 'data."topic-id"')"; }
for _ in $(seq 1 30); do [[ "$(q ons topic get --topic-id "$TOPIC" --query 'data."lifecycle-state"')" == ACTIVE ]] && break; sleep 5; done
SUB="$(q ons subscription list --compartment-id "$COMP" --topic-id "$TOPIC" --all --query "data[?endpoint=='$EMAIL' && \"lifecycle-state\"!='DELETED'].id | [0]")"
[[ -n "$SUB" ]] || { log "subscribing the alert email (Oracle sends a confirmation mail)"; SUB="$(q ons subscription create --compartment-id "$COMP" \
    --topic-id "$TOPIC" --protocol EMAIL --subscription-endpoint "$EMAIL" --freeform-tags "$TAGS" --query data.id)"; }
SUB_STATE="$(q ons subscription get --subscription-id "$SUB" --query 'data."lifecycle-state"')"
log "topic $TOPIC_NAME ACTIVE; email subscription $SUB_STATE"

alarm() {   # alarm <name> <namespace> <query> <enabled> <body>
    local id; id="$(q monitoring alarm list --compartment-id "$COMP" --all --query "data[?\"display-name\"=='$1'].id | [0]")"
    if [[ -z "$id" ]]; then
        log "creating alarm $1"
        id="$(q monitoring alarm create --compartment-id "$COMP" --metric-compartment-id "$COMP" --namespace "$2" --query-text "$3" \
            --display-name "$1" --severity CRITICAL --destinations "[\"$TOPIC\"]" --is-enabled "$4" --pending-duration PT5M \
            --repeat-notification-duration PT4H --body "$5" --message-format ONS_OPTIMIZED --freeform-tags "$TAGS" --query data.id)"
    else
        oci monitoring alarm update --alarm-id "$id" --query-text "$3" --destinations "[\"$TOPIC\"]" --pending-duration PT5M --body "$5" --force >/dev/null
    fi
    printf '%s' "$id"
}
# the NLB's "unhealthy backends" metric, by its real name (metrics appear a few minutes after the NLB starts)
NLB_METRIC="$(q monitoring metric list --compartment-id "$COMP" --namespace oci_nlb --all --query "data[?contains(name, 'nhealthy')].name | [0]")"
if [[ -z "$NLB_METRIC" ]]; then NLB_METRIC=UnHealthyBackendServers; log "  (no oci_nlb metrics yet; using $NLB_METRIC, re-run later to check)"; fi
# the NLB alarm starts disabled: the backends are unhealthy until the site is deployed (alarms.sh on turns it on)
ALARM_NLB=""; ALARM_VM=""
[[ -n "$NLB" ]] && ALARM_NLB="$(alarm trafficbd-nlb-unhealthy oci_nlb "$NLB_METRIC[1m]{resourceId = \"$NLB\"}.max() > 0" false \
    "trafficbd.me: the load balancer has had no healthy web server for 5 minutes. Check the VM (deploy/oracle/infra/ssh.sh) and the dhaka-traffic / caddy services.")"
[[ -n "$VM" ]] && ALARM_VM="$(alarm trafficbd-vm-down oci_computeagent "CpuUtilization[1m]{resourceId = \"$VM\"}.absent(5m)" true \
    "trafficbd.me: the web VM $VM_NAME has sent no metrics for 5 minutes (stopped, hung or out of memory).")"
if [[ -n "$ALARM_NLB" && -n "$ALARM_VM" ]]; then
    log "alarms ok: trafficbd-nlb-unhealthy ($(q monitoring alarm get --alarm-id "$ALARM_NLB" --query 'data."is-enabled"')), trafficbd-vm-down ($(q monitoring alarm get --alarm-id "$ALARM_VM" --query 'data."is-enabled"'))"
else log "alarms: skipped until the VM and load balancer exist"; fi

# zero-spend budget on the whole tenancy: everything here is Always Free, so any actual spend is a mistake worth a mail
BUDGET="$(q budgets budget budget list --compartment-id "$TEN" --all --query "data[?\"display-name\"=='$BUDGET_NAME'].id | [0]")"
[[ -n "$BUDGET" ]] || { log "creating budget $BUDGET_NAME"; BUDGET="$(q budgets budget budget create --compartment-id "$TEN" --amount 1 \
    --reset-period MONTHLY --target-type COMPARTMENT --targets "[\"$TEN\"]" --display-name "$BUDGET_NAME" \
    --description "trafficbd.me runs on Always Free only: any actual spend is a mistake" --freeform-tags "$TAGS" --query data.id)"; }
RULE="$(q budgets budget alert-rule list --budget-id "$BUDGET" --all --query "data[?\"display-name\"=='any-actual-spend'].id | [0]")"
[[ -n "$RULE" ]] || { log "adding the any-spend alert"; RULE="$(q budgets budget alert-rule create --budget-id "$BUDGET" --type ACTUAL --threshold 1 \
    --threshold-type PERCENTAGE --recipients "$EMAIL" --display-name any-actual-spend \
    --message "Oracle Cloud is charging money (trafficbd.me should be Always Free only). Check Billing > Cost Analysis." --query data.id)"; }
log "budget $BUDGET_NAME: $(q budgets budget budget get --budget-id "$BUDGET" --query 'data.amount') per month, alert at 1% actual spend"

# ======================================================================================== state
( umask 077
  jq -n --arg tenancy "$TEN" --arg region "$REGION" --arg namespace "$NS" --arg ad "$AD" --arg compartment "$COMP" \
    --arg vcn "$VCN" --arg subnet_public "$SUB_PUB" --arg subnet_private "$SUB_PRIV" --arg nsg_lb "$NSG_LB" --arg nsg_app "$NSG_APP" \
    --arg igw "$IGW" --arg nat "$NAT" --arg sgw "$SGW" --arg bastion "$BASTION" --arg bastion_ip "$BASTION_IP" \
    --arg vm "$VM" --arg vm_private_ip "$VM_IP" --arg nlb "$NLB" --arg nlb_ip "$NLB_IP" --arg reserved_ip "$RIP" \
    --arg bucket "$BUCKET" --arg s3_endpoint "https://$NS.compat.objectstorage.$REGION.oraclecloud.com" \
    --arg storage_user "$SUSER" --arg storage_group "$GROUP" --arg topic "$TOPIC" --arg alarm_nlb "$ALARM_NLB" \
    --arg alarm_vm "$ALARM_VM" --arg budget "$BUDGET" --arg vm_user ubuntu \
    '{tenancy:$tenancy, region:$region, namespace:$namespace, availability_domain:$ad, compartment:$compartment, vcn:$vcn,
      subnet_public:$subnet_public, subnet_private:$subnet_private, nsg_lb:$nsg_lb, nsg_app:$nsg_app, igw:$igw, nat:$nat, sgw:$sgw,
      bastion:$bastion, bastion_private_ip:$bastion_ip, vm:$vm, vm_private_ip:$vm_private_ip, vm_user:$vm_user,
      nlb:$nlb, nlb_public_ip:$nlb_ip, nlb_reserved_ip:$reserved_ip, bucket:$bucket, s3_endpoint:$s3_endpoint,
      storage_user:$storage_user, storage_group:$storage_group, alert_topic:$topic, alarm_nlb:$alarm_nlb, alarm_vm:$alarm_vm,
      budget:$budget}' > "$STATE.tmp" && mv "$STATE.tmp" "$STATE" )
chmod 600 "$STATE"
log "state written to $STATE"
log "done: NLB $NLB_IP -> $VM_NAME $VM_IP; bucket $BUCKET; bastion $BASTION_NAME"
