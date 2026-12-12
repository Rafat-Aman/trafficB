#!/usr/bin/env bash
# The trafficbd alarms (made by create.sh): turn them on or off, or show them.
#
#   deploy/oracle/infra/alarms.sh status
#   deploy/oracle/infra/alarms.sh on      after the site is deployed and the NLB backends are healthy
#   deploy/oracle/infra/alarms.sh off     during planned maintenance
#
# trafficbd-nlb-unhealthy starts OFF (the backends cannot be healthy before the site listens on 443);
# trafficbd-vm-down starts ON.
set -euo pipefail
OCI="${OCI:-$HOME/.venvs/oci/bin/oci}"
export SUPPRESS_LABEL_WARNING=True
STATE="$HOME/.oci/trafficbd-state.json"
[[ -f "$STATE" ]] || { echo "no $STATE: run deploy/oracle/infra/create.sh first" >&2; exit 1; }
ids=("$(jq -r .alarm_nlb "$STATE")" "$(jq -r .alarm_vm "$STATE")")
case "${1:-status}" in
    on|off)
        for id in "${ids[@]}"; do
            "$OCI" monitoring alarm update --alarm-id "$id" --is-enabled "$([[ $1 == on ]] && echo true || echo false)" --force >/dev/null
        done ;&
    status)
        for id in "${ids[@]}"; do
            "$OCI" monitoring alarm get --alarm-id "$id" --query 'data.{name:"display-name", enabled:"is-enabled", query:query}' --output table
        done
        "$OCI" monitoring alarm-status list-alarms-status --compartment-id "$(jq -r .compartment "$STATE")" \
            --query 'data[].{name:"display-name", status:status}' --output table 2>/dev/null || true ;;
    *) echo "usage: $0 status|on|off" >&2; exit 2 ;;
esac
