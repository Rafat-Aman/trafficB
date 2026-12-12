# trafficbd.me on Oracle Cloud: the infrastructure

The web site runs on one Arm VM that has no public address. Visitors reach it only through a network load balancer;
administrators reach it only through Oracle's Bastion service. Everything is in Oracle's **Always Free** allowance, so
it keeps running (and costs nothing) after the trial credit ends on 2 Jan 2027.

```
                       Internet
                          │  TCP 80 / 443 (client source IP preserved)
                ┌─────────▼──────────┐   reserved public IP (stays the same if the NLB is ever rebuilt)
                │ trafficbd-nlb      │   network load balancer, subnet lb-public 10.20.0.0/24, NSG nsg-lb
                └─────────┬──────────┘   TCP health check on 443
                          │
   laptop ── SSH ──► trafficbd-bastion ──► port 22
   (allow list:           │
    its NAT range)  ┌─────▼──────────────┐
                    │ trafficbd-web      │   VM.Standard.A1.Flex 2 OCPU / 12 GB, Ubuntu 24.04 aarch64, 60 GB boot
                    │ Caddy :80/:443     │   subnet app-private 10.20.1.0/24 (no public IPs), NSG nsg-app
                    │ dashboard :8000    │
                    └─────┬───────┬──────┘
          NAT gateway ◄───┘       └───► service gateway ──► Object Storage bucket trafficbd-data
          (apt, pip, Google,               (Oracle network only)    private, versioned; S3-compatible API
           Runpod, SSLCommerz)
```

## What `create.sh` makes

| Resource | Name | Notes | Always Free |
|---|---|---|---|
| Compartment | `trafficbd` | holds everything below except IAM user/group and the budget | free |
| VCN | `trafficbd-vcn` 10.20.0.0/16 | does not overlap the older `a1-vcn` 10.0.0.0/16, which is left alone | free |
| Gateways | `trafficbd-igw`, `trafficbd-nat`, `trafficbd-sgw` | internet (public subnet), NAT (private subnet egress), service gateway to All XSP Services | free |
| Route tables | `rt-public`, `rt-private` | public: 0/0 → IGW; private: 0/0 → NAT, Oracle services → SGW | free |
| Subnets | `lb-public` 10.20.0.0/24, `app-private` 10.20.1.0/24 | app-private prohibits public IPs and internet ingress | free |
| Security lists | `sl-public`, `sl-private` | no TCP/UDP ingress at all, only the ICMP that path-MTU discovery needs | free |
| NSGs | `nsg-lb`, `nsg-app` | lb: 80/443 in from anywhere, out to nsg-app; app: 80/443 in, 22 only from the bastion's private endpoint, all out | free |
| Bastion | `trafficbd-bastion` (STANDARD) | target subnet app-private, sessions up to 3 h, allow list = this laptop's NAT range | free |
| VM | `trafficbd-web` | A1.Flex 2/12 (falls back to 1/6 or 4/24 on capacity errors, never to a paid shape), legacy IMDS endpoints off, Bastion + monitoring agent plugins on | 4 OCPU / 24 GB A1 free |
| Public IP | `trafficbd-nlb-ip` (reserved) | the address DNS points at | free |
| Network load balancer | `trafficbd-nlb` | listeners `http` 80 → `bs-http`, `https` 443 → `bs-https`; 5-tuple hash, source IP preserved | 1 NLB free |
| Bucket | `trafficbd-data` | NoPublicAccess, versioning on; lifecycle: delete previous versions after 30 days, abort multipart uploads after 1 day | 20 GB free |
| IAM | group `trafficbd-storage`, user `trafficbd-storage-app`, policies `trafficbd-storage-policy`, `trafficbd-objectstorage-lifecycle` | the user can use customer secret keys only (no console, no API keys, no tokens); the policy allows `read buckets` and `manage objects` on `trafficbd-data` only | free |
| S3 key | customer secret key of `trafficbd-storage-app` | written to `~/.oci/trafficbd-s3.env` (0600) on the machine that runs create.sh, nowhere else | free |
| Alerts | topic `trafficbd-alerts` + email subscription; alarms `trafficbd-nlb-unhealthy` (starts disabled), `trafficbd-vm-down` | the email must be confirmed from Oracle's mail | free (1,000 emails/month) |
| Budget | `trafficbd-zero-spend` | 1 SGD a month on the whole tenancy, mails at 1% actual spend: anything that costs money is a mistake | free |

`cloud-init.yaml` (first boot of the VM) opens 80/443 in the VM's own iptables (Oracle's Ubuntu images reject all but
22), keeps that across reboots, and turns on unattended security upgrades with an automatic reboot at 03:30 Dhaka
time when an update needs one.

## Running it

```bash
deploy/oracle/infra/create.sh      # creates what is missing, repairs drifted rules, reads everything back
```

Needs the OCI CLI (`python3 -m venv ~/.venvs/oci && ~/.venvs/oci/bin/pip install oci-cli`), an administrator API key
in `~/.oci/config`, `jq`, `curl` and `python3`. It is safe to run again: resources are found by name. It writes, outside
the repository and mode 0600:

- `~/.oci/trafficbd-state.json`: OCIDs and addresses (no secrets): `nlb_public_ip`, `vm_private_ip`, `bastion`, ...
- `~/.oci/trafficbd-s3.env`: `S3_ENDPOINT`, `S3_REGION`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`.
  Copy it to the server's `/etc/dhaka-traffic.env` (root, 0600) without printing it. A new key is made only when this
  file is lost; the old key of that user is then deleted.

If the A1 shape is out of capacity, the launch is retried every minute for up to 45 minutes (`CAPACITY_WAIT_S`).

## Getting onto the VM

```bash
deploy/oracle/infra/ssh.sh                         # shell
deploy/oracle/infra/ssh.sh 'uname -m; df -h /'     # one command
deploy/oracle/infra/ssh.sh --ssh-config >> ~/.ssh/config   # once; then:
./deploy/push.sh trafficbd-web                     # push.sh, ssh and rsync work through the bastion
rsync -e "$(deploy/oracle/infra/ssh.sh --rsync-e)" ...   # or without the config block
```

`ssh.sh` opens a Bastion port-forwarding session to the VM's port 22 (about a minute; reused for up to 3 hours) and
uses it as the ssh ProxyCommand. The bastion only accepts connections from its allow list. This laptop's public address
comes from a carrier-grade NAT pool (it changes between connections, e.g. 165.101.132.51–63), so the allow list is the
smallest network that covers several samples of it (a /28 here), never wider than a /24. When the laptop moves to
another network, `ssh.sh` notices and updates the list (or run `ssh.sh --update-ip`). A session also needs this
machine's SSH key, so the allow list is a second fence, not the only one.

## After the site is deployed

- Confirm the subscription in the email Oracle sends to the alert address (until then no alert mail is delivered).
- `deploy/oracle/infra/alarms.sh on` once the NLB reports its backends healthy (Caddy answering on 443). The
  unhealthy-backend alarm starts disabled because it would fire until then.
- `python3 deploy/oracle/infra/s3_check.py` checks the S3 key (put, get, pre-signed get, list, delete under `test/`);
  `--other <bucket>` proves it is refused on any other bucket.

## Not done here

- DNS (`trafficbd.me` → the NLB's reserved IP) is changed at Namecheap.
- The application, Caddy and the service on the VM: `deploy/setup.sh` / `deploy/push.sh`.
- No destroy script: deleting is rare and should be deliberate. Order if ever needed: NLB, VM (and its boot volume),
  bastion, NSGs, subnets, route tables, security lists, gateways, VCN, reserved IP, bucket (after emptying all
  versions), policies, user/group, alarms, topic, budget, compartment.
