# Putting the dashboard on a test server

One small Linux VM runs the dashboard over HTTPS so anyone with the link can log in and upload recorded videos.
It is a test box: no camera feeds, no real citizen data, and payments use the built-in test gateway.

```
laptop ──push.sh (rsync)──▶ VM: ~/dhaka-traffic        code + detector/plate/helmet/ReID weights (~270 MB)
                               ~/dhaka-traffic-data   database, uploads, evidence (never touched by a push)
browser ──HTTPS──▶ Caddy :443 ──▶ dashboard 127.0.0.1:8000 (systemd service "dhaka-traffic")
```

Files here:

| File | Runs on | Does |
|---|---|---|
| `push.sh` | laptop | copies the working tree (uncommitted changes included) to the VM; restarts the service once it is installed |
| `setup.sh` | VM, once | packages, swap, venv (CPU-only PyTorch), secrets file, systemd service, Caddy + HTTPS |

## 1. Get the credit (no credit card needed)

**Azure for Students:** go to <https://azure.microsoft.com/free/students>, sign in and verify with your NSU email
(`@northsouth.edu`). You get **US$100 for 12 months** and can renew it each year while you are a student. It asks
for no card, and when the credit runs out the subscription is suspended; it does not bill you.

(DigitalOcean's US$200 from the GitHub Student Pack also works with these scripts, but it needs a card or PayPal
on file. See [DigitalOcean instead](#digitalocean-instead) if your dual-currency debit card is accepted.)

## 2. Create the VM (Azure portal)

**Virtual machines → Create → Azure virtual machine:**

| Field | Value |
|---|---|
| Region | Southeast Asia (Singapore) or Central India. Student subscriptions only allow some regions; pick any one that is allowed |
| Image | **Ubuntu Server 24.04 LTS – x64 Gen2** |
| Size | **B2s** (2 vCPU, 4 GiB), enough without the VLM. **B2ms** (8 GiB) if you have spare credit |
| Authentication | SSH public key, username `azureuser`. "Use existing public key" → paste `~/.ssh/id_ed25519.pub` (make one with `ssh-keygen -t ed25519` if you have none) |
| Inbound ports | **SSH (22), HTTP (80), HTTPS (443)** |
| Disks | OS disk **64 GiB, Standard SSD**. The default 30 GiB fills up after a few uploads |

After it is created, open the VM's **Public IP address** resource → **Configuration** → **DNS name label**, e.g.
`dhaka-traffic-g05`. The server's name becomes `dhaka-traffic-g05.<region>.cloudapp.azure.com`. Caddy gets the
HTTPS certificate for that name.

**Stop the VM paying for itself while nobody is testing:**

- VM → **Auto-shutdown**: on, e.g. 02:00, time zone Dhaka.
- Use the portal's **Stop** button (it *deallocates*; compute billing stops). `sudo shutdown` inside the VM does
  not stop the bill.
- **Cost Management → Budgets**: alert at US$50 and US$80.

Rough cost, B2s (check the Azure pricing calculator for your region): about US$30–40/month if it runs 24/7,
including the disk and IP. The disk and IP (about US$8/month) keep billing while it is stopped. Running only when
you test (around 8 h a day) makes the credit last the semester.

## 3. Deploy

From the project folder on your laptop (use the VM's public IP):

```bash
./deploy/push.sh azureuser@<public-ip>
ssh azureuser@<public-ip> bash dhaka-traffic/deploy/setup.sh dhaka-traffic-g05.<region>.cloudapp.azure.com
```

`setup.sh` takes 5–10 minutes the first time (PyTorch download). At the end it prints the URL and the **admin
password, once**. That password is also in `/etc/dhaka-traffic.env` on the VM.

Open the URL, log in as `admin`, create the police/driver test accounts, then upload a video from the dashboard.

## 4. Updating

After changing code on the laptop:

```bash
./deploy/push.sh azureuser@<public-ip>
```

It copies the changed files, installs any new Python packages and restarts the dashboard (about a minute until it
answers again). Uploaded videos and cases stay.

### Passed vehicles from the processed videos

The Passed vehicles page lists the corridor's and the field tests' vehicles from one file the laptop makes
(`tools/passed_import.py build`, docs/VEHICLES.md). `push.sh` never copies it (it leaves `data/` alone). Either
import it from the page (**Passed vehicles → Import results**, administrators), or copy it and restart:

```bash
ssh azureuser@trafficbd.me 'mkdir -p dhaka-traffic-data/import'
scp data/import/passed_bundle.json.gz azureuser@trafficbd.me:dhaka-traffic-data/import/
ssh azureuser@trafficbd.me 'sudo systemctl restart dhaka-traffic'     # loaded at start unless already loaded
```

The vehicle photos of the corridor rows come with the 3D data (`deploy/push_corridor.sh`).

## 5. Running it

On the VM (`ssh azureuser@<public-ip>`):

| Task | Command |
|---|---|
| Logs (live) | `journalctl -u dhaka-traffic -f` |
| Driver login codes | `journalctl -u dhaka-traffic \| grep "login code"`: there is no SMS gateway, so codes go to the log |
| Restart | `sudo systemctl restart dhaka-traffic` |
| Settings / secrets | `sudoedit /etc/dhaka-traffic.env`, then restart |
| Disk space | `df -h /` and the dashboard's Storage page |
| HTTPS problems | `journalctl -u caddy -n 30`: usually port 80/443 closed or the DNS name not set yet |
| Back up the data to the laptop | (on the laptop) `rsync -az azureuser@<public-ip>:dhaka-traffic-data/ ./backup-data/` |

## What is different from the laptop

- **No VLM by default** (`VLM_BACKEND=off`): the Qwen models need more RAM than a 4 GB VM has. To get the Explain
  button, set `VLM_BACKEND=cloud` and an `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY` + `OPENAI_BASE_URL`) in
  `/etc/dhaka-traffic.env`.
- **Slower analysis.** Two vCPUs give roughly a third of the laptop's throughput (`docs/CAPACITY.md`). Upload short
  clips, and set the camera's "Frames analysed per second" to 15 for test runs.
- **Fresh database.** The laptop's `data/` (test accounts, demo cases) is not copied. Only `admin` exists at first.
- **No CoreML packages.** `push.sh` leaves out `*.mlpackage`, so the helmet rule uses `helmet_cls.pt` (CoreML only
  predicts on macOS).
- **Secure settings.** `OTP_DELIVERY=log`, Secure cookies, `TRUST_PROXY_HEADER=1` behind Caddy. Never copy
  `OTP_DELIVERY=echo` or `INSECURE_COOKIES=1` from `tools/run_dashboard.sh` to the server: it is on the public
  internet.

## Sign in with Google

Optional. Without it the login page is unchanged. To turn it on:

1. Google Cloud console → **Google Auth Platform** (project `trafficbd`): Branding (app name, support email, home page
   `https://trafficbd.me`, privacy link `https://trafficbd.me/privacy`, authorised domain `trafficbd.me`), Audience
   **External** and **In production**. Only the basic scopes are used, so Google does not review the app. Do not
   upload a logo: that triggers verification.
2. **Clients → Create client → Web application**, Authorised JavaScript origins: `https://trafficbd.me` (plus
   `http://localhost:8000` and `http://localhost` for the laptop). No redirect URI is needed, and the client secret is
   not used.
3. On the VM, in `/etc/dhaka-traffic.env`: `GOOGLE_CLIENT_ID=<the client id>` and `PRIVACY_CONTACT=<email shown on
   /privacy>`, then `sudo systemctl restart dhaka-traffic`.

Who becomes what: an unknown Google account becomes a **driver**. A staff account signs in with Google only after
an administrator puts that Gmail address on it (People → Google email). Set it **before** that person first uses
Google sign-in, or they get a driver account and the address is taken.

## Locking the site to a few accounts

Three settings in `/etc/dhaka-traffic.env` (setup.sh appends them as commented placeholders; the addresses live only
there, never in the repository):

- `LOGIN_METHODS=google` turns password and one-time-code sign-in off (their routes answer 403, and no first-start
  password admin is created). Unset = all three, as on a laptop.
- `SITE_ADMIN_EMAILS`, `SITE_POLICE_EMAILS` (role `controller`) and `SITE_DRIVER_EMAILS`: comma-separated Google
  addresses. A listed address always has that role: the accounts are created at start-up, a different stored role is
  corrected (and audited), and `/api/users` refuses to change it (409). Any other Google account is refused with
  "This site is invite-only for now". Set `SITE_DRIVER_EMAILS=*` (or leave it unset) to let anyone in as a driver.
- A session of an account that is no longer on the lists stops working at its next request.

With none of these set nothing is checked and the site behaves as before.

## GPU analysis service

The VM only serves the site. Video analysis runs on a Runpod Serverless GPU worker (`serverless/`), and the old CPU
analysis answers 410 once `ANALYSIS_BACKEND=runpod`. The flow, from the Upload page or `POST /api/gpu/jobs` (admin):

1. The video is saved under `data/uploads/<job id>/` and queued. One job is at Runpod at a time; a poller thread
   checks it every 15 seconds. Instead of a file the admin can paste the link of a Google Drive file shared as "Anyone
   with the link" (`drive_url`): the worker downloads it, so the video never touches the admin's network or this VM
   (a Drive job has no raw video here, and a rerun downloads it again). Optional "Start at" and "Length" fields
   (`start_s`, `duration_s`; length 5 to 3600 s) analyse only that slice.
2. The worker fetches the code bundle, the video and (at the end) PUTs its results back over **signed links**
   (HMAC with `GPU_LINK_SECRET`, 11 hours, the signature is the only credential). `/worker/start.sh` and
   `/worker/handler.py` are public and contain no secrets.
3. The site unpacks the results safely, makes one case per flagged event of the rules in `GPU_RULES` (evidence is
   copied to `data/evidence/gpu/<job id>/`), and the Qwen reviewer routes each case: confident violation with a read
   plate = citation issued automatically with a plain-English explanation; anything else waits for the police.
4. The raw video and run files are deleted `UPLOAD_TTL_DAYS` (default 3) after the job was last used (opening the job
   or its report restarts the clock). Evidence the cases and citations use is kept. The report stays at
   `/runs/<job id>/report/` until then.

Needed in `/etc/dhaka-traffic.env`: `ANALYSIS_BACKEND=runpod`, `RUNPOD_API_KEY` (a key restricted to this endpoint),
`RUNPOD_ENDPOINT_ID`, `GPU_LINK_SECRET` (`openssl rand -hex 32`), `PUBLIC_BASE_URL`, and for the review
`DASHSCOPE_API_KEY` + `QWEN_BASE_URL`. Keys live only there. If the key file is not complete, uploads answer 503 and
say which names are missing. `ffmpeg` (with `ffprobe`) is installed by setup.sh.

## DigitalOcean instead

Same scripts, three differences:

1. **Create → Droplet:** Ubuntu 24.04 x64, Basic / Regular, **4 GB / 2 vCPU (US$24/month)**, region Bangalore or
   Singapore, your SSH key. Then **Networking → Firewalls**: allow 22, 80, 443.
2. **A droplet logs you in as root.** Make a normal user first:
   `ssh root@<ip>`, then `adduser deploy && usermod -aG sudo deploy && rsync -a ~/.ssh /home/deploy/ && chown -R deploy: /home/deploy/.ssh`.
   Use `deploy@<ip>` everywhere above.
3. **No free DNS name.** Use `<ip-with-dashes>.sslip.io` (e.g. `165-22-10-5.sslip.io`): it resolves to that IP and
   Caddy can get a certificate for it.

DigitalOcean bills a powered-off droplet in full. To stop paying, snapshot it and destroy it.

## Oracle Cloud

Oracle Cloud's Always Free tier is used for storage today, and a move of the server itself is prepared: one Arm
server with no public address, behind a network load balancer, with a private object storage bucket for the database
copy, backups and the corridor 3D data.

**Where it stands (12 Dec 2026): the live site stays on the Azure VM.** Oracle offered no free Arm (A1) capacity in
`ap-singapore-2` (the tenancy's only region) in four days of tries, and the scripts never fall back to a paid shape.
What exists on Oracle (`deploy/oracle/infra/create.sh`, run with `SKIP_VM=1`): the network, Bastion, the bucket, the
storage-only access key, the alert topic and the zero-spend budget, all Always Free. The Azure VM has the `S3_*`
settings, so its database copy (every 15 minutes), hourly backups and the corridor data pull use the Oracle bucket.
To finish the move later, run `create.sh` without `SKIP_VM` (it retries for capacity), then follow "First deploy"
below.

```
browser ──TCP 80/443──▶ Network Load Balancer (public IP, visitor's address preserved)
                              │
                              ▼  private subnet, no public IP; SSH only through Oracle's Bastion service
                        Ubuntu 24.04 arm64 server
                          Caddy :443 (Let's Encrypt, security headers) ──▶ dashboard 127.0.0.1:8000
                          dhaka-traffic-dbcopy.timer ─▶ trafficbd-data/db/              (database; every 15 min)
                          dhaka-traffic-backup.timer ─▶ trafficbd-data/backup/data/     (evidence, uploads, outbox; hourly)
                          dhaka-traffic-corridor.timer ◀─ trafficbd-data/corridor/view/ (3D page data; laptop publishes)
```

- **TLS** ends on the server (Caddy), so the load balancer only passes TCP and certificates renew themselves. The
  balancer keeps the visitor's IP address; Caddy replaces any `X-Forwarded-For` a visitor sends, so the dashboard's
  rate limits see the real address (`TRUST_PROXY_HEADER=1`). The only proxy ever trusted is the old server during a
  DNS move (`setup.sh --trust-proxy <ip>`; remove it afterwards with `--trust-proxy none`).
- **Sandbox.** The dashboard and the jobs run as the login user under systemd with `NoNewPrivileges`,
  `ProtectSystem=strict`, a read-only home except the data folder, `models/`, `runs/` and caches, no capabilities and a
  private `/tmp` (setup.sh). The machine's own firewall opens 80/443 (Oracle's Ubuntu image rejects them otherwise).
- **Object storage** is reached through its S3-compatible API with an access key that may use only this bucket. The
  five `S3_*` settings live in `/etc/dhaka-traffic.env` (root-only) and, for publishing from the laptop, in
  `~/.oci/trafficbd-s3.env` (chmod 600). Nothing prints them.
- **Database copy.** Every 15 minutes a consistent SQLite snapshot (the online backup API, safe while the dashboard
  writes) is checked, compressed and uploaded to `db/surveillance.db.gz`, only when the database changed. So up to 15
  minutes of changes can be lost with the server. The bucket keeps 30 days of earlier copies as object versions.
  (Litestream 0.5.20 was tried first: Oracle's S3 API refused its requests with SignatureDoesNotMatch.)
- **Request budget.** Always Free includes 20 GB and 50,000 requests a month. The database copy costs at most 96
  uploads a day; the backup and the corridor pull work from manifests, so an idle hour costs at most one request. Files over `BACKUP_MAX_FILE_MB` (default 300; raw uploads) are left out of the backup.
- **Public landing map** uses OpenStreetMap: `LANDING_GOOGLE_MAP_LOADS` defaults to 0, so no Google key is handed to
  visitors. Set a number only after restricting the browser key to the site in Google Cloud.

### First deploy

1. Create the network, server, load balancer, bucket and access key (`deploy/oracle/infra/`). It writes the
   addresses to `~/.oci/trafficbd-state.json` and the S3 settings to `~/.oci/trafficbd-s3.env`.
2. Copy the code and set the server up, with a temporary test name until DNS moves (the load balancer's IP with
   dashes, at sslip.io):
   ```bash
   PUSH_SSH="<ssh command through the Bastion>" ./deploy/push.sh ubuntu@<private ip>
   <ssh command> ubuntu@<private ip> bash dhaka-traffic/deploy/setup.sh trafficbd.me www.trafficbd.me --also <ip-with-dashes>.sslip.io
   ```
   Without `S3_*` settings yet, this sets up the site only, so no copy of an empty database reaches the bucket.
3. Publish the corridor data from the laptop: `.venv/bin/python tools/corridor_publish.py`.
4. Move the live data and switch over, one step at a time (`deploy/oracle/server/migrate_from_azure.sh`; the variables
   are at its top): `preflight`, `maintenance`, `copy`, `verify` (row counts must match; it runs setup.sh again, which
   now adds the database copy and the timers), `forward` (Azure sends every request to Oracle while DNS changes).
5. Point the DNS records (`@` and `www`) at the load balancer's IP. Once `curl -sI https://trafficbd.me` shows Oracle
   (Caddy has the certificate; `sudo systemctl reload caddy` asks again), stop forwarding later and drop the trusted
   proxy: `setup.sh --trust-proxy none`.

### Updating

`PUSH_SSH="<ssh command>" ./deploy/push.sh ubuntu@<private ip>` (code), `tools/corridor_publish.py` (corridor data:
the server pulls it within 6 hours, or at once with `sudo systemctl start dhaka-traffic-corridor`; push.sh starts that
too).

### Backups and the restore drill

| What | Where | How often |
|---|---|---|
| Database | `db/surveillance.db.gz` | every 15 minutes when it changed; 30 days of earlier versions |
| Evidence, uploads, outbox, videos, autozone, settings files | `backup/data/` | hourly; deletions follow, old versions stay in the bucket |
| Corridor 3D data | `corridor/view/` | published from the laptop |

The bucket keeps object versions, so an overwritten or deleted backup can be brought back until its lifecycle rule
removes the old version.

**Restore drill** (do it once after setting up, and after changing the backup settings):

```bash
# on the server: restore the database from the bucket into a scratch file and compare with the live one
sudo systemd-run --quiet --wait --pipe --uid="$USER" -p EnvironmentFile=/etc/dhaka-traffic.env \
    ~/dhaka-traffic/.venv/bin/python ~/dhaka-traffic/tools/objstore_sync.py db-restore --data /tmp/drill
sqlite3 /tmp/drill/surveillance.db 'PRAGMA integrity_check; SELECT COUNT(*) FROM users;'
sqlite3 ~/dhaka-traffic-data/surveillance.db 'SELECT COUNT(*) FROM users;'
rm -r /tmp/drill
```

**A lost or rebuilt server** comes back with its data: run setup.sh with the `S3_*` settings in place, and the
dashboard's start (`deploy/db_restore.sh`) restores the newest database copy before anything else. It refuses to start
on an empty database while a copy exists but cannot be read. Then bring the files back:

```bash
sudo bash -c 'set -a; . /etc/dhaka-traffic.env; set +a; runuser -u "$SUDO_USER" -- \
    "/home/$SUDO_USER/dhaka-traffic/.venv/bin/python" "/home/$SUDO_USER/dhaka-traffic/tools/objstore_sync.py" restore-data'
```

### Rollback

Until DNS has moved and settled, `migrate_from_azure.sh rollback` makes the Azure server serve the site itself again
(its saved Caddyfile, its dashboard started) and DNS goes back to `20.192.1.183`. Anything written on Oracle since the
copy is not on Azure. After the move, keep the Azure VM stopped (not deleted) for a week as a fallback.
