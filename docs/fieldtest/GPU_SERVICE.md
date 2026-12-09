# GPU analysis service: website (Azure VM) + Runpod Serverless. Shared contract.

Written 2026-11-21 by the lead (Opus) for the Sonnet agents building it. Owned by the lead: change it only by
asking the lead. Every agent codes against THIS file, so keep names exactly as written.

## What the owner asked for (2026-11-21)

- Push the whole field-test pipeline (surveillance/fieldtest, tools/field_test.py) to the live site
  https://trafficbd.me (Azure VM: 2 vCPU, 4 GB RAM, Ubuntu 24.04, FastAPI behind Caddy). The VM only serves the
  site; all video analysis runs on Runpod Serverless GPU workers. GPU-only: the old on-VM CPU analysis is switched
  off on the live site.
- Accounts: Google sign-in only, three fixed accounts (addresses live in the VM's private settings file, never in
  the repo): admin, police (role `controller` in code), and one driver (citizen). Everyone else is refused for now.
  Later the driver list becomes "anyone" (`*`).
- Qwen (qwen3-vl-plus, Alibaba Model Studio) reviews every flagged event:
  - confident it IS a violation and the plate was read -> the citation is issued automatically, with a
    plain-English explanation for the driver;
  - unsure / low confidence / plate not read / API error -> the case waits for police review;
  - confident it is NOT a violation -> still goes to police, labelled "Qwen: probably not a violation"
    (advice only: nothing is silently dropped);
  - the driver can dispute a citation -> police review (the existing disputes flow).
- No Runpod storage at all: each job fetches the video, code and models from the site over one-time signed links;
  the worker's disk vanishes with it. On the site, an upload's raw video and run files are deleted 3 days after
  last use; evidence that cases/citations use is kept.
- Never leak keys: keys only in /etc/dhaka-traffic.env on the VM (root-only). Never in the repo, web pages, job
  inputs, worker logs, results, or the code bundle.

## 1. Environment variables (VM, /etc/dhaka-traffic.env)

| Name | Example | Meaning |
|---|---|---|
| `LOGIN_METHODS` | `google` | comma list of `password`, `otp`, `google`. Unset = all three (laptop/dev default) |
| `SITE_ADMIN_EMAILS` | `a@gmail.com` | comma list; these Google accounts are admins |
| `SITE_POLICE_EMAILS` | `p@gmail.com` | comma list; role `controller` |
| `SITE_DRIVER_EMAILS` | `d@gmail.com` or `*` | comma list of drivers allowed to sign in; `*` = any Google account becomes a driver. Unset = `*` (old behaviour) |
| `DEMO_CITATION_RECIPIENT` | `d@gmail.com` | a citation whose plate has no registered owner goes to this driver account. Unset = no fallback |
| `DEMO_SKIP_PLATE_MATCH` | `1` | demo phase: no plate reading or owner matching is needed; every citation (Qwen's or an officer's) is addressed and emailed to `DEMO_CITATION_RECIPIENT`, whose driver account is created on first use. Qwen's confidence gate still applies. Unset = normal rules |
| `ANALYSIS_BACKEND` | `runpod` | `runpod` = uploads go to the GPU service and the CPU analysis routes answer 410. Unset = old behaviour |
| `RUNPOD_API_KEY` | (secret) | restricted key that may only run this endpoint |
| `RUNPOD_ENDPOINT_ID` | `abc123` | the Serverless endpoint |
| `GPU_LINK_SECRET` | (secret, 64 hex) | HMAC key for the signed links |
| `GPU_JOB_TIMEOUT_MIN` | `120` | Runpod executionTimeout for one job |
| `GPU_RULES` | `V4,V5,V12,V13` | codes imported as cases (V6 helmet stays off until retrained; one job can still test it, see below) |
| `UPLOAD_TTL_DAYS` | `3` | raw upload + run files deleted this long after last use |
| `DASHSCOPE_API_KEY`, `QWEN_BASE_URL` | (secret), workspace URL | Qwen, OpenAI-compatible chat endpoint |
| `QWEN_REVIEW_MODEL` | `qwen3-vl-plus` | |
| `VLM_AUTO_ISSUE_MIN_CONF` | `0.8` | auto-issue only at or above this confidence |
| `VLM_MAX_REVIEWS_PER_JOB` | `80` | beyond this, cases go to police without a Qwen review |
| `PUBLIC_BASE_URL` | `https://trafficbd.me` | already set; used to build the signed links |

Code reads these with `os.environ.get`, at call time (tests set them with monkeypatch).

**Helmet test on one job (2026-11-29).** The GPU page's **Also check helmets (test)** box adds V6 to that job only (`gpu_jobs.TEST_RULES`, stored in the job's `extra_rules`; a re-run keeps it). The worker runs the helmet stage and the site imports V6 cases for that job. A V6 case is never issued automatically: `vlm_review` has no driver explanation for V6, so it always goes to police review, with the AI check's verdict as advice. Every other job keeps `GPU_RULES`.

## 2. Login policy: `surveillance/access_policy.py` (site-backend agent)

- `login_methods() -> set[str]`
- `pinned_role(email) -> "admin" | "controller" | "driver" | None` (exact lower-case match; drivers: listed, or `*`)
- `may_sign_in(email) -> bool`
- `ensure_pinned_accounts(store)`: at startup create missing pinned users (role, email, name from the address,
  no password, google_sub NULL: the first Google sign-in links by email, as today) and correct a pinned user whose
  stored role differs (audit it). When `password` is not in `login_methods()`, do not create the bootstrap
  password admin, and refuse password and OTP login routes with 403 "This sign-in method is turned off".
- Session resolve refuses a user whose email is no longer allowed or whose role no longer matches the pin.
- Pinned users' role cannot be changed through `/api/users` (409).

## 3. Job lifecycle (site side: `surveillance/gpu_jobs.py`, site-backend agent)

Statuses: `uploaded -> queued -> running -> importing -> reviewing -> done`; or `failed`, `cancelled`.
Table `gpu_jobs` (created in store.py's schema): `id TEXT PRIMARY KEY` (uuid4 hex), `camera_id`, `status`,
`runpod_job_id`, `video_path`, `video_name`, `video_bytes`, `created_by`, `created_at`, `updated_at`,
`last_used_at`, `progress` (short text), `error`, `result_dir`, `summary` (JSON), `worker` (JSON from the worker
result), `deleted_at`.

At most ONE job at Runpod at a time (others stay `uploaded` and are submitted in turn). A background thread polls
Runpod every 15 s. Runpod API: `POST https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/run` with
`{"input": ..., "policy": {"executionTimeout": GPU_JOB_TIMEOUT_MIN*60000}}`; `GET .../status/{id}`;
`POST .../cancel/{id}`; header `Authorization: Bearer RUNPOD_API_KEY`. Use urllib (no new dependency).

## 4. Signed links (site side)

`sig = hmac_sha256(GPU_LINK_SECRET, f"{METHOD}\n{path}\n{exp}").hexdigest()`, query `?exp=<unix>&sig=<hex>`,
constant-time compare, exp at most 12 h ahead, path is the URL path only. Routes (no session needed, the
signature is the authority):

| Route | Purpose |
|---|---|
| `GET /api/gpu/bundle/{sha256}.tar` | code + models bundle (see 6) |
| `GET /api/gpu/jobs/{job_id}/video` | the uploaded video, streamed, supports Range |
| `PUT /api/gpu/jobs/{job_id}/results` | results tar upload, streamed to disk, max 3 GB |

Public, unsigned (no secrets inside): `GET /worker/start.sh` and `GET /worker/handler.py` serve
`serverless/start.sh` and `serverless/handler.py` from the repo.

## 5. Runpod job input / output (worker agent implements, site-backend agent sends)

Input:
```json
{"job_id": "<gpu_jobs.id>",
 "bundle": {"url": "<signed GET>", "sha256": "<hex>"},
 "video": {"url": "<signed GET>", "name": "20261106_103754.mp4", "bytes": 123},
 "results_url": "<signed PUT>",
 "opts": {"rules": ["V4", "V5", "V12", "V13"], "helmet": false, "time_budget_s": 7080}}
```
`video` has a second form, for the testing phase (owner's request 2026-11-21: uploading from the admin's own
network is slow and costs money): `{"drive_id": "<Google Drive file id>", "name": "<optional>"}`. The admin pastes a
Drive link shared as "Anyone with the link"; the WORKER downloads it straight from Drive with gdown (retries;
Drive's "too many downloads" quota or a private file -> handled failure with a plain reason), so the video never
touches the admin's network or the VM. Site: `POST /api/gpu/jobs` takes either the multipart `file` or a form
field `drive_url` (exactly one); accepted links: drive.google.com/file/d/<id>/..., drive.google.com/open?id=<id>,
drive.google.com/uc?id=<id>, docs.google.com/...id=<id>; folder links are refused; the id must match
`[A-Za-z0-9_-]{20,}`. gpu_jobs gains `video_source` ('upload'|'drive') and `drive_id`; such jobs have no raw video
on the VM (the TTL cleanup only removes run files) and a rerun downloads again.
Optional `opts.trim = {"start_s": 18, "duration_s": 30}` (both forms of `video`): the worker cuts that slice with
ffmpeg stream copy (`-ss` before `-i`, `-c copy`, no re-encode) right after the download and analyses only the
slice; times in the results are relative to the slice and `worker.json` records the trim. The site's job form has
two optional fields, "Start at (s)" and "Length (s)" (both empty = whole video; length 5-3600 s), stored on the job
as `trim` JSON.
`time_budget_s` = GPU_JOB_TIMEOUT_MIN*60 - 120: the worker starts no new stage after ~80 % of it and always
uploads what it has before it runs out (Runpod kills the job at the timeout and nothing would be uploaded).
Output on success: `{"ok": true, "results_bytes": N, "results_sha256": "<hex>", "worker": {...}}` where `worker`
holds gpu name, decoder used and measured fps, cpu count, per-stage seconds and exit status, input probe
(codec, w, h, fps, duration, rotation), pipeline warnings. On failure: `{"ok": false, "failure": "<short reason>",
"worker": {...}}` (still upload whatever results exist). Do NOT use the key `error` for a handled failure: Runpod
strips the output down to `error` and marks the job FAILED, losing `worker`. A Runpod FAILED status therefore means
the handler itself crashed; the site imports a partial results tar in either case when one was uploaded. Progress: `runpod.serverless.progress_update(job,
"<stage> <pct>%")` so `/status` shows it. Never print or return URLs with their signatures in logs/output.

## 6. Code bundle

`serverless/bundle_manifest.txt` (worker agent owns): one repo-relative path or glob per line, e.g.
`surveillance/**/*.py`, `tools/field_test.py`, `vehicle_tracker.py`, `violations/**/*.py`, `bd_vehicles_best.pt`,
`models/plate_detector.onnx`, `models/bd_plate_chars.pt`, `models/bd_plate_ocr_v4_best.pt`, `models/helmet_cls.pt`,
`serverless/*.py`, `serverless/requirements.txt`. The site builds an uncompressed tar of those files (sorted,
fixed mtimes), names it by its SHA-256 and caches it in `DATA/gpu_bundle/`. Never include `.env`, `*.db`, `data/`,
`Dataset02/`, `.claude/`, `deploy/`, `tests/`.

## 7. Results tar layout (worker writes, site imports)

Top folder `run/` = the field-test cache dir, light parts only: `meta.json`, `stage_*.json`, `tracks.jsonl` (if
under 200 MB), `rules/` (events.json, wrongway_view*.jpg, crossings.json), `render/events/` (stills + clips named
`<CODE>_<tid>_f<frame>.jpg|.mp4`), `plates/plates.json` and `plates/best/`, `report/` (index.html + its files),
`roadmarks/`, `roadrules/`, `turns/`, and `worker.json` (the same `worker` dict). Excluded: `helmet/crops/`,
`plates/samples/`, `background/samples/`, `indicators/part_*.npz`, `render/annotated.mp4`. Example of real
contents: `Dataset02/results/v1/` on the laptop (read small files only).

Site import: safe extraction (no absolute paths, no `..`, no links, size cap), then one case per event in
`rules/events.json` whose code is in `GPU_RULES`, via the existing `store.add_violation(...)`, with the camera
row made for the upload (`kind` = `"gpu"`). Evidence (still, clip, plate crop) is COPIED under
`DATA/evidence/gpu/<job_id>/` so it outlives the 3-day cleanup. Plate text comes from `plates/plates.json` for
that track when it was read.

## 8. Qwen review: `surveillance/vlm_review.py` (vlm-review agent)

```python
def review_case(store, vid, data_dir) -> dict
    # {"verdict": "violation"|"not_violation"|"unsure", "confidence": float, "police_note": str,
    #  "driver_explanation": str, "model": str, "tokens": int, "error": str}
    # Saved as JSON in violations.vlm with vlm_status 'done' / 'failed'. Never raises.
def route_case(store, vid, data_dir, review) -> str
    # "auto_issued" | "police" | "police_not_violation"; issues the citation when auto_issued
def review_job(store, case_ids, data_dir, progress=None) -> dict   # counts per route; the site calls this
```

Auto-issue only when: verdict `violation`, confidence >= `VLM_AUTO_ISSUE_MIN_CONF`, plate read, no API error. It
confirms the case as the system reviewer ("AI check (<model>)", no user id; records before 2026-11-21 say "Qwen reviewer (<model>)") and issues the citation through
`surveillance/citation.py` with the driver explanation stored on the citation. Recipient: the plate's registered
owner, else the `DEMO_CITATION_RECIPIENT` account. With `DEMO_SKIP_PLATE_MATCH=1` (demo phase) the plate check
and the registry are skipped and every citation goes to the `DEMO_CITATION_RECIPIENT` account. The driver explanation is plain English, 2-4 sentences, says
what the vehicle did and which rule it broke; date, time, place and plate are filled in from the record, never
written by the model.

Citations table gains `recipient_user_id INTEGER` and `explanation TEXT DEFAULT ''` (site-backend agent adds the
columns in store.py with a migration; the vlm-review agent writes them through `citation.py`).

## 9. File ownership (one owner per file; do not edit files you do not own)

| Agent | Owns |
|---|---|
| site-backend | `surveillance/server.py`, `surveillance/store.py`, `surveillance/gpu_jobs.py` (new), `surveillance/access_policy.py` (new), `surveillance/google_signin.py`, `surveillance/webauth.py`, `surveillance/auth.py`, `deploy/*`, `tests/test_gpu_jobs.py`, `tests/test_access_policy.py`, existing tests of these modules |
| vlm-review | `surveillance/vlm_review.py` (new), `surveillance/citation.py`, `tests/test_vlm_review.py`, existing citation tests |
| worker | `serverless/*` (new: `handler.py`, `start.sh`, `run_pipeline.py`, `requirements.txt`, `bundle_manifest.txt`), `tests/test_serverless_worker.py` |
| pipeline-hardening | `surveillance/fieldtest/*.py`, `tests/test_fieldtest_*.py` |
| frontend (second wave) | `web/*` |

Rules for every agent: no git commands; no heavy processing on this laptop (no full-video runs; tests use tiny
synthetic inputs and mocks); tests are unittest: `.venv/bin/python -m unittest tests.test_x tests.test_y`
(pytest is not installed); never print a secret. The citations columns `recipient_user_id` and `explanation`
already exist in store.py (the lead added them, with the migration).
