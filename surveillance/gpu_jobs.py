"""The GPU analysis service, as the website sees it (docs/fieldtest/GPU_SERVICE.md).

The website's small VM never analyses video. An administrator uploads a video; this module sends it, as a Runpod
Serverless job, to a GPU worker that fetches everything it needs from this site over signed links, runs the field-test
pipeline, and uploads a results archive back. The site then unpacks the archive, turns each flagged event into a case,
hands the cases to the Qwen reviewer (surveillance/vlm_review.py) and, three days after the job was last used,
deletes the raw video and the run files (the evidence the cases and citations use is kept).

    uploaded -> queued -> running -> importing -> reviewing -> done        or   failed / cancelled

What lives here
    configuration     read from the environment when asked, never at import
    signed links      HMAC-signed, expiring URLs: the worker has no account, the signature is its only credential
    the code bundle   a tar of the files listed in serverless/bundle_manifest.txt, named by its SHA-256
    the Runpod client urllib only; the API key travels in a header and never into a log line
    results import    safe unpacking, one case per event, evidence copied under data/evidence/gpu/<job>/
    GpuService        a poller thread: one job at Runpod at a time, results imported one at a time, expired jobs removed

Nothing in the logs or the API ever carries a full signed link: log lines go through mask().
"""

import hashlib
import hmac
import importlib
import json
import os
import re
import shutil
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlsplit

from .citation import resolve_under

ROOT = Path(__file__).resolve().parents[1]
RUNPOD_API = "https://api.runpod.ai/v2"

LINK_MAX_AHEAD_SEC = 12 * 3600       # the contract's ceiling on how far ahead a link may expire
LINK_TTL_SEC = 11 * 3600             # what the site issues: a queued job may wait for a cold GPU worker
RESULTS_MAX_BYTES = 3 << 30          # the results upload is refused beyond this
UPLOAD_MAX_BYTES = 8 << 30           # so is a video
MAX_EXTRACT_BYTES = 8 << 30          # and an archive that unpacks to more than this
MAX_EXTRACT_MEMBERS = 200_000
CLEANUP_EVERY_SEC = 3600
RUN_AREAS = ("report", "render", "plates", "rules", "roadmarks", "roadrules", "turns", "indicators")
RUNPOD_DONE = {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}

# Used when serverless/bundle_manifest.txt (written by the worker's author) is not there yet.
DEFAULT_MANIFEST = ("surveillance/**/*.py", "tools/field_test.py", "vehicle_tracker.py", "violations/**/*.py",
                    "bd_vehicles_best.pt", "models/plate_detector.onnx", "models/bd_plate_chars.pt",
                    "models/bd_plate_ocr_v4_best.pt", "models/helmet_cls.pt", "serverless/*.py",
                    "serverless/requirements.txt")
# Whatever the manifest says, these never go into the bundle: secrets, databases, footage, the tests.
NEVER_DIRS = {".git", ".venv", "venv", "__pycache__", "data", "Dataset02", ".claude", "deploy", "tests",
              "publications", "node_modules", "videos", "runs"}
NEVER_NAMES = re.compile(r"(^\.env|\.db$|\.db-wal$|\.db-shm$|\.sqlite3?$|\.pem$|\.key$|\.pyc$|\.mp4$|\.mov$|\.zip$)",
                         re.IGNORECASE)

# Callbacks told when a job changes: server.py wires one to the dashboard's live feed.
on_change = []


# ---------------------------------------------------------------- configuration

def _env(name, default=""):
    return (os.environ.get(name) or default).strip()


def backend():
    """'runpod' when uploads go to the GPU service (the old CPU analysis then answers 410), else 'local'."""
    return "runpod" if _env("ANALYSIS_BACKEND").lower() == "runpod" else "local"


def missing_settings():
    """Names (never values) of the settings the GPU service still needs."""
    return [n for n in ("RUNPOD_API_KEY", "RUNPOD_ENDPOINT_ID", "GPU_LINK_SECRET", "PUBLIC_BASE_URL") if not _env(n)]


def configured():
    return not missing_settings()


def gpu_rules():
    """The rule codes imported as cases (V6, helmet, stays off until its classifier is retrained)."""
    return [c.strip().upper() for c in _env("GPU_RULES", "V4,V5,V12,V13").split(",") if c.strip()]


# Rules an admin may switch on for one job only, as a test. V6 (no helmet): its classifier is not retrained yet, so
# its cases are never issued straight away: vlm_review has no driver explanation for V6, so every V6 case goes to
# police review, whatever the AI check says.
TEST_RULES = ("V6",)


def job_rules(job):
    """The rule codes for one job: the site's (GPU_RULES) plus the test rules switched on for this job."""
    rules = gpu_rules()
    return rules + [c for c in (job.get("extra_rules") or []) if c in TEST_RULES and c not in rules]


def _number(name, default, low, high):
    try:
        value = float(_env(name, str(default)))
    except ValueError:
        return default
    return value if low <= value <= high else default


def ttl_days():
    return _number("UPLOAD_TTL_DAYS", 3, 0.0001, 3650)


def timeout_min():
    return int(_number("GPU_JOB_TIMEOUT_MIN", 120, 1, 1440))


def mask(text):
    """`text` with the query string of any signed link hidden: the signature is a credential."""
    return re.sub(r"([?&](?:exp|sig)=)[^&\s\"'<>]*", r"\1...", str(text))


def log(msg):
    print(f"[gpu] {mask(msg)}", flush=True)


def _changed(job_id, status):
    for cb in list(on_change):
        try:
            cb({"type": "gpu_job", "id": job_id, "status": status})
        except Exception:                                    # noqa: BLE001 - a dashboard must not stop a job
            pass


# ---------------------------------------------------------------- signed links

def sign(method, path, exp):
    """The signature for `METHOD\\npath\\nexp`. Empty when GPU_LINK_SECRET is not set (nothing then verifies)."""
    secret = _env("GPU_LINK_SECRET").encode()
    if not secret:
        return ""
    return hmac.new(secret, f"{method.upper()}\n{path}\n{int(exp)}".encode(), hashlib.sha256).hexdigest()


def signed_url(method, path, ttl=LINK_TTL_SEC, now=None, base=None):
    """The full URL a worker uses, valid for `ttl` seconds (never more than 12 hours)."""
    exp = int((time.time() if now is None else now) + min(ttl, LINK_MAX_AHEAD_SEC - 60))
    base = (base if base is not None else _env("PUBLIC_BASE_URL")).rstrip("/")
    return f"{base}{path}?exp={exp}&sig={sign(method, path, exp)}"


def check_link(method, path, exp, sig, now=None):
    """'ok', 'invalid' or 'expired'. A link that does not verify is 'invalid' whatever else is wrong with it, so
    only a link this site really issued can be told it has expired. HEAD is checked as GET."""
    method = "GET" if method.upper() == "HEAD" else method.upper()
    try:
        exp = int(exp)
    except (TypeError, ValueError):
        return "invalid"
    want = sign(method, path, exp)
    if not want or not isinstance(sig, str) or not hmac.compare_digest(want, sig.lower()):
        return "invalid"
    now = time.time() if now is None else now
    if exp < now:
        return "expired"
    if exp > now + LINK_MAX_AHEAD_SEC + 60:
        return "invalid"                  # a link claiming more than 12 hours was not made by this code
    return "ok"


# ---------------------------------------------------------------- the code bundle

def manifest_patterns(root=ROOT):
    """The patterns in serverless/bundle_manifest.txt, else the default list from the contract."""
    f = Path(root) / "serverless" / "bundle_manifest.txt"
    try:
        lines = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines()]
    except OSError:
        return list(DEFAULT_MANIFEST)
    found = [ln for ln in lines if ln and not ln.startswith("#")]
    return found or list(DEFAULT_MANIFEST)


def _allowed_in_bundle(rel):
    parts = PurePosixPath(rel).parts
    return not any(p in NEVER_DIRS for p in parts[:-1]) and not NEVER_NAMES.search(parts[-1])


def bundle_files(root=ROOT, patterns=None):
    """Sorted repo-relative paths matched by the patterns: real files inside `root` only."""
    root = Path(root).resolve()
    out = set()
    for pat in patterns if patterns is not None else manifest_patterns(root):
        if not pat or pat.startswith("/") or ".." in PurePosixPath(pat).parts:
            continue
        for p in root.glob(pat):
            try:
                real = p.resolve()
            except OSError:
                continue
            if not real.is_file() or not real.is_relative_to(root):
                continue
            rel = p.relative_to(root).as_posix()
            if _allowed_in_bundle(rel):
                out.add(rel)
    return sorted(out)


def _fingerprint(root, files):
    h = hashlib.sha256()
    for rel in files:
        st = (Path(root) / rel).stat()
        h.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_bundle(data_dir, root=ROOT):
    """The code + models tar for the workers: {"sha256", "bytes", "path", "files"}.

    Uncompressed, files sorted, every timestamp and owner fixed, so the same files always give the same SHA-256.
    It is cached in data/gpu_bundle/<sha256>.tar and rebuilt only when a listed file's size or mtime changes."""
    root = Path(root).resolve()
    out_dir = Path(data_dir) / "gpu_bundle"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = bundle_files(root)
    if not files:
        raise RuntimeError("the code bundle would be empty: check serverless/bundle_manifest.txt")
    fp = _fingerprint(root, files)
    index = out_dir / "index.json"
    try:
        cached = json.loads(index.read_text())
        if cached.get("fingerprint") == fp and (out_dir / f"{cached['sha256']}.tar").is_file():
            return {"sha256": cached["sha256"], "bytes": cached["bytes"], "files": len(files),
                    "path": out_dir / f"{cached['sha256']}.tar"}
    except (OSError, ValueError, KeyError):
        pass
    part = out_dir / f"build-{os.getpid()}-{int(time.time() * 1000)}.part"
    try:
        with tarfile.open(part, "w", format=tarfile.GNU_FORMAT) as tar:
            for rel in files:
                src = root / rel
                info = tar.gettarinfo(str(src), arcname=rel)
                info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
                info.mode = 0o755 if rel.endswith(".sh") else 0o644
                with open(src, "rb") as f:
                    tar.addfile(info, f)
        sha = _sha256_file(part)
        final = out_dir / f"{sha}.tar"
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)
    index.write_text(json.dumps({"fingerprint": fp, "sha256": sha, "bytes": final.stat().st_size}))
    for old in sorted(out_dir.glob("*.tar"), key=lambda p: p.stat().st_mtime, reverse=True)[2:]:
        old.unlink(missing_ok=True)       # keep this one and the one before it
    return {"sha256": sha, "bytes": final.stat().st_size, "files": len(files), "path": final}


# ---------------------------------------------------------------- the Runpod client

class GpuError(Exception):
    """The GPU service could not do what was asked. `transient` errors are worth retrying on the next tick."""

    def __init__(self, message, status=None, transient=False):
        super().__init__(message)
        self.status = status
        self.transient = transient


def _http(method, url, payload=None, headers=None, timeout=30):
    """One HTTPS call: (status code, parsed JSON or {}). The only place the network is touched, so tests replace it."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, raw = resp.status, resp.read(4 << 20)
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read(1 << 16)
    try:
        return status, json.loads(raw or b"{}")
    except ValueError:
        return status, {}


def _runpod(method, path, payload=None):
    url = f"{RUNPOD_API}/{_env('RUNPOD_ENDPOINT_ID')}/{path}"
    try:
        status, body = _http(method, url, payload, {"Authorization": f"Bearer {_env('RUNPOD_API_KEY')}"})
    except (OSError, TimeoutError, urllib.error.URLError):
        raise GpuError("Could not reach the GPU service", transient=True) from None
    if status in (401, 403):
        raise GpuError("The GPU service refused the site's API key", status)
    if status == 404:
        raise GpuError("The GPU service does not know that job or endpoint", 404)
    if status == 429 or status >= 500:
        raise GpuError(f"The GPU service is busy or down (HTTP {status})", status, transient=True)
    if status >= 400:
        raise GpuError(f"The GPU service refused the request (HTTP {status})", status)
    return body if isinstance(body, dict) else {}


def runpod_submit(job_input, minutes=None):
    """Start a job; returns Runpod's job id."""
    body = _runpod("POST", "run", {"input": job_input,
                                   "policy": {"executionTimeout": int((minutes or timeout_min()) * 60000)}})
    if not body.get("id"):
        raise GpuError("The GPU service did not return a job id")
    return str(body["id"])


def runpod_status(runpod_id):
    return _runpod("GET", f"status/{runpod_id}")


def runpod_cancel(runpod_id):
    return _runpod("POST", f"cancel/{runpod_id}")


def _progress_text(body):
    """The worker's latest progress line from a /status answer, whatever shape Runpod puts it in."""
    out = body.get("output")
    if isinstance(out, str):
        return out[:120]
    if isinstance(out, dict):
        out = out.get("progress") or out.get("message") or out.get("output")
        return out[:120] if isinstance(out, str) else ""
    if isinstance(out, list):
        for item in reversed(out):
            if isinstance(item, dict):
                item = item.get("output") or item.get("progress")
            if isinstance(item, str) and item:
                return item[:120]
    return ""


# ---------------------------------------------------------------- paths of one job

def valid_job_id(job_id):
    return bool(re.fullmatch(r"[0-9a-f]{32}", job_id or ""))


def new_job_id():
    return uuid.uuid4().hex


def upload_dir(data_dir, job_id):
    return Path(data_dir) / "uploads" / job_id


def runs_dir(data_dir, job_id):
    return Path(data_dir) / "runs" / job_id


def evidence_dir(data_dir, job_id):
    return Path(data_dir) / "evidence" / "gpu" / job_id


def results_path(data_dir, job_id):
    return upload_dir(data_dir, job_id) / "results.tar"


def video_file(data_dir, job):
    """The job's uploaded video if it is still on the disk and really inside its own folder, else None."""
    rel = job.get("video_path") or ""
    if not rel:                                  # a video that lives on Drive is never on this machine
        return None
    base = Path(data_dir) / "uploads" / job["id"]
    try:
        f = (Path(data_dir) / rel).resolve()
    except (OSError, ValueError):
        return None
    return f if f.is_file() and f.is_relative_to(base.resolve()) else None


def run_file(data_dir, job_id, area, path):
    """A file from an unpacked run for the report pages, or None. Only the listed folders can be read, and the
    path may not leave them (resolve_under refuses '..', links pointing out and anything absolute)."""
    if not valid_job_id(job_id) or area not in RUN_AREAS:
        return None
    if area == "report" and not path:
        path = "index.html"
    return resolve_under(runs_dir(data_dir, job_id) / "run" / area, path)


# ---------------------------------------------------------------- what the admin typed: a Drive link, a slice

DRIVE_HOSTS = ("drive.google.com", "docs.google.com")
DRIVE_ID = re.compile(r"[A-Za-z0-9_-]{20,128}")


def parse_drive_link(text):
    """The Google Drive file id in a shared link, or ValueError with a plain reason.

    Accepted: drive.google.com/file/d/<id>/..., drive.google.com/open?id=<id>, drive.google.com/uc?id=<id> and
    docs.google.com/...id=<id>. Folder links are refused, as is any other host (including a look-alike such as
    drive.google.com.example.com or one hidden in the user-info part of the address) and any id that is not 20 or
    more letters, digits, '-' or '_'. Nothing is fetched here: the worker downloads the file."""
    text = (text or "").strip()
    if not text or len(text) > 2000:
        raise ValueError("Paste the Google Drive link of one video file")
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise ValueError("That does not look like a link") from None
    if parts.scheme not in ("http", "https") or port not in (None, 80, 443):
        raise ValueError("That does not look like a Google Drive link")
    if (parts.hostname or "").lower() not in DRIVE_HOSTS:
        raise ValueError("Only drive.google.com and docs.google.com links are accepted")
    path = parts.path
    if "/folders/" in path or path.rstrip("/").endswith("/folders") or "folderview" in path:
        raise ValueError("That is a folder link: share one video file, not a folder")
    found = re.search(r"/d/([^/?#]+)", path)
    if found:
        file_id = found.group(1)
    else:
        ids = parse_qs(parts.query).get("id") or []
        if len(ids) != 1:
            raise ValueError("The link has no Drive file id in it")
        file_id = ids[0]
    if not DRIVE_ID.fullmatch(file_id):
        raise ValueError("That does not look like a Google Drive file id")
    return file_id


def parse_trim(start_s, duration_s):
    """{"start_s", "duration_s"} for the slice the admin asked for, or None for the whole video.

    Both fields empty = whole video. A length alone means "the first N seconds"; a start alone is refused (how long?).
    Start must be 0 or more (at most 24 hours in), the length 5 to 3600 seconds. ValueError with a plain reason."""
    def number(raw, what):
        raw = ("" if raw is None else str(raw)).strip()
        if not raw:
            return None
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{what} must be a number of seconds") from None
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{what} must be a number of seconds")
        return int(value) if value == int(value) else round(value, 3)

    start, length = number(start_s, "Start at"), number(duration_s, "Length")
    if start is None and length is None:
        return None
    if length is None:
        raise ValueError("Give a length (5 to 3600 seconds) as well as a start")
    start = 0 if start is None else start
    if not 0 <= start <= 86400:
        raise ValueError("Start at must be 0 or more seconds")
    if not 5 <= length <= 3600:
        raise ValueError("Length must be between 5 and 3600 seconds")
    return {"start_s": start, "duration_s": length}


# ---------------------------------------------------------------- creating, cancelling, re-running

def register_job(store, data_dir, job_id, video_file_path, video_name, created_by=None, start_time=None,
                 start_how="", name="", location="", drive_id="", trim=None, extra_rules=()):
    """Make the camera row and the job row for a video that is already saved at `video_file_path`, or (with
    `drive_id`, and no file) for one the worker will download from Google Drive. `trim` is the slice to analyse.

    The camera is an ordinary kind 'file' camera (the cameras table only allows 'file' and 'live'); what marks it as
    analysed by the GPU service is settings.analysis == "gpu" (see is_gpu_camera), so nothing on the site ever tries
    to analyse it locally. `extra_rules` are test rules (TEST_RULES) switched on for this job only."""
    extra_rules = tuple(dict.fromkeys(str(c).strip().upper() for c in (extra_rules or ()) if str(c).strip()))
    unknown = [c for c in extra_rules if c not in TEST_RULES]
    if unknown:
        raise ValueError(f"Only {', '.join(TEST_RULES)} can be switched on for one job (not {', '.join(unknown)})")
    drive = bool(drive_id)
    if drive:
        source, rel, size = f"drive:{drive_id}", None, 0
    else:
        video_file_path = Path(video_file_path)
        source, rel = str(video_file_path), video_file_path.relative_to(Path(data_dir)).as_posix()
        size = video_file_path.stat().st_size
    cid = store.add_camera(
        (name or "").strip()[:80] or Path(video_name).stem[:80] or "GPU upload", "file", source,
        (location or "").strip()[:120], start_time.isoformat(timespec="seconds") if start_time else None, start_how,
        {"analysis": "gpu", "gpu_job_id": job_id})
    job = store.add_gpu_job(job_id, cid, rel, video_name, size, created_by, "drive" if drive else "upload",
                            drive_id or "", trim, extra_rules)
    _changed(job_id, "uploaded")
    return job


def is_gpu_camera(cam):
    """True for a camera made for a GPU upload: its video is analysed on the GPU service, never on this machine."""
    return bool(cam) and (cam.get("settings") or {}).get("analysis") == "gpu"


def cancel_job(store, job_id):
    """Cancel a job that has not finished at the GPU. Raises ValueError for one that cannot be cancelled."""
    job = store.gpu_job(job_id)
    if job is None:
        raise LookupError("No such job")
    if job["status"] not in ("uploaded", "queued", "running"):
        raise ValueError(f"A job that is {job['status']} cannot be cancelled")
    if job["runpod_job_id"] and job["status"] in store.GPU_ACTIVE:
        try:
            runpod_cancel(job["runpod_job_id"])
        except GpuError as e:
            log(f"cancel of {job_id[:8]} at the GPU service failed: {e}")
    store.update_gpu_job(job_id, status="cancelled", progress="", error="")
    _changed(job_id, "cancelled")
    return store.gpu_job(job_id)


def rerun_job(store, data_dir, job_id, created_by=None):
    """Run the same video again as a NEW job (with its own camera, so the first job's cases are untouched), with the
    same slice. An uploaded video is hard-linked (or copied) so each job's 3-day clock deletes only its own copy; a
    video that lives on Drive is simply downloaded again by the worker."""
    job = store.gpu_job(job_id)
    if job is None:
        raise LookupError("No such job")
    if job["status"] in ("uploaded", "queued", "running", "importing", "reviewing"):
        raise ValueError("This job is still in progress")
    cam = store.camera(job["camera_id"]) if job["camera_id"] else None
    start = None
    if cam and cam.get("start_time"):
        try:
            start = datetime.fromisoformat(cam["start_time"])
        except ValueError:
            start = None
    again = ((cam or {}).get("start_time_source", ""), f"{(cam or {}).get('name') or 'GPU upload'} (rerun)",
             (cam or {}).get("location", ""))
    new_id = new_job_id()
    if job["video_source"] == "drive":
        return register_job(store, data_dir, new_id, None, job["video_name"], created_by, start, *again,
                            drive_id=job["drive_id"], trim=job["trim"], extra_rules=job.get("extra_rules") or ())
    src = video_file(data_dir, job)
    if job["deleted_at"] or src is None:
        raise FileNotFoundError("The video was removed from the site; upload it again")
    dest_dir = upload_dir(data_dir, new_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)
    return register_job(store, data_dir, new_id, dest, job["video_name"], created_by, start, *again,
                        trim=job["trim"], extra_rules=job.get("extra_rules") or ())


def remove_job_files(data_dir, job_id):
    """Delete the raw upload and the unpacked run. The copied evidence stays."""
    for d in (upload_dir(data_dir, job_id), runs_dir(data_dir, job_id)):
        shutil.rmtree(d, ignore_errors=True)


def forget_camera(store, data_dir, camera_id):
    """A GPU camera is being deleted: its jobs' files and copied evidence go with it."""
    for job in store.gpu_jobs_of_camera(camera_id):
        remove_job_files(data_dir, job["id"])
        shutil.rmtree(evidence_dir(data_dir, job["id"]), ignore_errors=True)
        store.update_gpu_job(job["id"], deleted_at=_now(), result_dir=None, camera_id=None)


def cleanup_expired(store, data_dir, now=None):
    """Remove the raw video and run files of jobs last used more than UPLOAD_TTL_DAYS ago. Returns their ids.

    The clock is `last_used_at`, restarted by anyone who opens the job or its report. A job that never ran
    (still `uploaded` after the whole period) is cancelled and cleared too. Evidence the cases use is not touched."""
    now = now or datetime.now()
    cutoff = (now - timedelta(days=ttl_days())).isoformat(timespec="seconds")
    gone = []
    for job in store.expired_gpu_jobs(cutoff):
        remove_job_files(data_dir, job["id"])
        fields = {"deleted_at": now.isoformat(timespec="seconds"), "result_dir": None, "progress": ""}
        if job["status"] == "uploaded":
            fields.update(status="cancelled", error="Expired before it was sent to the GPU service")
        store.update_gpu_job(job["id"], **fields)
        _changed(job["id"], fields.get("status", job["status"]))
        gone.append(job["id"])
    if gone:
        log(f"removed the files of {len(gone)} expired job(s)")
    return gone


def _now():
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- the job a worker receives

def build_input(store, data_dir, job, bundle=None):
    """The Runpod input for a job (contract section 5). Every link is signed, expires in 11 hours, and is never logged."""
    bundle = bundle or build_bundle(data_dir)
    rules = job_rules(job)
    if job.get("video_source") == "drive":
        video = {"drive_id": job["drive_id"], "name": job["video_name"]}      # the worker downloads it from Drive
    else:
        video = {"url": signed_url("GET", f"/api/gpu/jobs/{job['id']}/video"), "name": job["video_name"],
                 "bytes": job["video_bytes"]}
    opts = {"rules": rules, "helmet": "V6" in rules, "time_budget_s": max(60, timeout_min() * 60 - 120)}
    if job.get("trim"):
        opts["trim"] = {"start_s": job["trim"]["start_s"], "duration_s": job["trim"]["duration_s"]}
    return {"job_id": job["id"],
            "bundle": {"url": signed_url("GET", f"/api/gpu/bundle/{bundle['sha256']}.tar"), "sha256": bundle["sha256"]},
            "video": video, "results_url": signed_url("PUT", f"/api/gpu/jobs/{job['id']}/results"), "opts": opts}


# ---------------------------------------------------------------- results: safe unpacking

class UnsafeArchive(Exception):
    pass


def safe_extract(tar_path, dest, max_bytes=MAX_EXTRACT_BYTES, max_members=MAX_EXTRACT_MEMBERS, top="run"):
    """Unpack the results tar into `dest`, member by member, refusing anything that is not a plain file or folder
    under `<top>/`: absolute paths, '..', links of any kind, devices, more members or bytes than the caps.

    Files are written by hand rather than with extractall, so no archive can create a link, set a mode or land
    outside `dest`. Raises UnsafeArchive (and leaves whatever it had written; the caller removes it)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    total = count = 0
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf:
            count += 1
            if count > max_members:
                raise UnsafeArchive("the archive has too many files")
            name = m.name
            if not name or "\0" in name or "\\" in name or name.startswith("/") or re.match(r"^[A-Za-z]:", name):
                raise UnsafeArchive(f"unsafe path in the archive: {name[:60]!r}")
            parts = PurePosixPath(name).parts
            if ".." in parts:
                raise UnsafeArchive(f"unsafe path in the archive: {name[:60]!r}")
            if not parts:
                continue
            if m.issym() or m.islnk():
                raise UnsafeArchive(f"a link in the archive: {name[:60]!r}")
            if not (m.isfile() or m.isdir()):
                raise UnsafeArchive(f"a special file in the archive: {name[:60]!r}")
            if parts[0] != top:
                raise UnsafeArchive(f"a path outside {top}/ in the archive: {name[:60]!r}")
            target = (root / Path(*parts)).resolve()
            if target != root and root not in target.parents:
                raise UnsafeArchive(f"unsafe path in the archive: {name[:60]!r}")
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            total += m.size
            if total > max_bytes:
                raise UnsafeArchive("the archive unpacks to too much data")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            with open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            os.chmod(target, 0o644)
    return {"files": count, "bytes": total}


# ---------------------------------------------------------------- results: one case per event

def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def plate_bangla(text_en):
    """'DHAKA METRO-GA 22-3473' written in Bangla script, '' if it does not have that shape."""
    m = re.fullmatch(r"([A-Z]+)( METRO)?-([A-Z]+) (\d{2})-(\d{4})", (text_en or "").strip().upper())
    if not m:
        return ""
    try:
        from .anpr import CITY, CLASS_LETTER, DIGITS, METRO
    except Exception:                                        # noqa: BLE001 - the English text is the record anyway
        return ""
    city = next((bn for bn, en in CITY.values() if en == m[1]), None)
    letter = next((bn for bn, en in CLASS_LETTER.values() if en == m[3]), None)
    if not city or not letter:
        return ""
    digits = "".join(DIGITS[int(d)] for d in m[4] + m[5])
    return f"{city}{' ' + METRO[0] if m[2] else ''}-{letter} {digits[:2]}-{digits[2:]}"


def _copy(src, dst_dir, name):
    """Copy a file into the job's evidence folder; returns its file name there, or None if there was no such file."""
    src = Path(src)
    if not src.is_file():
        return None
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / name)
    return name


def import_run(store, data_dir, job, run_dir):
    """Turn the events of an unpacked run into cases. Returns the summary dict (with the new case ids).

    One case per event in rules/events.json whose code is in GPU_RULES, through the ordinary store.add_violation,
    on the camera made for the upload. The still, the clip and the plate picture are COPIED to
    data/evidence/gpu/<job>/ so they outlive the 3-day clean-up. The plate text is taken from plates/plates.json
    only when the number was read; a conflicting or unreadable plate leaves the case's plate empty (the police see
    the picture) rather than guessing."""
    run_dir, data_dir = Path(run_dir), Path(data_dir)
    cid = job["camera_id"]
    cam = store.camera(cid) if cid else None
    if cam is None:
        raise RuntimeError("The camera made for this upload no longer exists")
    events_doc = _read_json(run_dir / "rules" / "events.json", {}) or {}
    events = events_doc.get("events", []) if isinstance(events_doc, dict) else []
    meta = _read_json(run_dir / "meta.json", {}) or {}
    plates = _read_json(run_dir / "plates" / "plates.json", {}) or {}
    wanted = set(job_rules(job))
    start = None
    if cam.get("start_time"):
        try:
            start = datetime.fromisoformat(cam["start_time"])
        except ValueError:
            start = None
    ev_dir = evidence_dir(data_dir, job["id"])
    rel_dir = f"evidence/gpu/{job['id']}"
    fps = float(meta.get("fps") or 0)
    frames = int(meta.get("n_frames") or 0)
    run_id = store.start_run(cid, None, "gpu")
    summary = {"events": len(events), "imported": 0, "by_code": {}, "skipped": {}, "plates_read": 0, "case_ids": []}
    wrongway_view = {}
    for ev in events:
        code = str(ev.get("code") or "").upper()
        if code not in wanted:
            summary["skipped"][code] = summary["skipped"].get(code, 0) + 1
            continue
        tid, frame, t = ev.get("tid"), ev.get("f"), float(ev.get("t") or 0)
        stem = f"{code}_{tid}_f{frame}"
        snap = _copy(run_dir / "render" / "events" / f"{stem}.jpg", ev_dir, f"{stem}.jpg")
        clip = _copy(run_dir / "render" / "events" / f"{stem}.mp4", ev_dir, f"{stem}.mp4")
        final = ((plates.get(str(tid)) or {}).get("final")) or {}
        status, text = final.get("status") or "", (final.get("text") or "").strip()
        plate_img = None
        if status in ("read", "conflict"):
            image = final.get("image") or ((plates.get(str(tid)) or {}).get("images") or {}).get("final") or ""
            plate_img = _copy(run_dir / image, ev_dir, f"{stem}_plate.png") if image else None
        details = dict(ev.get("details") or {})
        details.update(source="gpu", job=job["id"], frame=frame, view=ev.get("view"), bbox=ev.get("bbox"),
                       rule_confidence=ev.get("confidence"))
        if status == "conflict":
            details["plate_conflict"] = {"text": text, "confidence": final.get("confidence")}
        extra = []
        if code == "V13":
            view = ev.get("view") or 0
            if view not in wrongway_view:
                wrongway_view[view] = _copy(run_dir / "rules" / f"wrongway_view{view}.jpg", ev_dir,
                                            f"wrongway_view{view}.jpg")
            if wrongway_view[view]:
                extra.append({"label": "scene", "time_s": round(t, 2), "wall_time": "",
                              "path": f"{rel_dir}/{wrongway_view[view]}"})
        rec = {"code": code, "violation": ev.get("title") or code, "track_id": tid, "class": ev.get("cls") or "",
               "class_confidence": ev.get("confidence"), "video_time_s": round(t, 2), "started_s": None,
               "wall_time": (start + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S") if start else "",
               "zone": str(details.get("line") or ""), "areas": "", "kph": None, "details": details}
        vid = store.add_violation(cid, run_id, None, rec, f"{rel_dir}/{snap}" if snap else None, None,
                                  f"{rel_dir}/{clip}" if clip else None, "unreadable", extra)
        if status == "read" and text:
            store.set_plate(vid, "read", plate_bangla(text), text, final.get("confidence"),
                            f"{rel_dir}/{plate_img}" if plate_img else None)
            summary["plates_read"] += 1
        else:
            store.set_plate(vid, "unreadable", "", "", None, f"{rel_dir}/{plate_img}" if plate_img else None)
        summary["imported"] += 1
        summary["by_code"][code] = summary["by_code"].get(code, 0) + 1
        summary["case_ids"].append(vid)
    store.end_run(run_id, "finished", frames, (frames / fps) if fps else 0.0, None)
    return summary


def import_results(store, data_dir, job):
    """Unpack the results archive of a job in status `importing` and import its events. Returns the summary.

    Safe to repeat after a crash: cases a half-finished earlier import made (nothing is reviewed or cited before
    this step ends) are removed first. The archive is deleted once the import has succeeded."""
    data_dir = Path(data_dir)
    tar = results_path(data_dir, job["id"])
    if not tar.is_file():
        raise RuntimeError("The GPU worker's results did not arrive")
    expected = (job.get("summary") or {})
    if expected.get("results_sha256") and _sha256_file(tar) != expected["results_sha256"]:
        raise RuntimeError("The results archive is damaged (checksum differs from the worker's)")
    if job["camera_id"]:
        store.clear_violations(job["camera_id"])
    shutil.rmtree(evidence_dir(data_dir, job["id"]), ignore_errors=True)
    dest = runs_dir(data_dir, job["id"])
    shutil.rmtree(dest, ignore_errors=True)
    try:
        stats = safe_extract(tar, dest)
    except (UnsafeArchive, tarfile.TarError, OSError, EOFError) as e:
        shutil.rmtree(dest, ignore_errors=True)
        raise RuntimeError(f"The results archive could not be unpacked: {e}") from None
    store.update_gpu_job(job["id"], result_dir=f"runs/{job['id']}/run")
    summary = import_run(store, data_dir, job, dest / "run")
    summary.update({k: v for k, v in expected.items() if k.startswith("results_")}, unpacked=stats)
    tar.unlink(missing_ok=True)
    return summary


def run_review(store, data_dir, case_ids, progress=None):
    """Hand the new cases to the Qwen reviewer. The reviewer module is imported here, not at the top, so a site
    without it (or with it broken) still imports results: the cases then simply wait for the police."""
    if not case_ids:
        return {}
    try:
        vlm_review = importlib.import_module(f"{__package__}.vlm_review")
    except Exception as e:                                   # noqa: BLE001 - missing or broken: leave cases pending
        log(f"reviewer not available, cases left for the police: {type(e).__name__}: {e}")
        return {"error": "The automatic reviewer is not available; the cases wait for police review"}
    try:
        return dict(vlm_review.review_job(store, case_ids, data_dir, progress=progress) or {})
    except Exception as e:                                   # noqa: BLE001 - never lose the job over a review
        log(f"review failed, cases left for the police: {type(e).__name__}: {e}")
        return {"error": "The automatic review failed; the cases wait for police review"}


def _short(text, n=300):
    return mask(" ".join(str(text or "").split()))[:n]


def process_job(store, data_dir, job_id):
    """Finish a job whose results are in: import (if still `importing`), review, then `done`. Any failure marks the
    job `failed` with a short reason; nothing here raises."""
    job = store.gpu_job(job_id)
    if job is None or job["status"] not in ("importing", "reviewing"):
        return
    try:
        if job["status"] == "importing":
            store.update_gpu_job(job_id, progress="unpacking the results and creating cases")
            summary = import_results(store, data_dir, job)
            store.update_gpu_job(job_id, status="reviewing", summary={**(job.get("summary") or {}), **summary},
                                 progress=f"{summary['imported']} case(s) created; reviewing")
            _changed(job_id, "reviewing")
            job = store.gpu_job(job_id)
        summary = job.get("summary") or {}
        ids = summary.get("case_ids") or [
            r["id"] for r in store.q("SELECT id FROM violations WHERE camera_id=? AND COALESCE(vlm_status,'') IN"
                                     " ('', 'pending') ORDER BY id", (job["camera_id"],))]

        def progress(*a, **_k):
            text = a[0] if len(a) == 1 and isinstance(a[0], str) else (
                f"review {a[0]} of {a[1]}" if len(a) >= 2 and all(isinstance(x, int) for x in a[:2]) else "")
            if text:                                         # the reviewer sends e.g. "AI check 3/12"
                store.update_gpu_job(job_id, progress=_short(text, 100))

        review = run_review(store, data_dir, ids, progress)
        # A run that failed at the GPU but left partial results ends `failed`, keeping its reason, with its cases.
        final = "failed" if summary.get("partial") else "done"
        store.update_gpu_job(job_id, status=final, progress="", summary={**summary, "review": review})
        _changed(job_id, final)
    except Exception as e:                                   # noqa: BLE001
        log(f"job {job_id[:8]} failed while finishing: {type(e).__name__}: {e}")
        traceback.print_exc()
        before = (store.gpu_job(job_id) or {}).get("error") or ""
        store.update_gpu_job(job_id, status="failed", progress="",
                             error=_short(f"{before} (its results could not be imported: {e})" if before else e))
        _changed(job_id, "failed")


# ---------------------------------------------------------------- the poller

class GpuService:
    """Sends one job at a time to Runpod, watches it every `interval` seconds, and finishes it when it is done.

    `get_store` and `get_data` are called each time, so the server's (and the tests') current store and data folder
    are used. With `inline=True` (tests) the import and review run inside tick() instead of on their own thread."""

    def __init__(self, get_store, get_data, interval=15.0, inline=False):
        self.get_store, self.get_data = get_store, get_data
        self.interval, self.inline = interval, inline
        self._stop = threading.Event()
        self._thread = None
        self._post = None
        self._last_cleanup = 0.0
        self._failures = {}

    @property
    def store(self):
        return self.get_store()

    @property
    def data(self):
        return self.get_data()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="gpu-poller", daemon=True)
        self._thread.start()
        log("poller started" + ("" if configured() else f" (not configured: missing {', '.join(missing_settings())})"))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.tick()

    def tick(self):
        """One pass: watch the running job, send the next waiting one, finish a returned one, clear expired ones."""
        for step in (self._poll_active, self._submit_next, self._finish_next, self._cleanup_maybe):
            try:
                step()
            except Exception as e:                           # noqa: BLE001 - the thread must outlive any one failure
                log(f"{step.__name__} failed: {type(e).__name__}: {e}")

    # -- watching the job at Runpod
    def _poll_active(self):
        for job in self.store.gpu_jobs_in(self.store.GPU_ACTIVE):
            if job["runpod_job_id"]:
                self._poll_one(job)

    def _poll_one(self, job):
        store, jid = self.store, job["id"]
        try:
            body = runpod_status(job["runpod_job_id"])
        except GpuError as e:
            if e.status == 404:
                store.update_gpu_job(jid, status="failed", error="The GPU service lost track of this job", progress="")
                _changed(jid, "failed")
            else:
                log(f"status of {jid[:8]}: {e}")
            return
        state = str(body.get("status") or "").upper()
        if state == "IN_QUEUE":
            if job["status"] != "queued":
                store.update_gpu_job(jid, status="queued", progress="waiting for a GPU worker")
                _changed(jid, "queued")
        elif state == "IN_PROGRESS":
            text = _progress_text(body) or "running on the GPU"
            if job["status"] != "running" or text != job["progress"]:
                store.update_gpu_job(jid, status="running", progress=text)
                _changed(jid, "running")
        elif state == "COMPLETED":
            self._completed(job, body.get("output"))
        elif state == "CANCELLED":
            store.update_gpu_job(jid, status="cancelled", progress="")
            _changed(jid, "cancelled")
        elif state in RUNPOD_DONE:                           # FAILED (the handler crashed) or TIMED_OUT
            out = body.get("output") if isinstance(body.get("output"), dict) else {}
            why = "The GPU job timed out" if state == "TIMED_OUT" else (
                body.get("error") or out.get("error") or "The GPU job failed")
            self._ended_badly(job, why, out.get("worker"))

    def _completed(self, job, output):
        """Runpod says COMPLETED: the handler returned. {"ok": true} is a clean run; {"ok": false, "failure": ...} is
        a failure the worker handled itself (partial results may have been uploaded)."""
        store, jid = self.store, job["id"]
        out = output if isinstance(output, dict) else {}
        worker = out.get("worker")
        if not out.get("ok"):
            self._ended_badly(job, out.get("failure") or out.get("error") or "The GPU worker reported a failure", worker)
            return
        if not results_path(self.data, jid).is_file():
            self._ended_badly(job, "The GPU worker finished but its results did not arrive", worker)
            return
        keep = {k: out[k] for k in ("results_bytes", "results_sha256") if out.get(k) is not None}
        store.update_gpu_job(jid, status="importing", worker=worker if isinstance(worker, dict) else {},
                             progress="results received", summary={**(job.get("summary") or {}), **keep})
        _changed(jid, "importing")

    def _ended_badly(self, job, reason, worker=None):
        """The job failed at the GPU (a handled failure, a crash or a timeout). If the worker still uploaded a results
        archive, import what is in it as PARTIAL results (the cases are real events) and keep the reason on the job;
        otherwise the job is simply failed."""
        store, jid = self.store, job["id"]
        worker = worker if isinstance(worker, dict) else {}
        reason = _short(reason or "The GPU job failed")
        if results_path(self.data, jid).is_file():
            store.update_gpu_job(jid, status="importing", error=reason, worker=worker,
                                 progress="partial results received",
                                 summary={**(job.get("summary") or {}), "partial": True})
            _changed(jid, "importing")
        else:
            store.update_gpu_job(jid, status="failed", error=reason, worker=worker, progress="")
            _changed(jid, "failed")

    # -- sending the next waiting job
    def _submit_next(self):
        store = self.store
        if not configured() or store.gpu_jobs_in(store.GPU_ACTIVE):
            return                                           # one job at Runpod at a time
        waiting = store.gpu_jobs_in(("uploaded",))
        if not waiting:
            return
        job = waiting[0]
        jid = job["id"]
        if job["video_source"] != "drive" and video_file(self.data, job) is None:
            store.update_gpu_job(jid, status="failed", error="The uploaded video is missing from the site", progress="")
            _changed(jid, "failed")
            return
        try:
            payload = build_input(store, self.data, job)
            runpod_id = runpod_submit(payload)
        except GpuError as e:
            n = self._failures[jid] = self._failures.get(jid, 0) + 1
            if not e.transient or n >= 20:
                store.update_gpu_job(jid, status="failed", error=_short(e), progress="")
                _changed(jid, "failed")
            else:
                store.update_gpu_job(jid, progress=f"waiting to reach the GPU service (try {n})")
            log(f"submit of {jid[:8]} failed: {e}")
            return
        self._failures.pop(jid, None)
        store.update_gpu_job(jid, status="queued", runpod_job_id=runpod_id, progress="sent to the GPU service",
                             error="")
        _changed(jid, "queued")
        log(f"job {jid[:8]} sent to the GPU service")

    # -- finishing a job whose results are in (also resumes one a restart interrupted)
    def _finish_next(self):
        if self._post is not None and self._post.is_alive():
            return
        jobs = self.store.gpu_jobs_in(("importing", "reviewing"))
        if not jobs:
            return
        run = lambda: process_job(self.store, self.data, jobs[0]["id"])
        if self.inline:
            run()
        else:
            self._post = threading.Thread(target=run, name="gpu-finish", daemon=True)
            self._post.start()

    def _cleanup_maybe(self):
        if time.time() - self._last_cleanup < CLEANUP_EVERY_SEC:
            return
        self._last_cleanup = time.time()
        cleanup_expired(self.store, self.data)


def job_view(store, job, detail=False):
    """A job as the dashboard may see it: no paths, no signatures, nothing about Runpod's own ids."""
    out = {k: job[k] for k in ("id", "camera_id", "status", "video_name", "video_bytes", "video_source", "trim",
                               "created_at", "updated_at", "last_used_at", "progress", "error", "deleted_at")}
    out["extra_rules"] = list(job.get("extra_rules") or [])
    try:
        expires = datetime.fromisoformat(job["last_used_at"]) + timedelta(days=ttl_days())
        out["expires_at"] = None if job["deleted_at"] else expires.isoformat(timespec="seconds")
    except ValueError:
        out["expires_at"] = None
    s = job.get("summary") or {}
    out["cases"] = s.get("imported")
    out["report_url"] = f"/runs/{job['id']}/report/" if job.get("result_dir") and not job["deleted_at"] else None
    if detail:
        out["summary"] = {k: v for k, v in s.items() if k != "case_ids"}
        out["case_ids"] = s.get("case_ids", [])
        out["worker"] = job.get("worker") or {}
        out["drive_id"] = job.get("drive_id") or ""
    return out
