#!/usr/bin/env python3
"""Runpod Serverless queue handler: one job = one video analysed by the field-test pipeline.

Started by serverless/start.sh (downloaded from the site on every cold start, so this file stays small and stable; the
heavy logic that changes more often, serverless/run_pipeline.py, travels inside the code bundle).

Per job (input and output: docs/fieldtest/GPU_SERVICE.md section 5):
  1. validate the input;
  2. fetch the code + models bundle by its SHA-256 into a per-hash cache folder and unpack it once (a warm worker skips this);
  3. get the video: stream it from its signed link to disk (retries, resumes with a Range header), or, when the input names
     a Google Drive file (`video: {"drive_id": ...}`), download it with gdown (3 tries; Drive's daily quota and a file that
     is not shared as "Anyone with the link" are handled failures with a plain reason);
     with opts.trim the slice is cut right away (ffmpeg stream copy) and the full download is deleted;
  4. run serverless/run_pipeline.py from the bundle in a child process and pass its "@@progress <stage> <pct>%" lines on
     to Runpod with progress_update;
  5. pack the light results into a tar (section 7) and PUT it to results_url (retries);
  6. return {"ok", "results_bytes", "results_sha256", "worker"}, or {"ok": false, "failure", "worker"} (partial results are
     still uploaded when the pipeline got far enough to produce any), and delete the job's working folder.
A handled failure never uses the key "error": Runpod would cut the output down to it and drop "worker". Only a crash of the
handler itself (a bug) is raised, which Runpod shows as FAILED.
Time budget: opts.time_budget_s (job timeout minus 120 s) is turned into the time left for the pipeline, which starts no new
stage after ~80 % of it and stops a running one just before it ends, so the tar is always built and uploaded in time.
Signed links are never printed: every log line and every error text goes through mask(). The only imports from outside
the standard library are runpod (guarded, so tests run without it).
"""
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from fnmatch import fnmatch
from pathlib import Path

try:                                # not installed on a laptop: only the Runpod loop needs it
    import runpod
except ImportError:                 # pragma: no cover
    runpod = None

# Files the pipeline cannot start without (helmet_cls.pt only when the job asks for the helmet stage).
REQUIRED_FILES = ("tools/field_test.py", "serverless/run_pipeline.py", "bd_vehicles_best.pt", "models/plate_detector.onnx",
                  "models/bd_plate_chars.pt", "models/bd_plate_ocr_v4_best.pt")
HELMET_FILE = "models/helmet_cls.pt"
# Section 7: what is NOT packed (paths inside the cache folder). Big, regenerable, or only useful for debugging.
EXCLUDE_PATHS = ("helmet/crops", "plates/samples", "plates/sheets", "background/samples", "render/annotated.mp4")
EXCLUDE_GLOBS = ("indicators/part_*.npz", "*.part", "*.tmp", "*/__pycache__/*")
MAX_TRACKS_BYTES = 200 * 1024 * 1024        # tracks.jsonl is shipped only when smaller than this
MAX_RESULTS_BYTES = 2800 * 1024 * 1024      # the site accepts 3 GB; above this the clips go first
MAX_BUNDLE_BYTES = 3 * 1024 ** 3            # sanity cap on an unpacked bundle
LOG_KEEP_BYTES = 1024 * 1024                # worker.log inside the results keeps the last megabyte
JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".ts")
CODE = re.compile(r"^V\d{1,3}$")
DRIVE_ID = re.compile(r"^[A-Za-z0-9_-]{20,}$")
DRIVE_URL = "https://drive.google.com/uc?export=download&id={}"      # only used to find out WHY gdown failed
TRIM_MIN_S, TRIM_MAX_S = 5.0, 3600.0                                  # allowed slice lengths
DRIVE_TRIES = 3
DRIVE_QUOTA_MSG = "Google Drive refused the download: too many downloads today; try later or upload a copy"
DRIVE_PRIVATE_MSG = "the Drive file is not shared as 'Anyone with the link'"
DRIVE_UNSURE_MSG = ("Google Drive refused the download: the file is not shared as 'Anyone with the link', or Drive's daily "
                    "download limit is reached; check the sharing, try later or upload a copy")


class JobError(Exception):
    """A failure with a short readable message for the user (it becomes the job's "failure")."""


# ------------------------------------------------------------------------------------------------ logging, masking

_URL_QUERY = re.compile(r"(https?://[^\s\"'<>?#]+)\?[^\s\"'<>]*")
_SIG_PARAM = re.compile(r"\b(sig|exp|signature|token|key)=[^\s&\"'<>]+", re.I)


def mask(text):
    """Hide the query string of every URL (that is where the signature is) and any stray sig=/token= parameter."""
    return _SIG_PARAM.sub(r"\1=<hidden>", _URL_QUERY.sub(r"\1?<hidden>", str(text)))


def log(msg):
    print(mask(msg), flush=True)


def short(text, n=300):
    text = " ".join(mask(text).split())
    return text if len(text) <= n else text[:n - 3] + "..."


def _sleep(seconds):                # a name of its own so tests can make retries instant
    time.sleep(seconds)


# ------------------------------------------------------------------------------------------------ folders

def home():
    return Path(os.environ.get("WORKER_HOME", "/root/worker"))


def cache_dir():
    return home() / "cache"


def jobs_dir():
    return home() / "jobs"


class Progress:
    """progress_update(job, "<stage> <pct>%"), at most every `interval` seconds unless the stage changes."""

    def __init__(self, send, interval=8.0):
        self.send, self.interval, self.last_t, self.last_stage = send, interval, 0.0, None

    def __call__(self, text):
        text = short(text, 100)
        stage = text.split(" ")[0]
        now = time.time()
        if stage == self.last_stage and now - self.last_t < self.interval and not text.endswith(" 100%"):
            return
        self.last_t, self.last_stage = now, stage
        try:
            self.send(text)
        except Exception as e:      # progress is a courtesy: never let it fail a job
            log(f"progress update failed: {type(e).__name__}")


# ------------------------------------------------------------------------------------------------ input

def validate_input(inp):
    """Check and normalise the job input. Raises JobError naming the first problem."""
    if not isinstance(inp, dict):
        raise JobError("the job input must be a JSON object")

    def url(d, what):
        u = (d or {}).get("url") if isinstance(d, dict) else None
        if not isinstance(u, str) or urllib.parse.urlparse(u).scheme not in ("http", "https"):
            raise JobError(f"input.{what}.url is missing or not an http(s) link")
        return u

    job_id = str(inp.get("job_id") or "")
    if not JOB_ID.match(job_id):
        raise JobError("input.job_id is missing or has unsafe characters")
    bundle = inp.get("bundle")
    sha = str((bundle or {}).get("sha256") or "") if isinstance(bundle, dict) else ""
    if not SHA256.match(sha):
        raise JobError("input.bundle.sha256 must be 64 hex characters")
    video = inp.get("video")
    if not isinstance(video, dict):
        raise JobError("input.video is missing")
    drive_id = video.get("drive_id")
    if drive_id is not None:                    # the second form: a Google Drive file, fetched by the worker
        if video.get("url"):
            raise JobError("input.video must have either url or drive_id, not both")
        if not isinstance(drive_id, str) or not DRIVE_ID.match(drive_id):
            raise JobError("input.video.drive_id is not a Google Drive file id")
        vurl = ""
    else:
        vurl = url(video, "video")
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", os.path.basename(str(video.get("name") or "video.mp4"))) or "video.mp4"
    if not name.lower().endswith(VIDEO_EXT):
        name += ".mp4"
    vbytes = video.get("bytes")
    vbytes = int(vbytes) if isinstance(vbytes, (int, float)) and vbytes > 0 else 0
    opts = inp.get("opts") if isinstance(inp.get("opts"), dict) else {}
    rules = opts.get("rules")
    if rules is not None and not (isinstance(rules, list) and all(isinstance(c, str) and CODE.match(c) for c in rules)):
        raise JobError("input.opts.rules must be a list of codes like V4")
    results_url = inp.get("results_url")
    if not isinstance(results_url, str) or urllib.parse.urlparse(results_url).scheme not in ("http", "https"):
        raise JobError("input.results_url is missing or not an http(s) link")
    trim = opts.get("trim")
    if trim is not None:
        def num(key, default=None):
            v = trim.get(key, default) if isinstance(trim, dict) else None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise JobError(f"input.opts.trim.{key} must be a number of seconds")
            return float(v)
        start, length = num("start_s", 0), num("duration_s")
        if start < 0:
            raise JobError("input.opts.trim.start_s must be 0 or more")
        if not TRIM_MIN_S <= length <= TRIM_MAX_S:
            raise JobError(f"input.opts.trim.duration_s must be between {TRIM_MIN_S:.0f} and {TRIM_MAX_S:.0f} seconds")
        trim = {"start_s": start, "duration_s": length}
    budget = opts.get("time_budget_s")
    if budget is not None and not (isinstance(budget, (int, float)) and not isinstance(budget, bool) and budget > 0):
        raise JobError("input.opts.time_budget_s must be a positive number of seconds")
    return {"job_id": job_id, "bundle_url": url(bundle, "bundle"), "bundle_sha": sha.lower(), "video_url": vurl,
            "drive_id": drive_id or "", "video_name": name, "video_bytes": vbytes, "results_url": results_url,
            "opts": {"rules": rules, "helmet": bool(opts.get("helmet")), "trim": trim}, "time_budget_s": float(budget) if budget else 0.0}


# ------------------------------------------------------------------------------------------------ download / upload

RETRYABLE = (urllib.error.URLError, http.client.HTTPException, socket.timeout, ConnectionError, OSError)


def download(url, dest, label, expected_bytes=0, retries=6, on_progress=None, timeout=60):
    """Stream url to dest, resuming a partial <dest>.part with a Range request after any interruption.
    Client errors (an expired or wrong link) fail at once; network errors and 5xx are retried with a growing pause."""
    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    attempt, last = 0, ""
    while True:
        have = part.stat().st_size if part.exists() else 0
        if expected_bytes and have > expected_bytes:
            part.unlink()
            have = 0
        try:
            if expected_bytes and have == expected_bytes:
                break
            req = urllib.request.Request(url, headers={"User-Agent": "dhaka-gpu-worker/1"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                length = int(r.headers.get("Content-Length") or 0)
                if r.status == 206:
                    mode, total = "ab", have + length
                else:                                   # the server ignored Range: start over
                    mode, have, total = "wb", 0, length
                got = have
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
                        if on_progress:
                            on_progress(got, expected_bytes or total)
                if total and got != total:
                    raise http.client.IncompleteRead(b"", total - got)
            break
        except urllib.error.HTTPError as e:
            e.close()
            if e.code == 416 and have:                  # asked for bytes beyond the end: what we have may be it
                if expected_bytes and have == expected_bytes:
                    break
                part.unlink()
            elif 400 <= e.code < 500 and e.code not in (408, 429):
                hint = " (the link has probably expired)" if e.code in (401, 403) else ""
                raise JobError(f"{label} download refused: HTTP {e.code}{hint}")
            last = f"HTTP {e.code}"
        except RETRYABLE as e:
            last = type(e).__name__
        attempt += 1
        if attempt > retries:
            raise JobError(f"{label} download failed after {retries} retries ({last})")
        log(f"{label} download interrupted ({last}), retry {attempt} of {retries}")
        _sleep(min(2 ** attempt, 30))
    size = part.stat().st_size if part.exists() else 0
    if expected_bytes and size != expected_bytes:
        part.unlink(missing_ok=True)
        raise JobError(f"{label} has {size} bytes, expected {expected_bytes}")
    os.replace(part, dest)
    return dest.stat().st_size


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def upload(url, path, retries=5, timeout=600):
    """PUT the file to url, streamed in 1 MiB blocks, retried with a growing pause. Raises JobError when it cannot."""
    path = Path(path)
    size = path.stat().st_size
    u = urllib.parse.urlparse(url)
    target = u.path + (f"?{u.query}" if u.query else "")
    last = ""
    for attempt in range(retries + 1):
        if attempt:
            log(f"results upload interrupted ({last}), retry {attempt} of {retries}")
            _sleep(min(2 ** attempt, 30))
        conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(u.netloc, timeout=timeout, blocksize=1 << 20)
        try:
            with open(path, "rb") as f:
                conn.request("PUT", target, body=f, headers={"Content-Length": str(size),
                                                               "Content-Type": "application/x-tar"})
            resp = conn.getresponse()
            body = resp.read(300)
            if 200 <= resp.status < 300:
                return
            last = f"HTTP {resp.status}"
            if 400 <= resp.status < 500 and resp.status not in (408, 429):
                hint = " (the link has probably expired)" if resp.status in (401, 403) else ""
                raise JobError(f"results upload refused: HTTP {resp.status}{hint} {short(body.decode(errors='replace'), 80)}")
        except JobError:
            raise
        except RETRYABLE as e:
            last = type(e).__name__
        finally:
            conn.close()
    raise JobError(f"results upload failed after {retries} retries ({last})")


# ------------------------------------------------------------------------------------------------ video from Google Drive

def classify_drive_text(text):
    """What a gdown error message or a Drive page says: "quota" (too many downloads), "ambiguous" (gdown's generic
    "change the permission to 'Anyone with the link', or have had many accesses"), "private", or "" (nothing recognised)."""
    t = str(text).lower()
    if any(h in t for h in ("too many users", "viewed or downloaded this file recently", "download quota", "quota exceeded",
                            "can't view or download this file at this time")):
        return "quota"
    if "many accesses" in t:
        return "ambiguous"
    if any(h in t for h in ("anyone with the link", "permission", "you need access", "request access", "sign in",
                            "accounts.google.com", "access denied", "does not exist", "file not found", "forbidden")):
        return "private"
    return ""


def _drive_probe(drive_id):
    """Ask Drive itself why a file cannot be fetched: "quota", "private" or "" (unknown). Only used when gdown's own message
    does not say."""
    req = urllib.request.Request(DRIVE_URL.format(drive_id), headers={"User-Agent": "Mozilla/5.0 dhaka-gpu-worker/1"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            if "accounts.google.com" in r.geturl():
                return "private"
            body = r.read(200_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        body = e.read(200_000).decode("utf-8", "replace")
        e.close()
        return classify_drive_text(body) or ("private" if e.code in (401, 403, 404) else "")
    except RETRYABLE:
        return ""
    kind = classify_drive_text(body)
    return kind if kind in ("quota", "private") else ""


def _gdown_fetch(drive_id, out_dir):
    """Download one Drive file with gdown into out_dir under the name Drive gives it; returns the path. (Replaced by tests.)"""
    try:
        import gdown
    except ImportError:
        raise JobError("the worker has no gdown installed")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return gdown.download(id=drive_id, output=str(out_dir) + os.sep, quiet=True, resume=True)


def fetch_drive_video(drive_id, jobdir, name_hint, progress):
    """Download the Drive file `drive_id` into jobdir. Up to DRIVE_TRIES tries with a growing pause; a quota refusal or a
    private file stops at once with a plain reason (retrying cannot help). Returns (path, {"name": Drive's file name,
    "bytes": size})."""
    where = Path(jobdir) / "drive"
    progress("video 0%")
    last = ""
    for attempt in range(1, DRIVE_TRIES + 1):
        log(f"downloading the video from Google Drive (file {drive_id[:6]}..., try {attempt} of {DRIVE_TRIES})")
        path = None
        try:
            path = _gdown_fetch(drive_id, where)
            last = "" if path else "gdown returned no file"
        except JobError:
            raise
        except Exception as e:                  # gdown raises its own error types, and sometimes only prints
            last = f"{type(e).__name__}: {e}"
        if path and Path(path).is_file() and Path(path).stat().st_size > 0:
            break
        kind = classify_drive_text(last)
        if kind in ("", "ambiguous"):
            kind = _drive_probe(drive_id) or kind
        if kind == "quota":
            raise JobError(DRIVE_QUOTA_MSG)
        if kind == "private":
            raise JobError(DRIVE_PRIVATE_MSG)
        if kind == "ambiguous":
            raise JobError(DRIVE_UNSURE_MSG)
        if attempt == DRIVE_TRIES:
            raise JobError(f"Google Drive download failed after {DRIVE_TRIES} tries ({short(last, 100)})")
        log(f"Google Drive download failed ({short(last, 100)}); trying again")
        _sleep(min(10 * attempt, 30))
    path = Path(path)
    drive_name = path.name
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", drive_name) or "video.mp4"
    if not name.lower().endswith(VIDEO_EXT):
        hint_ext = Path(name_hint).suffix.lower()
        name += hint_ext if hint_ext in VIDEO_EXT else ".mp4"
    dest = Path(jobdir) / name
    shutil.move(str(path), str(dest))
    size = dest.stat().st_size
    progress("video 100%")
    log(f"Google Drive file {drive_name!r}: {size} bytes")
    return dest, {"name": drive_name, "bytes": size}


# ------------------------------------------------------------------------------------------------ trim

def _duration(path):
    """Length of the video in seconds (ffprobe), or raises JobError when the file cannot be read."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=180)
        return float(json.loads(r.stdout)["format"]["duration"])
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError):
        raise JobError("the video file could not be read, so it cannot be trimmed")


def trim_video(video, trim, jobdir, progress):
    """Cut {"start_s", "duration_s"} out of `video` with ffmpeg stream copy (-ss before -i, no re-encode, the rotation tag
    survives, the first video stream plus any audio is kept), delete the full file to free the disk, and return
    (slice path, record for worker.json). A start at or past the end of the video is a handled failure; a slice that would run
    past the end is cut at the end and says so."""
    video = Path(video)
    t0 = time.time()
    progress("trim 0%")
    total = _duration(video)
    start, length = trim["start_s"], trim["duration_s"]
    if start >= total:
        raise JobError(f"the trim starts at {start:g} s but the video is only {total:.0f} s long")
    out = Path(jobdir) / ("slice" + (video.suffix.lower() if video.suffix.lower() in VIDEO_EXT else ".mp4"))
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", f"{start:g}", "-i", str(video), "-t", f"{length:g}",
           "-map", "0:v:0", "-map", "0:a?", "-sn", "-dn", "-c", "copy", str(out)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise JobError(f"the video could not be trimmed ({type(e).__name__})")
    if r.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        why = (r.stderr.strip().splitlines() or ["no message"])[-1]
        raise JobError(f"the video could not be trimmed (ffmpeg: {short(why, 100)})")
    video.unlink()                              # the full download is no longer needed: free its disk
    record = {"start_s": start, "duration_s": length, "source_duration_s": round(total, 2),
              "slice_bytes": out.stat().st_size, "seconds": round(time.time() - t0, 1)}
    if start + length > total:
        record["cut_at_end"] = True
        record["actual_duration_s"] = round(total - start, 2)
    progress("trim 100%")
    log(f"trimmed to {start:g} s + {length:g} s: {record['slice_bytes']} bytes")
    return out, record


# ------------------------------------------------------------------------------------------------ the code bundle

def _safe_members(tar, limit=MAX_BUNDLE_BYTES):
    """Members that stay inside the target folder: no absolute path, no .., no links or devices, bounded size."""
    total, ok = 0, []
    for m in tar.getmembers():
        parts = Path(m.name).parts
        if os.path.isabs(m.name) or ".." in parts or "\\" in m.name:
            raise JobError(f"the bundle has an unsafe path ({short(m.name, 60)})")
        if not (m.isreg() or m.isdir()):
            raise JobError(f"the bundle has a link or special file ({short(m.name, 60)})")
        total += m.size
        if total > limit:
            raise JobError("the bundle is larger than expected")
        m.uid = m.gid = 0
        m.uname = m.gname = ""
        ok.append(m)
    return ok


def extract_bundle(tar_path, target):
    with tarfile.open(tar_path, "r:*") as tar:
        members = _safe_members(tar)
        kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(target, members=members, **kw)


def check_files(repo, helmet):
    missing = [f for f in REQUIRED_FILES + ((HELMET_FILE,) if helmet else ()) if not (repo / f).is_file()]
    if missing:
        raise JobError("the bundle is missing: " + ", ".join(missing))


def ensure_bundle(url, sha, progress):
    """The unpacked bundle (the repo folder) for this hash. Downloaded and unpacked once; a warm worker reuses it."""
    root = cache_dir()
    target = root / f"bundle-{sha}"
    if (target / ".ok").is_file():
        log(f"bundle {sha[:12]} already unpacked")
        return target
    root.mkdir(parents=True, exist_ok=True)
    tar_path = root / f"bundle-{sha}.tar"
    t0 = time.time()
    log(f"downloading bundle {sha[:12]}")
    download(url, tar_path, "bundle", on_progress=lambda got, tot: progress(f"bundle {100 * got // tot}%") if tot else None)
    if file_sha256(tar_path) != sha:
        tar_path.unlink(missing_ok=True)
        raise JobError("the code bundle failed its checksum (corrupt download or wrong bundle)")
    tmp = root / f"bundle-{sha}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        extract_bundle(tar_path, tmp)
    except (tarfile.TarError, OSError) as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise JobError(f"the code bundle could not be unpacked ({type(e).__name__})")
    finally:
        tar_path.unlink(missing_ok=True)
    (tmp / ".ok").write_text(sha + "\n")
    shutil.rmtree(target, ignore_errors=True)
    os.replace(tmp, target)
    for old in root.glob("bundle-*"):           # an older bundle is dead weight on a small disk
        if old != target:
            shutil.rmtree(old, ignore_errors=True) if old.is_dir() else old.unlink(missing_ok=True)
    log(f"bundle unpacked in {time.time() - t0:.0f} s")
    return target


# ------------------------------------------------------------------------------------------------ results

def results_files(run_dir):
    """[(absolute path, path inside run/)] of the light results, sorted; plus notes on what was left out."""
    run_dir = Path(run_dir)
    files, notes = [], []
    for dirpath, dirnames, filenames in os.walk(run_dir, followlinks=False):
        rel_dir = Path(dirpath).relative_to(run_dir).as_posix()
        dirnames[:] = sorted(d for d in dirnames
                             if not (Path(dirpath, d).is_symlink()
                                     or (f"{rel_dir}/{d}" if rel_dir != "." else d) in EXCLUDE_PATHS))
        for name in sorted(filenames):
            p = Path(dirpath, name)
            rel = f"{rel_dir}/{name}" if rel_dir != "." else name
            if p.is_symlink() or not p.is_file() or rel in EXCLUDE_PATHS or any(fnmatch(rel, g) for g in EXCLUDE_GLOBS):
                continue
            if rel == "tracks.jsonl" and p.stat().st_size > MAX_TRACKS_BYTES:
                notes.append("tracks.jsonl left out (over 200 MB)")
                continue
            files.append((p, rel))
    total = sum(p.stat().st_size for p, _ in files)
    if total > MAX_RESULTS_BYTES:               # too big for the site: clips first, largest first
        clips = sorted((x for x in files if x[1].startswith("render/events/") and x[1].endswith(".mp4")),
                       key=lambda x: -x[0].stat().st_size)
        dropped = 0
        for item in clips:
            if total <= MAX_RESULTS_BYTES:
                break
            total -= item[0].stat().st_size
            files.remove(item)
            dropped += 1
        notes.append(f"{dropped} event clips left out (results over {MAX_RESULTS_BYTES >> 20} MB)")
    return files, notes


def build_results_tar(run_dir, dest):
    """Write the plain (uncompressed) tar with the top folder run/. Returns (bytes, sha256, notes)."""
    files, notes = results_files(run_dir)
    dirs = sorted({str(Path("run", rel).parent.as_posix()) for _, rel in files} | {"run"})
    with tarfile.open(dest, "w", format=tarfile.PAX_FORMAT) as tar:
        for d in dirs:
            ti = tarfile.TarInfo(d)
            ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, 0o755, int(time.time())
            tar.addfile(ti)
        for p, rel in files:
            ti = tar.gettarinfo(str(p), arcname=f"run/{rel}")
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            ti.mode = 0o644
            with open(p, "rb") as f:
                tar.addfile(ti, f)
    return Path(dest).stat().st_size, file_sha256(dest), notes


# ------------------------------------------------------------------------------------------------ the pipeline child

def child_env():
    """The worker's own secrets (the Runpod API key used for progress updates) must not reach the pipeline."""
    return {k: v for k, v in os.environ.items() if not re.search(r"(API_KEY|SECRET|TOKEN|PASSWORD)", k, re.I)}


def run_pipeline_child(repo, video, out, opts, progress, log_path):
    """Run serverless/run_pipeline.py from the bundle; relay its output (masked) and its progress lines.
    Returns (exit code, last lines)."""
    cmd = [sys.executable, "-u", str(repo / "serverless" / "run_pipeline.py"), "--repo", str(repo), "--video", str(video),
           "--out", str(out), "--opts-json", json.dumps(opts)]
    tail = deque(maxlen=40)
    proc = subprocess.Popen(cmd, cwd=str(repo), env=child_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, errors="replace")
    with open(log_path, "w") as lf:
        for raw in proc.stdout:
            line = mask(raw.rstrip("\n"))
            if line.startswith("@@progress "):
                progress(line[len("@@progress "):])
                continue
            lf.write(line + "\n")
            tail.append(line)
            print(line, flush=True)
    proc.stdout.close()
    return proc.wait(), list(tail)


def _trim_log(path, keep=LOG_KEEP_BYTES):
    """Keep only the last `keep` bytes of a log file (the start of a long run is rarely needed)."""
    try:
        size = path.stat().st_size
        if size > keep:
            with open(path, "rb") as f:
                f.seek(size - keep)
                data = f.read()
            path.write_bytes(data[data.find(b"\n") + 1:])
    except OSError:
        pass


def gpu_name():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=30)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


# ------------------------------------------------------------------------------------------------ one job

def process_job(inp, progress=None):
    """Run one job end to end and return the output dict. Every expected failure becomes {"ok": false, "failure": ...};
    only a bug in this file raises (a RuntimeError with a masked message)."""
    progress = progress or (lambda text: None)
    worker = {}
    jobdir = None
    t_job = time.time()
    try:
        job = validate_input(inp)
        jobdir = jobs_dir() / job["job_id"]
        shutil.rmtree(jobdir, ignore_errors=True)
        out = jobdir / "out"
        run_dir = out / "run"
        run_dir.mkdir(parents=True)
        timings = {}

        need = job["video_bytes"] * 1.2 + (2 << 30)
        free = shutil.disk_usage(jobdir).free
        if job["video_bytes"] and free < need:
            raise JobError(f"not enough disk space on the worker (need {need / 2**30:.0f} GB, have {free / 2**30:.0f} GB)")

        t0 = time.time()
        repo = ensure_bundle(job["bundle_url"], job["bundle_sha"], progress)
        check_files(repo, job["opts"]["helmet"])
        timings["bundle_s"] = round(time.time() - t0, 1)

        t0 = time.time()
        drive = None
        if job["drive_id"]:
            video, drive = fetch_drive_video(job["drive_id"], jobdir, job["video_name"], progress)
            got = drive["bytes"]
        else:
            video = jobdir / job["video_name"]
            log(f"downloading video {job['video_name']} ({job['video_bytes']} bytes)")
            got = download(job["video_url"], video, "video", expected_bytes=job["video_bytes"],
                           on_progress=lambda g, tot: progress(f"video {100 * g // tot}%") if tot else None)
        timings["video_s"] = round(time.time() - t0, 1)

        trim_record = None
        if job["opts"].get("trim"):
            t0 = time.time()
            video, trim_record = trim_video(video, job["opts"]["trim"], jobdir, progress)
            timings["trim_s"] = round(time.time() - t0, 1)

        t0 = time.time()
        opts = {k: v for k, v in job["opts"].items() if k != "trim"}      # already applied: the pipeline sees the slice
        if job["time_budget_s"]:                # what is left for the pipeline after the downloads
            opts["time_budget_s"] = max(1.0, job["time_budget_s"] - (t0 - t_job))
        rc, tail = run_pipeline_child(repo, video, out, opts, progress, jobdir / "pipeline.log")
        timings["pipeline_s"] = round(time.time() - t0, 1)

        # What the pipeline said about itself, plus what only the handler knows.
        try:
            worker = json.loads((run_dir / "worker.json").read_text())
        except (OSError, ValueError):
            worker = {}
        worker.setdefault("gpu", gpu_name())
        worker.update(job_id=job["job_id"], bundle_sha=job["bundle_sha"][:12], video_bytes=got, timings=timings,
                      video_source="drive" if drive else "upload")
        if drive:
            worker["drive_file"] = drive
        if trim_record:
            worker["trim"] = trim_record
            if trim_record.get("cut_at_end"):
                worker.setdefault("warnings", []).append("the trim ran past the end of the video and was cut there")
        error = ""
        if rc != 0 or worker.get("ok") is False:
            error = short(worker.get("failure") or f"the pipeline stopped with exit code {rc}: {tail[-1] if tail else 'no output'}")
            worker.update(ok=False, failure=error, log_tail=tail[-12:])
        return _finish(job, jobdir, run_dir, worker, error, progress)
    except JobError as e:
        log(f"job failed: {short(e)}")
        return {"ok": False, "failure": short(e), "worker": worker}
    except Exception as e:                      # a bug in the handler itself: a crash, so Runpod shows it as FAILED
        log("unexpected error:\n" + mask(traceback.format_exc()))
        raise RuntimeError(short(f"worker crashed: {type(e).__name__}: {e}", 200)) from None
    finally:
        if jobdir is not None:
            shutil.rmtree(jobdir, ignore_errors=True)
        log(f"job finished in {time.time() - t_job:.0f} s")


def _finish(job, jobdir, run_dir, worker, error, progress):
    """Pack and upload whatever results exist, then build the output dict."""
    has_results = any(run_dir.glob("meta.json")) or any(run_dir.glob("stage_*.json"))
    if not has_results and error:               # nothing worth sending
        return {"ok": False, "failure": error, "worker": worker}
    log_src = jobdir / "pipeline.log"
    if log_src.is_file():
        _trim_log(log_src)
        shutil.copyfile(log_src, run_dir / "worker.log")
    (run_dir / "worker.json").write_text(json.dumps(worker, indent=2, default=str) + "\n")
    progress("upload 0%")
    tar_path = jobdir / "results.tar"
    size, sha, notes = build_results_tar(run_dir, tar_path)
    for n in notes:
        worker.setdefault("warnings", []).append(n)
    log(f"results: {size} bytes, uploading")
    try:
        upload(job["results_url"], tar_path)
    except JobError as e:
        return {"ok": False, "failure": short(f"{error + '; ' if error else ''}{e}"), "worker": worker}
    progress("upload 100%")
    if error:
        return {"ok": False, "failure": error, "worker": worker, "results_bytes": size, "results_sha256": sha}
    return {"ok": True, "results_bytes": size, "results_sha256": sha, "worker": worker}


def cleanup_stale():
    """A container that is reused after a crash may hold an old job's files."""
    shutil.rmtree(jobs_dir(), ignore_errors=True)


def handler(job):
    """The function Runpod calls. job = {"id": ..., "input": {...}}."""
    send = (lambda text: runpod.serverless.progress_update(job, text)) if runpod else (lambda text: None)
    return process_job(job.get("input") or {}, Progress(send))


def main():
    if runpod is None:
        sys.exit("the runpod package is not installed (serverless/start.sh installs it)")
    cleanup_stale()
    log("worker ready")
    runpod.serverless.start({"handler": handler})


if __name__ == "__main__":
    main()
