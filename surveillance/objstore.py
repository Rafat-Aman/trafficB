"""Object storage through the S3-compatible API: the server's hourly data backup and the 3D corridor page's files.

Oracle Cloud's bucket answers the S3 API at https://<namespace>.compat.objectstorage.<region>.oraclecloud.com, with
path-style addressing. It also holds the database copy: a consistent SQLite snapshot every 15 minutes (snapshot_db,
restore_db; dhaka-traffic-dbcopy.timer in deploy/setup.sh).

Settings come from the environment (/etc/dhaka-traffic.env on the server, a root-only file; a private file such as
~/.oci/trafficbd-s3.env on the laptop). The keys are secrets: they never go in the repository, and nothing here
prints them.

    S3_ENDPOINT   S3_REGION   S3_BUCKET   S3_ACCESS_KEY_ID   S3_SECRET_ACCESS_KEY

Bucket layout:  db/ (database snapshot)   backup/data/ (backup)   corridor/view/ (publish / pull)

Request budget. Oracle's Always Free tier includes 50,000 object-storage requests a month. Mirrors work from a
manifest, so an idle run costs one request (pull) or none (backup), and only changed files are sent.
"""

import gzip
import hashlib
import json
import mimetypes
import os
import shutil
import sqlite3
import tempfile
import time
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

ENV_NAMES = ("S3_ENDPOINT", "S3_REGION", "S3_BUCKET", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY")
MANIFEST = "manifest.json"
PULL_STATE = ".objstore_pull.json"            # in the pulled folder: the manifest last applied there
BACKUP_STATE = ".objstore_backup.json"        # in the data folder: what the bucket already holds
CHUNK = 1 << 20

mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("application/json", ".json")
mimetypes.add_type("video/mp4", ".mp4")


class ConfigError(RuntimeError):
    pass


def load_env_file(path):
    """KEY=VALUE lines (comments and blank lines skipped, surrounding quotes removed) as a dict."""
    out = {}
    for line in Path(path).expanduser().read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        out[k] = v
    return out


def settings(env=None):
    """The five S3_* settings, or ConfigError naming the missing ones (names only, never values)."""
    env = os.environ if env is None else env
    vals = {k: (env.get(k) or "").strip() for k in ENV_NAMES}
    missing = [k for k, v in vals.items() if not v]
    if missing:
        raise ConfigError("object storage is not configured; missing: " + ", ".join(missing))
    if not vals["S3_ENDPOINT"].startswith("https://"):
        raise ConfigError("S3_ENDPOINT must be an https:// address")
    return vals


def client(env=None):
    """A boto3 S3 client for the bucket's S3-compatible endpoint.

    Path-style addressing (Oracle needs it), and checksums only where the API requires them: recent AWS SDKs add
    CRC headers and aws-chunked uploads by default, which S3-compatible services such as Oracle's refuse."""
    import boto3
    from botocore.config import Config
    s = settings(env)
    cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"},
                 request_checksum_calculation="when_required", response_checksum_validation="when_required",
                 retries={"max_attempts": 5, "mode": "standard"}, connect_timeout=10, read_timeout=120)
    return boto3.client("s3", endpoint_url=s["S3_ENDPOINT"], region_name=s["S3_REGION"],
                        aws_access_key_id=s["S3_ACCESS_KEY_ID"], aws_secret_access_key=s["S3_SECRET_ACCESS_KEY"],
                        config=cfg), s["S3_BUCKET"]


# ---------------------------------------------------------------- helpers

def safe_rel(rel):
    """`rel` as a clean relative POSIX path, or ValueError: no absolute paths, '..', backslashes or hidden parts.
    Every key that comes back from the bucket passes through here before it names a local file."""
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel or "\x00" in rel:
        raise ValueError(f"unsafe path {rel!r}")
    parts = rel.split("/")
    if any(p in ("", ".", "..") or p.startswith(".") for p in parts):
        raise ValueError(f"unsafe path {rel!r}")
    return PurePosixPath(*parts).as_posix()


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def content_type(name):
    return mimetypes.guess_type(name)[0] or "application/octet-stream"


def _is_missing(err):
    resp = getattr(err, "response", None) or {}
    code = str((resp.get("Error") or {}).get("Code", ""))
    status = (resp.get("ResponseMetadata") or {}).get("HTTPStatusCode")
    return code in ("NoSuchKey", "404", "NotFound") or status == 404


def get_json(s3, bucket, key):
    """The JSON object at `key`, or None when there is none."""
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except Exception as e:                      # botocore ClientError; checked by code so tests need no botocore
        if _is_missing(e):
            return None
        raise
    return json.loads(body)


def put_file(s3, bucket, key, path, md5=None):
    with open(path, "rb") as f:
        s3.put_object(Bucket=bucket, Key=key, Body=f, ContentType=content_type(str(path)),
                      Metadata={"md5": md5 or file_md5(path)})


def download(s3, bucket, key, dest):
    """Write the object to `dest` atomically (a temporary file in the same folder, then a rename)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".dl-", dir=dest.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            body = s3.get_object(Bucket=bucket, Key=key)["Body"]
            for b in iter(lambda: body.read(CHUNK), b""):
                out.write(b)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def list_keys(s3, bucket, prefix):
    """{key: {"size", "etag"}} under `prefix`, following continuation tokens."""
    out, token = {}, None
    while True:
        kw = {"Bucket": bucket, "Prefix": prefix}
        if token:
            kw["ContinuationToken"] = token
        page = s3.list_objects_v2(**kw)
        for o in page.get("Contents") or []:
            out[o["Key"]] = {"size": int(o.get("Size", 0)), "etag": str(o.get("ETag", "")).strip('"')}
        if not page.get("IsTruncated"):
            return out
        token = page.get("NextContinuationToken")


def scan(root, excluded=lambda rel: False):
    """{rel: Path} of the regular files under `root` (symbolic links and hidden files skipped)."""
    root = Path(root)
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        dirnames[:] = sorted(n for n in dirnames if not n.startswith(".") and not (d / n).is_symlink()
                             and not excluded((d / n).relative_to(root).as_posix() + "/"))
        for n in sorted(filenames):
            p = d / n
            if n.startswith(".") or p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if not excluded(rel):
                out[rel] = p
    return out


def _prefix(p):
    p = p.strip("/")
    return p + "/" if p else ""


# ---------------------------------------------------------------- publish (laptop) and pull (server): one folder

def delete_keys(s3, bucket, keys):
    """Delete `keys`, up to 1,000 per request where the store takes the S3 batch call, else one request each."""
    keys = list(keys)
    for i in range(0, len(keys), 1000):
        chunk = keys[i:i + 1000]
        try:
            r = s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in chunk], "Quiet": True})
            if r.get("Errors"):
                raise RuntimeError(f"{len(r['Errors'])} keys not deleted")
        except Exception:                      # no batch call here (or refused): one at a time
            for k in chunk:
                s3.delete_object(Bucket=bucket, Key=k)


def publish(s3, bucket, local_dir, prefix, exclude=(), dry_run=False, log=print, skip=None):
    """Mirror `local_dir` to `prefix` in the bucket: changed files up, everything else under the prefix deleted, then
    the manifest (written last, so a server pulling meanwhile sees the previous complete set). `skip(rel)` leaves a
    file out like `exclude` does. When there is no manifest (an upload was interrupted before writing it), an object
    already there with the same size counts as sent: the bucket cannot tell its MD5 without a request per object."""
    prefix = _prefix(prefix)
    local = scan(local_dir, lambda rel: any(fnmatch(rel.rstrip("/"), pat) for pat in exclude)
                 or (skip is not None and not rel.endswith("/") and skip(rel)))     # skip: files only, never folders
    manifest = get_json(s3, bucket, prefix + MANIFEST)
    if manifest is not None:
        old = manifest.get("files", {})
    else:                                       # recovery: what is there, by size (listing: 1 request per 1,000 keys)
        old = {k[len(prefix):]: {"size": v["size"]} for k, v in list_keys(s3, bucket, prefix).items()
               if k != prefix + MANIFEST}
    files, sent, bytes_sent = {}, 0, 0
    for rel, path in local.items():
        md5, size = file_md5(path), path.stat().st_size
        files[rel] = {"size": size, "md5": md5}
        prev = old.get(rel) or {}
        if prev.get("md5") == md5 or ("md5" not in prev and prev.get("size") == size):
            continue
        sent += 1
        bytes_sent += size
        if not dry_run:
            put_file(s3, bucket, prefix + rel, path, md5)
    gone = sorted(set(old) - set(files))
    if not dry_run:
        delete_keys(s3, bucket, [prefix + rel for rel in gone])
        s3.put_object(Bucket=bucket, Key=prefix + MANIFEST, ContentType="application/json",
                      Body=json.dumps({"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                       "files": files}, sort_keys=True).encode())
    stats = {"files": len(files), "sent": sent, "bytes_sent": bytes_sent, "deleted": len(gone), "dry_run": dry_run}
    log(f"publish {prefix}: {stats}")
    return stats


def pull(s3, bucket, prefix, local_dir, log=print):
    """Mirror `prefix` from the bucket into `local_dir`, by its manifest: one request when nothing changed. Files the
    previous manifest listed and the new one does not are removed; other local files are left alone."""
    prefix, local_dir = _prefix(prefix), Path(local_dir)
    man = get_json(s3, bucket, prefix + MANIFEST)
    if man is None:
        log(f"pull {prefix}: nothing published yet")
        return {"files": 0, "fetched": 0, "removed": 0}
    new = {safe_rel(rel): info for rel, info in (man.get("files") or {}).items()}
    local_dir.mkdir(parents=True, exist_ok=True)
    state_file = local_dir / PULL_STATE
    try:
        have = json.loads(state_file.read_text()).get("files", {})
    except (OSError, ValueError):
        have = {}
    fetched = removed = 0
    for rel, info in new.items():
        dest = local_dir / rel
        if (have.get(rel) or {}).get("md5") == info.get("md5") and dest.is_file() \
                and dest.stat().st_size == info.get("size"):
            continue
        download(s3, bucket, prefix + rel, dest)
        fetched += 1
    for rel in set(have) - set(new):
        try:
            p = local_dir / safe_rel(rel)
        except ValueError:
            continue
        if p.is_file():
            p.unlink()
            removed += 1
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps({"generated": man.get("generated"), "files": new}, sort_keys=True))
    os.replace(tmp, state_file)
    stats = {"files": len(new), "fetched": fetched, "removed": removed}
    log(f"pull {prefix}: {stats}")
    return stats


# ---------------------------------------------------------------- backup (server): the data folder

BACKUP_DIRS = ("evidence", "uploads", "outbox", "videos", "autozone")      # what the app writes and cannot remake
BACKUP_SKIP = ("surveillance.db*", "*-litestream", "*-litestream/*",      # the database: snapshot_db copies it
               "gpu_bundle", "gpu_bundle/*", "runs", "runs/*",           # rebuilt from the code / temporary
               "corridor", "corridor/*",                                 # pulled from the bucket
               "*.part", "*.tmp", "*.partial", "*.lock")


def backup_excluded(rel, dirs=BACKUP_DIRS, skip=BACKUP_SKIP):
    """True for paths the backup leaves out: anything outside `dirs` except small top-level settings (*.json)."""
    r = rel.rstrip("/")
    if any(fnmatch(r, pat) for pat in skip):
        return True
    top = r.split("/", 1)[0]
    if "/" not in r and not rel.endswith("/"):
        return not r.endswith(".json")                 # top-level files: settings such as vlm_settings.json only
    return top not in dirs


def backup(s3, bucket, data_dir, prefix="backup/data/", max_bytes=300 << 20, log=print):
    """Send new and changed files of the data folder to `prefix`, and delete objects whose file is gone (the bucket
    keeps versions, so a deletion can be undone until its lifecycle rule expires the old version).

    State lives in the data folder (BACKUP_STATE). Without it (a new server), the bucket is listed once to learn
    what is already there, so nothing is sent twice."""
    prefix, data_dir = _prefix(prefix), Path(data_dir)
    state_file = data_dir / BACKUP_STATE
    try:
        state = json.loads(state_file.read_text()).get("files", {})
    except (OSError, ValueError):
        state = None
    remote = None
    if state is None:
        remote = {k[len(prefix):]: v for k, v in list_keys(s3, bucket, prefix).items()}
        state = {}
    local = scan(data_dir, backup_excluded)
    sent = skipped = deleted = 0
    new_state = {}
    for rel, path in local.items():
        st = path.stat()
        if st.st_size > max_bytes:
            skipped += 1
            log(f"backup: {rel} is {st.st_size >> 20} MB, over the {max_bytes >> 20} MB limit; left out")
            continue
        prev = state.get(rel)
        if prev and prev.get("size") == st.st_size and prev.get("mtime_ns") == st.st_mtime_ns:
            new_state[rel] = prev
            continue
        md5 = file_md5(path)
        known = prev or (remote or {}).get(rel)
        if known and (known.get("md5") == md5 or (known.get("etag") == md5 and known.get("size") == st.st_size)):
            new_state[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "md5": md5}
            continue
        put_file(s3, bucket, prefix + rel, path, md5)
        sent += 1
        new_state[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "md5": md5}
    gone = set(state) - set(local)
    if remote is not None:
        gone |= {rel for rel in remote if rel not in local and not backup_excluded(rel)}
    for rel in sorted(gone):
        s3.delete_object(Bucket=bucket, Key=prefix + rel)
        deleted += 1
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps({"updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": new_state}))
    os.chmod(tmp, 0o600)
    os.replace(tmp, state_file)
    stats = {"files": len(new_state), "sent": sent, "deleted": deleted, "too_big": skipped}
    log(f"backup {prefix}: {stats}")
    return stats


def restore_backup(s3, bucket, data_dir, prefix="backup/data/", log=print):
    """Bring the backed-up files back into `data_dir` (a rebuilt server). Files already there with the same size are
    kept; nothing is deleted. Keys pass the same path check as pulls, so the bucket cannot write outside the folder."""
    prefix, data_dir = _prefix(prefix), Path(data_dir)
    fetched = kept = 0
    for key, info in list_keys(s3, bucket, prefix).items():
        dest = data_dir / safe_rel(key[len(prefix):])
        if dest.is_file() and dest.stat().st_size == info["size"]:
            kept += 1
            continue
        download(s3, bucket, key, dest)
        fetched += 1
    stats = {"fetched": fetched, "kept": kept}
    log(f"restore {prefix}: {stats}")
    return stats


# ---------------------------------------------------------------------------------------------- the database copy
DB_KEY = "db/surveillance.db.gz"


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def _integrity(path):
    con = sqlite3.connect(path)
    try:
        return con.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        con.close()


def snapshot_db(s3, bucket, db_path, key=DB_KEY, state=None, log=print):
    """Copy the SQLite database to `key`: SQLite's online backup (a consistent copy while the dashboard keeps
    writing), an integrity check, gzip, upload. Skipped when the database has not changed since the last copy
    (`state`, a small JSON file next to it). The bucket keeps earlier copies as object versions; its lifecycle rule
    drops them after 30 days. Returns the copy's sha256, or None when nothing was uploaded."""
    db_path = Path(db_path)
    if not db_path.exists():
        log(f"no database at {db_path}: nothing to copy")
        return None
    state = Path(state) if state else db_path.with_name(".objstore_db.json")
    fd, tmp = tempfile.mkstemp(prefix=".dbcopy-", suffix=".db", dir=db_path.parent)
    os.close(fd)
    gz = tmp + ".gz"
    try:
        src, dst = sqlite3.connect(db_path), sqlite3.connect(tmp)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        ok = _integrity(tmp)
        if ok != "ok":
            raise RuntimeError(f"the database copy failed its integrity check: {ok}")
        digest = file_sha256(tmp)
        try:
            prev = json.loads(state.read_text())
        except (OSError, ValueError):
            prev = {}
        if prev.get("sha256") == digest and prev.get("key") == key:
            log("database unchanged since the last copy")
            return None
        with open(tmp, "rb") as f_in, gzip.open(gz, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out)
        with open(gz, "rb") as f:
            s3.put_object(Bucket=bucket, Key=key, Body=f, ContentType="application/gzip", Metadata={"sha256": digest})
        state.write_text(json.dumps({"key": key, "sha256": digest, "at": int(time.time())}))
        log(f"database copied to {key} ({os.path.getsize(gz) / 1e6:.2f} MB compressed)")
        return digest
    finally:
        for p in (tmp, gz, tmp + "-journal"):
            Path(p).unlink(missing_ok=True)


def restore_db(s3, bucket, db_path, key=DB_KEY, log=print):
    """On a server without a database, bring back the latest copy. True when restored, False when the bucket holds
    none (a fresh start). Raises when a copy exists but cannot be restored intact, so the dashboard does not start on
    an empty database instead (that would create a new admin and leave the cases behind)."""
    db_path = Path(db_path)
    if db_path.exists():
        log(f"database present at {db_path}: nothing restored")
        return False
    db_path.parent.mkdir(parents=True, exist_ok=True)
    fd, gz = tempfile.mkstemp(prefix=".dbrestore-", suffix=".gz", dir=db_path.parent)
    os.close(fd)
    out = gz[:-3]
    try:
        try:
            obj = s3.get_object(Bucket=bucket, Key=key)
        except Exception as e:                  # botocore ClientError
            if _is_missing(e):
                log(f"no database copy at {key}: starting with a new database")
                return False
            raise
        with open(gz, "wb") as f:
            body = obj["Body"]
            for b in iter(lambda: body.read(CHUNK), b""):
                f.write(b)
        with gzip.open(gz, "rb") as f_in, open(out, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        want = (obj.get("Metadata") or {}).get("sha256")
        if want and file_sha256(out) != want:
            raise RuntimeError(f"the copy at {key} does not match its checksum: not restored")
        ok = _integrity(out)
        if ok != "ok":
            raise RuntimeError(f"the copy at {key} failed its integrity check ({ok}): not restored")
        os.chmod(out, 0o600)
        os.replace(out, db_path)
        log(f"database restored from {key}")
        return True
    finally:
        for p in (gz, out):
            Path(p).unlink(missing_ok=True)
