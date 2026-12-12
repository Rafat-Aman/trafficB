"""Passed vehicles from results processed elsewhere: the corridor build and the field-test runs (docs/VEHICLES.md).

Two halves, so the server never needs the raw results:

    build   (laptop)    result folders -> one bundle file: the rows, plus small JPEG pictures of the plates
                        (tools/passed_import.py build)
    load    (anywhere)  bundle -> passed_vehicles. Idempotent: loading the same bundle twice changes nothing, and a
                        newer bundle replaces its datasets' rows (added, changed and removed rows are counted).
                        On the website: the administrator's "Import" on the Passed vehicles page, or at start-up from
                        <data>/import/passed_bundle.json.gz (`load_pending`).

What a row is
    corridor    one row per vehicle per footbridge camera that saw it: the vehicle's class and colour (all its cameras
                voted), when it was in that camera's view (Dhaka time) and its speed there, the plate as read at that
                camera (OCR v4's most confident reading among the tracker ids joined into the sighting) with its
                confidence, and the corridor's vehicle id, the same at every camera (`vehicle_ref`). Its photo is the
                camera's thumbnail, which the server already has with the 3D data (data/corridor/view/thumbs/).
    fieldtest   one row per tracked vehicle whose plate the camera saw closely enough to try reading. Tracks that read
                the same six digits in one video are one vehicle (the tracker splits vehicles: docs/LABELLING.md);
                tracks whose plate could not be read cannot be grouped and stay one row each. The photo is the plate.

Imported rows are not under PASSED_RETENTION_DAYS (see passed.py); `clear` removes them.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Callable, Optional

from . import passed as pv

FORMAT = "dhaka-passed/1"
BUNDLE_NAME = "passed_bundle.json.gz"
PENDING_DIR = "import"              # under the data folder: a bundle here is loaded at start-up
IMG_DIR = "import"                  # under data/passed/: pictures that came with an import
SOURCES = ("corridor", "fieldtest")
DHAKA = timezone(timedelta(hours=6))

MAX_BUNDLE_BYTES = 256 * 2 ** 20    # decompressed
MAX_ROWS = 300_000
MAX_IMAGE_BYTES = 256 * 1024
PLATE_IMG_PX = 180                  # plate pictures are stored at most this wide (JPEG, ~3 KB each)

# Recording starts that the file name does not carry (Dhaka time). IMG_0210.MOV: its file metadata, as recorded in
# docs/fieldtest/STAGED_TEST_2026-11-27.md.
KNOWN_STARTS = {"IMG_0210": "2026-11-27T16:14:03"}
# Where the field-test videos were filmed. The footbridges are not named in the results; edit with --places.
FIELDTEST_PLACES = {
    "20261116_141252": "Field-test footbridge, video 1 (16 Nov)",
    "20261116_143408": "Field-test footbridge, video 2 (16 Nov)",
    "20261106_103754": "Field-test footbridge, training road 1 (6 Nov)",
    "20261106_111532": "Field-test footbridge, training road 2 (6 Nov)",
}
STAGED_PLACE = "Staged-test footbridge (27 Nov)"     # IMG_0210 and the 20261127_* videos, one footbridge

_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,120}\.jpg$")
_CORRIDOR_THUMB = re.compile(r"^thumbs/[A-Za-z0-9_.-]{1,80}/[A-Za-z0-9_.-]{1,80}\.jpg$")
_STEM_TIME = re.compile(r"(\d{8})_(\d{6})")


class BundleError(ValueError):
    """The bundle is not one this module wrote, or breaks a limit. The message is safe to show."""


# ---------------------------------------------------------------- small helpers

def dhaka_text(epoch: Optional[float]) -> str:
    return datetime.fromtimestamp(epoch, DHAKA).strftime("%Y-%m-%d %H:%M:%S") if epoch is not None else ""


def plate_status(final: dict) -> str:
    """passed.py's words for OCR v4's verdict: a reading with an unknown part ("DHAKA METRO-? 20-3988") is the number
    only; two pictures disagreeing is a conflict; no text is unreadable."""
    st, text = (final or {}).get("status"), (final or {}).get("text") or ""
    if st == "conflict" and text:
        return pv.CONFLICT
    if st == "read" and text:
        return pv.PARTIAL if "?" in text else pv.READ
    return pv.UNREADABLE


def plate_jpeg(path: Path, width: int = PLATE_IMG_PX) -> Optional[bytes]:
    """A small JPEG of a plate picture, or None if it cannot be read."""
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        return None
    if img.shape[1] > width:
        s = width / img.shape[1]
        img = cv2.resize(img, (width, max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes() if ok else None


def _best_plate(entries) -> Optional[tuple]:
    """(tid, entry) with the best reading among a sighting's tracker ids: read before conflict before unreadable,
    then the most confident."""
    rank = {pv.READ: 0, pv.PARTIAL: 0, pv.CONFLICT: 1, pv.UNREADABLE: 2}
    best = None
    for tid, e in entries:
        f = e.get("final") or {}
        key = (rank[plate_status(f)], -float(f.get("confidence") or 0.0))
        if best is None or key < best[0]:
            best = (key, tid, e)
    return (best[1], best[2]) if best else None


def _digits(text: str) -> str:
    d = re.sub(r"\D", "", text or "")
    return d[-6:] if len(d) >= 6 else ""


# ---------------------------------------------------------------- build: corridor

def corridor_dataset(view, results, log: Callable = print) -> tuple:
    """(dataset, images) from the corridor's view folder (vehicles.json, scene.json) and its per-recording results
    (results/<recording>/plates/plates.json and the plate pictures)."""
    view, results = Path(view), Path(results)
    scene = json.loads((view / "scene.json").read_text())
    vehicles = json.loads((view / "vehicles.json").read_text())["vehicles"]
    start = datetime.fromisoformat(scene["timeline_start"])
    if start.tzinfo is None:
        start = start.replace(tzinfo=DHAKA)
    t0 = start.timestamp()
    names = {c["id"]: c.get("name") or c["id"] for c in scene.get("cameras", [])}
    plates_by_stem: dict = {}

    def plates(stem):
        if stem not in plates_by_stem:
            pj = results / stem / "plates" / "plates.json"
            plates_by_stem[stem] = json.loads(pj.read_text()) if pj.is_file() else {}
            if not pj.is_file():
                log(f"  corridor {stem}: no plates.json, its plates count as not seen")
        return plates_by_stem[stem]

    rows, images = [], {}
    for v in vehicles:
        for seg in v.get("segments", []):
            if seg.get("kind") != "seen" or not seg.get("t"):
                continue
            cam, stem, tids = seg["camera"], seg["stem"], [int(t) for t in seg.get("tids") or []]
            if not tids:
                continue
            row = {"key": f"{stem}:{tids[0]}", "place": f"{names.get(cam, cam)} footbridge", "recording": stem,
                   "vehicle_ref": str(v["id"]), "track_id": tids[0], "cls": v.get("cls") or "",
                   "colour": v.get("colour") or "", "first_epoch": round(t0 + seg["t"][0], 3),
                   "last_epoch": round(t0 + seg["t"][-1], 3), "frames": len(seg["t"]),
                   "plate_status": pv.NO_PLATE, "plate_en": "", "plate_conf": None, "plate_px": None}
            speeds = [x for x in seg.get("v") or [] if x is not None and x > 0]
            row["speed_kmh"] = round(3.6 * median(speeds), 1) if speeds else None
            thumb = (v.get("thumbs") or {}).get(cam) or ""
            if thumb and _CORRIDOR_THUMB.match(thumb):
                row.update(thumb=thumb, thumb_area="corridor")
            found = _best_plate((t, plates(stem)[str(t)]) for t in tids if str(t) in plates(stem))
            if found:
                tid, e = found
                f = e.get("final") or {}
                row.update(plate_status=plate_status(f), plate_px=round(e["best_plate_px"]) if e.get("best_plate_px") else None)
                if f.get("text"):
                    row.update(plate_en=f["text"], plate_conf=round(float(f.get("confidence") or 0.0), 3))
                    img = f.get("image") or (e.get("images") or {}).get("final")
                    jpg = plate_jpeg(results / stem / img) if img else None
                    if jpg:
                        name = f"{stem}_{tid}.jpg"
                        images[name] = jpg
                        row["image"] = name
            rows.append(row)
    site = scene.get("site") or "corridor"
    title = scene.get("title") or "Corridor"
    log(f"corridor {site}: {len(vehicles)} vehicles, {len(rows)} sightings, "
        f"{sum(1 for r in rows if r['plate_en'])} plate readings, {len(images)} plate pictures")
    return {"id": f"corridor:{site}", "source": "corridor", "title": title, "rows": rows}, images


# ---------------------------------------------------------------- build: field test

def recording_start(stem: str) -> Optional[float]:
    """Epoch seconds of a recording's start, from its name (phone names: YYYYMMDD_HHMMSS, Dhaka time)."""
    m = _STEM_TIME.search(stem)
    if m:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(tzinfo=DHAKA).timestamp()
    if stem in KNOWN_STARTS:
        return datetime.fromisoformat(KNOWN_STARTS[stem]).replace(tzinfo=DHAKA).timestamp()
    return None


def fieldtest_runs(results) -> list:
    """The field-test result folders worth importing: one per video slice, the most complete when there are
    several (older partial sessions of the same video are skipped). [(folder, video stem, slice start s, meta)]."""
    best = {}
    for d in sorted(Path(results).iterdir()) if Path(results).is_dir() else []:
        pj, mj = d / "plates" / "plates.json", d / "meta.json"
        if not (pj.is_file() and mj.is_file()):
            continue
        meta = json.loads(mj.read_text())
        src = json.loads((d / "SOURCE.json").read_text()) if (d / "SOURCE.json").is_file() else {}
        stem = Path(src.get("video") or meta.get("video") or d.name).stem
        sl = src.get("slice")
        s0 = float(sl.get("start_s") or 0) if isinstance(sl, dict) else 0.0
        n = int(meta.get("n_processed") or 0)
        k = (stem, s0)
        if k not in best or n > best[k][3]:
            best[k] = (d, stem, s0, n, meta)
    return [(d, stem, s0, meta) for d, stem, s0, n, meta in sorted(best.values(), key=lambda x: x[0].name)]


def fieldtest_dataset(folder, stem, slice_s, meta, place, log: Callable = print) -> tuple:
    folder = Path(folder)
    entries = json.loads((folder / "plates" / "plates.json").read_text())
    fps = float(meta.get("fps") or 30.0)
    start = recording_start(stem)
    groups: dict = {}
    for tid, e in entries.items():
        f = e.get("final") or {}
        st = plate_status(f)
        digits = _digits(f.get("text")) if st in (pv.READ, pv.PARTIAL) else ""
        groups.setdefault(("d", digits) if digits else ("t", tid), []).append((int(tid), e))
    rows, images = [], {}
    for members in groups.values():
        tid, e = _best_plate(members)
        f = e.get("final") or {}
        spans = [m[1].get("track_frames") or m[1].get("frames") or [0, 0] for m in members]
        f0, f1 = min(s[0] for s in spans), max(s[-1] for s in spans)
        t_a, t_b = slice_s + f0 / fps, slice_s + f1 / fps
        row = {"key": f"{folder.name}:{tid}", "place": place, "recording": stem, "vehicle_ref": "", "track_id": tid,
               "cls": e.get("cls") or "", "colour": "", "first_video_t": round(t_a, 2), "last_video_t": round(t_b, 2),
               "first_epoch": round(start + t_a, 3) if start is not None else None,
               "last_epoch": round(start + t_b, 3) if start is not None else None, "frames": f1 - f0 + 1,
               "plate_status": plate_status(f), "plate_en": f.get("text") or "",
               "plate_conf": round(float(f["confidence"]), 3) if f.get("text") and f.get("confidence") is not None else None,
               "plate_px": round(e["best_plate_px"]) if e.get("best_plate_px") else None, "speed_kmh": None}
        img = f.get("image") or (e.get("images") or {}).get("final")
        jpg = plate_jpeg(folder / img) if img else None
        if jpg:
            name = f"{tid}.jpg"
            images[name] = jpg
            row["image"] = name
        rows.append(row)
    rows.sort(key=lambda r: (r["first_video_t"], r["track_id"]))
    log(f"fieldtest {folder.name} ({stem}{f', from {slice_s:g} s' if slice_s else ''}): {len(entries)} plate tracks"
        f" -> {len(rows)} vehicles, {sum(1 for r in rows if r['plate_status'] in (pv.READ, pv.PARTIAL))} read"
        f"{'' if start is not None else '; recording start unknown, so no clock times'}")
    return {"id": f"fieldtest:{folder.name}", "source": "fieldtest", "title": f"Field test {stem}", "rows": rows}, images


# ---------------------------------------------------------------- the bundle file

def build(corridor_view=None, corridor_results=None, fieldtest_results=None, places: Optional[dict] = None,
          sources=SOURCES, log: Callable = print) -> dict:
    """Everything found, as one bundle (a dict; `write` puts it in a file)."""
    datasets, images = [], {}
    if "corridor" in sources and corridor_view and (Path(corridor_view) / "vehicles.json").is_file():
        ds, imgs = corridor_dataset(corridor_view, corridor_results or Path(corridor_view).parent / "results", log)
        datasets.append(ds)
        images[ds["id"]] = imgs
    elif "corridor" in sources:
        log(f"corridor: no vehicles.json in {corridor_view}; skipped")
    if "fieldtest" in sources and fieldtest_results:
        names = {**FIELDTEST_PLACES, **(places or {})}
        for folder, stem, s0, meta in fieldtest_runs(fieldtest_results):
            place = names.get(stem) or (STAGED_PLACE if stem == "IMG_0210" or stem.startswith("20261127_")
                                        else f"Field-test footbridge ({stem})")
            ds, imgs = fieldtest_dataset(folder, stem, s0, meta, place, log)
            datasets.append(ds)
            images[ds["id"]] = imgs
    for ds in datasets:
        for r in ds["rows"]:
            if (places or {}).get(r["recording"]) and ds["source"] == "corridor":
                r["place"] = places[r["recording"]]
    return {"format": FORMAT, "made_at": datetime.now(DHAKA).isoformat(timespec="seconds"),
            "datasets": datasets,
            "images": {ds_id: {n: base64.b64encode(b).decode("ascii") for n, b in imgs.items()}
                       for ds_id, imgs in images.items()}}


def write(bundle: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        json.dump(bundle, f, separators=(",", ":"), ensure_ascii=False)
    tmp.replace(path)
    return path


def read(raw: bytes) -> dict:
    """A bundle from its bytes (gzip or plain JSON), checked. BundleError otherwise."""
    if raw[:2] == b"\x1f\x8b":
        out = io.BytesIO()
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as g:
                while True:
                    chunk = g.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    if out.tell() > MAX_BUNDLE_BYTES:
                        raise BundleError("the bundle is too large once unpacked")
        except (OSError, EOFError) as e:
            raise BundleError(f"the bundle is not a readable gzip file ({e})") from None
        raw = out.getvalue()
    if len(raw) > MAX_BUNDLE_BYTES:
        raise BundleError("the bundle is too large")
    try:
        b = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise BundleError("the bundle is not JSON") from None
    if not isinstance(b, dict) or b.get("format") != FORMAT or not isinstance(b.get("datasets"), list):
        raise BundleError(f"not a passed-vehicle bundle (expected format {FORMAT}); make one with "
                          "tools/passed_import.py build")
    if sum(len(d.get("rows") or []) for d in b["datasets"] if isinstance(d, dict)) > MAX_ROWS:
        raise BundleError(f"more than {MAX_ROWS} rows")
    return b


# ---------------------------------------------------------------- load

IMPORTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS passed_imports (
    dataset TEXT PRIMARY KEY,       -- corridor:airport_rd_20261211, fieldtest:v1, ...
    source TEXT NOT NULL,
    title TEXT DEFAULT '',
    rows INTEGER NOT NULL DEFAULT 0,
    bundle_sha256 TEXT DEFAULT '',  -- of the bundle file it last came from: start-up skips a bundle already loaded
    bundle_made_at TEXT DEFAULT '',
    imported_at REAL NOT NULL,
    imported_by TEXT DEFAULT ''
);
"""
# The columns an import sets; everything else keeps its default (or, on an update, its value).
MANAGED = ("source", "dataset", "place", "recording", "vehicle_ref", "track_id", "cls", "colour", "first_video_t",
           "last_video_t", "first_wall", "last_wall", "first_epoch", "last_epoch", "frames", "thumb", "thumb_area",
           "plate_status", "plate_bn", "plate_en", "plate_norm", "plate_conf", "plate_px", "plate_img", "speed_kmh")


def ensure_schema(store) -> None:
    pv.ensure_schema(store)
    with store.lock:
        store.db.executescript(IMPORTS_SCHEMA)
        store.db.commit()


def _slug(dataset_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", dataset_id)[:80]


def _num(v, kind=float):
    if v is None or v == "":
        return None
    try:
        x = kind(v)
    except (TypeError, ValueError):
        raise BundleError(f"not a number: {str(v)[:20]!r}") from None
    if kind is float and x != x:
        return None
    return x


def _text(v, n=120) -> str:
    return str(v or "")[:n]


def _record(ds_id: str, source: str, r: dict, has_image: bool) -> dict:
    """The table row for one bundle row (validated: a bad value is a BundleError, never SQL)."""
    if not isinstance(r, dict) or not r.get("key"):
        raise BundleError(f"{ds_id}: a row without a key")
    status = _text(r.get("plate_status"), 20) or pv.NO_PLATE
    if status not in pv.PLATE_STATUSES:
        raise BundleError(f"{ds_id}: unknown plate status {status!r}")
    first, last = _num(r.get("first_epoch")), _num(r.get("last_epoch"))
    plate_en = _text(r.get("plate_en"), 60)
    plate_bn = _text(r.get("plate_bn"), 60)
    img = _text(r.get("image"), 130)
    if img and (not _NAME.match(img) or not has_image):
        raise BundleError(f"{ds_id}: row {str(r['key'])[:40]} names a picture the bundle does not carry")
    rel = f"{IMG_DIR}/{_slug(ds_id)}/{img}" if img else ""
    thumb, area = rel, ""
    if r.get("thumb_area") == "corridor":
        thumb, area = _text(r.get("thumb"), 200), "corridor"
        if not _CORRIDOR_THUMB.match(thumb):
            raise BundleError(f"{ds_id}: bad corridor thumbnail path {thumb[:60]!r}")
    return {"import_key": f"{ds_id}|{_text(r['key'], 120)}", "source": source, "dataset": ds_id,
            "place": _text(r.get("place"), 80), "recording": _text(r.get("recording"), 80),
            "vehicle_ref": _text(r.get("vehicle_ref"), 40), "track_id": _num(r.get("track_id"), int) or 0,
            "cls": _text(r.get("cls"), 30), "colour": _text(r.get("colour"), 20),
            "first_video_t": _num(r.get("first_video_t")), "last_video_t": _num(r.get("last_video_t")),
            "first_wall": dhaka_text(first), "last_wall": dhaka_text(last), "first_epoch": first, "last_epoch": last,
            "frames": _num(r.get("frames"), int) or 0, "thumb": thumb, "thumb_area": area, "plate_status": status,
            "plate_bn": plate_bn, "plate_en": plate_en,
            "plate_norm": (pv.normalise_plate(plate_en) + "|" + pv.normalise_plate(plate_bn)) if (plate_en or plate_bn) else "",
            "plate_conf": _num(r.get("plate_conf")), "plate_px": _num(r.get("plate_px"), int), "plate_img": rel,
            "speed_kmh": _num(r.get("speed_kmh"))}


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(float(a) - float(b)) < 1e-6 or (a is None and b is None)
    return (a if a is not None else None) == (b if b is not None else None)


def load(store, data_dir, bundle: dict, *, sha256: str = "", who: str = "", dry_run: bool = False,
         now: Optional[float] = None) -> dict:
    """Bring the bundle's datasets into passed_vehicles: insert new rows, update changed ones, delete the dataset's
    rows the bundle no longer has, write the plate pictures. All database changes in one transaction. Datasets not in
    the bundle are left alone. Returns what changed (or, with dry_run, what would)."""
    ensure_schema(store)
    now = time.time() if now is None else now
    root = pv.passed_dir(data_dir)
    images = bundle.get("images") or {}
    plan, writes = [], []
    for ds in bundle["datasets"]:
        if not isinstance(ds, dict) or not re.match(r"^[a-z]+:[A-Za-z0-9_.:-]{1,100}$", str(ds.get("id", ""))):
            raise BundleError("a dataset without a proper id")
        if ds.get("source") not in SOURCES:
            raise BundleError(f"{ds['id']}: unknown source {ds.get('source')!r}")
        imgs = images.get(ds["id"]) or {}
        if not isinstance(imgs, dict):
            raise BundleError(f"{ds['id']}: bad picture list")
        rows = {}
        for r in ds.get("rows") or []:
            rec = _record(ds["id"], ds["source"], r, str(r.get("image") or "") in imgs if isinstance(r, dict) else False)
            rows[rec["import_key"]] = rec
        pics = {}
        for name, b64 in imgs.items():
            if not _NAME.match(str(name)):
                raise BundleError(f"{ds['id']}: bad picture name {str(name)[:40]!r}")
            try:
                data = base64.b64decode(b64, validate=True)
            except (ValueError, TypeError):
                raise BundleError(f"{ds['id']}: picture {name} is not base64") from None
            if len(data) > MAX_IMAGE_BYTES or data[:3] != b"\xff\xd8\xff":
                raise BundleError(f"{ds['id']}: picture {name} is not a small JPEG")
            pics[name] = data
        have = {r["import_key"]: r for r in store.q(
            f"SELECT id, import_key, {', '.join(MANAGED)} FROM passed_vehicles WHERE dataset=?", (ds["id"],))}
        new = [k for k in rows if k not in have]
        changed = [k for k in rows if k in have and not all(_same(have[k][c], rows[k][c]) for c in MANAGED)]
        gone = [k for k in have if k not in rows]
        plan.append((ds, rows, have, new, changed, gone))
        folder = root / IMG_DIR / _slug(ds["id"])
        for name, data in pics.items():
            p = folder / name
            if not (p.is_file() and p.stat().st_size == len(data) and p.read_bytes() == data):
                writes.append((p, data))
        if folder.is_dir():
            writes += [(p, None) for p in folder.glob("*.jpg") if p.name not in pics]
    out = {"dry_run": dry_run, "sha256": sha256, "made_at": bundle.get("made_at", ""),
           "pictures_written": sum(1 for _, d in writes if d is not None),
           "pictures_removed": sum(1 for _, d in writes if d is None),
           "datasets": [{"id": ds["id"], "title": ds.get("title", ""), "source": ds["source"], "rows": len(rows),
                         "inserted": len(new), "updated": len(changed), "deleted": len(gone),
                         "unchanged": len(rows) - len(new) - len(changed)}
                        for ds, rows, have, new, changed, gone in plan]}
    if dry_run:
        return out
    for p, data in writes:                           # pictures first: a row never points at a missing file
        if data is None:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(p)
    cols = ("import_key", "created_at") + MANAGED
    with store.lock:
        db = store.db
        db.commit()
        db.execute("BEGIN")
        try:
            for ds, rows, have, new, changed, gone in plan:
                db.executemany(f"INSERT INTO passed_vehicles ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                               [tuple(now if c == "created_at" else rows[k][c] for c in cols) for k in new])
                db.executemany(f"UPDATE passed_vehicles SET {', '.join(c + '=?' for c in MANAGED)} WHERE id=?",
                               [tuple(rows[k][c] for c in MANAGED) + (have[k]["id"],) for k in changed])
                db.executemany("DELETE FROM passed_vehicles WHERE id=?", [(have[k]["id"],) for k in gone])
                db.execute("INSERT INTO passed_imports (dataset, source, title, rows, bundle_sha256, bundle_made_at,"
                           " imported_at, imported_by) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(dataset) DO UPDATE SET"
                           " source=excluded.source, title=excluded.title, rows=excluded.rows,"
                           " bundle_sha256=excluded.bundle_sha256, bundle_made_at=excluded.bundle_made_at,"
                           " imported_at=excluded.imported_at, imported_by=excluded.imported_by",
                           (ds["id"], ds["source"], _text(ds.get("title"), 120), len(rows), sha256,
                            _text(bundle.get("made_at"), 40), now, _text(who, 120)))
            db.execute("COMMIT")
        except Exception:
            db.execute("ROLLBACK")
            raise
    for p, data in writes:                           # pictures no row uses any more, after the rows are gone
        if data is None:
            try:
                p.unlink()
            except OSError:
                pass
    return out


def clear(store, data_dir, dataset: Optional[str] = None, dry_run: bool = False) -> dict:
    """Remove imported rows (one dataset, or every import) and their pictures. The recorder's rows are untouched."""
    ensure_schema(store)
    where, args = ("dataset=?", (dataset,)) if dataset else ("source != ?", (pv.CAMERA,))
    n = store.q(f"SELECT COUNT(*) AS n FROM passed_vehicles WHERE {where}", args)[0]["n"]
    sets = [r["dataset"] for r in store.q(f"SELECT DISTINCT dataset FROM passed_vehicles WHERE {where}", args)]
    if dataset and dataset not in sets:
        sets.append(dataset)
    if not dry_run:
        with store.lock:
            store.db.execute(f"DELETE FROM passed_vehicles WHERE {where}", args)
            store.db.executemany("DELETE FROM passed_imports WHERE dataset=?", [(d,) for d in sets])
            store.db.commit()
        for d in sets:
            folder = pv.passed_dir(data_dir) / IMG_DIR / _slug(d)
            for p in folder.glob("*.jpg") if folder.is_dir() else []:
                p.unlink()
            try:
                folder.rmdir()
            except OSError:
                pass
    return {"rows": n, "datasets": sets, "dry_run": dry_run}


def imports(store) -> list:
    ensure_schema(store)
    return store.q("SELECT * FROM passed_imports ORDER BY dataset")


def pending_path(data_dir) -> Path:
    return Path(data_dir) / PENDING_DIR / BUNDLE_NAME


def sha256_of(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def pending(store, data_dir) -> Optional[dict]:
    """The bundle waiting in <data>/import/, if any: its size and whether it is already loaded."""
    p = pending_path(data_dir)
    if not p.is_file():
        return None
    raw = p.read_bytes()
    sha = sha256_of(raw)
    loaded = {r["bundle_sha256"] for r in imports(store)}
    return {"file": f"{PENDING_DIR}/{BUNDLE_NAME}", "bytes": len(raw), "sha256": sha, "loaded": sha in loaded}


def load_pending(store, data_dir, who: str = "at start-up", log: Callable = print) -> Optional[dict]:
    """Load <data>/import/passed_bundle.json.gz unless that exact file is already loaded. Never raises: a bad bundle is
    logged and left where it is."""
    try:
        p = pending_path(data_dir)
        if not p.is_file():
            return None
        raw = p.read_bytes()
        sha = sha256_of(raw)
        if sha in {r["bundle_sha256"] for r in imports(store)}:
            return None
        out = load(store, data_dir, read(raw), sha256=sha, who=who)
        n = sum(d["inserted"] + d["updated"] + d["deleted"] for d in out["datasets"])
        store.audit(None, "passed.import", "passed_vehicles", "", f"{p.name} {sha[:12]}: {n} rows changed in "
                    f"{len(out['datasets'])} datasets ({who})")
        log(f"passed vehicles: loaded {p} ({n} rows changed)")
        return out
    except Exception as e:                       # a bad file must not stop the site
        log(f"passed vehicles: {pending_path(data_dir)} not loaded: {e}")
        return None
