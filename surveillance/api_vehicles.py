"""HTTP surface of the passed-vehicle list, "find a vehicle" and look-alike suggestions (WP17, P5): a feature module
with its own router.

Wiring (the only edits server.py needs; see docs/VEHICLES.md):
    from . import api_vehicles
    vehicles = api_vehicles.build(store, DATA, current_user, require, CONTROLLER, ADMIN)
    app.include_router(vehicles.router)
    vehicles.purge.start()                      # on startup (expires old records daily); vehicles.purge.stop() on shutdown

Endpoints (staff = controller or admin; drivers get 403 from the server's fail-shut /api guard AND from `require`
here - do NOT list any of these in DRIVER_API). `/api/vehicles` already belongs to the cross-camera journeys, so
everything here is under /api/passed.
    GET  /passed                         page
    GET  /api/passed/cameras             cameras with how many passed vehicles each has
    GET  /api/passed/runs?camera_id=     the runs of one camera that have records, newest first
    GET  /api/passed                     the list. camera_id, run_id (default: the camera's newest run; "all" for every
                                         run), q, plate, cls, colour, gid, since, until, status, confidence, sort, limit, offset
    GET  /api/passed/export.csv          the same filter, streamed as CSV (audited)
    GET  /api/passed/find                across the network by gid / plate / colour / cls / q, each with where it was last seen
    GET  /api/passed/{id}                one vehicle: the record, its sighting and its journey if linked
    GET  /api/passed/{id}/thumb          its thumbnail
    GET  /api/passed/{id}/similar?k=     look-alike suggestions (read-only; never links anything)
    GET  /api/passed/{id}/plate          the picture of its plate (imported rows)
    GET  /api/passed/lookalike/status    what the look-alike index holds
    GET  /api/passed/facets              the places (cameras and imported footbridges), classes and days to filter by
    GET  /api/passed/import              ADMIN: what is imported, and whether a bundle waits in <data>/import/
    POST /api/passed/import?dry_run=     ADMIN: load a bundle (the request body; empty = the waiting file); audited

Rows imported from results processed elsewhere (surveillance/passed_import.py) have no camera here: their `place` names
where they were seen, and `vehicle_ref` links the same vehicle across that dataset's cameras (the corridor's re-ID).
`place` filters take "cam:<id>" or "place:<name>"; `day` is a date in Dhaka time.
"""

from __future__ import annotations

import csv
import io
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse

from . import lookalike as la
from . import passed as pv
from . import passed_import as PI

WEB = Path(__file__).resolve().parents[1] / "web"
MAX_LIMIT = 500
FIND_LIMIT = 50
EXPORT_BATCH = 1000
MAX_EXPORT_ROWS = 500_000
MAX_UPLOAD = 160 * 2 ** 20          # an import bundle sent from the page
DHAKA = timezone(timedelta(hours=6))

# A record plus what lives elsewhere: the camera, and the global id / tracklet of the same vehicle (read, never
# copied: the linker revises global ids after the fact). Correlated sub-selects, not a join, so a tracker id that
# somehow has two tracklets cannot double a row.
_TRACK = "t.camera_id=p.camera_id AND t.run_id=p.run_id AND t.track_id=p.track_id"
BASE = ("SELECT p.*, COALESCE(c.name, p.place) AS camera_name, COALESCE(c.location, '') AS camera_location,"
        f" (SELECT t.global_id FROM tracklets t WHERE {_TRACK} ORDER BY t.id DESC LIMIT 1) AS global_id,"
        f" (SELECT t.id FROM tracklets t WHERE {_TRACK} ORDER BY t.id DESC LIMIT 1) AS tracklet_id,"
        " (SELECT COUNT(*) FROM passed_vehicles s WHERE p.vehicle_ref != '' AND s.dataset=p.dataset"
        " AND s.vehicle_ref=p.vehicle_ref) AS n_sightings"
        " FROM passed_vehicles p LEFT JOIN cameras c ON c.id=p.camera_id")
FROM_WHERE = " FROM passed_vehicles p"

_GID = re.compile(r"^g(?:id)?[:#]?(\d+)$", re.I)
_TID = re.compile(r"^(?:#|id:|t:|track:)(\d+)$", re.I)
_VREF = re.compile(r"^(?:dv|c)-0*(\d+)$", re.I)           # an imported vehicle's number as the pages show it: DV-001000
PLATE_CONFIDENCE = "CASE WHEN p.plate_status != 'no plate seen' THEN p.plate_conf END"
CONFIDENCE_FILTERS = {
    "high": ("{score} >= ?", (0.9,)),
    "medium": ("{score} >= ? AND {score} < ?", (0.7, 0.9)),
    "low": ("{score} < ?", (0.7,)),
    "unknown": ("{score} IS NULL", ()),
}


def to_epoch(value, name) -> Optional[float]:
    """A time as given in a query: epoch seconds, or an ISO date/time in the server's local time."""
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        raise HTTPException(400, f"{name} must be epoch seconds or an ISO date like 2026-10-30T09:00") from None


def day_range(day) -> tuple:
    """Epoch seconds [start, end) of a calendar day in Dhaka time, from YYYY-MM-DD."""
    try:
        d = datetime.strptime(str(day), "%Y-%m-%d").replace(tzinfo=DHAKA)
    except ValueError:
        raise HTTPException(400, "day must be a date like 2026-12-11") from None
    return d.timestamp(), (d + timedelta(days=1)).timestamp()


def like(text: str) -> str:
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def build_filter(store, *, camera_id=None, run_id=None, q=None, plate=None, cls=None, colour=None, gid=None,
                 since=None, until=None, status=None, newest_run=True, place=None, day=None, source=None,
                 confidence=None) -> tuple:
    """(where sql, args, resolved run id). Every part is a bound parameter; nothing typed by a user reaches the SQL."""
    where, args = [], []
    run = None
    if place:
        if str(place).startswith("cam:"):
            camera_id = _int(str(place)[4:], "place")
        elif str(place).startswith("place:") and len(str(place)) > 6:
            where.append("p.camera_id IS NULL AND p.place=?")
            args.append(str(place)[6:])
        else:
            raise HTTPException(400, "place must be cam:<id> or place:<name>")
    if source:
        where.append("p.source=?")
        args.append(str(source))
    if day:
        lo, hi = day_range(day)
        where.append("p.first_epoch >= ? AND p.first_epoch < ?")
        args += [lo, hi]
    if camera_id is not None:
        where.append("p.camera_id=?")
        args.append(camera_id)
        if run_id in (None, "") and newest_run:
            r = store.q("SELECT MAX(run_id) AS r FROM passed_vehicles WHERE camera_id=?", (camera_id,))
            run = r[0]["r"] if r else None
        elif run_id not in (None, "", "all"):
            run = _int(run_id, "run_id")
    elif run_id not in (None, "", "all"):
        run = _int(run_id, "run_id")
    if run is not None:
        where.append("p.run_id=?")
        args.append(run)
    if plate:
        n = pv.normalise_plate(plate)
        if n:
            where.append("p.plate_norm LIKE ? ESCAPE '\\'")
            args.append(like(n))
    for col, val in (("cls", cls),):
        if val:
            names = [v.strip().lower() for v in str(val).split(",") if v.strip()]
            if names:
                where.append(f"LOWER(p.{col}) IN ({','.join('?' * len(names))})")
                args += names
    if colour:
        names = [v.strip().lower() for v in str(colour).split(",") if v.strip()]
        if names:
            where.append(f"p.colour IN ({','.join('?' * len(names))})")
            args += names
    if status:
        where.append("p.plate_status=?")
        args.append(status)
    if confidence:
        level = confidence.removeprefix("plate_")
        if level not in CONFIDENCE_FILTERS:
            raise HTTPException(400, "Unknown confidence filter")
        score = PLATE_CONFIDENCE if confidence.startswith("plate_") else "p.class_conf"
        clause, values = CONFIDENCE_FILTERS[level]
        where.append(clause.format(score=score))
        args.extend(values)
    if gid not in (None, ""):
        where.append(f"(p.camera_id, p.run_id, p.track_id) IN (SELECT t.camera_id, t.run_id, t.track_id FROM tracklets t"
                     " WHERE t.global_id=?)")
        args.append(_int(gid, "gid"))
    lo, hi = to_epoch(since, "since"), to_epoch(until, "until")
    if lo is not None:                       # records without a wall clock cannot be placed in time: left out
        where.append("p.last_epoch >= ?")
        args.append(lo)
    if hi is not None:
        where.append("p.first_epoch <= ?")
        args.append(hi)
    if q:
        known = {r["cls"].lower() for r in store.q("SELECT DISTINCT cls FROM passed_vehicles WHERE cls != ''")}
        for tok in str(q).split():
            low = tok.lower()
            if low in pv.COLOURS or low == pv.MIXED:
                where.append("p.colour=?")
                args.append(low)
            elif low in known:
                where.append("LOWER(p.cls)=?")
                args.append(low)
            elif _TID.match(tok):
                where.append("p.track_id=?")
                args.append(int(_TID.match(tok).group(1)))
            elif _VREF.match(tok):
                where.append("p.vehicle_ref=?")
                args.append(_VREF.match(tok).group(1))
            elif _GID.match(tok):
                where.append("(p.camera_id, p.run_id, p.track_id) IN (SELECT t.camera_id, t.run_id, t.track_id"
                             " FROM tracklets t WHERE t.global_id=?)")
                args.append(int(_GID.match(tok).group(1)))
            else:
                n = pv.normalise_plate(tok)
                where.append("(p.plate_norm LIKE ? ESCAPE '\\' OR LOWER(p.look_vlm) LIKE ? ESCAPE '\\')")
                args += [like(n) if n else like(low), like(low)]
    return (" WHERE " + " AND ".join(where)) if where else "", args, run


def _int(v, name):
    try:
        return int(v)
    except (TypeError, ValueError):
        raise HTTPException(400, f"{name} must be a number") from None


FIRST_SEEN = "COALESCE(p.first_epoch, p.created_at)"
ORDER = f" ORDER BY {FIRST_SEEN} DESC, p.id DESC"
TIME_SORTS = {
    "first_newest": ("first", "DESC"), "first_oldest": ("first", "ASC"),
    "last_newest": ("last", "DESC"), "last_oldest": ("last", "ASC"),
}
OTHER_SORTS = {
    "confidence_high": "p.class_conf DESC NULLS LAST",
    "confidence_low": "p.class_conf ASC NULLS LAST",
    "plate_confidence_high": f"{PLATE_CONFIDENCE} DESC NULLS LAST",
    "plate_confidence_low": f"{PLATE_CONFIDENCE} ASC NULLS LAST",
    "class": "p.cls COLLATE NOCASE",
    "colour": "p.colour COLLATE NOCASE",
    "place": "COALESCE(c.name, p.place) COLLATE NOCASE",
    "vehicle": "p.track_id",
}


def list_order(sort, run):
    if sort in TIME_SORTS:
        stamp, direction = TIME_SORTS[sort]
        # Video offsets share a clock within one analysis. Across analyses, use wall time or recording time.
        video = f"p.{stamp}_video_t, " if run is not None else ""
        return f" ORDER BY COALESCE(p.{stamp}_epoch, {video}p.created_at) {direction}, p.id {direction}"
    if sort in OTHER_SORTS:
        return f" ORDER BY {OTHER_SORTS[sort]}, {FIRST_SEEN} DESC, p.id DESC"
    raise HTTPException(400, "Unknown vehicle sort")


def public(row: dict) -> dict:
    """What leaves the server: no file paths, no search key."""
    out = {k: v for k, v in row.items() if k not in ("thumb", "plate_norm", "plate_img", "thumb_area", "import_key")}
    out["thumb_url"] = f"/api/passed/{row['id']}/thumb" if row.get("thumb") else ""
    out["plate_img_url"] = f"/api/passed/{row['id']}/plate" if row.get("plate_img") else ""
    out["plate"] = row.get("plate_bn") or row.get("plate_en") or ""
    return out


CSV_COLUMNS = ("id", "camera_id", "camera", "run_id", "track_id", "global_id", "class", "colour", "first_seen",
               "last_seen", "first_video_s", "last_video_s", "plate_status", "plate_bn", "plate_en",
               "plate_confidence", "plate_width_px", "vehicle_width_px", "source", "recording", "vehicle_ref",
               "speed_kmh")


def _cell(v):
    """A CSV cell that a spreadsheet will not run as a formula."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return "" if v is None else v


def csv_row(r: dict) -> list:
    return [_cell(v) for v in (r["id"], r["camera_id"], r.get("camera_name") or "", r["run_id"], r["track_id"],
                               r.get("global_id"), r["cls"], r["colour"], r["first_wall"], r["last_wall"],
                               r["first_video_t"], r["last_video_t"], r["plate_status"], r["plate_bn"], r["plate_en"],
                               r["plate_conf"], r["plate_px"], r["width_px"], r.get("source") or "",
                               r.get("recording") or "", r.get("vehicle_ref") or "", r.get("speed_kmh"))]


def make_router(store, current_user, require, controller: str = "controller", admin: str = "admin", *,
                data_dir=None, web_dir: Optional[Path] = None, index: Optional[la.LookalikeIndex] = None,
                now_fn: Callable = time.time) -> APIRouter:
    PI.ensure_schema(store)
    router = APIRouter()
    staff = require(controller)
    admin_only = require(admin)
    page = (web_dir or WEB) / "vehicles.html"
    root = pv.passed_dir(data_dir) if data_dir is not None else None
    corridor_root = Path(data_dir) / "corridor" / "view" if data_dir is not None else None
    index = index or la.LookalikeIndex(store)

    def row_or_404(pid: int) -> dict:
        r = store.q(BASE + " WHERE p.id=?", (pid,))
        if not r:
            raise HTTPException(404, "No such vehicle")
        return r[0]

    @router.get("/passed")
    def vehicles_page(user=Depends(current_user)):
        if user is None:            # signed out: the page itself, empty; its data needs a session (web/authgate.js)
            return FileResponse(page, headers={"Cache-Control": "no-store"})
        if user["role"] not in (controller, admin):
            return RedirectResponse("/portal", status_code=302)
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    @router.get("/api/passed/cameras")
    def cameras(user=Depends(staff)):
        return {"items": store.q(
            "SELECT c.id, c.name, c.location, COUNT(p.id) AS vehicles, MAX(p.run_id) AS latest_run"
            " FROM cameras c LEFT JOIN passed_vehicles p ON p.camera_id=c.id GROUP BY c.id ORDER BY c.id"),
            "retention_days": pv.retention_days()}

    @router.get("/api/passed/runs")
    def runs(camera_id: int, user=Depends(staff)):
        return {"items": store.q(
            "SELECT p.run_id, COUNT(*) AS vehicles, MIN(p.first_wall) AS first_seen, MAX(p.last_wall) AS last_seen,"
            " r.started_at, r.mode, r.status FROM passed_vehicles p LEFT JOIN runs r ON r.id=p.run_id"
            " WHERE p.camera_id=? GROUP BY p.run_id ORDER BY p.run_id DESC LIMIT 100", (camera_id,))}

    def filters(camera_id, run_id, q, plate, cls, colour, gid, since, until, status, newest_run=True, place=None,
                day=None, source=None, confidence=None):
        return build_filter(store, camera_id=camera_id, run_id=run_id, q=q, plate=plate, cls=cls, colour=colour,
                            gid=gid, since=since, until=until, status=status, newest_run=newest_run, place=place,
                            day=day, source=source, confidence=confidence)

    @router.get("/api/passed/facets")
    def facets(user=Depends(staff)):
        """What the page's filters offer: every place with vehicles (cameras here, imported footbridges), the classes
        and the days (Dhaka time) that occur, and how many rows in all."""
        places = []
        for r in store.q("SELECT p.camera_id, c.name AS camera_name, c.location AS camera_location, p.place, p.source,"
                         " COUNT(*) AS vehicles, MIN(p.first_epoch) AS first, MAX(p.first_epoch) AS last"
                         " FROM passed_vehicles p LEFT JOIN cameras c ON c.id=p.camera_id"
                         " GROUP BY p.camera_id, p.place, p.source ORDER BY p.source, MIN(p.first_epoch)"):
            cam = r["camera_id"] is not None
            places.append({"key": f"cam:{r['camera_id']}" if cam else f"place:{r['place']}",
                           "name": (r["camera_name"] or f"camera {r['camera_id']}") if cam else r["place"],
                           "location": r["camera_location"] or "", "source": r["source"] or pv.CAMERA,
                           "vehicles": r["vehicles"], "first": r["first"], "last": r["last"]})
        classes = store.q("SELECT cls, COUNT(*) AS n FROM passed_vehicles WHERE cls != '' GROUP BY cls ORDER BY n DESC")
        colours = store.q("SELECT DISTINCT colour FROM passed_vehicles WHERE colour != '' ORDER BY colour")
        days = store.q("SELECT date(first_epoch + 21600, 'unixepoch') AS day, COUNT(*) AS n FROM passed_vehicles"
                       " WHERE first_epoch IS NOT NULL GROUP BY day ORDER BY day DESC")
        total = store.q("SELECT COUNT(*) AS n, SUM(plate_status IN ('read', 'partial', 'conflict')) AS plates"
                        " FROM passed_vehicles")[0]
        refs = store.q("SELECT COUNT(*) AS vehicles, SUM(n > 1) AS linked FROM (SELECT COUNT(*) AS n FROM passed_vehicles"
                       " WHERE vehicle_ref != '' GROUP BY dataset, vehicle_ref)")[0]
        return {"places": places, "classes": classes, "colours": [r["colour"] for r in colours], "days": days,
                "total": total["n"], "plates_read": total["plates"] or 0,
                "tracked_vehicles": refs["vehicles"] or 0, "linked_vehicles": refs["linked"] or 0,
                "retention_days": pv.retention_days()}

    @router.get("/api/passed/import")
    def import_status(user=Depends(admin_only)):
        return {"imports": PI.imports(store), "pending": PI.pending(store, data_dir) if data_dir is not None else None,
                "bundle_name": PI.BUNDLE_NAME, "max_mb": MAX_UPLOAD // 2 ** 20}

    @router.post("/api/passed/import")
    async def import_bundle(request: Request, dry_run: bool = False, user=Depends(admin_only)):
        """Load a bundle made by tools/passed_import.py: the request body, or with an empty body the file waiting in
        <data>/import/. Idempotent; a dry run says what would change."""
        if data_dir is None:
            raise HTTPException(409, "This server has no data folder")
        buf, size = bytearray(), 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, f"The bundle is larger than {MAX_UPLOAD // 2 ** 20} MB")
            buf += chunk
        raw, where = bytes(buf), "uploaded"
        if not raw:
            path = PI.pending_path(data_dir)
            if not path.is_file():
                raise HTTPException(404, f"No bundle was sent, and none waits in the data folder ({PI.PENDING_DIR}/"
                                         f"{PI.BUNDLE_NAME})")
            raw, where = path.read_bytes(), "from the data folder"
        sha = PI.sha256_of(raw)
        try:
            bundle = PI.read(raw)
            out = await run_in_threadpool(PI.load, store, data_dir, bundle, sha256=sha,
                                          who=user.get("name") or user.get("username") or "", dry_run=dry_run)
        except PI.BundleError as e:
            raise HTTPException(400, str(e)) from None
        if not dry_run:
            n = sum(d["inserted"] + d["updated"] + d["deleted"] for d in out["datasets"])
            store.audit(user, "passed.import", "passed_vehicles", "", f"bundle {sha[:12]} {where}: {n} rows changed in "
                        f"{len(out['datasets'])} datasets", user.get("address", ""))
        return out

    @router.get("/api/passed")
    def listing(camera_id: Optional[int] = None, run_id: Optional[str] = None, q: Optional[str] = None,
                plate: Optional[str] = None, cls: Optional[str] = None, colour: Optional[str] = None,
                gid: Optional[str] = None, since: Optional[str] = None, until: Optional[str] = None,
                status: Optional[str] = None, place: Optional[str] = None, day: Optional[str] = None,
                source: Optional[str] = None, confidence: Optional[str] = None, sort: Optional[str] = None,
                limit: int = Query(100, ge=1, le=MAX_LIMIT),
                offset: int = Query(0, ge=0), user=Depends(staff)):
        where, args, run = filters(camera_id, run_id, q, plate, cls, colour, gid, since, until, status, place=place,
                                   day=day, source=source, confidence=confidence)
        order = list_order(sort, run) if sort else ORDER
        total = store.q("SELECT COUNT(*) AS n" + FROM_WHERE + where, args)[0]["n"]
        rows = store.q(BASE + where + order + " LIMIT ? OFFSET ?", (*args, limit, offset))
        # how the plates of this selection came out, ignoring a status filter so the chips stay clickable
        w2, a2, _ = filters(camera_id, run_id, q, plate, cls, colour, gid, since, until, None, place=place, day=day,
                            source=source, confidence=confidence)
        counts = {r["plate_status"]: r["n"] for r in store.q(
            "SELECT plate_status, COUNT(*) AS n" + FROM_WHERE + w2 + " GROUP BY plate_status", a2)}
        return {"items": [public(r) for r in rows], "total": total, "limit": limit, "offset": offset,
                "run_id": run, "plate_status_counts": counts}

    @router.get("/api/passed/export.csv")
    def export(camera_id: Optional[int] = None, run_id: Optional[str] = None, q: Optional[str] = None,
               plate: Optional[str] = None, cls: Optional[str] = None, colour: Optional[str] = None,
               gid: Optional[str] = None, since: Optional[str] = None, until: Optional[str] = None,
               status: Optional[str] = None, place: Optional[str] = None, day: Optional[str] = None,
               source: Optional[str] = None, confidence: Optional[str] = None, user=Depends(staff)):
        where, args, run = filters(camera_id, run_id, q, plate, cls, colour, gid, since, until, status, place=place,
                                   day=day, source=source, confidence=confidence)
        store.audit(user, "passed.export", "passed_vehicles", "", f"camera {camera_id} place {place!r} run {run} "
                    f"day {day!r} q={q!r} plate={plate!r}", user.get("address", ""))

        def chunks():
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(CSV_COLUMNS)
            yield "﻿" + buf.getvalue()                  # BOM: Excel opens the Bangla plates as UTF-8
            last, sent = 0, 0
            while sent < MAX_EXPORT_ROWS:
                rows = store.q(BASE + (where + " AND " if where else " WHERE ") + "p.id > ? ORDER BY p.id LIMIT ?",
                               (*args, last, EXPORT_BATCH))
                if not rows:
                    return
                buf = io.StringIO()
                w = csv.writer(buf)
                for r in rows:
                    w.writerow(csv_row(r))
                yield buf.getvalue()
                last, sent = rows[-1]["id"], sent + len(rows)

        name = f"passed-vehicles-cam{camera_id or 'all'}-run{run or 'all'}.csv"
        return StreamingResponse(chunks(), media_type="text/csv; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="{name}"',
                                          "Cache-Control": "no-store"})

    @router.get("/api/passed/lookalike/status")
    def lookalike_status(user=Depends(staff)):
        return index.stats()

    @router.get("/api/passed/find")
    def find(q: Optional[str] = None, plate: Optional[str] = None, cls: Optional[str] = None,
             colour: Optional[str] = None, gid: Optional[str] = None, limit: int = Query(FIND_LIMIT, ge=1, le=200),
             user=Depends(staff)):
        """Find one vehicle anywhere in the network. Records are grouped by global vehicle id (a vehicle seen on three
        cameras is one result); each result says where it was last seen, counting the cross-camera sightings too."""
        if not any((q, plate, cls, colour, gid not in (None, ""))):
            raise HTTPException(400, "give a global id, a plate, a class, a colour or some text to look for")
        where, args, _ = filters(None, "all", q, plate, cls, colour, gid, None, None, None)
        rows = store.q(BASE + where + ORDER + " LIMIT 1000", args)
        groups: dict = {}
        for r in rows:
            key = ("g", r["global_id"]) if r["global_id"] else (("v", r["dataset"], r["vehicle_ref"]) if r["vehicle_ref"]
                                                                 else ("p", r["id"]))
            groups.setdefault(key, []).append(r)
        for key in [k for k in groups if k[0] == "v"]:      # an imported vehicle: all of its sightings, not only the hits
            groups[key] = _imported_journey(key[1], key[2], full=True)
        if gid not in (None, "") and ("g", _int(gid, "gid")) not in groups:
            groups[("g", _int(gid, "gid"))] = []             # known to the linker even if no record of it survives
        items = [item for item in (_find_item(key, rs) for key, rs in groups.items()) if item]
        items.sort(key=lambda i: -(i["last_seen"]["epoch"] or 0) if i["last_seen"] else 0)
        return {"items": items[:limit], "total": len(items)}

    def _sighting(r, source):
        epoch = r.get("last_epoch") if source == "passed" else r.get("t_cross")
        return {"source": source, "camera_id": r["camera_id"], "camera_name": r.get("camera_name") or "",
                "camera_location": r.get("camera_location") or "", "run_id": r.get("run_id"), "epoch": epoch,
                "wall": r.get("last_wall") if source == "passed" else (
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(epoch)) if epoch else ""),
                "video_t": r.get("last_video_t") if source == "passed" else r.get("video_t"),
                "passed_id": r.get("id") if source == "passed" else None,
                "tracklet_id": r.get("tracklet_id") if source == "passed" else r.get("id")}

    def _journey(gid):
        return store.q(
            "SELECT t.id, t.camera_id, t.run_id, t.track_id, t.cls, t.t_cross, t.video_t, t.speed, t.direction,"
            " t.link_source, c.name AS camera_name, c.location AS camera_location FROM tracklets t"
            " LEFT JOIN cameras c ON c.id=t.camera_id WHERE t.global_id=? ORDER BY t.t_cross", (gid,))

    def _imported_journey(dataset, ref, full=False):
        """The sightings of one imported vehicle (the same vehicle_ref in its dataset), earliest first."""
        cols = BASE if full else ("SELECT p.id, p.place, p.recording, p.first_epoch, p.last_epoch, p.first_wall,"
                                  " p.plate_status, p.plate_en, p.plate_conf, p.speed_kmh, p.cls,"
                                  " p.thumb != '' AS has_thumb, p.plate_img != '' AS has_plate FROM passed_vehicles p")
        return store.q(cols + " WHERE p.dataset=? AND p.vehicle_ref=? ORDER BY p.first_epoch, p.id"
                       + ("" if full else " LIMIT 20"), (dataset, ref))

    def _find_item(key, rs):
        gid = key[1] if key[0] == "g" else None
        journey = _journey(gid) if gid else []
        seen = [_sighting(r, "passed") for r in rs] + [_sighting(j, "tracklet") for j in journey]
        if not seen:
            return None
        last = max(seen, key=lambda s: s["epoch"] or 0)
        best = next((r for r in rs if r["plate_status"] == pv.READ), None) or \
            next((r for r in rs if r["plate_status"] == pv.PARTIAL), None) or (rs[0] if rs else None)
        newest = max(rs, key=lambda r: (r["first_epoch"] or 0, r["id"])) if rs else None
        return {"global_id": gid, "vehicle_ref": key[2] if key[0] == "v" else "", "cls": (best or {}).get("cls") or (journey[-1]["cls"] if journey else ""),
                "colour": (best or {}).get("colour", ""), "plate": (best or {}).get("plate_bn") or
                (best or {}).get("plate_en") or "", "plate_status": (best or {}).get("plate_status", ""),
                "passed_id": newest["id"] if newest else None,
                "thumb_url": f"/api/passed/{newest['id']}/thumb" if newest and newest["thumb"] else "",
                "sightings": max(len(rs), len(journey)),
                "cameras": len({s["camera_id"] if s["camera_id"] is not None else s["camera_name"] for s in seen}),
                "last_seen": last}

    def picture(rel, base):
        """A file under `base`, or 404: no symlinked file, nothing outside the folder (the folder itself may be a link,
        as the corridor's view often is on a laptop)."""
        if not rel or base is None:
            raise HTTPException(404, "No picture")
        p = base / rel
        if p.is_symlink() or not p.is_file() or base.resolve() not in p.resolve().parents:
            raise HTTPException(404, "No picture")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @router.get("/api/passed/{pid}/thumb")
    def thumb(pid: int, user=Depends(staff)):
        r = store.q("SELECT thumb, thumb_area FROM passed_vehicles WHERE id=?", (pid,))
        if not r:
            raise HTTPException(404, "No picture")
        return picture(r[0]["thumb"], corridor_root if r[0]["thumb_area"] == "corridor" else root)

    @router.get("/api/passed/{pid}/plate")
    def plate_picture(pid: int, user=Depends(staff)):
        r = store.q("SELECT plate_img FROM passed_vehicles WHERE id=?", (pid,))
        return picture(r[0]["plate_img"] if r else "", root)

    @router.get("/api/passed/{pid}/similar")
    def similar(pid: int, k: int = Query(la.DEFAULT_K, ge=1, le=la.MAX_K), same_class: bool = True,
                user=Depends(staff)):
        r = row_or_404(pid)
        if not r["tracklet_id"]:
            return {"items": [], "suggestions_only": True,
                    "reason": "this vehicle has no stored appearance vector (it was not tracked long enough to be "
                              "summarised, or it was parked)"}
        out = index.similar(r["tracklet_id"], k, same_class)
        for it in out["items"]:
            it["thumb_url"] = f"/api/passed/{it['passed_id']}/thumb" if it.get("passed_id") and it.get("thumb") else ""
            it.pop("thumb", None)
        out["suggestions_only"] = True
        return out

    @router.get("/api/passed/{pid}")
    def detail(pid: int, user=Depends(staff)):
        r = row_or_404(pid)
        out = public(r)
        out["journey"] = _journey(r["global_id"]) if r["global_id"] else []
        # an imported vehicle: its sightings at the other cameras of its dataset (the corridor's re-ID), in order
        out["sightings"] = [{**{k: v for k, v in x.items() if not k.startswith("has_")},
                             "thumb_url": f"/api/passed/{x['id']}/thumb" if x["has_thumb"] else "",
                             "plate_img_url": f"/api/passed/{x['id']}/plate" if x["has_plate"] else ""}
                            for x in _imported_journey(r["dataset"], r["vehicle_ref"])] if r.get("vehicle_ref") else []
        return out

    return router


def build(store, data_dir, current_user, require, controller: str = "controller", admin: str = "admin", *,
          web_dir: Optional[Path] = None, purge_interval_s: float = pv.DAY):
    """The router, the look-alike index and the daily purge (call `.purge.start()` / `.purge.stop()`)."""
    index = la.LookalikeIndex(store)
    router = make_router(store, current_user, require, controller, admin, data_dir=data_dir, web_dir=web_dir,
                         index=index)
    return SimpleNamespace(router=router, index=index,
                           purge=pv.PurgeLoop(store, data_dir, interval_s=purge_interval_s),
                           load_pending=lambda log=print: PI.load_pending(store, data_dir, log=log))
