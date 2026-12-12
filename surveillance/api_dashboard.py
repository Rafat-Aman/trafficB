"""The control room's charts, computed in one staff-only answer: GET /api/dashboard (web/dashcharts.js draws them).

    corridor     the three-camera corridor (api_corridor.corridor_charts): vehicles, how many cameras saw each, vehicles
                 per minute at each camera, journey times and speeds between neighbouring cameras, classes, and the share
                 of plates read at each camera (from the imported passed-vehicle rows, when they are loaded)
    enforcement  cases by status (pending, issued by the AI, confirmed by police, rejected, disputed, withdrawn, paid),
                 by rule, per day over 30 days, the AI review's routing, dispute outcomes, how long cases waited
    time         cases by hour of day and by weekday x hour
    system       GPU jobs by state, when the database was last copied and the data last backed up, disk space,
                 accounts by role

Counts only: no plate, name, address or picture leaves this way. The /api/ guard in server.py already refuses a
visitor (401) and a driver (403); `require(controller)` says so again here. It is not in PUBLIC_API.
"""

from __future__ import annotations

import json
import shutil
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

from fastapi import APIRouter, Depends

from . import api_corridor

DHAKA = timezone(timedelta(hours=6))
# When a case happened: the camera's clock where the video had one, else when the system found it (as /api/stats).
WHEN = "COALESCE(NULLIF(v.wall_time, ''), v.created_at)"
ROUTE = "CASE WHEN json_valid(v.vlm) THEN json_extract(v.vlm, '$.route') END"
WAIT_BINS = ((1, "under 1 h"), (6, "1–6 h"), (24, "6–24 h"), (72, "1–3 days"), (None, "over 3 days"))
WEEKDAYS = ("Sat", "Sun", "Mon", "Tue", "Wed", "Thu", "Fri")      # the Bangladeshi week: Friday and Saturday off
RULE_TITLES = {"V1": "Bus stopping", "V2": "Speeding", "V3": "Kerb parking", "V4": "Wrong side", "V5": "Solid line",
               "V6": "No helmet", "V7": "Lane blocking", "V8": "Banned vehicle", "V9": "Bus lane", "V10": "Erratic",
               "V11": "Near-collision", "V12": "No indicator", "V13": "Prohibited turn"}


def _n(store, sql, args=()):
    r = store.q(sql, args)
    return int(r[0]["n"] or 0) if r else 0


def enforcement(store, today: Optional[date] = None) -> dict:
    today = today or datetime.now().date()
    total = _n(store, "SELECT COUNT(*) AS n FROM violations")
    route = {r["route"]: r["n"] for r in store.q(f"SELECT {ROUTE} AS route, COUNT(*) AS n FROM violations v GROUP BY route")}
    st = {r["status"]: r["n"] for r in store.q("SELECT status, COUNT(*) AS n FROM violations GROUP BY status")}
    auto = _n(store, f"SELECT COUNT(*) AS n FROM violations v WHERE v.status='confirmed' AND {ROUTE}='auto_issued'")
    cit = {r["status"]: r["n"] for r in store.q("SELECT status, COUNT(*) AS n FROM citations GROUP BY status")}
    disp = {r["status"]: r["n"] for r in store.q("SELECT status, COUNT(*) AS n FROM disputes GROUP BY status")}
    by_status = [
        {"key": "pending", "label": "Waiting for review", "n": st.get("pending", 0)},
        {"key": "auto_issued", "label": "Issued by the AI", "n": auto},
        {"key": "confirmed", "label": "Confirmed by police", "n": max(0, st.get("confirmed", 0) - auto)},
        {"key": "rejected", "label": "Rejected", "n": st.get("rejected", 0)},
        {"key": "disputed", "label": "Disputed", "n": sum(disp.values())},
        {"key": "withdrawn", "label": "Citation withdrawn", "n": cit.get("withdrawn", 0)},
        {"key": "paid", "label": "Fine paid", "n": cit.get("paid", 0)},
    ]
    codes = {r["code"]: r["n"] for r in store.q("SELECT code, COUNT(*) AS n FROM violations GROUP BY code")}
    by_code = [{"code": c, "label": t, "n": codes.pop(c, 0)} for c, t in RULE_TITLES.items()]
    by_code += [{"code": c, "label": c, "n": n} for c, n in sorted(codes.items())]          # a code made later
    first = today - timedelta(days=29)
    days = {r["day"]: r["n"] for r in store.q(
        f"SELECT date({WHEN}) AS day, COUNT(*) AS n FROM violations v WHERE date({WHEN}) >= ? GROUP BY day",
        (first.isoformat(),))}
    per_day = [{"day": (first + timedelta(days=i)).isoformat(), "n": days.get((first + timedelta(days=i)).isoformat(), 0)}
               for i in range(30)]
    # how long a case waited: until a person (or the AI) decided it; still pending: how long so far
    waits, pending_ages = [], []
    for r in store.q("SELECT status, (julianday(COALESCE(reviewed_at, datetime('now', 'localtime'))) - julianday(created_at))"
                     " * 24 AS h FROM violations WHERE created_at IS NOT NULL"):
        if r["h"] is None or r["h"] < 0:
            continue
        (pending_ages if r["status"] == "pending" else waits).append(r["h"])
    bins = [0] * len(WAIT_BINS)
    for h in waits:
        bins[next(i for i, (hi, _) in enumerate(WAIT_BINS) if hi is None or h < hi)] += 1
    srt = sorted(waits)
    return {
        "total": total, "by_status": by_status, "by_code": by_code, "per_day": per_day,
        "ai": {"issued": route.get("auto_issued", 0), "police": route.get("police", 0),
               "not_violation": route.get("police_not_violation", 0), "not_reviewed": route.get(None, 0)},
        "disputes": {"open": disp.get("open", 0), "upheld": disp.get("upheld", 0), "accepted": disp.get("accepted", 0),
                     "moot": disp.get("moot", 0)},
        "wait": {"labels": [label for _, label in WAIT_BINS], "counts": bins, "decided": len(waits),
                 "median_h": round(srt[len(srt) // 2], 1) if srt else None,
                 "pending": len(pending_ages), "oldest_pending_h": round(max(pending_ages), 1) if pending_ages else None},
        "detected_24h": _n(store, "SELECT COUNT(*) AS n FROM violations WHERE datetime(created_at) >= datetime('now', 'localtime', '-1 day')"),
    }


def time_patterns(store) -> dict:
    hours = {r["h"]: r["n"] for r in store.q(f"SELECT CAST(strftime('%H', {WHEN}) AS INTEGER) AS h, COUNT(*) AS n"
                                             " FROM violations v GROUP BY h") if r["h"] is not None}
    grid = [[0] * 24 for _ in WEEKDAYS]
    for r in store.q(f"SELECT CAST(strftime('%w', {WHEN}) AS INTEGER) AS d, CAST(strftime('%H', {WHEN}) AS INTEGER) AS h,"
                     " COUNT(*) AS n FROM violations v GROUP BY d, h"):
        if r["d"] is not None and r["h"] is not None:
            grid[(r["d"] + 1) % 7][r["h"]] += r["n"]            # %w: 0 = Sunday; rows start on Saturday
    return {"by_hour": [hours.get(h, 0) for h in range(24)], "weekdays": list(WEEKDAYS), "weekday_hour": grid}


def _stamp(path: Path, key: str):
    """An epoch from a small JSON state file the backup jobs write (surveillance/objstore.py), or None."""
    try:
        v = json.loads(path.read_text()).get(key)
    except (OSError, ValueError, AttributeError):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def system(store, data_dir) -> dict:
    data_dir = Path(data_dir)
    jobs = store.q("SELECT status, COUNT(*) AS n FROM gpu_jobs GROUP BY status ORDER BY n DESC")
    roles = {r["role"]: r["n"] for r in store.q("SELECT role, COUNT(*) AS n FROM users WHERE active=1 GROUP BY role")}
    try:
        du = shutil.disk_usage(data_dir)
        disk = {"total": du.total, "used": du.used, "free": du.free}
    except OSError:
        disk = None
    db = sum(p.stat().st_size for p in data_dir.glob("surveillance.db*") if p.is_file())
    return {
        "gpu_jobs": jobs,
        # the jobs of objstore_sync.py, where this server runs them: the copy of the database (every 15 minutes, only
        # when it changed), the backup of the data folder (hourly), the 3D corridor data pulled from the bucket
        "copies": {"database": _stamp(data_dir / ".objstore_db.json", "at"),
                   "backup": _stamp(data_dir / ".objstore_backup.json", "updated"),
                   "corridor": _stamp(data_dir / "corridor" / "view" / ".objstore_pull.json", "generated")},
        "disk": disk, "database_bytes": db,
        "accounts": [{"role": k, "label": {"admin": "Administrators", "controller": "Traffic police", "driver": "Drivers"}[k],
                      "n": roles.get(k, 0)} for k in ("admin", "controller", "driver")],
    }


def corridor(store, data_dir) -> dict:
    got = api_corridor.load_view(Path(data_dir) / "corridor" / "view")
    if not got:
        return {"available": False}
    out = api_corridor.corridor_charts(*got)
    # the plates read at each camera: from the corridor's rows in Passed vehicles (tools/passed_import.py), if loaded
    rows = {r["place"]: r for r in store.q(
        "SELECT place, COUNT(*) AS n, SUM(plate_status IN ('read', 'partial', 'conflict')) AS read FROM passed_vehicles"
        " WHERE source='corridor' GROUP BY place")} if _has_table(store, "passed_vehicles") else {}
    out["plates_by_camera"] = [{"name": c["name"], "sightings": rows[f"{c['name']} footbridge"]["n"],
                                "read": rows[f"{c['name']} footbridge"]["read"] or 0}
                               for c in out["cameras"] if f"{c['name']} footbridge" in rows]
    return out


def _has_table(store, name) -> bool:
    return bool(store.q("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)))


def dashboard(store, data_dir) -> dict:
    return {"generated_at": time.time(), "corridor": corridor(store, data_dir), "enforcement": enforcement(store),
            "time": time_patterns(store), "system": system(store, data_dir)}


def make_router(get_store: Callable, get_data: Callable, require, controller: str = "controller") -> APIRouter:
    router = APIRouter()

    @router.get("/api/dashboard")
    def dashboard_view(user=Depends(require(controller))):
        return dashboard(get_store(), get_data())

    return router
