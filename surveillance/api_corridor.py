"""Corridor 3D on the website: the page and its data (docs/CORRIDOR.md).

    GET /corridor                  the page (web/corridor.html). Signed out it opens as an empty shell, like every page
                                   (web/authgate.js asks for a sign-in before any data); a driver goes to the portal.
    GET /api/corridor/{file}       the files `tools/corridor.py build` wrote: scene.json, vehicles.json, stats.json,
                                   boxes/<recording>.json, thumbs/..., ground/<recording>.webp, video/<recording>.mp4. Staff only (controller or
                                   admin; the /api/ guard in server.py already answers 401 to a visitor and 403 to a
                                   driver). Videos answer byte ranges (Starlette's FileResponse), so the page can seek.

    GET /api/landing/sites         PUBLIC: where the corridor's cameras stand, the road they cover and when they
                                   recorded (landing_sites below). No vehicles, plates or pictures: those stay above.

The files live in <data>/corridor/view/ on the server (copied there from the laptop: deploy/push_corridor.sh). They are
derived data: vehicle tracks, thumbnails and plate readings. Plate readings identify vehicle owners, which is why the
data is staff-only and never cached by a shared cache.
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, RedirectResponse

WEB = Path(__file__).resolve().parents[1] / "web"
TYPES = {".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp", ".mp4": "video/mp4"}


def resolve(base: Path, rel: str):
    """`rel` under `base`, or None: no '..', no absolute paths, no hidden files, only the known file types."""
    if not rel or rel.startswith("/") or "\\" in rel:
        return None
    parts = rel.split("/")
    if any(p in ("", ".", "..") or p.startswith(".") for p in parts):
        return None
    p = (base / rel).resolve()
    try:
        p.relative_to(base.resolve())
    except ValueError:
        return None
    if p.suffix.lower() not in TYPES or not p.is_file():
        return None
    return p


DHAKA = timezone(timedelta(hours=6))


def landing_sites(scene: dict) -> dict:
    """The public part of scene.json, for the landing map: each camera's position, heading and covered road (lat/lon),
    its recordings' clock times, the corridor's centre line, and the window when all three cameras recorded at once.
    Video file names are listed so a signed-in page can play them; the files themselves stay staff-only."""
    from .corridor import osm as OSM
    origin = (scene["origin"]["lat"], scene["origin"]["lon"])
    road = OSM.Polyline(scene["corridor"]["line"])
    start = datetime.fromisoformat(scene["timeline_start"])
    if start.tzinfo is None:
        start = start.replace(tzinfo=DHAKA)
    clock = lambda t: (start + timedelta(seconds=float(t))).astimezone(DHAKA).isoformat(timespec="seconds")
    ll = lambda s, d: [round(v, 7) for v in OSM.to_latlon(*road.frame(s, d), origin)]
    cams, spans = [], []
    for c in scene["cameras"]:
        recs = []
        for r in c["recordings"]:
            v = r.get("video") or {}
            recs.append({"stem": r["stem"], "t0": r["t0"], "t1": r["t1"], "start": clock(r["t0"]), "end": clock(r["t1"]),
                         "video": v.get("file"), "video_t_first": v.get("t_first"), "video_t_last": v.get("t_last"),
                         "video_frames": v.get("frames"), "video_fps": v.get("fps"),
                         "footprint": [ll(s, d) for s, d in r.get("footprint") or []]})
        spans.append([(r["t0"], r["t1"]) for r in c["recordings"]])
        cams.append({"id": c["id"], "name": c["name"], "lat": c.get("lat"), "lon": c.get("lon"),
                     "heading_deg": c.get("heading_deg"), "s": c["s"], "recordings": recs})
    # the longest stretch of time every camera was recording
    best = None
    for a0, a1 in spans[0] if spans else []:
        lo, hi = a0, a1
        ok = True
        for other in spans[1:]:
            ov = [(max(lo, b0), min(hi, b1)) for b0, b1 in other if min(hi, b1) > max(lo, b0)]
            if not ov:
                ok = False
                break
            lo, hi = max(ov, key=lambda x: x[1] - x[0])
        if ok and (best is None or hi - lo > best[1] - best[0]):
            best = (lo, hi)
    s_lo, s_hi = min(c["s"] for c in cams) - 120, max(c["s"] for c in cams) + 150
    line = [ll(s, 0.0) for s in [s_lo + i * (s_hi - s_lo) / 60 for i in range(61)]]
    return {"site": scene.get("site"), "title": scene.get("title"), "cameras": cams, "corridor": line,
            "all_three": None if best is None else {"t0": round(best[0], 3), "t1": round(best[1], 3),
                                                    "start": clock(best[0]), "end": clock(best[1])}}


def make_router(current_user, require, controller="controller", admin="admin", data_dir=None, web_dir=None):
    router = APIRouter()
    staff = require(controller)
    page = (web_dir or WEB) / "corridor.html"
    base = Path(data_dir or ".") / "corridor" / "view"

    @router.get("/corridor")
    def corridor_page(user=Depends(current_user)):
        if user is not None and user["role"] not in (controller, admin):
            return RedirectResponse("/portal", status_code=302)
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    cache = {}

    @router.get("/api/landing/sites")
    def sites():
        f = base / "scene.json"
        if not f.is_file():
            return {"site": None, "cameras": [], "corridor": [], "all_three": None}
        key = f.stat().st_mtime_ns
        if cache.get("key") != key:
            cache.update(key=key, value=landing_sites(json.loads(f.read_text())))
        return cache["value"]

    @router.get("/api/corridor/{rel:path}")
    def corridor_file(rel: str, user=Depends(staff)):
        p = resolve(base, rel)
        if p is None:
            raise HTTPException(404, "Not found")
        # (the /api/ guard marks every answer no-store: nothing from here stays in a cache after signing out)
        return FileResponse(p, media_type=TYPES[p.suffix.lower()], headers={"X-Content-Type-Options": "nosniff"})

    return router
