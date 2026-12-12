"""Corridor 3D on the website: the page and its data (docs/CORRIDOR.md).

    GET /corridor                  the page (web/corridor.html). Signed out it opens as an empty shell, like every page
                                   (web/authgate.js asks for a sign-in before any data); a driver goes to the portal.
    GET /api/corridor/{file}       the files `tools/corridor.py build` wrote: scene.json, vehicles.json, stats.json,
                                   boxes/<recording>.json, thumbs/..., ground/<recording>.webp, video/<recording>.mp4. Staff only (controller or
                                   admin; the /api/ guard in server.py already answers 401 to a visitor and 403 to a
                                   driver). Videos answer byte ranges (Starlette's FileResponse), so the page can seek.

    GET /api/corridor/summary      the numbers the dashboard shows (corridor_summary below): vehicles, sightings, links,
                                   journeys between the cameras (median time and speed), plates read. Staff only.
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


def corridor_summary(scene: dict, vehicles: list, stats: dict) -> dict:
    """The corridor in a few numbers, for the dashboard's tiles: no plates, no vehicle ids, nothing per vehicle."""
    from collections import Counter
    names = {c["id"]: c.get("name") or c["id"] for c in scene.get("cameras", [])}
    order = [c["id"] for c in scene.get("cameras", [])]
    seen_at = Counter(cam for v in vehicles for cam in v.get("seen", []))
    by_n = Counter(len(v.get("seen", [])) for v in vehicles)
    journeys = []
    for key, j in (stats.get("journeys") or {}).items():
        a, _, b = key.partition("->")
        journeys.append({"from": a, "to": b, "from_name": names.get(a, a), "to_name": names.get(b, b), "vehicles": j.get("n", 0),
                         "travel_s": (j.get("travel_s") or {}).get("median"), "kmh": (j.get("kmh") or {}).get("median"),
                         "kmh_p15": (j.get("kmh") or {}).get("p15"), "kmh_p85": (j.get("kmh") or {}).get("p85"),
                         "adjacent": order.index(b) - order.index(a) == 1 if a in order and b in order else False})
    journeys.sort(key=lambda j: (not j["adjacent"], order.index(j["from"]) if j["from"] in order else 99))
    sites = landing_sites(scene)
    return {"available": True, "title": scene.get("title") or "", "vehicles": len(vehicles),
            "sightings": sum(seen_at.values()), "cameras": [{"id": c, "name": names[c], "vehicles": seen_at.get(c, 0)} for c in order],
            "seen_by": {str(k): by_n.get(k, 0) for k in range(1, len(order) + 1)},
            "followed": sum(n for k, n in by_n.items() if k > 1), "links": (stats.get("matching") or {}).get("links"),
            "plates": sum(1 for v in vehicles if v.get("plate")), "classes": dict(Counter(v.get("cls") or "?" for v in vehicles).most_common(6)),
            "journeys": journeys, "all_three": sites.get("all_three"),
            "recorded": {"start": min((r["start"] for c in sites["cameras"] for r in c["recordings"]), default=None),
                         "end": max((r["end"] for c in sites["cameras"] for r in c["recordings"]), default=None)}}


_VIEW_CACHE = {}


def load_view(base: Path):
    """(scene, vehicles, stats) of a built view folder, read once per build (vehicles.json is ~11 MB), or None."""
    files = [Path(base) / n for n in ("scene.json", "vehicles.json", "stats.json")]
    if not all(f.is_file() for f in files):
        return None
    key = (str(base),) + tuple(f.stat().st_mtime_ns for f in files)
    if _VIEW_CACHE.get("key") != key:
        scene, veh, st = (json.loads(f.read_text()) for f in files)
        _VIEW_CACHE.clear()
        _VIEW_CACHE.update(key=key, value=(scene, veh.get("vehicles", []), st))
    return _VIEW_CACHE["value"]


def _hist(values, step, top):
    """Counts in bins [0, step), [step, 2 step) ... up to `top`; everything above `top` in the last bin."""
    n = int(top // step)
    counts = [0] * n
    for v in values:
        if v is None or v < 0:
            continue
        counts[min(n - 1, int(v // step))] += 1
    return {"step": step, "top": top, "counts": counts}


def _median(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    m = len(v) // 2
    return round(v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2, 1)


def corridor_charts(scene: dict, vehicles: list, stats: dict) -> dict:
    """What the dashboard draws of the corridor (numbers only, nothing per vehicle): vehicles per minute at each
    camera on the shared clock, the spread of journey times and speeds between neighbouring cameras, and the
    classes."""
    from collections import Counter
    out = corridor_summary(scene, vehicles, stats)
    start = datetime.fromisoformat(scene["timeline_start"])
    if start.tzinfo is None:
        start = start.replace(tzinfo=DHAKA)
    per = stats.get("per_minute") or {}
    last = max((int(m) for cam in per.values() for m in cam), default=-1)
    out["per_minute"] = {
        "labels": [(start + timedelta(minutes=m)).astimezone(DHAKA).strftime("%H:%M") for m in range(last + 1)],
        "series": [{"id": c["id"], "name": c["name"],
                    "values": [sum((per.get(c["id"]) or {}).get(str(m), {}).values()) for m in range(last + 1)]}
                   for c in out["cameras"]]}
    legs = []
    for j in out["journeys"]:
        if not j["adjacent"]:
            continue
        samples = (stats.get("journeys") or {}).get(f"{j['from']}->{j['to']}", {}).get("samples") or []
        legs.append({**j, "travel_hist": _hist([x[0] for x in samples], 5, 120),
                     "kmh_hist": _hist([x[1] for x in samples], 5, 80)})
    out["legs"] = legs
    samples = [x for j in legs for x in ((stats.get("journeys") or {}).get(f"{j['from']}->{j['to']}", {}).get("samples") or [])]
    all_kmh = [x[1] for x in samples]
    out["speed"] = {**_hist(all_kmh, 5, 80), "median": _median(all_kmh), "limit": 60, "n": len(all_kmh)}
    by_cls = {}
    for x in samples:
        by_cls.setdefault(x[2] or "unknown", []).append(x[1])
    out["speed_by_class"] = sorted(({"label": k, "kmh": _median(v), "n": len(v)} for k, v in by_cls.items() if len(v) >= 5),
                                   key=lambda r: -r["kmh"])
    classes = Counter(v.get("cls") or "unknown" for v in vehicles).most_common()
    top, rest = classes[:7], classes[7:]
    out["classes"] = [{"label": k, "n": n} for k, n in top] + ([{"label": "Other", "n": sum(n for _, n in rest)}] if rest else [])
    return out


def make_router(current_user, require, controller="controller", admin="admin", data_dir=None, web_dir=None):
    router = APIRouter()
    staff = require(controller)
    page = (web_dir or WEB) / "corridor.html"
    # data_dir may be a function (server.py passes one, so a test that points the server elsewhere is obeyed)
    view = lambda: Path((data_dir() if callable(data_dir) else data_dir) or ".") / "corridor" / "view"   # noqa: E731

    @router.get("/corridor")
    def corridor_page(user=Depends(current_user)):
        if user is not None and user["role"] not in (controller, admin):
            return RedirectResponse("/portal", status_code=302)
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    cache = {}

    @router.get("/api/landing/sites")
    def sites():
        f = view() / "scene.json"
        if not f.is_file():
            return {"site": None, "cameras": [], "corridor": [], "all_three": None}
        key = f.stat().st_mtime_ns
        if cache.get("key") != key:
            cache.update(key=key, value=landing_sites(json.loads(f.read_text())))
        return cache["value"]

    @router.get("/api/corridor/summary")
    def summary(user=Depends(staff)):
        got = load_view(view())
        return corridor_summary(*got) if got else {"available": False}

    @router.get("/api/corridor/{rel:path}")
    def corridor_file(rel: str, user=Depends(staff)):
        p = resolve(view(), rel)
        if p is None:
            raise HTTPException(404, "Not found")
        # (the /api/ guard marks every answer no-store: nothing from here stays in a cache after signing out)
        return FileResponse(p, media_type=TYPES[p.suffix.lower()], headers={"X-Content-Type-Options": "nosniff"})

    return router
