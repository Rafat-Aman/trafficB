"""What the Ask page knows about the corridor, computed once so that no question has to read the videos.

`tools/corridor_ask.py index` (on the laptop, after `tools/corridor.py build`) writes into the 3D page's view folder:

    ask/facts.json             every vehicle with its sightings (camera, time in view, speed there, lane where the
                               camera measured all lane lines, plate read there, picture), its journeys between
                               cameras, traffic per camera per minute, the cameras' recording spans, and the
                               bus-stand check (surveillance/corridor/busstop.py)
    ask/frames/<recording>/<t>.jpg   one picture every 5 s of each recording (timeline second t), from the browser
                               videos the 3D page already plays: what the AI is shown for "why" questions
    ask/busstop/<event>.jpg    the bus-stand check's evidence pictures

All of it is derived from the build's own files (vehicles.json, scene.json, stats.json, the per-recording plates and
crops): nothing is re-detected. Speeds and lanes follow the 3D page's rules (web/corridor.js sightings()): the speed
at a camera is the average over its view, and a lane is given only where that camera measured every lane line.
Descriptions of the vehicles' looks are added later on the server (tools/corridor_ask.py describe), where the Qwen
key is.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

DHAKA = timezone(timedelta(hours=6))
FRAMES_EVERY = 5.0
FRAME_MAX_SIDE = 640
STANDING_MS = 1.0


def timeline_clock(scene: dict):
    start = datetime.fromisoformat(scene["timeline_start"])
    if start.tzinfo is None:
        start = start.replace(tzinfo=DHAKA)
    return lambda t: (start + timedelta(seconds=float(t))).astimezone(DHAKA).strftime("%H:%M:%S")


def _seconds_past_minute(iso: str) -> float:
    t = datetime.fromisoformat(iso)
    return t.second + t.microsecond / 1e6


def digits(text) -> str:
    return "".join(ch for ch in str(text or "") if ch.isdigit())


def best_plate(plates: dict, tids) -> dict | None:
    """The most confident plate read among a sighting's tracker ids (OCR v4's `final`), as tools/corridor.py does."""
    best = None
    for t in tids or []:
        f = (plates.get(str(t)) or {}).get("final") or {}
        if f.get("text") and (best is None or float(f.get("confidence") or 0) > best["conf"]):
            best = {"text": f["text"], "conf": round(float(f.get("confidence") or 0), 3)}
    return best


def lane_of(d_med: float, lines_d) -> str:
    """'2 of 4' as the 3D page counts it: only where the camera measured all five lines of the four lanes."""
    L = sorted(lines_d or [])
    if len(L) < 5:
        return ""
    if d_med < L[0]:
        return "left edge"
    if d_med > L[-1]:
        return "right edge"
    k = 0
    while k < len(L) - 1 and d_med > L[k + 1]:
        k += 1
    return f"{k + 1} of {len(L) - 1}"


def sighting(seg: dict, cam: dict, plates: dict, thumb: str) -> dict:
    t, s, d, v = seg["t"], seg["s"], seg.get("d") or [], seg.get("v") or []
    n = len(t)
    span = max(0.1, t[-1] - t[0]) if n > 1 else 0.1
    kmh = (s[-1] - s[0]) / span * 3.6 if n > 1 else None
    stand = sum(t[i + 1] - t[i] for i in range(n - 1) if abs(v[i]) < STANDING_MS) if len(v) == n else 0.0
    d_med = statistics.median(d) if d else None
    pl = best_plate(plates, seg.get("tids"))
    out = {"cam": seg["camera"], "stem": seg["stem"], "tids": [int(x) for x in seg.get("tids") or []],
           "t0": round(t[0], 2), "t1": round(t[-1], 2),
           "kmh": round(kmh, 1) if kmh is not None else None,
           "kmh_min": round(min(abs(x) for x in v) * 3.6, 1) if v else None,
           "stand_s": round(stand, 1), "d": round(d_med, 2) if d_med is not None else None,
           "lane": lane_of(d_med, cam.get("lines_d")) if d_med is not None else "",
           "crop": thumb or ""}
    if pl:
        out["plate"], out["plate_conf"] = pl["text"], pl["conf"]
    return out


def vehicle_facts(v: dict, cams: dict, plates_of) -> dict:
    sights = []
    for seg in v.get("segments") or []:
        if seg.get("kind") != "seen" or not seg.get("t"):
            continue
        cam = cams.get(seg["camera"]) or {}
        thumb = (v.get("thumbs") or {}).get(seg["camera"]) or ""
        sights.append(sighting(seg, cam, plates_of(seg["stem"]), thumb))
    sights.sort(key=lambda x: x["t0"])
    out = {"id": v["id"], "cls": v.get("cls") or "", "colour": v.get("colour") or "", "seen": list(v.get("seen") or []),
           "t0": round(v.get("t0", sights[0]["t0"] if sights else 0), 2),
           "t1": round(v.get("t1", sights[-1]["t1"] if sights else 0), 2),
           "width_m": v.get("width_m"), "sightings": sights,
           "journey": {k: {kk: j[kk] for kk in ("travel_s", "dist_m", "kmh") if kk in j} for k, j in (v.get("journey") or {}).items()}}
    if v.get("plate"):
        out["plate"], out["plate_digits"] = v["plate"], digits(v["plate"])
        confs = [s.get("plate_conf") for s in sights if s.get("plate") == v["plate"] and s.get("plate_conf") is not None]
        if confs:
            out["plate_conf"] = max(confs)
    if (v.get("model") or {}).get("unidentified"):
        out["unsettled_class"] = True
    return out


def minutes(vehicles: list, cameras: list, offset: float = 0.0) -> dict:
    """Per camera, per clock minute (12:40:00 to 12:41:00; `offset` = the timeline start's seconds past the minute):
    vehicles that came into view, by class, their median speed there, how many stood still at least 3 s, and how many
    seconds of the minute the camera recorded. "t0" is the minute's start in timeline seconds."""
    per = defaultdict(lambda: defaultdict(list))
    for v in vehicles:
        for s in v["sightings"]:
            per[s["cam"]][int((s["t0"] + offset) // 60)].append((v["cls"], s["kmh"], s["stand_s"]))
    out = {}
    for c in cameras:
        spans = [(r["t0"], r["t1"]) for r in c["recordings"]]
        rows = []
        lo = int((min((a for a, _ in spans), default=0) + offset) // 60)
        hi = int((max((b for _, b in spans), default=0) + offset) // 60)
        for m in range(lo, hi + 1):
            t0 = m * 60 - offset
            covered = sum(max(0.0, min(b, t0 + 60) - max(a, t0)) for a, b in spans)
            items = per[c["id"]].get(m, [])
            speeds = [k for _, k, _ in items if k is not None and k > 0]
            rows.append({"m": m, "t0": round(t0, 3), "n": len(items),
                         "by_class": dict(Counter(cls for cls, _, _ in items).most_common()),
                         "kmh": round(statistics.median(speeds), 1) if speeds else None,
                         "standing": sum(1 for _, _, st in items if st >= 3), "covered_s": round(covered, 1)})
        out[c["id"]] = rows
    return out


def sections(cameras: list, stats: dict) -> list:
    out = []
    order = [c["id"] for c in cameras]
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            key = f"{a}->{b}"
            j = (stats.get("journeys") or {}).get(key) or {}
            sa = next(c["s"] for c in cameras if c["id"] == a)
            sb = next(c["s"] for c in cameras if c["id"] == b)
            out.append({"id": key, "from": a, "to": b, "dist_m": round(sb - sa, 1), "n": j.get("n"),
                        "travel_s": j.get("travel_s"), "kmh": j.get("kmh"), "by_class_kmh": j.get("by_class")})
    return out


def keyframes(view_dir: Path, out_dir: Path, recordings: list, every: float = FRAMES_EVERY, log=print) -> dict:
    """One JPEG every `every` seconds of each recording, read in one pass through its browser video."""
    import cv2
    made = {}
    for rec in recordings:
        v = rec.get("video")
        if not v:
            continue
        span = max(1e-6, v["t_last"] - v["t_first"])
        def vt(t):
            return max(0.0, (t - v["t_first"]) * ((v["frames"] - 1) / v["fps"]) / span)
        times = []
        t = math.ceil(v["t_first"] / every) * every
        while t <= v["t_last"] + 1e-6:
            times.append(round(t, 3))
            t += every
        want = {}
        for t in times:
            want.setdefault(int(round(vt(t) * v["fps"])), []).append(t)
        d = out_dir / rec["stem"]
        d.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(view_dir / v["file"]))
        k, last, saved = 0, max(want) if want else -1, []
        while k <= last:
            if not cap.grab():
                break
            if k in want:
                ok, img = cap.retrieve()
                if ok:
                    h, w = img.shape[:2]
                    sc = FRAME_MAX_SIDE / max(h, w)
                    if sc < 1:
                        img = cv2.resize(img, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
                    for t in want[k]:
                        cv2.imwrite(str(d / f"{int(round(t)):05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 78])
                        saved.append(int(round(t)))
            k += 1
        cap.release()
        made[rec["stem"]] = {"every": every, "t": saved}
        log(f"[ask] {rec['stem']}: {len(saved)} pictures")
    return made


def build(view_dir, results_dir, data_dir, calib_file, frames=True, busstop_check=True, every=FRAMES_EVERY, log=print) -> dict:
    view_dir, results_dir = Path(view_dir), Path(results_dir)
    out = view_dir / "ask"
    out.mkdir(parents=True, exist_ok=True)
    scene = json.loads((view_dir / "scene.json").read_text())
    raw = json.loads((view_dir / "vehicles.json").read_text())["vehicles"]
    stats = json.loads((view_dir / "stats.json").read_text()) if (view_dir / "stats.json").exists() else {}
    clock = timeline_clock(scene)
    plates_cache = {}

    def plates_of(stem):
        if stem not in plates_cache:
            pj = results_dir / stem / "plates" / "plates.json"
            plates_cache[stem] = json.loads(pj.read_text()) if pj.is_file() else {}
        return plates_cache[stem]

    cams_scene = {c["id"]: c for c in scene["cameras"]}
    cameras = [{"id": c["id"], "name": c.get("name") or c["id"], "s": c["s"], "heading_deg": c.get("heading_deg"),
                "lines_d": c.get("lines_d") or [], "lanes_measured": len(c.get("lines_d") or []) >= 5,
                "recordings": [{"stem": r["stem"], "t0": r["t0"], "t1": r["t1"], "has_video": bool(r.get("video"))}
                               for r in c["recordings"]]} for c in scene["cameras"]]
    vehicles = [vehicle_facts(v, cams_scene, plates_of) for v in raw]
    facts = {"version": 1, "built_at": datetime.now(DHAKA).isoformat(timespec="seconds"),
             "site": scene.get("site"), "title": scene.get("title"), "timeline_start": scene["timeline_start"],
             "duration": scene.get("duration"), "road": scene.get("corridor", {}).get("name"),
             "speed_limit_kmh": int(scene.get("corridor", {}).get("maxspeed") or 0) or None,
             "lanes": scene.get("corridor", {}).get("lanes"),
             "cameras": cameras, "sections": sections(cameras, stats), "vehicles": vehicles,
             "minutes": minutes(vehicles, cameras, offset=_seconds_past_minute(scene["timeline_start"])),
             "counts": {"vehicles": len(vehicles), "sightings": sum(len(v["sightings"]) for v in vehicles),
                        "plates": sum(1 for v in vehicles if v.get("plate")),
                        "seen_by": dict(Counter(len(v["seen"]) for v in vehicles))}}
    acc = view_dir / "accuracy_plates.json"
    if acc.exists():
        facts["accuracy"] = json.loads(acc.read_text())
    if frames:
        recs = [r for c in scene["cameras"] for r in c["recordings"]]
        facts["frames"] = keyframes(view_dir, out / "frames", recs, every, log=log)
    else:                       # keep the pictures already made: list what is on disk
        facts["frames"] = {d.name: {"every": every, "t": sorted(int(f.stem) for f in d.glob("*.jpg") if f.stem.isdigit())}
                           for d in sorted((out / "frames").glob("*")) if d.is_dir()}
    if busstop_check:
        from . import busstop
        facts["busstop"] = busstop.analyse(data_dir, results_dir, calib_file, view_dir, site_id=scene.get("site"),
                                           out_dir=out / "busstop", clock=clock, log=log)
    tmp = out / "facts.json.tmp"
    tmp.write_text(json.dumps(facts, separators=(",", ":"), ensure_ascii=False))
    tmp.replace(out / "facts.json")
    log(f"[ask] wrote {out / 'facts.json'}: {len(vehicles)} vehicles, "
        f"{facts['counts']['sightings']} sightings, {facts['counts']['plates']} plates"
        + (f", {len(facts['busstop']['events'])} bus-stand stops" if busstop_check else ""))
    return facts
