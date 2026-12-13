"""Bus-stand check on the corridor videos: buses that stop outside the bus bay, and other vehicles standing in it.

The team pointed at the one bus stand the corridor's cameras see well (2026-12-13): Kurmitola, the OpenStreetMap
stop "Dhaka Cantt. Railway Station", 12.6 m past the footbridge. Buses there should stop in the bus bay beside the
platform kerb. The team's rule for this demo counts two things as violations:
  * a bus that stops in a running lane (the 2nd lane from the kerb or further out) instead of the bay;
  * any other vehicle standing in the bay, which keeps it from the buses.
Buses that stop in the bay are listed too (the lawful case), so the two can be compared.

Where the bay is comes from the road itself, never from what vehicles do (Dhaka traffic does not keep to lanes):
the painted dashed line between the bay and the running lanes measures d = -8.7 m (three points of the paint on the
calibrated Kurmitola view: -8.63, -8.71, -8.82 m), the platform kerb about -12.2 m, and the three lane lines further
out are the ones the calibration measured (-3.5, 0, +3.55 m). The stand is the platform with the shelter and the
railing, 5 to 60 m past the footbridge.

How: the Kurmitola recordings' tracks are placed on the road again exactly as for the 3D page (trajectories.build,
then duplicates merged and fragments joined), but with a lateral range that reaches the kerb: the 3D page keeps
-9 to +8.5 m, which leaves most of the bay out. A vehicle stands while its smoothed speed is under 1 m/s; a stop is a
run of standing (gaps under 2 s bridged) of at least 5 s for a bus and 10 s for any other vehicle. Light work (no
detector): it runs on the laptop inside `tools/corridor_ask.py index`, from the packed GPU results.

Limits, said wherever the results are shown: positions come from one calibrated phone camera (about 0.3 m across
near the camera, worse far away); a vehicle hidden behind a bus is not seen; why a bus stopped outside the bay (the
bay blocked, a passenger at the kerb, a queue) is not measured, only where it stood; the evidence pictures let a
person check each case.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

STANDS = {
    "airport_rd_20261211": [{
        "id": "kurmitola", "camera": "kurmitola", "name": "Kurmitola bus stand",
        "osm": "Dhaka Cantt. Railway Station bus stop",
        "along": [5.0, 60.0],            # metres past the footbridge: the platform with the shelter and railing
        "kerb_d": -12.2,                 # the platform kerb (measured on the calibrated view)
        "bay_line_d": -8.7,              # the painted dashed line between the bay and the running lanes (measured)
        "lane_lines_d": [-3.5, 0.0, 3.55],   # the lane lines the calibration measured
        "source": "bay line and kerb measured from the paint and the kerb on the calibrated Kurmitola view "
                  "(2026-12-13); stand marked by the team as the corridor's one well-visible bus stand",
    }],
}
STAND_MS = 1.0          # m/s: slower than this = standing
BUS_MIN_S = 5.0         # a bus standing this long inside the stand has stopped there
OTHER_MIN_S = 10.0      # any other vehicle standing this long in the bay is blocking it
PARKED_S = 60.0         # ... and this long is called parked
MERGE_GAP_S = 2.0       # standing runs closer than this are one stop
WIDE = (-14.0, 8.5)     # lateral range of the re-run: reaches the kerb
NOT_VEHICLES = {"Pedestrian"}
KINDS = {
    "bus_outside_bay": "bus stopped outside the bus bay",
    "standing_in_bay": "vehicle standing in the bus bay",
    "bus_in_bay": "bus stopped in the bus bay",
}
VIOLATIONS = ("bus_outside_bay", "standing_in_bay")


def lane_index(d: float, stand: dict) -> int:
    """0 = the bus bay, 1 = the 2nd lane from the kerb, 2 = the 3rd, ..."""
    i = 0
    for edge in [stand["bay_line_d"], *stand["lane_lines_d"]]:
        if d < edge:
            break
        i += 1
    return i


def lane_name(i: int) -> str:
    if i == 0:
        return "the bus bay"
    n = i + 1
    return f"the {n}{'nd' if n == 2 else 'rd' if n == 3 else 'th'} lane from the kerb"


def standing_runs(t, along, v, lo, hi, min_s):
    """[(i0, i1)] sample ranges where the vehicle stands inside [lo, hi] metres past the footbridge for >= min_s."""
    t, along, v = np.asarray(t, float), np.asarray(along, float), np.asarray(v, float)
    st = (np.abs(v) < STAND_MS) & (along >= lo) & (along <= hi)
    runs, i, n = [], 0, len(t)
    while i < n:
        if not st[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and st[j + 1]:
            j += 1
        if runs and t[i] - t[runs[-1][1]] <= MERGE_GAP_S:
            runs[-1] = (runs[-1][0], j)
        else:
            runs.append((i, j))
        i = j + 1
    return [(a, b) for a, b in runs if t[b] - t[a] >= min_s]


def classify(cls: str, lane: int, seconds: float):
    if cls in NOT_VEHICLES:
        return None
    if cls == "Bus":
        return "bus_in_bay" if lane == 0 else "bus_outside_bay"
    if lane == 0 and seconds >= OTHER_MIN_S:
        return "standing_in_bay"
    return None


def stops_in_paths(paths, cam_s: float, stand: dict, stem: str) -> list:
    """Stops at the stand found in one recording's paths -> event dicts (without ids, links or pictures)."""
    lo, hi = stand["along"]
    out = []
    for p in paths:
        if p["cls"] in NOT_VEHICLES:
            continue
        min_s = BUS_MIN_S if p["cls"] == "Bus" else OTHER_MIN_S
        along = np.asarray(p["s"], float) - cam_s
        for i0, i1 in standing_runs(p["t"], along, p["v"], lo, hi, min_s):
            d = float(np.median(np.asarray(p["d"][i0:i1 + 1], float)))
            secs = float(p["t"][i1] - p["t"][i0])
            lane = lane_index(d, stand)
            kind = classify(p["cls"], lane, secs)
            if kind is None:
                continue
            m = (i0 + i1) // 2
            out.append({"kind": kind, "stand": stand["id"], "camera": stand["camera"], "stem": stem,
                        "tid": int(p["tid"]), "tids": [int(x) for x in p.get("tids", [p["tid"]])],
                        "cls": p["cls"], "colour": p.get("colour") or "",
                        "t0": round(float(p["t"][i0]), 2), "t1": round(float(p["t"][i1]), 2), "seconds": round(secs, 1),
                        "parked": kind == "standing_in_bay" and secs >= PARKED_S,
                        "d": round(d, 2), "along": round(float(np.median(along[i0:i1 + 1])), 1),
                        "lane": lane, "lane_name": lane_name(lane),
                        "f": int(p["f"][m]), "box": [round(float(x), 1) for x in p["boxes"][m]],
                        "first_seen": round(float(p["t"][0]), 2), "last_seen": round(float(p["t"][-1]), 2)})
    return out


def n0(x) -> str:
    """A whole number for text, rounded half up as the page's Math.round does: Python's own rounding (what :.0f
    does) sends 8.5 to 8, and the page would show 9 beside it."""
    return str(math.floor(float(x) + 0.5))


def describe(e: dict, clock) -> str:
    """One sentence about an event, from the measurements only."""
    word = e["cls"] if e["cls"] in ("CNG", "MPV") else e["cls"].lower()
    who = f"{e['colour'] + ' ' if e['colour'] and e['colour'] != 'mixed' else ''}{word}"
    ref = f" (vehicle #{e['vehicle_id']})" if e.get("vehicle_id") else ""
    when = f"{clock(e['t0'])} to {clock(e['t1'])}"
    if e["kind"] == "bus_outside_bay":
        held = e.get("bay_held_by") or []
        why = f"; the bay meanwhile held {len(held)} other vehicle{'s' if len(held) != 1 else ''}" if held else ""
        return (f"A {who}{ref} stood {n0(e['seconds'])} s in {e['lane_name']} at the Kurmitola bus stand, "
                f"not in the bus bay, {when}{why}.")
    if e["kind"] == "standing_in_bay":
        return (f"A {who}{ref} stood {n0(e['seconds'])} s in the bus bay of the Kurmitola bus stand"
                f"{' (parked)' if e['parked'] else ''}, {when}.")
    return f"A {who}{ref} stopped {n0(e['seconds'])} s in the bus bay of the Kurmitola bus stand, {when}."


def link(events: list) -> None:
    """Each bus that stopped outside the bay gets the bay's other occupants at that time, and the other way round."""
    bay = [e for e in events if e["kind"] in ("standing_in_bay", "bus_in_bay")]
    out = [e for e in events if e["kind"] == "bus_outside_bay"]
    for e in out:
        e["bay_held_by"] = [b["id"] for b in bay if b["t0"] < e["t1"] and b["t1"] > e["t0"] and b["stem"] == e["stem"]]
    for b in bay:
        b["buses_outside_meanwhile"] = [e["id"] for e in out if b["t0"] < e["t1"] and b["t1"] > e["t0"] and b["stem"] == e["stem"]]


# ---------------------------------------------------------------- evidence pictures

def _apply(H, pts):
    P = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, float).T
    return P[:, :2] / P[:, 2:3]


def ground_to_proxy(cal_rec, Hf, video, cam_s, x_mid, s_d):
    """Ground points (s, d) -> pixels of the browser video (proxy) frame whose stabilisation homography is Hf."""
    G = np.asarray(cal_rec["H_img_to_ground"], float)
    M = G @ np.asarray(Hf, float)                       # frame work px -> ground (X, Y)
    pts = np.array([[d + x_mid, s - cam_s] for s, d in s_d], float)
    work = _apply(np.linalg.inv(M), pts)
    return work / float(cal_rec["scale"]) * float(video["scale"])


def draw_evidence(img, video, boxes, bay_px=None, title=""):
    """Boxes [(full-res box, BGR colour, label)] and the bay outline on a proxy frame (in place). Labels sit on a dark
    plate above their box and move out of each other's way (the first box, the stop itself, is placed first)."""
    import cv2
    sc = float(video["scale"])
    H, W = img.shape[:2]
    labels = []
    if bay_px is not None and np.all(np.isfinite(bay_px)):
        over = img.copy()
        cv2.fillPoly(over, [bay_px.astype(np.int32)], (255, 170, 40))
        cv2.addWeighted(over, 0.22, img, 0.78, 0, img)
        cv2.polylines(img, [bay_px.astype(np.int32)], True, (255, 170, 40), 2, cv2.LINE_AA)
    for box, colour, label in boxes:
        x1, y1, x2, y2 = (int(round(v * sc)) for v in box)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 3, cv2.LINE_AA)
        if label:
            labels.append((label, colour, (x1, y1, x2, y2)))
    placed = []
    if title:
        placed.append(_plate(img, title, 6, 6, (255, 255, 255), 0.6))
    for text, colour, (x1, y1, x2, y2) in labels:
        placed.append(_place_label(img, text, colour, (x1, y1, x2, y2), placed, W, H))
    if bay_px is not None and np.all(np.isfinite(bay_px)):
        top = bay_px[np.argmin(bay_px[:, 1])]
        placed.append(_place_label(img, "bus bay", (255, 170, 40), (int(top[0]), int(top[1]), int(top[0]), int(top[1])),
                                   placed, W, H, scale=0.5))
    return img


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _place_label(img, text, colour, box, placed, W, H, scale=0.55):
    """The label above its box if that spot is free, else just inside its top, below it, or further up."""
    import cv2
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pw, ph = w + 8, h + base + 6
    x1, y1, x2, y2 = box
    x = min(max(0, x1), max(0, W - pw))
    for y in [y1 - ph - 2, y1 + 3, y2 + 3] + [y1 - ph - 2 - k * (ph + 2) for k in range(1, 6)]:
        r = (x, y, x + pw, y + ph)
        if y >= 0 and y + ph <= H and not any(_overlap(r, q) for q in placed):
            return _plate(img, text, x, y, colour, scale)
    return _plate(img, text, x, min(max(0, y1 - ph - 2), H - ph), colour, scale)


def _plate(img, text, x, y, colour, scale):
    """Text on a dark plate with its top-left at (x, y) -> the plate's rectangle."""
    import cv2
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    r = (int(x), int(y), int(x + w + 8), int(y + h + base + 6))
    over = img.copy()
    cv2.rectangle(over, (r[0], r[1]), (r[2], r[3]), (20, 20, 20), -1)
    cv2.addWeighted(over, 0.72, img, 0.28, 0, img)
    cv2.putText(img, text, (r[0] + 4, r[1] + 3 + h), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
    return r


def read_proxy_frame(video_file, video, f):
    """The browser video's frame for full-rate frame f (the proxy keeps every `step`-th frame from `f0`)."""
    import cv2
    k = int(round((f - video.get("f0", 0)) / max(1, video.get("step", 1))))
    k = max(0, min(int(video["frames"]) - 1, k))
    cap = cv2.VideoCapture(str(video_file))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, img = cap.read()
    finally:
        cap.release()
    return img if ok else None


SHORT = {"bus_outside_bay": "BUS {s:.0f}s NOT IN BAY", "standing_in_bay": "{c} {s:.0f}s IN BAY", "bus_in_bay": "BUS {s:.0f}s IN BAY"}
COLOUR = {"bus_outside_bay": (40, 40, 235), "standing_in_bay": (0, 150, 255), "bus_in_bay": (60, 200, 60)}


def evidence_pictures(events, scene_recs, cal, view_dir, out_dir, stands, stab_of, clock, log=print, max_side=960):
    """One JPEG per event: the browser video's frame at the middle of the stop, the bay outlined, the vehicle boxed
    (red: bus outside the bay, orange: another vehicle in the bay, green: bus in the bay) and, for a bus outside the
    bay, the bay's other occupants at that moment. Writes <out_dir>/<event id>.jpg; sets e["picture"]."""
    import cv2
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {e["id"]: e for e in events}
    from . import stabilize as S
    for e in events:
        rec = scene_recs.get(e["stem"]) or {}
        video = rec.get("video")
        cal_rec = cal["recordings"].get(e["stem"])
        if not video or not cal_rec:
            continue
        img = read_proxy_frame(Path(view_dir) / video["file"], video, e["f"])
        if img is None:
            continue
        stand = stands[e["stand"]]
        cam_s = cal["cameras"][e["camera"]]["s"]
        Hf = (S.interpolate(stab_of(e["stem"]), [e["f"]]) or {}).get(e["f"])
        bay_px = None
        if Hf is not None:
            a = np.linspace(stand["along"][0], stand["along"][1], 14)
            ring = [(cam_s + x, stand["kerb_d"]) for x in a] + [(cam_s + x, stand["bay_line_d"]) for x in a[::-1]]
            bay_px = ground_to_proxy(cal_rec, Hf, video, cam_s, cal_rec["x_mid"], ring)
        boxes = [(e["box"], COLOUR[e["kind"]], SHORT[e["kind"]].format(s=math.floor(e["seconds"] + 0.5), c=e["cls"].upper()))]
        for oid in (e.get("bay_held_by") or []):
            o = by_id[oid]
            box = _box_at(o, e["f"])
            if box is not None:
                boxes.append((box, COLOUR[o["kind"]], o["cls"].upper()))
        draw_evidence(img, video, boxes, bay_px, f"Kurmitola {clock((e['t0'] + e['t1']) / 2)}")
        h, w = img.shape[:2]
        if max(h, w) > max_side:
            k = max_side / max(h, w)
            img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
        name = f"{e['id']}.jpg"
        cv2.imwrite(str(out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        e["picture"] = f"ask/busstop/{name}"
    log(f"[busstop] {sum(1 for e in events if e.get('picture'))} evidence pictures in {out_dir}")


def _box_at(e, f):
    """The box an event's vehicle had at frame f, from its stored samples (nearest within 6 frames)."""
    fs = e.get("_f") or []
    if not fs:
        return None
    k = int(np.argmin(np.abs(np.asarray(fs) - f)))
    return e["_boxes"][k] if abs(fs[k] - f) <= 6 else None


# ---------------------------------------------------------------- the whole check

def analyse(data_dir, results_dir, calib_file, view_dir, site_id="airport_rd_20261211", out_dir=None, clock=None,
            pictures=True, log=print) -> dict:
    """Run the check for every stand of the site. Returns {"stands": [...], "events": [...], "summary": {...}}."""
    from . import site, trajectories as TR
    stands = {s["id"]: s for s in STANDS.get(site_id, [])}
    if not stands:
        return {"stands": [], "events": [], "summary": {}}
    cal = json.loads(Path(calib_file).read_text())
    view_dir = Path(view_dir)
    scene = json.loads((view_dir / "scene.json").read_text())
    vehicles = json.loads((view_dir / "vehicles.json").read_text())["vehicles"]
    scene_recs = {r["stem"]: r for c in scene["cameras"] for r in c["recordings"]}
    vid_of = {(sg["stem"], int(t)): v["id"] for v in vehicles for sg in v["segments"] if sg.get("kind") == "seen"
              for t in sg.get("tids") or []}
    recs = site.load(data_dir)
    clock = clock or (lambda t: f"{n0(t)} s")
    events, stab_cache = [], {}

    def stab_of(stem):
        if stem not in stab_cache:
            stab_cache[stem] = TR.load_stab(Path(results_dir) / stem)
        return stab_cache[stem]

    for stand in stands.values():
        cam = stand["camera"]
        cam_s = cal["cameras"][cam]["s"]
        for r in recs.get(cam, []):
            pk = Path(results_dir) / r.stem
            cr = cal["recordings"].get(r.stem)
            if cr is None or not (pk / "meta.json").exists():
                continue
            rz, ti = pk / "corridor" / "reid.npz", pk / "corridor" / "track_info.json"
            reid = dict(np.load(rz)) if rz.exists() else None
            info = json.loads(ti.read_text()) if ti.exists() else None
            paths = TR.build(pk, cr, cam_s, cr["x_mid"], r.frame_t, reid, info, log=log, carriageway=WIDE)
            paths = TR.join_fragments(TR.merge_duplicates(paths, log=log), log=log)
            found = stops_in_paths(paths, cam_s, stand, r.stem)
            by_tid = {int(p["tid"]): p for p in paths}
            for e in found:
                p = by_tid[e["tid"]]
                e["_f"], e["_boxes"] = list(p["f"]), list(p["boxes"])
                e["vehicle_id"] = next((vid_of[(r.stem, t)] for t in e["tids"] if (r.stem, t) in vid_of), None)
                e["crops"] = [f"thumbs/{r.stem}/{t}_{k}.jpg" for t in e["tids"] for k in range(6)
                              if (view_dir / "thumbs" / r.stem / f"{t}_{k}.jpg").is_file()][:3]
            events.extend(found)
            tally = ", ".join(f"{k} {sum(1 for e in found if e['kind'] == k)}" for k in KINDS)
            log(f"[busstop] {stand['id']} {r.stem}: {len(found)} stops ({tally})")
    events.sort(key=lambda e: (e["t0"], e["stem"], e["tid"]))
    for i, e in enumerate(events, 1):
        e["id"] = f"bs{i}"
    link(events)
    if pictures and out_dir is not None:
        evidence_pictures(events, scene_recs, cal, view_dir, out_dir, stands, stab_of, clock, log=log)
    for e in events:
        e.pop("_f", None)
        e.pop("_boxes", None)
        e["text"] = describe(e, clock)
    summary = {k: sum(1 for e in events if e["kind"] == k) for k in KINDS}
    summary["parked_in_bay"] = sum(1 for e in events if e.get("parked"))
    summary["bay_blocked_seconds"] = round(sum(e["seconds"] for e in events if e["kind"] == "standing_in_bay"), 1)
    stands_out = []
    for s in stands.values():
        recs_cam = [{"stem": r["stem"], "t0": r["t0"], "t1": r["t1"]} for c in scene["cameras"] if c["id"] == s["camera"]
                    for r in c["recordings"]]
        stands_out.append({**s, "recordings": recs_cam,
                           "rules": {"standing_ms": STAND_MS, "bus_min_s": BUS_MIN_S, "other_min_s": OTHER_MIN_S,
                                     "parked_s": PARKED_S}})
    return {"stands": stands_out, "events": events, "summary": summary}
