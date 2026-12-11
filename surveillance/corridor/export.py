"""Everything the corridor 3D page (web/corridor.*) loads, written as static files.

    scene.json          road model (OSM), cameras (footbridge, height, view footprint on the road, lane lines measured
                        from paint, recordings with their browser videos), shared clock
    vehicles.json       one entry per vehicle (global id): class, colour, plate, the cameras that saw it, and its
                        path as segments on the shared clock: "seen" (measured by a camera) and "estimated" (between
                        two sightings of the same vehicle: a monotone curve that meets both measured speeds)
    boxes/<stem>.json   per recording, per vehicle: frame numbers and boxes (full-resolution pixels) to draw on the
                        real video
    stats.json          journey times and speeds per section, vehicles per minute by class at each camera,
                        matching summary
    thumbs/, video/     copied from the GPU results

Coordinates: corridor metres (s along the OSM way, d to the right of travel); the page turns them into 3D with the
same polyline. Times: seconds on the shared timeline (0 = 12:25:05 Dhaka time).
"""

import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import osm as OSM
from . import site as SITE

EST_HZ = 2.0           # samples per second of an estimated segment (a smooth curve: the page interpolates)
SEEN_HZ = 5.0          # samples per second kept of a seen segment (already smoothed; keeps vehicles.json small)


def _decimate(t, *cols, hz=SEEN_HZ):
    keep, last = [], -1e9
    for i, v in enumerate(t):
        if v - last >= 1.0 / hz - 1e-6 or i == len(t) - 1:
            keep.append(i)
            last = v
    return [[c[i] for i in keep] for c in (t,) + cols]


def estimated(a, b):
    """Path between a's last sighting and b's first: s by a cubic Hermite curve whose end slopes are the measured
    speeds, scaled down (Fritsch-Carlson) when needed so the vehicle never drives backwards; d straight across."""
    t0, t1 = a["t"][-1], b["t"][0]
    s0, s1 = a["s"][-1], b["s"][0]
    T, D = t1 - t0, s1 - s0
    va, vb = max(0.0, a["v"][-1]), max(0.0, b["v"][0])
    al, be = va * T / max(D, 1e-6), vb * T / max(D, 1e-6)
    if al * al + be * be > 9.0:
        k = 3.0 / math.sqrt(al * al + be * be)
        va, vb = va * k, vb * k
    n = max(2, int(T * EST_HZ) + 1)
    tau = np.linspace(0, 1, n)
    h00, h10 = 2 * tau ** 3 - 3 * tau ** 2 + 1, tau ** 3 - 2 * tau ** 2 + tau
    h01, h11 = -2 * tau ** 3 + 3 * tau ** 2, tau ** 3 - tau ** 2
    s = h00 * s0 + h10 * T * va + h01 * s1 + h11 * T * vb
    ds = np.gradient(s, tau) / max(T, 1e-6)
    d = a["d"][-1] + (b["d"][0] - a["d"][-1]) * tau
    t = t0 + tau * T
    return {"kind": "estimated", "t": [round(float(v), 2) for v in t], "s": [round(float(v), 2) for v in s],
            "d": [round(float(v), 2) for v in d], "v": [round(float(v), 2) for v in ds],
            "from": a["camera"], "to": b["camera"]}


def view_footprint(cal_rec, cam_s, x_mid, max_m_per_px=0.6):
    """The stretch of road a recording's reference view covers, as a polygon in corridor (s, d)."""
    W, H = cal_rec["work_size"]
    G = np.asarray(cal_rec["H_img_to_ground"], float)
    scale = float(cal_rec["scale"])

    def gnd(u, v):
        p = G @ np.array([u, v, 1.0])
        return p[:2] / p[2]

    # how far up the picture is still usable: where one full-res pixel costs max_m_per_px along the road
    v_far = 0
    for v in range(H - 1, 0, -2):
        a, b = gnd(W / 2, v), gnd(W / 2, v - 1)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))) or a[1] < 0:
            v_far = v
            break
        if abs(b[1] - a[1]) * scale > max_m_per_px:      # work pixel -> full-res pixel
            v_far = v
            break
    pts = []
    for u in np.linspace(0, W - 1, 9):
        pts.append(gnd(u, H - 1))
    for v in np.linspace(H - 1, v_far, 9)[1:]:
        pts.append(gnd(W - 1, v))
    for u in np.linspace(W - 1, 0, 9)[1:]:
        pts.append(gnd(u, v_far))
    for v in np.linspace(v_far, H - 1, 9)[1:-1]:
        pts.append(gnd(0, v))
    return [[round(float(cam_s + p[1]), 2), round(float(p[0] - x_mid), 2)] for p in pts if np.all(np.isfinite(p))]


def cross_section(osm_scene, step=10.0, half=7.25, search=45.0):
    """Every `step` m along the corridor: where the other carriageway of the same road is (the nearest trunk way
    running the opposite way, to the right). The page draws the median between the two. [[s, d_centre_other], ...];
    d is None where OSM has no opposite way within `search` m."""
    from .osm import Polyline
    cor = Polyline(osm_scene["corridor"]["line"])
    others = []
    for r in osm_scene["roads"]:
        if r["cls"] in ("trunk", "primary") and r["oneway"] and r["id"] != osm_scene["corridor"]["way"] and not r["bridge"]:
            others.append(Polyline(r["line"]))
    out = []
    for s in np.arange(0.0, cor.length, step):
        p, d = cor.at(s)
        right = np.array([d[1], -d[0]])
        best = None
        for o in others:
            so, lat, dist = o.project(p)
            q, od = o.at(so)
            if np.dot(od, d) > -0.7:                 # same direction: not the other carriageway
                continue
            off = float((q - p) @ right)
            if 0 < off < search and (best is None or off < best):
                best = off
        out.append([round(float(s), 1), None if best is None else round(best, 2)])
    return out


def build_vehicles(cameras, order=("kuril", "shewra", "kurmitola")):
    """cameras: {cam: [path with gid]} -> {gid: vehicle dict}."""
    by = defaultdict(list)
    for cam in order:
        for p in cameras.get(cam, []):
            p["camera"] = cam
            by[p["gid"]].append(p)
    out = {}
    for gid, sightings in by.items():
        sightings.sort(key=lambda p: p["t0"])
        segs = []
        for k, p in enumerate(sightings):
            if k > 0:
                segs.append(estimated(sightings[k - 1], p))
            t, s, d, v = _decimate(p["t"], p["s"], p["d"], p["v"])
            segs.append({"kind": "seen", "camera": p["camera"], "stem": p["stem"], "tids": p.get("tids", [p["tid"]]),
                         "t": t, "s": s, "d": d, "v": v})
        votes = Counter()
        for p in sightings:
            votes.update(p["cls_votes"])
        cls = Counter({p["cls"]: p["n"] for p in sightings}).most_common(1)[0][0]
        colours = Counter(p.get("colour") for p in sightings if p.get("colour") and p.get("colour") != "mixed")
        plates = Counter(p["plate"]["text"] for p in sightings if p.get("plate") and p["plate"].get("text"))
        out[gid] = {"id": int(gid), "cls": cls, "colour": colours.most_common(1)[0][0] if colours else None,
                    "plate": plates.most_common(1)[0][0] if plates else None,
                    "seen": [p["camera"] for p in sightings], "t0": sightings[0]["t0"], "t1": sightings[-1]["t1"],
                    "width_m": float(np.median([p["width_m"] for p in sightings])),
                    "thumbs": {p["camera"]: f"thumbs/{p['stem']}/{p['thumbs'][0]}" for p in sightings if p.get("thumbs")},
                    "segments": segs}
        jr = {}
        for k in range(1, len(sightings)):
            a, b = sightings[k - 1], sightings[k]
            T = b["t0"] - a["t1"]
            D = b["s"][0] - a["s"][-1]
            jr[f"{a['camera']}->{b['camera']}"] = {"travel_s": round(T, 1), "dist_m": round(D, 1),
                                                   "kmh": round(3.6 * D / T, 1) if T > 0 else None}
        out[gid]["journey"] = jr
    return out


def stats(vehicles, cameras, links, order=("kuril", "shewra", "kurmitola")):
    sec = defaultdict(list)
    for v in vehicles.values():
        for k, j in v["journey"].items():
            if j["kmh"]:
                sec[k].append((j["travel_s"], j["kmh"], v["cls"]))
    q = lambda a, p: round(float(np.percentile(a, p)), 1)
    journeys = {}
    for k, lst in sec.items():
        T = [x[0] for x in lst]
        V = [x[1] for x in lst]
        journeys[k] = {"n": len(lst), "travel_s": {"median": q(T, 50), "p15": q(T, 15), "p85": q(T, 85)},
                       "kmh": {"median": q(V, 50), "p15": q(V, 15), "p85": q(V, 85)},
                       "by_class": {c: round(float(np.median([x[1] for x in lst if x[2] == c])), 1)
                                    for c in sorted({x[2] for x in lst})},
                       "samples": [[x[0], x[1], x[2]] for x in lst]}
    counts = {}
    for cam in order:
        per = defaultdict(Counter)
        for p in cameras.get(cam, []):
            per[int(p["t0"] // 60)][p["cls"]] += 1
        counts[cam] = {str(m): dict(c) for m, c in sorted(per.items())}
    n_cams = Counter(len(v["seen"]) for v in vehicles.values())
    return {"journeys": journeys, "per_minute": counts,
            "matching": {"vehicles": len(vehicles), "seen_by": {str(k): n_cams[k] for k in sorted(n_cams)},
                         "links": len(links)}}


GROUND_RES = 0.05              # metres per texture pixel of the road photo
GROUND_GOOD_M, GROUND_BAD_M = 0.12, 0.45   # along-road metres per picture pixel: opaque up to GOOD, gone by BAD
GROUND_EDGE_PX = 40            # fade over this many picture pixels at the picture's border
GROUND_EDGE_M = 1.5            # and over this many metres at the road strip's sides


def ground_texture(cal_rec, bg, cam_s, x_mid, s_back=-15.0, s_fwd=140.0):
    """The camera's traffic-free background laid onto the road: a top-down RGBA picture in corridor (s, d), rows =
    s (increasing), columns = d (increasing, right of travel). Alpha fades out where the picture gets too coarse,
    at its border, and beyond the road strip (outermost painted line plus a footpath / median edge), because
    anything standing above the road (trees, walls, buildings) smears when laid flat. Returns (rgba, [s0, s1, d0, d1])
    or None when the camera sees no usable road."""
    import cv2
    G = np.asarray(cal_rec["H_img_to_ground"], float)
    Gi = np.linalg.inv(G)
    W, H = cal_rec["work_size"]
    lines_d = [ln["X"] - x_mid for ln in cal_rec["lines"]]
    d_lo, d_hi = min(lines_d) - 4.5, max(lines_d) + 2.5
    s = np.arange(cam_s + s_back, cam_s + s_fwd, GROUND_RES)
    d = np.arange(d_lo - GROUND_EDGE_M, d_hi + GROUND_EDGE_M, GROUND_RES)
    D, S = np.meshgrid(d, s)
    X, Y = D + x_mid, S - cam_s

    def to_img(X, Y):
        p = np.stack([X, Y, np.ones_like(X)], -1) @ Gi.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    u, v = to_img(X, Y)
    u2, v2 = to_img(X, Y + 0.5)
    with np.errstate(invalid="ignore"):
        m_per_px = 0.5 / np.maximum(np.hypot(u2 - u, v2 - v), 1e-6)
        inside = np.isfinite(u) & np.isfinite(v) & (Y > 0) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
        edge = np.clip(np.minimum.reduce([u, W - 1 - u, v, H - 1 - v]) / GROUND_EDGE_PX, 0, 1)
        coarse = np.clip((GROUND_BAD_M - m_per_px) / (GROUND_BAD_M - GROUND_GOOD_M), 0, 1)
    side = np.clip(np.minimum(D - (d_lo - GROUND_EDGE_M), (d_hi + GROUND_EDGE_M) - D) / GROUND_EDGE_M, 0, 1)
    a = np.where(inside, np.nan_to_num(edge) * np.nan_to_num(coarse) * side, 0.0)
    if a.max() < 0.05:
        return None
    img = cv2.remap(bg, np.nan_to_num(u, nan=-1).astype(np.float32), np.nan_to_num(v, nan=-1).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rgba = np.dstack([img, (a * 255).astype(np.uint8)])
    rows, cols = np.where(a.max(1) > 0.01)[0], np.where(a.max(0) > 0.01)[0]
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return rgba[r0:r1, c0:c1], [round(float(s[r0]), 3), round(float(s[r0] + (r1 - r0) * GROUND_RES), 3),
                                round(float(d[c0]), 3), round(float(d[c0] + (c1 - c0) * GROUND_RES), 3)]


def write_ground(out, stem, cal_rec, pack, cam_s, log=print):
    """ground/<stem>.webp from the recording's background.jpg; the scene.json entry, or None."""
    import cv2
    bg_path = Path(pack) / "corridor" / "background.jpg"
    if not bg_path.exists():
        return None
    bg = cv2.imread(str(bg_path))
    if bg is None or tuple(bg.shape[1::-1]) != tuple(cal_rec["work_size"]):
        log(f"  {stem}: background is not the calibrated picture size; no road photo")
        return None
    res = ground_texture(cal_rec, bg, cam_s, cal_rec["x_mid"])
    if res is None:
        return None
    rgba, box = res
    (out / "ground").mkdir(exist_ok=True)
    cv2.imwrite(str(out / "ground" / f"{stem}.webp"), rgba, [cv2.IMWRITE_WEBP_QUALITY, 82])
    return {"file": f"ground/{stem}.webp", "box": box, "px": [int(rgba.shape[1]), int(rgba.shape[0])]}


def write(out_dir, osm_scene, site_cal, recs, packs, cameras, links, log=print):
    """recs: site.load(...) result; packs: {stem: pack/cache dir}; cameras: {cam: [paths with gid, stem]}."""
    out = Path(out_dir)
    (out / "boxes").mkdir(parents=True, exist_ok=True)
    vehicles = build_vehicles(cameras)
    scene = dict(osm_scene)
    scene.update(site=SITE.SITE_ID, title=SITE.TITLE, timeline_start=SITE.TIMELINE_START.isoformat(),
                 duration=max(r.t_end for lst in recs.values() for r in lst), lane_w=site_cal["lane_w_assumed"])
    cams = []
    road = OSM.Polyline(osm_scene["corridor"]["line"])
    origin = (osm_scene["origin"]["lat"], osm_scene["origin"]["lon"])
    for c in SITE.CAMERAS:
        cc = site_cal["cameras"][c["id"]]
        fits = list(cc["fits"].values())
        cam = {"id": c["id"], "name": c["name"], "s": cc["s"], "bridge_osm": cc["bridge_osm"],
               "height_m": round(float(np.median([f["camera"]["height_m"] for f in fits])), 2), "recordings": []}
        master = fits[0]
        x_mid = None
        for r in recs[c["id"]]:
            cr = site_cal["recordings"].get(r.stem)
            if cr is None:
                continue
            x_mid = cr["x_mid"]
            rec = {"stem": r.stem, "t0": round(r.t_start, 3), "t1": round(r.t_end, 3),
                   "footprint": view_footprint(cr, cc["s"], cr["x_mid"]),
                   "lines_d": [round(ln["X"] - cr["x_mid"], 2) for ln in cr["lines"]]}
            fit = cc["fits"].get(r.stem) or cc["fits"].get(cr.get("calibrated_on"))
            if fit:     # where the phone was and how it looked: the page can show the 3D scene through it
                k = fit["camera"]
                w, h = k["size"]
                rec["pose"] = {"d": round(-cr["x_mid"], 3), "h": round(k["height_m"], 3),
                               "pitch": round(k["theta_deg"], 3), "yaw": round(k["psi_deg"], 3),
                               "roll": round(k["phi_deg"], 3),
                               "vfov": round(math.degrees(2 * math.atan(h / 2.0 / k["f"])), 3),
                               "aspect": round(w / h, 5), "exact": r.stem in cc["fits"]}
            pk = packs.get(r.stem)
            if pk is not None:
                pj = Path(pk) / "corridor" / "proxy.json"
                if pj.exists() and (Path(pk) / "corridor" / "proxy.mp4").exists():
                    pr = json.loads(pj.read_text())
                    (out / "video").mkdir(exist_ok=True)
                    dst = out / "video" / f"{r.stem}.mp4"
                    if not dst.exists() or dst.stat().st_size != (Path(pk) / "corridor" / "proxy.mp4").stat().st_size:
                        shutil.copyfile(Path(pk) / "corridor" / "proxy.mp4", dst)
                    rec["video"] = {"file": f"video/{r.stem}.mp4", "fps": pr["fps"], "f0": pr["f0"], "step": pr["step"],
                                    "frames": pr["frames"], "size": pr["size"], "scale": pr["scale"]}
                    # timeline seconds of every proxy frame (the file's frames, VFR-exact, from frames.csv)
                    fr = pr["f0"] + pr["step"] * np.arange(pr["frames"])
                    fr = fr[fr < len(r.frame_t)]
                    rec["video"]["t_first"] = round(float(r.frame_t[fr[0]]), 4) if len(fr) else None
                    rec["video"]["t_last"] = round(float(r.frame_t[fr[-1]]), 4) if len(fr) else None
                gr = write_ground(out, r.stem, cr, pk, cc["s"], log)
                if gr:
                    rec["ground"] = gr
                thumbs = Path(pk) / "corridor" / "thumbs"
                if thumbs.is_dir():
                    dst = out / "thumbs" / r.stem
                    dst.mkdir(parents=True, exist_ok=True)
                    for f in thumbs.iterdir():
                        if not (dst / f.name).exists():
                            shutil.copyfile(f, dst / f.name)
            cam["recordings"].append(rec)
        # where the phone stood and which way it looked, for maps: the first recording's pose (the camera looks
        # along the road, the direction of travel)
        pose = next((r["pose"] for r in cam["recordings"] if r.get("pose")), {"d": 0.0})
        x, y = road.frame(cc["s"], pose["d"])
        lat, lon = OSM.to_latlon(x, y, origin)
        dx, dy = road.smoothed_dir(cc["s"])
        cam.update(lat=round(float(lat), 7), lon=round(float(lon), 7),
                   heading_deg=round(float(math.degrees(math.atan2(dx, dy))) % 360, 1))
        if master.get("dash_measured"):
            cam["dash"] = master["dash_measured"]
        x0 = x_mid if x_mid is not None else 0.0
        cam["lines_d"] = [round(ln["X"] - x0, 2) for ln in master["lines"]]
        cam["lines"] = [{"d": round(ln["X"] - x0, 2), "kind": ln["kind"]} for ln in master["lines"]]
        cams.append(cam)
    scene["cameras"] = cams
    scene["cross_section"] = cross_section(osm_scene)
    # boxes per recording, keyed by global id
    for stem in {p["stem"] for lst in cameras.values() for p in lst}:
        bx = {}
        for lst in cameras.values():
            for p in lst:
                if p["stem"] == stem:
                    bx[str(p["gid"])] = {"f": p["f"], "b": p["boxes"]}
        (out / "boxes" / f"{stem}.json").write_text(json.dumps(bx, separators=(",", ":")))
    st = stats(vehicles, cameras, links)
    (out / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    (out / "vehicles.json").write_text(json.dumps({"vehicles": list(vehicles.values())}, separators=(",", ":")))
    (out / "stats.json").write_text(json.dumps(st, separators=(",", ":")))
    log(f"[export] {len(vehicles)} vehicles, {sum(len(v) for v in cameras.values())} sightings -> {out}")
    return st
