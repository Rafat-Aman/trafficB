"""Tracks in pixels -> vehicle paths in metres on the corridor, on the shared Dhaka clock.

Per recording (one track cache from `tools/corridor.py harvest`):
    1. the ground point of every box: the middle of its bottom edge. The cameras look down the road from behind
       the traffic, so the lowest point of a vehicle in the picture is where its rear touches the road.
    2. stabilised: frame pixels -> the recording's reference view (surveillance/corridor/stabilize.py anchors,
       interpolated between them; a frame far from any good anchor is dropped, not guessed)
    3. calibrated: reference view -> local road metres (X across, Y along: surveillance/corridor/calib.py, the
       site file surveillance/corridor/sites/airport_rd_20261211_calib.json)
    4. placed on the corridor: s = footbridge's distance along the OSM way + Y, d = X - the middle lane line
       (positive = right of the direction of travel, towards the median)
    5. smoothed (constant-velocity Kalman filter + RTS smoother, the measurement noise grows with distance because
       one pixel covers more road far away) -> position and speed every frame
    6. kept only on this carriageway and inside the stretch where the picture still resolves the road
    7. joined: the tracker sometimes loses a vehicle for a moment and starts a new id. Fragments of one vehicle
       are joined inside a camera when the later one starts where the earlier one, driven on at its speed, would
       be, in the same lane band, of a compatible class and (when both have one) similar appearance.

Everything here is light (no images): it runs on the laptop from the packed GPU results.
"""

import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import stabilize as S

CARRIAGEWAY = (-9.0, 8.5)        # d range of this carriageway (m from the middle lane line; 4 lanes of ~3.5 m)
MAX_M_PER_PX = 0.6               # beyond this ground cost of one pixel (along the road) a point is too far to use
EDGE_PX = 3                      # a box touching the picture's edge does not show where the vehicle ends
MIN_POINTS = 6                   # shorter tracks are noise
SIGMA_ACC = 2.5                  # m/s^2: how hard traffic speeds up or brakes (process noise of the smoother)
SIGMA_ACC_LAT = 0.8              # m/s^2 sideways
JOIN_GAP_S = 4.0                 # longest blind spell bridged inside one camera
JOIN_POS_M = 4.0                 # how far from the predicted place the next fragment may start (+ 25% of the speed)
JOIN_LAT_M = 1.8
# Appearance limits inside one recording, per ReID network (reid.npz "model"; cosines differ in scale between networks):
# below "dup" two simultaneous tracks are not one vehicle (merge_duplicates); below "join" a later track is not the
# continuation of an earlier one (join_fragments). The team's were set by hand; VERI-Wild's are carried over so the same
# share of clearly different vehicles falls below them (tools/reid_limits.py, reid_lab/limits.json).
COS_LIMITS = {"team": {"dup": 0.40, "join": 0.45}, "veriwild": {"dup": 0.40, "join": 0.45}}
CLASS_GROUPS = [{"Car", "MPV", "Pickup"}, {"Bus"}, {"Truck"}, {"CNG", "Easybike", "Leguna"},
                {"Motorbike", "Bicycle"}, {"Rickshaw", "Van", "Wheelbarrow"}, {"Bhotbhoti", "PowerTiller"},
                {"Pedestrian"}]
LENGTH = {"Car": 4.4, "MPV": 4.6, "Pickup": 5.0, "Bus": 11.0, "Truck": 8.0, "CNG": 2.6, "Easybike": 2.8,
          "Leguna": 3.8, "Motorbike": 1.9, "Bicycle": 1.8, "Rickshaw": 2.5, "Van": 2.6, "Wheelbarrow": 1.5,
          "Bhotbhoti": 3.5, "PowerTiller": 3.0, "Pedestrian": 0.5}


def group_of(cls):
    for i, g in enumerate(CLASS_GROUPS):
        if cls in g:
            return i
    return -1


def load_tracks(cache):
    """{tid: [(f, cls, conf, (x1, y1, x2, y2)), ...]} from tracks.jsonl(.gz), frames in order."""
    p = Path(cache) / "tracks.jsonl"
    fh = open(p) if p.exists() else gzip.open(Path(cache) / "tracks.jsonl.gz", "rt")
    out = defaultdict(list)
    with fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break
            for tid, cls, conf, x1, y1, x2, y2 in r["objs"]:
                out[tid].append((r["f"], cls, conf, (x1, y1, x2, y2)))
    return out


def load_stab(cache):
    p = Path(cache) / "corridor" / "stab.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def _apply(H, pts):
    P = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, float).T
    return P[:, :2] / P[:, 2:3]


def rts_smooth(t, z, var, sigma_acc):
    """Constant-velocity Kalman filter + Rauch-Tung-Striebel smoother. Returns (position, velocity, pos sd)."""
    n = len(t)
    x = np.array([z[0], 0.0])
    P = np.diag([var[0], 25.0])
    xs, Ps, xp_s, Pp_s = [], [], [], []
    for i in range(n):
        if i > 0:
            dt = max(1e-3, t[i] - t[i - 1])
            F = np.array([[1, dt], [0, 1]])
            Q = sigma_acc ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
            x = F @ x
            P = F @ P @ F.T + Q
        xp_s.append(x.copy())
        Pp_s.append(P.copy())
        k = P[:, 0] / (P[0, 0] + var[i])
        x = x + k * (z[i] - x[0])
        P = P - np.outer(k, P[0, :])
        xs.append(x.copy())
        Ps.append(P.copy())
    xs, Ps = np.array(xs), np.array(Ps)
    for i in range(n - 2, -1, -1):
        dt = max(1e-3, t[i + 1] - t[i])
        F = np.array([[1, dt], [0, 1]])
        C = Ps[i] @ F.T @ np.linalg.inv(Pp_s[i + 1])
        xs[i] = xs[i] + C @ (xs[i + 1] - xp_s[i + 1])
        Ps[i] = Ps[i] + C @ (Ps[i + 1] - Pp_s[i + 1]) @ C.T
    return xs[:, 0], xs[:, 1], np.sqrt(np.maximum(Ps[:, 0, 0], 0))


class Mapper:
    """Full-resolution picture point of frame f -> local road metres, for one recording."""

    def __init__(self, cal_rec, stab_records, frames):
        self.scale = float(cal_rec["scale"])
        self.G = np.asarray(cal_rec["H_img_to_ground"], float)
        self.Hs = S.interpolate(stab_records, frames) if stab_records else {f: np.eye(3) for f in frames}

    def ground(self, f, pts_full):
        H = self.Hs.get(f)
        if H is None:
            return None
        ref = _apply(H, np.asarray(pts_full, float) * self.scale)
        return _apply(self.G, ref)


def build(cache, cal_rec, cam_s, x_mid, frame_t, reid=None, info=None, log=print, carriageway=None):
    """Vehicle paths of one recording. frame_t: timeline seconds of every frame of the file (site.Recording).
    Returns a list of dicts (one per track that survives), units metres / seconds on the shared timeline.
    `carriageway`: the (min, max) d a track's median must fall in; default CARRIAGEWAY. The bus-stand check
    (surveillance/corridor/busstop.py) widens it to reach the bus bay beside the kerb."""
    lo, hi = carriageway or CARRIAGEWAY
    meta = json.loads((Path(cache) / "meta.json").read_text())
    W, H = meta["width"], meta["height"]
    tracks = load_tracks(cache)
    frames = sorted({f for obs in tracks.values() for f, *_ in obs})
    mapper = Mapper(cal_rec, load_stab(cache), frames)
    vec_of = {}
    model = str(reid["model"]) if reid is not None and "model" in reid else "team"   # files from before the switch
    if reid is not None:
        for tid, v, n in zip(reid["tids"], reid["vecs"], reid["n_crops"]):
            if n > 0:
                vec_of[int(tid)] = v.astype(np.float32)
    out, dropped = [], Counter()
    for tid, obs in tracks.items():
        rows = []
        for f, cls, conf, (x1, y1, x2, y2) in obs:
            if y2 >= H - EDGE_PX or x1 <= EDGE_PX or x2 >= W - EDGE_PX:
                continue                                  # cut by the picture's edge: its end is not seen
            pts = np.array([[(x1 + x2) / 2, y2], [x1, y2], [x2, y2], [(x1 + x2) / 2, y2 - 2.0], [(x1 + x2) / 2 + 2.0, y2]])
            g = mapper.ground(f, pts)
            if g is None or not np.all(np.isfinite(g)):
                continue
            dy_dpx = abs(g[3, 1] - g[0, 1]) / 2.0        # metres along the road per pixel, here
            dx_dpx = abs(g[4, 0] - g[0, 0]) / 2.0
            if dy_dpx > MAX_M_PER_PX or g[0, 1] < 0:
                continue
            rows.append((frame_t[f], f, cls, conf, g[0, 0], g[0, 1], abs(g[2, 0] - g[1, 0]), dy_dpx, dx_dpx,
                         (x1, y1, x2, y2)))
        if len(rows) < MIN_POINTS:
            dropped["short"] += 1
            continue
        rows.sort()
        t = np.array([r[0] for r in rows])
        X = np.array([r[4] for r in rows])
        Y = np.array([r[5] for r in rows])
        d_med = float(np.median(X - x_mid))
        if not (lo <= d_med <= hi):
            dropped["other_side"] += 1
            continue
        var_y = np.maximum(0.15, 1.5 * np.array([r[7] for r in rows])) ** 2
        var_x = np.maximum(0.10, 1.5 * np.array([r[8] for r in rows])) ** 2
        ys, vy, sy = rts_smooth(t, Y, var_y, SIGMA_ACC)
        xs, vx, _ = rts_smooth(t, X, var_x, SIGMA_ACC_LAT)
        votes = Counter(r[2] for r in rows)
        conf_votes = Counter()
        for r in rows:
            conf_votes[r[2]] += r[3]
        cls = conf_votes.most_common(1)[0][0]
        width = float(np.median([r[6] for r in rows[: max(3, len(rows) // 3)]]))   # the nearest views
        moving = float(np.median(vy))
        rec = {"tid": int(tid), "cls": cls, "cls_votes": dict(votes), "n": len(rows),
               "t": [round(float(v), 3) for v in t], "f": [int(r[1]) for r in rows],
               "s": [round(float(cam_s + v), 2) for v in ys], "d": [round(float(v - x_mid), 2) for v in xs],
               "v": [round(float(v), 2) for v in vy], "s_sd": [round(float(v), 2) for v in sy],
               "boxes": [[round(v, 1) for v in r[9]] for r in rows],
               "t0": round(float(t[0]), 3), "t1": round(float(t[-1]), 3),
               "speed_kmh": round(3.6 * float(np.median(vy)), 1), "width_m": round(width, 2),
               "lateral_m": round(float(np.median(xs - x_mid)), 2), "moving": moving > 0.8}
        if info and str(tid) in info:
            rec.update(colour=info[str(tid)]["colour"], thumbs=info[str(tid)]["thumbs"])
        if int(tid) in vec_of:
            rec["vec"] = vec_of[int(tid)]
            rec["reid_model"] = model
        out.append(rec)
    log(f"[trajectories] {Path(cache).name}: {len(out)} paths kept; dropped {dict(dropped)}")
    return out


def _cos(a, b):
    if a is None or b is None:
        return None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _limit(a, b, kind):
    """The appearance limit for two paths of one recording (both from the same network)."""
    return COS_LIMITS.get(a.get("reid_model") or b.get("reid_model") or "team", COS_LIMITS["team"])[kind]


DUP_MIN_OVERLAP_S = 0.2
DUP_POS_M, DUP_LAT_M = 4.0, 1.2
DUP_TWO_WHEEL = (2.0, 0.6)       # motorbikes in Dhaka ride closer than 1.2 m side by side: stricter for them
TWO_WHEEL = {"Motorbike", "Bicycle"}


def merge_duplicates(paths, log=print):
    """Two tracker ids on ONE vehicle at the same time (seen on the footbridge videos: a short extra track where a
    vehicle comes out from under the bridge, or two boxes on one bus) -> one path. Overlapping in time for at least
    DUP_MIN_OVERLAP_S, within DUP_POS_M along and DUP_LAT_M across the road on average while they overlap, a
    compatible class, and not clearly different in appearance. The longer track is kept; the other adds the moments
    the longer one did not see."""
    paths = sorted(paths, key=lambda p: -len(p["t"]))
    gone = set()
    for i, a in enumerate(paths):
        if i in gone:
            continue
        ta = np.asarray(a["t"])
        for j in range(i + 1, len(paths)):
            if j in gone:
                continue
            b = paths[j]
            if group_of(a["cls"]) != group_of(b["cls"]):
                continue
            lo, hi = max(a["t0"], b["t0"]), min(a["t1"], b["t1"])
            if hi - lo < DUP_MIN_OVERLAP_S:
                continue
            tb = np.asarray(b["t"])
            m = (tb >= lo) & (tb <= hi)
            if m.sum() < 2:
                continue
            ds = np.abs(np.interp(tb[m], ta, a["s"]) - np.asarray(b["s"])[m]).mean()
            dd = np.abs(np.interp(tb[m], ta, a["d"]) - np.asarray(b["d"])[m]).mean()
            sim = _cos(a.get("vec"), b.get("vec"))
            pos_m, lat_m = DUP_TWO_WHEEL if (a["cls"] in TWO_WHEEL or b["cls"] in TWO_WHEEL) else (DUP_POS_M, DUP_LAT_M)
            if ds > pos_m or dd > lat_m or (sim is not None and sim < _limit(a, b, "dup")):
                continue
            keep = ~((tb >= a["t0"]) & (tb <= a["t1"]))
            if keep.any():
                order = np.argsort(np.concatenate([ta, tb[keep]]))
                for k in ("t", "f", "s", "d", "v", "s_sd", "boxes"):
                    merged = list(a[k]) + [x for x, kk in zip(b[k], keep) if kk]
                    a[k] = [merged[o] for o in order]
                ta = np.asarray(a["t"])
                a["t0"], a["t1"] = float(ta[0]), float(ta[-1])
            a.setdefault("tids", [a["tid"]])
            a["tids"] += b.get("tids", [b["tid"]])
            a["n"] += b["n"]
            for c, n in b["cls_votes"].items():
                a["cls_votes"][c] = a["cls_votes"].get(c, 0) + n
            gone.add(j)
    out = [p for k, p in enumerate(paths) if k not in gone]
    log(f"[trajectories] merged {len(gone)} duplicate tracks (two ids on one vehicle at once)")
    return sorted(out, key=lambda p: p["t0"])


def join_fragments(paths, log=print):
    """Join fragments of one vehicle inside one recording (greedy, best pair first). Returns the joined list;
    each result keeps `tids` = the tracker ids it was made of."""
    for p in paths:
        p.setdefault("tids", [p["tid"]])
    cand = []
    for a in paths:
        for b in paths:
            if a is b or group_of(a["cls"]) != group_of(b["cls"]):
                continue
            gap = b["t0"] - a["t1"]
            if not (-0.2 <= gap <= JOIN_GAP_S):
                continue
            va = a["v"][-1]
            pred = a["s"][-1] + va * max(gap, 0.0)
            ds = abs(b["s"][0] - pred)
            dd = abs(b["d"][0] - a["d"][-1])
            if ds > JOIN_POS_M + 0.25 * abs(va) * max(gap, 0.5) or dd > JOIN_LAT_M:
                continue
            sim = _cos(a.get("vec"), b.get("vec"))
            lim = _limit(a, b, "join")
            if sim is not None and sim < lim:
                continue
            cost = ds / JOIN_POS_M + dd / JOIN_LAT_M + gap / JOIN_GAP_S - (0.0 if sim is None else 2.0 * (sim - lim))
            cand.append((cost, id(a), id(b), a, b))
    cand.sort(key=lambda c: c[0])
    nxt, prv = {}, {}
    for cost, ia, ib, a, b in cand:
        if ia in nxt or ib in prv:
            continue
        # no cycles: walk back from a
        x, seen = ia, set()
        while x in prv and x not in seen:
            seen.add(x)
            x = id(prv[x])
        if x == ib:
            continue
        nxt[ia], prv[ib] = b, a
    byid = {id(p): p for p in paths}
    out = []
    for p in paths:
        if id(p) in prv:
            continue
        chain = [p]
        while id(chain[-1]) in nxt:
            chain.append(nxt[id(chain[-1])])
        out.append(_merge(chain) if len(chain) > 1 else p)
    log(f"[trajectories] joined {len(paths)} fragments into {len(out)} vehicles")
    return out


def _merge(chain):
    m = {"tid": chain[0]["tid"], "tids": [t for c in chain for t in c["tids"]]}
    for k in ("t", "f", "s", "d", "v", "s_sd", "boxes"):
        m[k] = [x for c in chain for x in c[k]]
    votes = Counter()
    for c in chain:
        votes.update(c["cls_votes"])
    m["cls_votes"] = dict(votes)
    m["cls"] = max(chain, key=lambda c: c["n"])["cls"]
    m["n"] = sum(c["n"] for c in chain)
    m["t0"], m["t1"] = chain[0]["t0"], chain[-1]["t1"]
    m["speed_kmh"] = round(3.6 * float(np.median(m["v"])), 1)
    m["width_m"] = chain[0]["width_m"]
    m["lateral_m"] = round(float(np.median(m["d"])), 2)
    m["moving"] = any(c["moving"] for c in chain)
    vecs = [c["vec"] for c in chain if c.get("vec") is not None]
    if vecs:
        v = np.mean(vecs, axis=0)
        m["vec"] = v / (np.linalg.norm(v) + 1e-9)
        m["reid_model"] = next((c["reid_model"] for c in chain if c.get("reid_model")), None)
    for k in ("colour", "thumbs"):
        for c in chain:
            if k in c:
                m[k] = c[k]
                break
    return m
