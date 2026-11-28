"""Lane-line rules on the field-test cache: V5 (crossed a solid line), V12 (changed lane across a dashed line without an
indicator), and the hooks that add V13 (prohibited turn) from turns.py, V4 (wrong-way driving) from wrongway.py, and the
V6 (no helmet) events that the helmet stage left in helmet/events.json.

WHAT THE TEAM WANTS. A SOLID line may not be crossed. A DASHED line may be crossed, but the driver must signal towards
the side they move to. A crossing where the line type is unknown yields no event. Every detected crossing, legal or not,
is written to rules/crossings.json with its decision, so recall can be audited.

HOW A CROSSING IS FOUND. This is violations/lane_change.py (the project's metric-space V5 rule) moved to the picture:
the vehicle's road contact point (bottom centre of its box) is mapped to the view's reference pixels with the camera-motion
transform, smoothed (centred median of 5), and compared with each painted polyline. Same logic as the original: the
vehicle must be CLEARLY on one side for a hold time, then clearly on the other (straddling does not count), and going
round the end of a line does not count. Two changes for pixels: the "clear" margin is a fraction of the vehicle's own
box width (so it means the same on a near and a far vehicle), and boxes cut by the frame edge get their centre
re-derived from the uncut edge and a typical width (a bus half out of the picture is not centred on its visible part);
samples whose bottom edge is cut are skipped (the contact point is off screen).

DECISION by the segment type at the crossing point (a line may change type along its length):
    solid  -> V5.
    dashed -> ask indicators.signal_state over [t_cross - 3 s, t_cross + 0.5 s] for the side moved to (the vehicle's own
              left/right: the image direction is mapped with which way the vehicle faces). Blinking seen (that side, or
              hazard lamps) -> legal. "Could not tell" -> recorded as undetermined, NO event. Clearly not blinking -> V12.
    unknown / no segment -> no event.
Classes without indicators (rickshaw, bicycle, pedal van, ...) are never given V12; pedestrians are never judged at all.
Two dashed crossings by one vehicle within MERGE_SEC are one lane change: one V12 event, both lines listed.

CONFIDENCE. Geometry: `reach` = how many margins away from the line the vehicle got on each side within 3 s (a decisive
lane change gets a vehicle width clear of the line, a vehicle that drives ALONG a line only just exceeds the margin and
scores low), reduced when the crossing took more than a few seconds (queues creeping over a line). Segment confidence
from roadmarks and a type change right next to the crossing also count. V12 multiplies by the indicator evidence
(signal_state's confidence: how well the vehicle was seen), halved when only the OTHER side blinks.
Every crossing in crossings.json carries `reach`, `transit_sec` and, for dashed lines, `signal` incl. `side_note`: why
the lamp on the side moved toward could or could not be judged (hidden, cut, paint, view too short, clear view).

WHICH LINES MAY BE CROSSED (vet_lines): only lines that pass the lane engine's trusted_lines (long, straight, on bare road) AND the
shared paint test linepaint.is_paint (a ridge brighter than the asphalt on both sides: a shadow edge is not paint) AND, when the lane
engine fitted the view on its own paint, are among the lines it used. Roadmarks applies the same paint test when it builds lines.

ABSTAINING. stage_rules.json carries `rule_status`: for each of V4, V5, V12, V13 and each view {status: ran | abstained, reason}, with
plain reasons (clip too short, camera moving, too few vehicles, no paint lines found, no solid/dashed line, no lanes or arrows, ...).
A rule that abstained did not look at the road: zero events there is not "no violations". run() never raises on bad input.

INPUTS. Cache: meta.json, tracks.jsonl, indicators/ (samples). Lines/views/motion default to the real files written by
the roadmarks and background stages; opts roadmarks=, views=, motion= (paths) replace them, which is how this stage is
developed and tested without them. OUTPUTS: rules/events.json, rules/crossings.json, optionally rules/evidence/*.jpg
(opts evidence=1: the path over the frame at the crossing with the line drawn).
"""

import importlib
import json
import math
import traceback
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .cache import load_meta, track_class, tracks_by_id
from .indicators import (INDICATOR_CLASSES, NO_INDICATOR_CLASSES, facing_of, signal_state, track_facing, vehicle_side,
                         video_facing)

# ---- crossing geometry (see lane_change.py for the metric originals) ------------------------------------------------
SMOOTH_SAMPLES = 5        # centred median over this many samples (lane_change.py: smooth_samples)
MARGIN_FRAC = 0.30        # "clearly on one side" = this fraction of the vehicle's box width from the line (0.6 m / 1.8 m)
HOLD_SEC = 0.5            # ...for this long on each side (lane_change.py: hold_sec)
END_MARGIN_FRAC = 0.5     # crossings beyond a line's ends by more than this x box width do not count (1.0 m / 1.8 m)
JUMP_FRAC = 0.6           # a sideways jump of more than this x box width between samples = track ID switch: forget state
MAX_GAP_SEC = 1.0         # a hole in the track longer than this forgets state
SLOW_TRANSIT_SEC, SLOWEST_TRANSIT_SEC = 4.0, 12.0   # crossings slower than this are creeping/drifting over the line (queues,
SLOW_TRANSIT_FACTOR = 0.4                            # straddling), not lane changes: confidence falls from 1 to this factor
REACH_SEC = 3.0           # how far either side of a crossing "how clearly did it get across" looks
MIN_SAMPLES = 8           # shorter tracks cannot hold two sides
NEAR_TYPE_CHANGE = 0.5    # crossing within this x box width of a solid/dashed boundary: lower confidence, flagged
NEAR_TYPE_FACTOR = 0.7
MIN_BOX_W = 20            # px: smaller boxes have no usable contact point
# ---- decision --------------------------------------------------------------------------------------------------------
SIGNAL_BEFORE, SIGNAL_AFTER = 3.0, 0.5       # s around the crossing in which a blink counts
MERGE_SEC = 4.0           # crossings of one vehicle this close are one lane change for V12
PATH_BEFORE, PATH_AFTER = 3.0, 1.0           # s of reference-space path stored with an event
PATH_MAX_POINTS = 40
WRONG_SIDE_FACTOR = 0.5   # blinking only on the OTHER side: a real wrong-way signal or a mixed-up facing; half confidence
EDGE_PX = 3
TITLES = {"V5": "Crossed solid lane line", "V12": "Changed lane without indicator", "V13": "Prohibited turn",
          "V4": "Wrong-way driving", "V6": "No helmet"}
BASE_CODES = ("V5", "V12", "V13")      # always counted in the stage summary; V4 / V6 appear when there are some
SKIPPED_CLASSES = ("Pedestrian",)
# ---- when a rule abstains (stage_rules.json "rule_status": per rule and view {status: ran|abstained, reason})
MIN_VIDEO_SEC = 8.0       # a clip shorter than this cannot hold a lane change (hold times, indicator window) or a flow direction
MIN_VIEW_SEC = 6.0        # a view (steady camera position) shorter than this: the camera was moving, nothing is learned from it
MIN_VIEW_TRACKS = 4       # fewer vehicles than this in a view: no majority direction, no crossings worth a verdict
UNSTABLE_SHARE = 0.5      # more than this share of the frames could not be registered to a steady view: the camera is moving
RULE_CODES = ("V4", "V5", "V12", "V13")


# ============================================================ motion (agent B's helper when it can be imported)

class Motion:
    """frame number -> (view id, 2x3 affine frame-pixels -> reference pixels), read from background/motion.jsonl."""

    def __init__(self, rows):
        self.frames = sorted(rows)
        self.rows = rows

    def row(self, f):
        if f in self.rows:
            return self.rows[f]
        i = bisect_right(self.frames, f) - 1      # between processed frames: the previous one
        return self.rows[self.frames[i]] if i >= 0 and f - self.frames[i] <= 8 else None

    def to_ref(self, f, xy):
        """(view_id, (x, y)) in reference pixels, or (-1, None) while the camera moves / no data for that frame."""
        r = self.row(int(f))
        if r is None or r[0] < 0:
            return -1, None
        M = r[1]
        return r[0], (M[0, 0] * xy[0] + M[0, 1] * xy[1] + M[0, 2], M[1, 0] * xy[0] + M[1, 1] * xy[1] + M[1, 2])


def read_motion(path):
    rows = {}
    with open(path) as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                rows[int(d["f"])] = (int(d["view"]), np.asarray(d["M"], float).reshape(2, 3))
    return Motion(rows)


def load_motion(cache_dir, opts):
    """opts["motion"] (a path) wins; otherwise background.load_motion(cache_dir) when that module can be imported,
    otherwise the same file read here (background/views.json says where it is, default background/motion.jsonl)."""
    cache_dir = Path(cache_dir)
    if opts.get("motion"):
        return read_motion(opts["motion"])
    try:
        from .background import load_motion as b_load
        return b_load(cache_dir)
    except (ImportError, AttributeError, FileNotFoundError):    # no helper, or the background stage has not run
        pass
    views = _read_json(Path(opts.get("views") or cache_dir / "background" / "views.json"), {})
    return read_motion(cache_dir / views.get("motion", "background/motion.jsonl"))


def _read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


# ============================================================ lines

class Line:
    """One painted line as a polyline in reference pixels, with its solid/dashed segments."""

    def __init__(self, d):
        pts = np.asarray(d["points"], float).reshape(-1, 2)
        keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6]
        self.index_map = np.cumsum(keep) - 1      # original point index -> index after dropping repeated points
        self.pts = pts[keep]
        self.id = d["id"]
        self.color = d.get("color")
        self.a = self.pts[:-1]
        vec = self.pts[1:] - self.a
        self.len = np.linalg.norm(vec, axis=1)
        self.u = vec / self.len[:, None]
        self.cum = np.r_[0.0, np.cumsum(self.len)]
        self.length = float(self.cum[-1])
        self.segments = [dict(s) for s in d.get("segments", [])]

    def measure(self, P):
        """For points P (n, 2): (lateral, along, k, foot). lateral = signed distance to the polyline (the sign is the
        side relative to the line's drawing direction), along = arclength of the projection (NOT clamped: beyond
        0..length means past the end), k = nearest segment, foot = nearest point on the line."""
        rel = P[:, None, :] - self.a[None]
        s = (rel * self.u[None]).sum(-1)
        foot = self.a[None] + np.clip(s, 0, self.len[None])[..., None] * self.u[None]
        dist = np.linalg.norm(P[:, None, :] - foot, axis=-1)
        k = dist.argmin(1)
        i = np.arange(len(P))
        cross = self.u[k, 0] * rel[i, k, 1] - self.u[k, 1] * rel[i, k, 0]
        return np.where(cross >= 0, 1.0, -1.0) * dist[i, k], self.cum[k] + s[i, k], k, foot[i, k]

    def type_at(self, k):
        """(type, confidence) of the line piece k (between points k and k+1 after de-duplication)."""
        for s in self.segments:
            i0, i1 = self.index_map[min(s["i0"], len(self.index_map) - 1)], self.index_map[min(s["i1"], len(self.index_map) - 1)]
            if i0 <= k and k + 1 <= i1:
                return s.get("type", "unknown"), float(s.get("confidence", 1.0))
        return "unknown", 0.0

    def distance_to_type_change(self, along):
        """Arclength from `along` to the nearest point where the segment type changes (inf if it never does)."""
        marks = []
        segs = sorted(self.segments, key=lambda s: s["i0"])
        for a, b in zip(segs, segs[1:]):
            if a.get("type") != b.get("type"):
                marks.append(self.cum[self.index_map[min(b["i0"], len(self.index_map) - 1)]])
        return min((abs(along - m) for m in marks), default=math.inf)


def load_lines(roadmarks):
    """{view_id: [Line]} from a roadmarks.json dict."""
    return {int(v["id"]): [Line(d) for d in v.get("lines", []) if len(d.get("points", [])) >= 2]
            for v in roadmarks.get("views", [])}


def _accepted_by_roadrules(cache_dir, vid):
    """The line ids the lane engine (roadrules.py) built this view's lanes from, or None when it cannot say (stage not run, the
    view's lanes were inherited from another view whose line ids are different, no lane fan was found)."""
    doc = _read_json(Path(cache_dir) / "roadrules" / "lanes.json", None)
    if not isinstance(doc, dict):
        return None
    for v in doc.get("views", []):
        if int(v.get("id", -1)) == vid and v.get("status") == "fitted" and v.get("real_lines"):
            return set(v["real_lines"])
    return None


def vet_lines(cache_dir, roadmarks, lines, frame_size, opts):
    """({view_id: [Line]}, {view_id: {line id: why dropped}}): only lines that pass ALL of these may be crossed, so V5 / V12 use the
    same trusted set as the lane engine:
      1 roadrules.trusted_lines: long enough, straight, lying on road that was really seen bare;
      2 linepaint.is_paint (the test roadmarks applies when it builds lines): a ridge brighter than the asphalt on BOTH sides, white
        or yellow, not zig-zag. On 20261106_103754 every V5 was a flyover / bus SHADOW edge that passed test 1;
      3 when the lane engine fitted this view's lanes on its own paint (roadrules/lanes.json status "fitted"), the line must be one
        it used (real_lines): a line it rejected ("not in the lane fan") is not trusted for crossings either.
    A line the paint test cannot judge (too close to the picture edge) is not dropped for that. Applied only to real pipeline
    output (background/views.json present, no hand-made opts["roadmarks"]); opts["vet_lines"]="0" switches it off. A smoothly
    curving real line also fails the straightness test: acceptable on this footage, and vetting can only remove events."""
    views_path = Path(cache_dir) / "background" / "views.json"
    if str(opts.get("vet_lines", "1")) == "0" or opts.get("roadmarks") or not views_path.is_file():
        return lines, {}
    from .roadrules import trusted_lines
    vinfo = {int(v["id"]): v for v in (_read_json(views_path, {}) or {}).get("views", [])}
    raw = {int(v["id"]): v.get("lines", []) for v in roadmarks.get("views", [])}
    kept, dropped = {}, {}
    for vid, view_lines in lines.items():
        vi = vinfo.get(vid, {})
        scale = float(vi.get("scale") or 1.0)
        pc = Path(cache_dir) / vi.get("coverage", "-")
        cov = cv2.imread(str(pc), cv2.IMREAD_UNCHANGED) if pc.is_file() else None
        pi = Path(cache_dir) / vi.get("image", "-")
        img = cv2.imread(str(pi)) if pi.is_file() else None
        raw_lines = raw.get(vid, [])
        ok, why = trusted_lines(raw_lines, frame_size, cov, scale, img)     # includes the shared paint test when the picture is there
        ok_ids = {st["id"] for st in ok}
        accepted = _accepted_by_roadrules(cache_dir, vid)
        if accepted is not None:
            for lid in list(ok_ids - accepted):
                ok_ids.discard(lid)
                why[lid] = "not accepted by the lane engine (not in the lane fan)"
        kept[vid] = [ln for ln in view_lines if ln.id in ok_ids]
        if why:
            dropped[vid] = why
    return kept, dropped


# ============================================================ one track in reference space

def reference_path(samples, motion, frame_size):
    """Per sample: (f, t, view, x, y, w_ref, box). Samples without a usable contact point are dropped (camera moving,
    box cut at the bottom, cut on both sides, tiny box). The centre of a box cut at the left/right frame edge is
    rebuilt from its uncut edge and the track's typical width."""
    W, H = frame_size
    widths = [o.box[2] - o.box[0] for _, _, o in samples
              if o.box[0] > EDGE_PX and o.box[2] < W - EDGE_PX]
    w_typ = float(np.median(widths)) if widths else None
    out = []
    for f, t, o in samples:
        x1, y1, x2, y2 = o.box
        w = x2 - x1
        if y2 >= H - EDGE_PX:
            continue
        left, right = x1 <= EDGE_PX, x2 >= W - EDGE_PX
        if left and right:
            continue
        if left or right:
            if w_typ is None:
                continue
            w = max(w, w_typ)
            cx = x2 - w / 2 if left else x1 + w / 2
        else:
            cx = (x1 + x2) / 2
        if w < MIN_BOX_W:
            continue
        v0, p0 = motion.to_ref(f, (cx - w / 2, y2))
        v1, p1 = motion.to_ref(f, (cx + w / 2, y2))
        if v0 < 0 or v1 < 0 or v0 != v1 or p0 is None or p1 is None:
            continue
        w_ref = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        out.append((f, t, v0, (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, w_ref, o.box))
    return out


def _median_smooth(a, n=SMOOTH_SAMPLES):
    """Centred running median, the window shrinking at the ends."""
    a = np.asarray(a, float)
    if len(a) < 3 or n <= 1:
        return a
    h = n // 2
    return np.array([np.median(a[max(i - h, 0):i + h + 1]) for i in range(len(a))])


def find_crossings(t, P, w, line, hold_sec=HOLD_SEC):
    """Crossings of `line` by one track: t (n,), P (n, 2) smoothed reference points, w (n,) box widths in reference px.
    Returns a list of dicts {"ia", "ib", "j", "t", "dx", "lateral", "along", "k", "foot", "clear": ratio}.

    State per track and line, as in lane_change.py: `confirmed` side (clearly on it for hold_sec), `cand` side (the
    clear side seen last, since cand_i). Crossing = confirmed side changes. Inside the margin nothing happens
    (straddling); beyond the ends of the line, or after a jump / hole in the track, everything is forgotten."""
    lat, along, k, foot = line.measure(P)
    margin, endm = MARGIN_FRAC * w, END_MARGIN_FRAC * w
    out = []
    confirmed = cand = 0
    cand_i = None
    last_clear = {1: None, -1: None}

    def forget():
        nonlocal confirmed, cand, cand_i, last_clear
        confirmed = cand = 0
        cand_i, last_clear = None, {1: None, -1: None}

    for i in range(len(t)):
        if i and (t[i] - t[i - 1] > MAX_GAP_SEC or abs(P[i, 0] - P[i - 1, 0]) > JUMP_FRAC * w[i]):
            forget()
        if along[i] < -endm[i] or along[i] > line.length + endm[i]:
            forget()
            continue
        if abs(lat[i]) < margin[i]:
            continue
        s = 1 if lat[i] > 0 else -1
        last_clear[s] = i
        if cand != s:
            cand, cand_i = s, i
        if t[i] - t[cand_i] < hold_sec:
            continue
        if confirmed == 0:
            confirmed = s
        elif confirmed != s:
            ia, ib = last_clear[confirmed], cand_i
            j = next((q for q in range(ia + 1, ib + 1) if (lat[q] > 0) != (lat[ia] > 0)), ib)
            denom = abs(lat[j - 1]) + abs(lat[j])
            tc = t[j - 1] + (t[j] - t[j - 1]) * (abs(lat[j - 1]) / denom if denom > 0 else 0.5)
            q = j - 1 if abs(lat[j - 1]) < abs(lat[j]) else j        # the sample nearer the line
            # direction of the change of side in the picture: the unit normal of the line towards the NEW side, its x part
            # (a vehicle driving down a slanting line crosses it without its own x changing, or even against it)
            side_dx = float(s * -line.u[int(k[q]), 1])
            out.append({"ia": ia, "ib": ib, "j": q, "t": float(tc), "dx": side_dx,
                        "lateral": float(lat[q]), "along": float(along[q]), "k": int(k[q]), "foot": foot[q].tolist(),
                        "clear": float(min(abs(lat[ia]) / margin[ia], abs(lat[ib]) / margin[ib]))})
            confirmed = s
    for k, c in enumerate(out):        # how far did it get from the line on each side? (decisive change vs. drift along it)
        before_lo = max(out[k - 1]["ib"] if k else 0, int(np.searchsorted(t, t[c["ia"]] - REACH_SEC)))
        after_hi = min(out[k + 1]["ia"] if k + 1 < len(out) else len(t) - 1,
                       int(np.searchsorted(t, t[c["ib"]] + REACH_SEC, side="right")) - 1)
        side = 1.0 if lat[c["ia"]] > 0 else -1.0            # the side it came from; it ends on -side
        before = np.maximum(side * lat[before_lo:c["ia"] + 1], 0) / margin[before_lo:c["ia"] + 1]
        after = np.maximum(-side * lat[c["ib"]:after_hi + 1], 0) / margin[c["ib"]:after_hi + 1]
        c["reach"] = float(min(before.max(), after.max()))
        c["transit"] = float(t[c["ib"]] - t[c["ia"]])
    return out


# ============================================================ decisions

def _geometry_confidence(c):
    """0.4 for a vehicle that only just got clear of the line on each side (driving along it, drifting across), up to 1.0 for
    one that got 3 margins (about a vehicle width) away on both sides. `clear` (the ratio at the instants the hold time
    was satisfied) is ~1 by construction and says nothing."""
    reach = 0.4 + 0.6 * min(1.0, max(c["reach"] - 1.0, 0.0) / 2.0)
    slow = max(0.0, min(1.0, (c["transit"] - SLOW_TRANSIT_SEC) / (SLOWEST_TRANSIT_SEC - SLOW_TRANSIT_SEC)))
    return reach * (1.0 - (1.0 - SLOW_TRANSIT_FACTOR) * slow)


def _round_pts(pts):
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts]


def decide(c, line, cls, tid, cache_dir, w_ref, facing, log, facing_opt=None):
    """The decision for one crossing dict `c` (from find_crossings) -> (record fields, event fields or None)."""
    seg_type, seg_conf = line.type_at(c["k"])
    near = line.distance_to_type_change(c["along"]) < NEAR_TYPE_CHANGE * w_ref
    geo = _geometry_confidence(c) * (seg_conf if seg_conf > 0 else 1.0) * (NEAR_TYPE_FACTOR if near else 1.0)
    rec = {"segment_type": seg_type, "near_type_change": bool(near), "geometry_confidence": round(geo, 3)}
    if seg_type == "solid":
        rec["decision"] = "V5"
        return rec, {"code": "V5", "confidence": geo, "details": {"line": line.id, "segment_type": "solid"}}
    if seg_type != "dashed":
        rec["decision"] = "unknown_line_type"
        return rec, None
    side_img = "left" if c["dx"] < 0 else "right"
    side = vehicle_side(side_img, facing)
    rec.update(image_side=side_img, vehicle_side=side)
    if cls in NO_INDICATOR_CLASSES or cls not in INDICATOR_CLASSES:
        rec["decision"] = "legal_class_without_indicators"
        return rec, None
    sig = signal_state(cache_dir, tid, c["t_abs"] - SIGNAL_BEFORE, c["t_abs"] + SIGNAL_AFTER, facing=facing_opt)
    keep = {k: sig.get(k) for k in ("left", "right", "hazard", "confidence", "n", "reason", "facing", "facing_basis")}
    keep["side_note"] = (sig.get("side_notes") or {}).get(side_img)      # why the side moved toward could / could not be judged
    rec["signal"] = keep
    if sig.get("hazard"):
        rec["decision"] = "legal_hazard_lamps"
    elif side is None:
        rec["decision"] = "legal_indicator_seen_side_unknown" if any(sig.get(s) for s in ("left", "right")) \
            else "undetermined_facing_unknown"
    elif sig.get(side):
        rec["decision"] = "legal_indicator_seen"
    elif sig.get(side) is None:
        rec["decision"] = "undetermined_indicator_not_judgeable"
    else:
        rec["decision"] = "V12"
        other = "right" if side == "left" else "left"
        conf = geo * float(sig.get("confidence", 0.0))
        details = {"line": line.id, "segment_type": "dashed", "side": side, "signal": keep, "samples": sig.get("n")}
        if sig.get(other):
            conf *= WRONG_SIDE_FACTOR
            details["note"] = f"indicator blinking on the other side ({other}) only"
        return rec, {"code": "V12", "confidence": conf, "details": details}
    return rec, None


def run_rules(cache_dir, opts, log=print):
    """The crossing analysis. -> (events list, crossings list, info dict). Pure of the turns hook."""
    cache_dir = Path(cache_dir)
    meta = load_meta(cache_dir)
    frame_size = (meta["width"], meta["height"])
    rm_path = Path(opts.get("roadmarks") or cache_dir / "roadmarks" / "roadmarks.json")
    roadmarks = _read_json(rm_path)
    info = {"roadmarks": str(rm_path), "tracks": 0, "lines": 0}
    if roadmarks is None:
        info["skipped"] = f"{rm_path} does not exist"
        return [], [], info
    lines = load_lines(roadmarks)
    if not lines:
        info["skipped"] = f"{rm_path} has no views (the background stage made no pictures)"
        return [], [], info
    n_found = {v: len(ls) for v, ls in lines.items()}
    lines, dropped = vet_lines(cache_dir, roadmarks, lines, frame_size, opts)
    info["lines"] = sum(len(v) for v in lines.values())
    info["lines_dropped"] = {str(k): v for k, v in dropped.items()}
    info["lines_by_view"] = {str(v): {"found": n_found.get(v, 0), "trusted": len(ls),
                                      "solid": sum(1 for ln in ls if any(sg.get("type") == "solid" for sg in ln.segments)),
                                      "dashed": sum(1 for ln in ls if any(sg.get("type") == "dashed" for sg in ln.segments))}
                             for v, ls in lines.items()}
    view_tracks = defaultdict(int)
    try:
        motion = load_motion(cache_dir, opts)
    except (FileNotFoundError, KeyError, ValueError) as e:
        info["skipped"] = f"no camera-motion file ({type(e).__name__}: {e})"
        return [], [], info
    tracks = tracks_by_id(cache_dir)
    info["tracks"] = len(tracks)
    facing_cache = {}

    def facing_of_track(tid, samples):
        if tid not in facing_cache:
            try:
                facing_cache[tid] = facing_of(cache_dir, tid, opts.get("facing"))[0]
            except Exception:
                facing_cache[tid] = 0
            if not facing_cache[tid]:     # no lamp samples for this track: the box motion says the same thing
                t = [s[1] for s in samples]
                facing_cache[tid] = track_facing(t, [s[2].box for s in samples])[0] or prior
        return facing_cache[tid]

    prior = video_facing([track_facing([s[1] for s in smp], [s[2].box for s in smp])[1] for smp in tracks.values()])
    if opts.get("facing") in ("front", "rear"):
        prior = 1 if opts["facing"] == "front" else -1

    crossings, per_track_events = [], defaultdict(list)
    for tid in sorted(tracks):
        samples = tracks[tid]
        cls = track_class(samples)
        if cls in SKIPPED_CLASSES or len(samples) < MIN_SAMPLES:
            continue
        path = reference_path(samples, motion, frame_size)
        if len(path) < MIN_SAMPLES:
            continue
        by_view = defaultdict(list)
        for row in path:
            by_view[row[2]].append(row)
        for view, rows in by_view.items():
            if len(rows) >= MIN_SAMPLES:
                view_tracks[view] += 1
            if view not in lines or len(rows) < MIN_SAMPLES:
                continue
            t = np.array([r[1] for r in rows])
            P = np.column_stack([_median_smooth([r[3] for r in rows]), _median_smooth([r[4] for r in rows])])
            w = np.maximum(_median_smooth([r[5] for r in rows]), 1.0)
            for line in lines[view]:
                for c in find_crossings(t, P, w, line):
                    j = c["j"]
                    c["t_abs"] = c["t"]
                    rec_fields, ev = decide(c, line, cls, tid, cache_dir, float(w[j]), facing_of_track(tid, samples), log,
                                           opts.get("facing"))
                    f, tt, _, _, _, _, box = rows[j]
                    rec = {"tid": tid, "cls": cls, "line": line.id, "view": view, "f": int(f), "t": round(c["t"], 3),
                           "direction": "left" if c["dx"] < 0 else "right", "reach": round(c["reach"], 2), "transit_sec": round(c["transit"], 2),
                           "box_width_ref": round(float(w[j]), 1), "along": round(c["along"], 1),
                           "foot": [round(v, 1) for v in c["foot"]], "bbox": [round(float(b), 1) for b in box],
                           **rec_fields, "event": None}
                    crossings.append(rec)
                    if ev is not None:
                        near = (t >= c["t"] - PATH_BEFORE) & (t <= c["t"] + PATH_AFTER)
                        idx = np.flatnonzero(near)
                        if len(idx) > PATH_MAX_POINTS:
                            idx = idx[np.linspace(0, len(idx) - 1, PATH_MAX_POINTS).astype(int)]
                        ev.update(title=TITLES[ev["code"]], tid=tid, cls=cls, f=int(f), t=round(c["t"], 3), view=int(view),
                                  bbox=rec["bbox"], path=_round_pts(P[idx]))
                        ev["confidence"] = round(float(min(max(ev["confidence"], 0.0), 1.0)), 3)
                        ev["details"].update(crossing_t=rec["t"], direction=rec["direction"],
                                             reach=rec["reach"], transit_sec=rec["transit_sec"], facing={1: "front", -1: "rear", 0: "unknown"}[
                                                 facing_of_track(tid, samples)])
                        per_track_events[tid].append((rec, ev))
    events = []
    for tid, items in per_track_events.items():
        items.sort(key=lambda it: it[0]["t"])
        merged = []
        for rec, ev in items:
            prev = merged[-1] if merged else None
            if prev and ev["code"] == "V12" and prev[1]["code"] == "V12" and ev["t"] - prev[1]["t"] <= MERGE_SEC:
                prev[1]["details"].setdefault("also_crossed", []).append(
                    {"line": ev["details"]["line"], "t": ev["t"], "f": ev["f"]})
                rec["event"], rec["merged_into"] = prev[0]["event"], prev[1]["t"]
                continue
            merged.append((rec, ev))
        for rec, ev in merged:
            rec["event"] = len(events)
            events.append(ev)
        for rec, ev in items:
            if "merged_into" in rec:       # point merged crossings at the event index of their leader
                lead = next(m for m in merged if m[1]["t"] == rec["merged_into"])
                rec["event"] = lead[0]["event"]
    order = sorted(range(len(events)), key=lambda i: (events[i]["t"], events[i]["tid"]))
    remap = {old: new for new, old in enumerate(order)}
    events = [events[i] for i in order]
    for rec in crossings:
        if rec["event"] is not None:
            rec["event"] = remap[rec["event"]]
    crossings.sort(key=lambda r: (r["t"], r["tid"], r["line"]))
    info["facing_prior"] = {1: "front", -1: "rear", 0: "unknown"}[prior]
    info["view_tracks"] = {str(v): n for v, n in view_tracks.items()}
    return events, crossings, info


def _call_detector(modname, label, cache_dir, opts, log):
    """modname.detect(cache_dir, opts) -> event dicts. A missing module is skipped with a log line; a module that is
    there but raises is REPORTED (status "error" with the traceback) and the lane-line events are still written."""
    try:
        mod = importlib.import_module(modname)
    except ModuleNotFoundError as e:
        if e.name and (modname == e.name or modname.startswith(e.name + ".")):
            log(f"rules: {modname} does not exist yet, {label} skipped")
            return [], {"status": "missing"}
        return [], {"status": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    except Exception as e:
        return [], {"status": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    try:
        events = list(mod.detect(cache_dir, dict(opts)))
    except Exception as e:
        log(f"rules: {modname.rsplit('.', 1)[-1]}.detect raised {type(e).__name__}: {e}")
        return [], {"status": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    return events, {"status": "ok", "events": len(events)}


def _call_turns(cache_dir, opts, log):
    """turns.detect(cache_dir, opts) -> V13 event dicts."""
    return _call_detector("surveillance.fieldtest.turns", "V13", cache_dir, opts, log)


def _call_wrongway(cache_dir, opts, log):
    """wrongway.detect(cache_dir, opts) -> V4 event dicts (opts wrongway=0 switches it off)."""
    if str(opts.get("wrongway", "1")) == "0":
        return [], {"status": "off"}
    return _call_detector("surveillance.fieldtest.wrongway", "V4", cache_dir, opts, log)


def _helmet_events(cache_dir, log):
    """Events that the helmet stage (V6 no helmet) wrote to helmet/events.json, as {"events": [...]} or a bare list. The file is
    optional: absent = the helmet stage has not run. Items that are not event dicts are dropped and counted."""
    p = Path(cache_dir) / "helmet" / "events.json"
    if not p.is_file():
        return [], {"status": "absent"}
    try:
        doc = json.loads(p.read_text())
    except Exception as e:
        log(f"rules: helmet/events.json is unreadable ({type(e).__name__}: {e})")
        return [], {"status": "error", "error": f"{type(e).__name__}: {e}"}
    items = doc.get("events", []) if isinstance(doc, dict) else doc
    events = [dict(e) for e in items if isinstance(e, dict) and e.get("code")] if isinstance(items, list) else []
    info = {"status": "ok", "events": len(events)}
    n_bad = (len(items) if isinstance(items, list) else 0) - len(events)
    if n_bad:
        info["dropped"] = n_bad
    return events, info


# ============================================================ evidence pictures

def render_evidence(cache_dir, events, crossings, opts, out_dir, limit=60, log=print):
    """One picture per event (and, with opts evidence=all, per undetermined/legal crossing too): the frame at the
    crossing cropped around the vehicle, the line drawn, the vehicle's path before/after. Reads frames from the video."""
    from .video import VideoReader
    cache_dir, out_dir = Path(cache_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_meta(cache_dir)
    video = opts.get("video") or meta["video"]
    roadmarks = _read_json(opts.get("roadmarks") or cache_dir / "roadmarks" / "roadmarks.json", {})
    lines = {int(v["id"]): {d["id"]: d for d in v.get("lines", [])} for v in roadmarks.get("views", [])}
    motion = load_motion(cache_dir, opts)
    tracks = tracks_by_id(cache_dir)
    todo = []
    for i, ev in enumerate(events):
        if ev["code"] in ("V5", "V12"):
            todo.append((f"event{i:03d}_{ev['code']}_t{ev['tid']}", ev["tid"], ev["f"], ev["details"]["line"], ev["view"],
                         f"{ev['code']} {ev['cls']} conf {ev['confidence']}"))
    if opts.get("evidence") == "all":
        for i, c in enumerate(crossings):
            if c["event"] is None:
                todo.append((f"cross{i:03d}_{c['decision']}_t{c['tid']}", c["tid"], c["f"], c["line"], c["view"],
                             f"{c['decision']} {c['cls']}"))
    written = []
    with VideoReader(video) as rd:
        for name, tid, f, line_id, view, label in todo[:limit]:
            frame = rd.read_at(f)
            samples = tracks[tid]
            M = motion.row(f)[1] if motion.row(f) else np.float64([[1, 0, 0], [0, 1, 0]])
            inv = cv2.invertAffineTransform(M.astype(np.float64))
            ln = lines.get(view, {}).get(line_id)
            pts = np.float64(ln["points"]) if ln else np.zeros((0, 2))
            pts_f = (pts @ inv[:, :2].T + inv[:, 2]) if len(pts) else pts
            near = [(s[0], s[2].box) for s in samples if abs(s[0] - f) <= 60]
            box = next(b for ff, b in near if ff == f) if any(ff == f for ff, _ in near) else near[0][1]
            xs = [b[0] for _, b in near] + [b[2] for _, b in near]
            ys = [b[1] for _, b in near] + [b[3] for _, b in near]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            pad = 0.4 * max(x1 - x0, y1 - y0, 600)
            X0, X1 = int(max(x0 - pad, 0)), int(min(x1 + pad, frame.shape[1]))
            Y0, Y1 = int(max(y0 - pad, 0)), int(min(y1 + pad, frame.shape[0]))
            crop = frame[Y0:Y1, X0:X1].copy()
            sc = 900.0 / max(crop.shape[:2])
            crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            tr = lambda p: (int((p[0] - X0) * sc), int((p[1] - Y0) * sc))
            if len(pts_f) >= 2:
                cv2.polylines(crop, [np.int32([tr(p) for p in pts_f])], False, (0, 255, 255), 2, cv2.LINE_AA)
            path = [((s[2].box[0] + s[2].box[2]) / 2, s[2].box[3]) for s in samples if abs(s[0] - f) <= 60]
            if len(path) >= 2:
                cv2.polylines(crop, [np.int32([tr(p) for p in path])], False, (255, 0, 255), 2, cv2.LINE_AA)
            cv2.rectangle(crop, tr(box[:2]), tr(box[2:]), (0, 255, 0), 2)
            cv2.putText(crop, f"{label} f={f} line {line_id}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(crop, f"{label} f={f} line {line_id}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            p = out_dir / f"{name}.jpg"
            cv2.imwrite(str(p), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            written.append(str(p))
    return written


# ============================================================ stage

def _video_seconds(meta):
    fps = float(meta.get("fps") or 30.0) or 30.0
    if meta.get("n_processed") and meta.get("f1", -1) >= meta.get("f0", 0):
        return (meta["f1"] - meta["f0"] + 1) / fps
    return float(meta.get("n_frames") or 0) / fps


def rule_status(cache_dir, meta, info, events, wrongway_info, turns_info):
    """{"V4": {view: {"status": "ran" | "abstained", "reason": words, ...}}, "V5": ..., "V12": ..., "V13": ...}.

    A rule that cannot judge a view says so instead of reporting a quiet zero. Reasons, in the order they are checked: the rule
    errored or is switched off; the video is too short; the camera was moving (most frames not registered to a steady view, or this
    view lasted only seconds); too few vehicles were tracked in the view; then the rule's own needs: V5 a solid line and V12 a
    dashed line among the lines that passed vetting (paint, not shadows), V13 lanes with arrow markings, V4 a vehicle-size scale
    and a majority direction. Nothing here is a verdict about the traffic: "ran" only means the rule had what it needs."""
    cache_dir = Path(cache_dir)
    views_doc = _read_json(cache_dir / "background" / "views.json", {}) or {}
    vinfo = {int(v["id"]): v for v in views_doc.get("views", []) if isinstance(v, dict) and "id" in v}
    ww = _read_json(cache_dir / "rules" / "wrongway.json", {}) or {}
    mv = _read_json(cache_dir / "turns" / "movements.json", {}) or {}
    lines_by_view = info.get("lines_by_view", {})
    ids = {int(k) for k in list(lines_by_view) + list(ww.get("views", {})) + list((mv.get("views") or {})) + list(info.get("view_tracks", {}))}
    ids |= set(vinfo)
    ids = sorted(ids) or [0]
    video_sec = _video_seconds(meta)
    n_frames = max(1, int(meta.get("n_processed") or meta.get("n_frames") or 1))
    unreg = float(views_doc.get("n_unregistered_frames") or 0) / n_frames
    out = {c: {} for c in RULE_CODES}
    n_events = defaultdict(int)
    for e in events:
        n_events[(e.get("code"), int(e.get("view", 0) or 0))] += 1
    broken = {"V5": info.get("error"), "V12": info.get("error"),
              "V13": turns_info.get("error") if turns_info.get("status") == "error" else None,
              "V4": wrongway_info.get("error") if wrongway_info.get("status") == "error" else None}
    for v in ids:
        sec = None
        if v in vinfo and vinfo[v].get("t0") is not None and vinfo[v].get("t1") is not None:
            sec = float(vinfo[v]["t1"]) - float(vinfo[v]["t0"])
        tracks_here = info.get("view_tracks", {}).get(str(v), 0)
        lv = lines_by_view.get(str(v), {})
        common = None
        if video_sec and video_sec < MIN_VIDEO_SEC:
            common = f"video too short ({video_sec:.0f} s; at least {MIN_VIDEO_SEC:.0f} s are needed)"
        elif unreg > UNSTABLE_SHARE:
            common = f"camera moving: {100 * unreg:.0f}% of the frames could not be matched to a steady view"
        elif sec is not None and sec < MIN_VIEW_SEC and len(ids) > 1:
            common = f"camera moving: this view lasted only {sec:.1f} s before the camera moved"
        elif "view_tracks" in info and tracks_here < MIN_VIEW_TRACKS:
            common = f"too few vehicles tracked in this view ({tracks_here}; at least {MIN_VIEW_TRACKS} are needed)"
        for code in RULE_CODES:
            reason = None
            if broken[code]:
                reason = f"the rule stopped on an internal error ({broken[code]})"
            elif code == "V4" and wrongway_info.get("status") == "off":
                reason = "switched off"
            elif code == "V13" and turns_info.get("status") == "missing":
                reason = "the turn module is not installed"
            elif code in ("V5", "V12") and info.get("skipped"):
                reason = "road markings were not analysed (" + info["skipped"] + ")"
            elif common:
                reason = common
            elif code == "V4":
                wv = (ww.get("views") or {}).get(str(v))
                if wv is None:
                    reason = "no usable vehicle tracks in this view"
                elif wv.get("status") == "abstained":
                    reason = wv.get("reason")
            elif code in ("V5", "V12"):
                kind = "solid" if code == "V5" else "dashed"
                if not lv.get("trusted"):
                    found = lv.get("found", 0)
                    reason = ("no paint lines found in this view" if not found else
                              f"no paint lines found: {found} candidate lines were checked and none passed (shadow edges, kerbs, "
                              "short or crooked pieces)")
                elif not lv.get(kind):
                    reason = (f"no {kind} line among the {lv['trusted']} paint lines found"
                              + (" (a solid line is needed to judge a crossing)" if code == "V5" else
                                 " (a dashed line is needed to judge a lane change)"))
            elif code == "V13":
                lanes = ((mv.get("views") or {}).get(str(v)) or {}).get("lanes", [])
                if not lanes:
                    reason = "no lanes could be built from the paint seen in this view"
                elif not any(ln.get("allowed") for ln in lanes):
                    reason = "no arrow marking was read in any lane, so no turn can be called prohibited"
            rec = {"status": "abstained", "reason": reason} if reason else {"status": "ran", "reason": None,
                                                                              "events": n_events.get((code, v), 0)}
            out[code][str(v)] = rec
    return out


def run(cache_dir, opts, log=print):
    """Post stage. opts: roadmarks=, views=, motion= (paths; default the real stage outputs), facing=front|rear,
    evidence=1|all (write rules/evidence/*.jpg), video= (for the evidence pictures).

    Never raises on bad input: when the crossing analysis itself fails the other rules still run, V5 / V12 abstain and the error is
    in the summary."""
    cache_dir = Path(cache_dir)
    out = cache_dir / "rules"
    out.mkdir(parents=True, exist_ok=True)
    try:
        events, crossings, info = run_rules(cache_dir, opts, log)
    except Exception as e:
        log(f"rules: the lane-line analysis failed ({type(e).__name__}: {e}); V4 / V13 still run")
        events, crossings = [], []
        info = {"tracks": 0, "lines": 0, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    turn_events, turns_info = _call_turns(cache_dir, opts, log)
    wrongway_events, wrongway_info = _call_wrongway(cache_dir, opts, log)
    helmet_events, helmet_info = _helmet_events(cache_dir, log)
    events = events + turn_events + wrongway_events + helmet_events
    (out / "events.json").write_text(json.dumps({"version": 1, "events": events}, indent=1) + "\n")
    (out / "crossings.json").write_text(json.dumps({"version": 1, "crossings": crossings}, indent=1) + "\n")
    decisions = defaultdict(int)
    for c in crossings:
        decisions[c["decision"]] += 1
    summary = {"version": 1, **info, "crossings": len(crossings), "decisions": dict(decisions),
               "events": {code: sum(1 for e in events if e["code"] == code)
                          for code in BASE_CODES + tuple(sorted({e["code"] for e in events} - set(BASE_CODES)))},
               "turns": turns_info, "wrongway": wrongway_info, "helmet": helmet_info}
    try:
        meta = load_meta(cache_dir)
    except Exception:
        meta = {}
    try:
        summary["rule_status"] = rule_status(cache_dir, meta, info, events, wrongway_info, turns_info)
    except Exception as e:                 # the status is a report about the run: its own failure must not lose the run
        summary["rule_status_error"] = f"{type(e).__name__}: {e}"
    if opts.get("evidence") and not info.get("skipped"):
        try:
            summary["evidence"] = len(render_evidence(cache_dir, events, crossings, opts, out / "evidence", log=log))
        except Exception as e:
            summary["evidence_error"] = f"{type(e).__name__}: {e}"
    return summary
