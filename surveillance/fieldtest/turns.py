"""V13 "Prohibited turn": a vehicle that was established in a lane whose paint forbids a turn, then turned.

WHY IT IS DONE IN LANE TERMS. The footbridge views look down the road from far away with a long lens: the road plane is
foreshortened ~10x along the lanes (one lane width sideways is ~10x as many pixels as one lane length forwards), so the
heading of a track in the image says almost nothing (a 5 degree real drift looks like 45 degrees). Everything here is
therefore measured in a lane-aligned frame:

  s(t)   lateral lane coordinate of the road-contact point (bottom-centre of the box), in lane widths. Lane k covers
         s in [k, k+1) counting from the left; s < 0 / s > K is outside the carriageway on the left / right. It is
         read along the picture row through the point (a line of constant depth, where the lane's two lines are an
         exact lane width apart), so perspective cancels out.
  sweep  one lateral movement: between two zig-zag extremes of s (a reversal under REVERSAL_LW is jitter), cut where
         the vehicle sits aligned in the middle of a lane, laterally still, for SETTLE_S (a finished lane change; a
         pause while straddling a line is not a settle, the vehicle is still crossing). Slow creeping in a queue is
         a sweep too: nothing here depends on how fast the vehicle moves sideways.
  lane   the lane a vehicle sits in, with hysteresis (it must be HYST_LW past a boundary to count as across).

A SWEEP IS A TURN (not a lane change) when its heading is well off the lane direction (HEADING_TURN_DEG; the steepest
stretch of at least HEADING_WIN_FRAC of the sweep, in metres not pixels, see heading_deg) AND it either crosses two or
more lane boundaries without settling in between (a double lane change that ends settled needs HEADING_CUT_DEG), or
crosses at least one and leaves the carriageway or the picture on that side. Lane changes are not reported here (that
is V5 / V12); they stay in movements.json. A single boundary crossed steeply out of a lane that forbids it, with
the track ending mid-sweep, is flagged "possible_cut_in_progress" in movements.json, never an event.

V13 fires when the sweep is a turn the origin lane does not allow, the vehicle was established in that lane for
OCCUPY_MIN_S before the sweep started, and the sweep started at or beyond the lane's arrow. A track that starts in
the middle of a sweep has no established lane and is never blamed. A lane with allowed == [] never fires, and
neither does one whose `allowed` comes from traffic or a default rather than a marking (TRUSTED_SOURCES).

SPLIT TRACKS (dense traffic): fragments of one vehicle are stitched (stitch()) when one ends and the next starts
within STITCH_GAP_S, nearby in lane units, with a similar box and class group, and the pairing is unambiguous both
ways. Whatever stitching misses is merged at event level (merge_events): two events whose paths overlap in time and
space are one vehicle, the stronger one is kept.

Inputs, all optional but the cache itself (opts values are strings; each overrides the default location):
  opts["roadmarks"]  roadmarks.json   (default <cache>/roadmarks/roadmarks.json)
  opts["lanes"]      lanes.json       (default <cache>/roadrules/lanes.json; preferred over the lanes in roadmarks.json)
  opts["views"]      views.json       (default <cache>/background/views.json)
  opts["motion"]     motion.jsonl     (default <cache>/background/motion.jsonl; identity, one view, if absent)
Outputs: events from detect(); <cache>/turns/movements.json (every track's classification, for audit); pictures from
render() (<cache>/turns/overview_v<view>.jpg, evidence_<tid>_f<f>.jpg).

All coordinates are in the view's reference pixels (full resolution; identical to frame pixels for a static camera).
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .cache import load_meta, track_class, tracks_by_id

VERSION = 1

# ---- lane geometry and heading
LANE_WIDTH_M = 3.5        # one lane in metres: turns lane widths into metres for the heading (Dhaka roads are 3.3-3.7 m)
FOCAL_WIDTHS = 5.6        # focal length in image widths (~10 deg field of view, a zoomed phone on a footbridge); only
#                           sets the foreshortening r(y); an ASSUMPTION fitted to one clip (dash spacing), see heading_deg
R_DEFAULT = 0.12          # foreshortening when the lane lines give no horizon (between 0.07 far and 0.17 near here)
R_MIN, R_MAX = 0.03, 0.5  # r(y) is clipped to this: the horizon estimate is noisy near the horizon row
PARALLEL_SPREAD = 0.03    # lane edges whose direction spreads less than this (rad) have no usable vanishing point
EDGE_PX = 40              # a box this close to the picture border is leaving the picture
TRACK_PAD = 0.03          # a point may sit this fraction of a lane's length beyond its ends and still count as in it

# ---- smoothing and sweeps
SMOOTH_SIGMA_S = 0.30     # contact-point smoothing: bottom-centre jitters when a box is partly hidden
VEL_WINDOW_S = 1.0        # window of the lateral-rate regression
REVERSAL_LW = 0.20        # a lateral movement ends when s turns back by this much (box-centre jitter in a queue is below it)
V_END = 0.04              # lane widths/s: slower than this is a pause (used to find where a vehicle settles)
REFINE_LW = 0.10          # a sweep starts/ends where s has moved this far from its extreme (the departure, not the wobble)
MIN_SWEEP_LW = 0.30       # a lateral movement smaller than this is drift inside the lane
HYST_LW = 0.12            # lane membership changes only this far past the boundary
SETTLE_S = 1.0            # aligned in the middle of a lane for this long = a finished lane change
CENTRE_BAND = (0.2, 0.8)  # "aligned": the position across the lane (0 = left line, 1 = right line) is within this band
OCCUPY_MIN_S = 1.0        # established in the origin lane at least this long before the sweep (brief: about a second)
OCCUPY_FULL_S = 4.0       # occupancy at which the confidence stops growing

# ---- what counts as a turn
TURN_MIN_BOUNDARIES = 2   # boundaries crossed in one sweep (the brief's definition)
HEADING_TURN_DEG = 15.0   # real heading off the lane: a free-flow double lane change is ~7 deg, a cut across is 30+
HEADING_CUT_DEG = 30.0    # a sweep that ends settled in a lane is still a turn only if it got this far off the lane
HEADING_WIN_S = 3.0       # the heading is the steepest stretch inside the sweep at least this long and at least ...
HEADING_WIN_FRAC = 0.4    # ... this fraction of the sweep (a slow crawl before the cut would dilute the whole-sweep
#                           figure; a shorter window is dominated by the jitter of the box bottom, 3 m or more of
#                           "forward" at the far end of the picture)
MIN_WINDOW_LW = 0.6       # ... that covers at least this much sideways movement
MIN_SWEEP_S = 0.8         # a sweep faster than this is a track jump (id switch, box swap), not a vehicle
U_TURN_M = 6.0            # net movement against the flow that makes a track a u-turn
U_TURN_DEG = 120.0        # heading against the lane flow that, with a net move backwards, makes a u-turn
MIN_TRACK_S = 1.0         # shorter tracks are 'unknown'
MIN_SAMPLES = 6
STATIONARY_M = 1.5        # forward progress below this (and no sweep) = stationary, not 'straight'
NOT_VEHICLES = ("Pedestrian",)
OVERSIZE_LW = 1.3         # a box wider than this many lane widths is several vehicles merged by the detector
CLASS_GROUPS = {"Car": "car", "MPV": "car", "Pickup": "car", "Van": "car", "CNG": "small", "Easybike": "small",
                "Rickshaw": "small", "Bhotbhoti": "small", "Leguna": "small", "PowerTiller": "small",
                "Motorbike": "bike", "Bicycle": "bike", "Bus": "big", "Truck": "big"}

# ---- stitching split tracks
STITCH_GAP_S = 2.0        # a fragment resumes within this many seconds
STITCH_LAT_LW = 0.55      # and within this many lane widths of where the first one would be
STITCH_FWD_M = 8.0        # and this many metres along the lane (a queue creeps; a tracker re-finds vehicles late)
STITCH_SIZE = (0.6, 1.6)  # box width ratio of the two fragments
STITCH_AMBIGUITY = 1.5    # second-best candidate must cost this much more than the best, both ways

# ---- V13
TRUSTED_SOURCES = ("arrows", "vlm", "manual")    # lanes whose `allowed` may be enforced (traffic/default guesses never)
ARROW_SLACK = 1.0         # the sweep may start this many arrow lengths before the arrow's near end and still count
DUP_LAT_LW = 0.4          # two live tracks closer than this across the lane (median over the overlap) are one vehicle
DUP_FWD_M = 3.0           # ... and closer than this along it (a car is 4.5 m long; vehicles in a queue are >= 5 m apart)
MERGE_TIME_S = 1.5        # a fragment that resumes within this long, nearby, is the same vehicle
PATH_POINTS = 80          # path points kept per event

REQUIRED = {"turn_left": "left", "turn_right": "right", "u_turn": "u_turn"}
SEVERITY = {"unknown": 0, "straight": 1, "lane_change_left": 2, "lane_change_right": 2, "u_turn": 3,
            "turn_left": 4, "turn_right": 4}


# =============================================================================================== motion

class IdentityMotion:
    """Static camera, one view: what a cache without a background stage looks like."""

    def to_ref(self, f, xy):
        return 0, (float(xy[0]), float(xy[1]))


class FileMotion:
    """motion.jsonl reader with the behaviour of background.load_motion(): .to_ref(f, xy) -> (view, (x, y)) or
    (-1, None) while the camera moves between views. A frame missing from the file takes the previous line's
    transform (tracks are written for the same frames, so this only covers a truncated file)."""

    def __init__(self, path):
        rows = {}
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    rows[int(r["f"])] = (int(r["view"]), np.asarray(r["M"], float).reshape(2, 3))
        self.rows = rows
        self.frames = np.array(sorted(rows))

    def matrix(self, f):
        if f in self.rows:
            return self.rows[f]
        i = int(np.searchsorted(self.frames, f)) - 1
        return self.rows[int(self.frames[max(i, 0)])] if len(self.frames) else (0, np.eye(2, 3))

    def to_ref(self, f, xy):
        view, M = self.matrix(f)
        if view < 0:
            return -1, None
        x, y = float(xy[0]), float(xy[1])
        return view, (M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2])


def load_motion(cache_dir, opts):
    """opts["motion"] file > background.load_motion(cache) > <cache>/background/motion.jsonl > identity."""
    if opts.get("motion"):
        return FileMotion(opts["motion"])
    p = Path(cache_dir) / "background" / "motion.jsonl"
    if not p.exists():
        return IdentityMotion()
    try:
        from . import background
        return background.load_motion(cache_dir)
    except (ImportError, AttributeError, OSError, ValueError, KeyError):
        return FileMotion(p)          # background module missing, or views.json absent next to the motion file


def inverse_affine(motion, f, ref_pts):
    """Frame pixels of reference-pixel points at frame f (for drawing on the decoded frame). Solved from three
    forward mappings, so it works with any motion object that has to_ref()."""
    src = np.array([[0.0, 0.0], [1000.0, 0.0], [0.0, 1000.0]])
    dst = []
    for p in src:
        v, q = motion.to_ref(f, p)
        if v < 0:
            return None
        dst.append(q)
    dst = np.array(dst)
    A = np.array([[dst[1][0] - dst[0][0], dst[2][0] - dst[0][0]], [dst[1][1] - dst[0][1], dst[2][1] - dst[0][1]]]) / 1000.0
    if abs(np.linalg.det(A)) < 1e-12:
        return None
    ref_pts = np.asarray(ref_pts, float).reshape(-1, 2)
    return (np.linalg.solve(A, (ref_pts - dst[0]).T)).T


# =============================================================================================== lanes

def _clipped_centroid(poly, size):
    """Centroid of the part of a polygon inside the picture [0,W]x[0,H] (Sutherland-Hodgman); the polygon's own mean
    when nothing is inside. Lane polygons run far past the picture edge in perspective, which skews a plain mean."""
    pts = [tuple(p) for p in poly]
    W, H = size
    for axis, lim, keep_less in ((0, 0.0, False), (0, float(W), True), (1, 0.0, False), (1, float(H), True)):
        out = []
        for i, p in enumerate(pts):
            q = pts[i - 1]
            pin = (p[axis] <= lim) if keep_less else (p[axis] >= lim)
            qin = (q[axis] <= lim) if keep_less else (q[axis] >= lim)
            if pin != qin:
                a = (lim - q[axis]) / (p[axis] - q[axis])
                out.append((q[0] + a * (p[0] - q[0]), q[1] + a * (p[1] - q[1])))
            if pin:
                out.append(p)
        pts = out
        if not pts:
            return np.asarray(poly, float).mean(0)
    return np.asarray(pts, float).mean(0)


def _lateral(d):
    """Direction the position across a lane is read along, pointing to the right of travel direction d. A row of the
    picture is a line of constant depth for a camera with no roll, and along it the two lines of a lane are an exact
    lane width apart whatever the perspective: so rows, unless the lane itself runs close to horizontal in the
    picture (then the perpendicular). Reading across the fan-tilted perpendicular instead cuts the two lines at
    different depths and lets sideways movement leak into 'forward'."""
    right = np.array([-d[1], d[0]])
    h = np.array([1.0, 0.0])
    if abs(float(d @ h)) < 0.8:
        return h if float(h @ right) > 0 else -h
    return right


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


class Lane:
    """One lane polygon plus what is known about it. The polygon's long edges are the lane's lines."""

    def __init__(self, d):
        self.id = str(d["id"])
        self.poly = np.asarray(d["polygon"], float).reshape(-1, 2)
        self.allowed = [str(a) for a in (d.get("allowed") or [])]
        self.source = str(d.get("source") or "default")
        self.confidence = float(d.get("confidence", 0.9 if self.source in TRUSTED_SOURCES else 0.4))
        self.evidence = list(d.get("evidence") or [])
        self.arrow_polys = [np.asarray(p, float).reshape(-1, 2) for p in (d.get("arrow_polygons") or [])]
        self.edges = np.stack([self.poly, np.roll(self.poly, -1, axis=0)], 1)         # (E, 2 ends, 2)
        # lane direction = mean direction of the two longest edges (the lane's lines); a principal-axis fit would be
        # pulled off by the fan shape of a wide lane seen in perspective
        e = self.edges[:, 1] - self.edges[:, 0]
        long2 = np.argsort(-np.linalg.norm(e, axis=1))[:2]
        self.long_edges = self.edges[long2]
        u = e[long2] / np.linalg.norm(e[long2], axis=1, keepdims=True)
        u = np.where((u @ u[0])[:, None] < 0, -u, u)
        ax = u.mean(0)
        self.axis = ax / np.linalg.norm(ax)
        self.d = self.axis            # forward unit vector, set by LaneModel once the flow direction is known
        self.n = np.array([-self.axis[1], self.axis[0]])

    def orient(self, g):
        self.d = self.axis if float(self.axis @ g) >= 0 else -self.axis
        self.n = _lateral(self.d)
        a = self.poly @ self.d
        self.a_min, self.a_max = float(a.min()), float(a.max())

    def transversal(self, P):
        """Cross the lane through each point P (N,2) along the lane's right-hand normal. Returns frac (position
        across: 0 at the left line, 1 at the right line, unclamped), width_px, local forward direction (N,2), valid."""
        N = len(P)
        A, B = self.edges[:, 0], self.edges[:, 1]
        e = B - A
        den = _cross(self.n[None, :], e)                                                  # (E,)
        w = A[None, :, :] - P[:, None, :]                                                 # (N, E, 2)
        ok_den = np.abs(den) > 1e-9 * (np.linalg.norm(e, axis=1) + 1e-12)
        den_safe = np.where(ok_den, den, 1.0)
        t = _cross(w, e[None, :, :]) / den_safe[None, :]
        u = _cross(w, self.n[None, None, :]) / den_safe[None, :]
        valid_e = ok_den[None, :] & (u >= -1e-6) & (u <= 1 + 1e-6)
        t_lo = np.where(valid_e, t, np.inf).min(1)
        t_hi = np.where(valid_e, t, -np.inf).max(1)
        lo_i = np.where(valid_e, t, np.inf).argmin(1)
        hi_i = np.where(valid_e, t, -np.inf).argmax(1)
        span = t_hi - t_lo
        valid = np.isfinite(t_lo) & np.isfinite(t_hi) & (span > 1e-6)
        a = P @ self.d
        pad = TRACK_PAD * (self.a_max - self.a_min)
        valid &= (a >= self.a_min - pad) & (a <= self.a_max + pad)
        span = np.where(valid, span, 1.0)
        frac = np.where(valid, -t_lo / span, np.nan)
        e_lo, e_hi = e[lo_i], e[hi_i]
        e_lo = np.where((e_lo @ self.d)[:, None] < 0, -e_lo, e_lo)
        e_hi = np.where((e_hi @ self.d)[:, None] < 0, -e_hi, e_hi)
        c = np.clip(np.nan_to_num(frac), 0, 1)[:, None]
        dl = (1 - c) * e_lo / (np.linalg.norm(e_lo, axis=1, keepdims=True) + 1e-12) + \
            c * e_hi / (np.linalg.norm(e_hi, axis=1, keepdims=True) + 1e-12)
        dl = dl / (np.linalg.norm(dl, axis=1, keepdims=True) + 1e-12)
        return frac, np.where(valid, span, np.nan), dl, valid

    def arrow_near_end(self):
        """(projection on the lane axis of the near (upstream) end of the first arrow traffic meets, arrow length) or
        None. The first arrow a driver sees is the one with the smallest projection on the forward axis."""
        if not self.arrow_polys:
            return None
        ends = [(float((p @ self.d).min()), float((p @ self.d).max() - (p @ self.d).min())) for p in self.arrow_polys]
        return min(ends)


class LaneModel:
    """The lanes of one view, ordered left to right, with the lateral coordinate s and the foreshortening r(y)."""

    def __init__(self, view_id, lane_dicts, size, forward=None, arrow_polys=None):
        self.view = view_id
        self.size = size                                    # (width, height) of the reference picture
        lanes = [Lane(d) for d in lane_dicts if d.get("polygon") and len(d["polygon"]) >= 3]
        self.ok = bool(lanes)
        if not lanes:
            self.lanes, self.K = [], 0
            return
        ax = [ln.axis if ln.axis[1] <= 0 else -ln.axis for ln in lanes]             # same hemisphere (pointing up)
        g = np.mean(ax, axis=0)
        g = g / np.linalg.norm(g)
        self.up = g
        self.forward = np.asarray(forward, float) if forward is not None else g
        self.forward = self.forward / np.linalg.norm(self.forward)
        for ln in lanes:
            ln.orient(self.forward)
        nrm = _lateral(self.forward)
        order = np.argsort([float(_clipped_centroid(ln.poly, size) @ nrm) for ln in lanes])
        self.lanes = [lanes[i] for i in order]
        self.K = len(self.lanes)
        self.normal = nrm
        self.horizon_y = self._horizon()

    @classmethod
    def build(cls, view_id, lane_dicts, size, traces=None):
        """Orient the model by the dominant flow of the tracks (the way most movement goes along the lanes)."""
        m = cls(view_id, lane_dicts, size)
        if m.ok and traces:
            tot = 0.0
            for tr in traces:
                if len(tr["x"]) > 2:
                    d = np.array([tr["x"][-1] - tr["x"][0], tr["y"][-1] - tr["y"][0]])
                    tot += float(d @ m.up) * min(1.0, np.linalg.norm(d) / 200.0)
            if tot < 0:
                m = cls(view_id, lane_dicts, size, forward=-m.up)
        return m

    def _horizon(self):
        """Row of the horizon from the vanishing point of the lanes' long edges (least squares), or None."""
        lines = []
        for ln in self.lanes:
            for a, b in ln.long_edges:
                e = b - a
                L = np.linalg.norm(e)
                if L > 0:
                    lines.append((a, e / L, L))
        if len(lines) < 2:
            return None
        angs = np.array([math.atan2(d[1], d[0]) for _, d, _ in lines])
        angs = np.where(angs < 0, angs + math.pi, angs)
        ref = angs[0]
        dev = np.angle(np.exp(2j * (angs - ref))) / 2
        if dev.max() - dev.min() < PARALLEL_SPREAD:
            return None
        M, b = np.zeros((2, 2)), np.zeros(2)
        for a, d, L in lines:
            P = np.eye(2) - np.outer(d, d)
            M += L * P
            b += L * P @ a
        if abs(np.linalg.det(M)) < 1e-9 * max(1.0, np.trace(M) ** 2) * 1e-6:
            return None
        vp = np.linalg.solve(M, b)
        top = min(float(ln.poly[:, 1].min()) for ln in self.lanes)
        return float(vp[1]) if vp[1] < top else None

    def r(self, y):
        """Foreshortening at image row y: metres-per-pixel along the lane over metres-per-pixel across it,
        inverted, i.e. longitudinal px per metre / lateral px per metre. r = (y - horizon) / focal for a camera with
        no roll over a flat road; a constant when the lines give no horizon."""
        y = np.asarray(y, float)
        if self.horizon_y is None:
            return np.full(y.shape, R_DEFAULT)
        return np.clip((y - self.horizon_y) / (FOCAL_WIDTHS * self.size[0]), R_MIN, R_MAX)

    def locate(self, P, with_normal=False):
        """For points (N,2): s (lateral lane coordinate), width_px of the lane there, local forward direction (N,2)
        and, with with_normal=True, the direction s was measured along (the lane's right-hand normal). NaN where no
        lane's span covers the point."""
        P = np.asarray(P, float).reshape(-1, 2)
        N = len(P)
        s = np.full(N, np.nan)
        wpx = np.full(N, np.nan)
        dl = np.tile(self.forward, (N, 1))
        nl = np.tile(self.normal, (N, 1))
        best = np.full(N, np.inf)
        for k, ln in enumerate(self.lanes):
            frac, width, d, valid = ln.transversal(P)
            fr = np.nan_to_num(frac)
            dist = np.where(valid, np.where(fr < 0, -fr, np.where(fr >= 1, fr - 1, 0.0)), np.inf)
            better = dist < best
            best = np.where(better, dist, best)
            s = np.where(better, k + fr, s)
            wpx = np.where(better, width, wpx)
            dl = np.where(better[:, None], d, dl)
            nl = np.where(better[:, None], ln.n[None, :], nl)
        return (s, wpx, dl, nl) if with_normal else (s, wpx, dl)

    def lane_at(self, k):
        return self.lanes[k] if 0 <= k < self.K else None

    def forward_m(self, dP, y, wpx, d=None, n=None):
        """Metres of travel along the lane for a pixel displacement dP (2,) at row y where one lane is wpx wide
        (measured across the lane); d = the lane's forward direction there (default: the road's mean direction).
        With n (the direction the lateral coordinate is measured along) dP is split as a*d + b*n and a is used, so
        sideways movement in a fan of converging lanes does not leak into 'forward'."""
        r = float(self.r(y))
        d = self.forward if d is None else d
        if n is not None:
            den = float(d[0] * n[1] - d[1] * n[0])
            a = float(dP[0] * n[1] - dP[1] * n[0]) / den if abs(den) > 0.2 else float(dP @ d)
        else:
            a = float(dP @ d)
        return a * LANE_WIDTH_M / max(r * wpx, 1e-6)


def lanes_from_files(cache_dir, opts):
    """{view_id: [lane dict, ...]} with arrow polygons attached. Order of trust: opts["lanes"], then
    <cache>/roadrules/lanes.json (the refined `allowed`), then the lanes of roadmarks.json. Markings (for the arrow
    positions) always come from roadmarks.json when it exists."""
    cache_dir = Path(cache_dir)
    rm_path = Path(opts["roadmarks"]) if opts.get("roadmarks") else cache_dir / "roadmarks" / "roadmarks.json"
    rm = json.loads(rm_path.read_text()) if rm_path.exists() else {"views": []}
    lanes_path = Path(opts["lanes"]) if opts.get("lanes") else cache_dir / "roadrules" / "lanes.json"
    used = rm_path
    src = rm
    if lanes_path.exists():
        src, used = json.loads(lanes_path.read_text()), lanes_path
    marks = {v["id"]: {m["id"]: m for m in v.get("markings", [])} for v in rm.get("views", [])}
    out = {}
    for v in src.get("views", []):
        lanes = []
        for ln in v.get("lanes", []):
            ln = dict(ln)
            if not ln.get("arrow_polygons"):
                ln["arrow_polygons"] = [marks.get(v["id"], {})[e]["polygon"] for e in ln.get("evidence", [])
                                        if e in marks.get(v["id"], {}) and marks[v["id"]][e].get("kind") == "arrow"
                                        and marks[v["id"]][e].get("polygon")]
            lanes.append(ln)
        out[v["id"]] = lanes
    return out, str(used)


def virtual_lines_from(cache_dir, opts):
    """{view_id: [virtual boundary dicts]} from lanes.json (roadrules), for pictures and the audit. Virtual lines only
    exist to bound lanes; they are never paint."""
    p = Path(opts["lanes"]) if opts.get("lanes") else Path(cache_dir) / "roadrules" / "lanes.json"
    if not p.exists():
        return {}
    return {v["id"]: v.get("virtual_lines", []) for v in json.loads(p.read_text()).get("views", [])}


# =============================================================================================== traces

def _smooth(t, x, sigma):
    """Gaussian smoothing on the (irregular) sample times; ends handled by normalising the weights."""
    out = np.empty_like(x)
    for i in range(len(t)):
        w = np.exp(-0.5 * ((t - t[i]) / sigma) ** 2)
        out[i] = (w[:, None] * x).sum(0) / w.sum() if x.ndim > 1 else (w * x).sum() / w.sum()
    return out


def _slope(t, y, win):
    """Least-squares slope of y(t) in a window of +-win/2 seconds around each sample."""
    v = np.zeros(len(t))
    for i in range(len(t)):
        m = np.abs(t - t[i]) <= win / 2
        if m.sum() >= 3:
            tt, yy = t[m] - t[m].mean(), y[m]
            den = float((tt * tt).sum())
            v[i] = float((tt * (yy - yy.mean())).sum() / den) if den > 1e-9 else 0.0
    return v


def build_traces(cache_dir, motion, meta, opts):
    """Per (tid, view) arrays of the road-contact point in reference pixels, plus what stitching and the event need.
    Samples taken while the camera moves between views are dropped."""
    tracks = tracks_by_id(cache_dir)
    W, H = meta["width"], meta["height"]
    traces = []
    for tid, samples in tracks.items():
        cls = track_class(samples)
        by_view = defaultdict(list)
        for f, t, o in samples:
            x1, y1, x2, y2 = o.box
            v, p = motion.to_ref(f, ((x1 + x2) / 2, y2))
            if v < 0:
                continue
            by_view[v].append((f, t, p[0], p[1], x2 - x1, y2 - y1, x1, y1, x2, y2))
        for v, rows in by_view.items():
            a = np.array(rows, float)
            traces.append({"tid": tid, "cls": cls, "view": v, "f": a[:, 0].astype(int), "t": a[:, 1], "x": a[:, 2],
                           "y": a[:, 3], "w": a[:, 4], "h": a[:, 5], "box": a[:, 6:10], "W": W, "H": H})
    return traces


def analyse_trace(tr, model):
    """Lane coordinates, lane membership (hysteresis) and sweeps of one trace. Adds keys to a copy of `tr`."""
    t = tr["t"]
    P = np.stack([tr["x"], tr["y"]], 1)
    Ps = _smooth(t, P, SMOOTH_SIGMA_S) if len(t) > 1 else P
    s, wpx, dl, nl = model.locate(Ps, with_normal=True)
    ok = np.isfinite(s)
    out = dict(tr)
    out.update({"Ps": Ps, "s": s, "wpx": wpx, "dloc": dl, "nloc": nl, "inside": ok})
    if ok.sum() < 3:
        out["v"] = np.zeros(len(t))
        out["lane"] = np.full(len(t), -999)
        return out
    # fill gaps outside the lane span by the nearest valid value so the rate and sweeps stay defined
    idx = np.where(ok)[0]
    s_f = np.interp(np.arange(len(t)), idx, s[idx])
    out["s_f"] = s_f
    out["v"] = _slope(t, s_f, VEL_WINDOW_S)
    out["lane"] = _hysteresis_lane(s_f)
    return out


def _hysteresis_lane(s):
    """Lane index per sample (floor of s) that only changes HYST_LW beyond the boundary."""
    lane = np.empty(len(s), int)
    cur = int(math.floor(s[0]))
    for i, v in enumerate(s):
        if v >= cur + 1 + HYST_LW or v < cur - HYST_LW:
            cur = int(math.floor(v))
        lane[i] = cur
    return lane


def _pivots(s):
    """Indices where s changes direction by at least REVERSAL_LW (zig-zag extremes), plus both ends."""
    n = len(s)
    piv, trend, lo, hi = [0], 0, 0, 0
    for i in range(1, n):
        if s[i] > s[hi]:
            hi = i
        if s[i] < s[lo]:
            lo = i
        if trend >= 0 and s[hi] - s[i] >= REVERSAL_LW:
            piv.append(hi)
            trend, lo, hi = -1, i, i
        elif trend <= 0 and s[i] - s[lo] >= REVERSAL_LW:
            piv.append(lo)
            trend, lo, hi = 1, i, i
    piv.append(n - 1)
    out = [piv[0]]
    for p in piv[1:]:
        if p > out[-1]:
            out.append(p)
    return out


def find_sweeps(t, s, v):
    """[(i0, i1, sign)]: lateral movements. Between two zig-zag extremes s moves one way (a reversal of up to
    REVERSAL_LW is jitter); a run is cut where the vehicle is aligned in the middle of a lane and laterally still
    for SETTLE_S (it has finished a lane change); the ends are moved to where s has left / reached its extreme by
    REFINE_LW (so the start is the departure, not a wobble before it); runs under MIN_SWEEP_LW are drift.
    A pause while straddling a line is not a settle: the vehicle is still crossing."""
    n = len(t)
    if n < 3:
        return []
    out = []
    piv = _pivots(s)
    for a, b in zip(piv[:-1], piv[1:]):
        sg = 1 if s[b] >= s[a] else -1
        pieces = [(a, b)]
        calm = np.array([abs(v[i]) < V_END and CENTRE_BAND[0] <= (s[i] % 1.0) <= CENTRE_BAND[1] for i in range(a, b + 1)])
        # split at settle pauses
        cuts, i = [], 0
        while i < len(calm):
            if calm[i]:
                j = i
                while j + 1 < len(calm) and calm[j + 1]:
                    j += 1
                if t[a + j] - t[a + i] >= SETTLE_S:
                    cuts.append((a + i, a + j))
                i = j + 1
            else:
                i += 1
        if cuts:
            pieces, prev = [], a
            for c0, c1 in cuts:
                pieces.append((prev, c0))
                prev = c1
            pieces.append((prev, b))
        for p0, p1 in pieces:
            if p1 - p0 < 2:
                continue
            i0, i1 = p0, p1
            while i0 < p1 and (s[i0 + 1] - s[p0]) * sg < REFINE_LW and (s[p1] - s[i0 + 1]) * sg >= 0:
                i0 += 1
            while i1 > i0 and (s[p1] - s[i1 - 1]) * sg < REFINE_LW:
                i1 -= 1
            if (s[i1] - s[i0]) * sg >= MIN_SWEEP_LW:
                out.append((i0, i1, sg))
    return out


def heading_deg(model, tr, i0, i1):
    """Angle between the vehicle's real motion over [i0, i1] and the lane direction, in metres: lateral = lane
    widths crossed x LANE_WIDTH_M (read straight from s, no perspective); forward = the along-lane pixel displacement
    divided by the foreshortening r(y) at that row. r(y) comes from the horizon of the lane lines and an assumed focal
    length (FOCAL_WIDTHS), so the angle is good to a factor of ~2 and is used as a loose gate, never as the decision."""
    s = tr["s_f"]
    lat_m = abs(s[i1] - s[i0]) * LANE_WIDTH_M
    mid = (i0 + i1) // 2
    dP = tr["Ps"][i1] - tr["Ps"][i0]
    w = tr["wpx"][mid] if np.isfinite(tr["wpx"][mid]) else float(np.nanmedian(tr["wpx"]))
    fwd = model.forward_m(dP, tr["Ps"][mid][1], w, tr["dloc"][mid], tr["nloc"][mid])
    return math.degrees(math.atan2(lat_m, fwd)), fwd, lat_m


def heading_peak(model, tr, i0, i1):
    """The largest heading over any stretch of max(HEADING_WIN_S, HEADING_WIN_FRAC x the sweep) seconds inside
    [i0, i1] that moves sideways by at least MIN_WINDOW_LW (the whole sweep when it is shorter than that). Returns
    (degrees, whole-sweep degrees)."""
    t, s = tr["t"], tr["s_f"]
    whole = heading_deg(model, tr, i0, i1)[0]
    win = max(HEADING_WIN_S, HEADING_WIN_FRAC * (t[i1] - t[i0]))
    if t[i1] - t[i0] <= win * 1.05:
        return whole, whole
    best = 0.0
    for a in range(i0, i1, 2):
        b = a + 1
        while b < i1 and t[b] - t[a] < win:
            b += 1
        if t[b] - t[a] < win * 0.9:
            break
        if abs(s[b] - s[a]) >= MIN_WINDOW_LW:
            best = max(best, heading_deg(model, tr, a, b)[0])
    return (best if best > 0 else whole), whole


def _edge_touch(tr, i):
    x1, y1, x2, y2 = tr["box"][i]
    return {"left": x1 <= EDGE_PX, "top": y1 <= EDGE_PX, "right": x2 >= tr["W"] - EDGE_PX,
            "bottom": y2 >= tr["H"] - EDGE_PX}


def classify(tr, model):
    """The movement of one analysed trace and the evidence behind it (the dict that goes to movements.json)."""
    t, K = tr["t"], model.K
    res = {"tid": tr["tid"], "cls": tr["cls"], "view": tr["view"], "tids": tr.get("tids", [tr["tid"]]),
           "f0": int(tr["f"][0]), "f1": int(tr["f"][-1]), "t0": round(float(t[0]), 3), "t1": round(float(t[-1]), 3),
           "n": int(len(t)), "movement": "unknown", "reason": None, "sweeps": [], "lanes": [], "confidence": 0.0}
    dur = float(t[-1] - t[0])
    if tr["cls"] in NOT_VEHICLES:
        res["reason"] = "not_a_vehicle"
        return res
    if len(t) < MIN_SAMPLES or dur < MIN_TRACK_S:
        res["reason"] = "too_short"
        return res
    if tr["inside"].sum() < max(3, 0.5 * len(t)):
        res["reason"] = "mostly_outside_lanes"
        return res
    ok = np.isfinite(tr["wpx"])
    if ok.any() and float(np.median(tr["w"][ok] / tr["wpx"][ok])) > OVERSIZE_LW:
        res["reason"] = "oversize_box"           # one box over several vehicles: its centre means nothing
        return res
    s, v, lane = tr["s_f"], tr["v"], tr["lane"]
    # lane occupancy over time
    runs, a = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or lane[i] != lane[a]:
            k = int(lane[a])
            name = model.lanes[k].id if 0 <= k < K else ("off_left" if k < 0 else "off_right")
            runs.append({"lane": name, "t0": round(float(t[a]), 3), "t1": round(float(t[i - 1]), 3)})
            a = i
    res["lanes"] = runs
    sweeps = []
    last = len(t) - 1
    for i0, i1, sg in find_sweeps(t, s, v):
        k0, k1 = int(lane[i0]), int(lane[i1])
        crossed = abs(k1 - k0)
        direction = "left" if sg < 0 else "right"
        # established in the lane before the sweep: time back to the last lane change or the track start
        j = i0
        while j > 0 and lane[j - 1] == k0:
            j -= 1
        occupied = float(t[i0] - t[j])
        # what happened after
        after = float(t[last] - t[i1])
        settled = False
        if after >= SETTLE_S:
            m = (t > t[i1]) & (t <= t[i1] + SETTLE_S)
            settled = bool(m.any() and np.all(np.abs(v[m]) < 2 * V_END) and np.all(lane[m] == k1))
        offroad = k1 < 0 or k1 >= K
        touch = _edge_touch(tr, i1) if i1 == last or after < 0.5 else {}
        edge_left = bool(touch) and (touch["left"] or touch["top"]) and direction == "left"
        edge_right = bool(touch) and (touch["right"]) and direction == "right"
        leaves = offroad or edge_left or edge_right
        if t[i1] - t[i0] < MIN_SWEEP_S:
            continue                                   # a jump of the track, not a manoeuvre
        hd_whole, fwd_m, lat_m = heading_deg(model, tr, i0, i1)
        hd, _ = heading_peak(model, tr, i0, i1)
        # the lane the vehicle was in when the sweep began, and where it left it (first boundary crossing)
        i_leave = i0
        for q in range(i0, i1 + 1):
            if lane[q] != k0:
                i_leave = q
                break
        else:
            i_leave = i1
        end = "offroad" if offroad else ("edge" if (edge_left or edge_right) else ("settled" if settled else
                                                                                  ("ended" if i1 == last else "continues")))
        # a double lane change that ends aligned in a lane is a lane change unless it went far off the lane
        multi = crossed >= TURN_MIN_BOUNDARIES and (end != "settled" or hd >= HEADING_CUT_DEG)
        if hd >= HEADING_TURN_DEG and (multi or (crossed >= 1 and leaves)):
            kind = f"turn_{direction}"
        elif crossed >= 1:
            kind = f"lane_change_{direction}"
        else:
            continue
        sweeps.append({"kind": kind, "dir": direction, "i0": int(i0), "i1": int(i1), "t0": round(float(t[i0]), 3),
                       "t1": round(float(t[i1]), 3), "s0": round(float(s[i0]), 3), "s1": round(float(s[i1]), 3),
                       "boundaries": int(crossed), "heading_deg": round(hd, 1), "heading_whole_deg": round(hd_whole, 1),
                       "forward_m": round(fwd_m, 2),
                       "lateral_m": round(lat_m, 2), "origin_k": k0, "origin_lane": model.lanes[k0].id if 0 <= k0 < K
                       else None, "end_k": k1, "occupied_s": round(occupied, 2), "end": end, "after_s": round(after, 2),
                       "exit_side": (direction if leaves else None), "i_leave": int(i_leave)})
    res["sweeps"] = sweeps
    # whole-track forward progress and u-turn
    P = tr["Ps"]
    w_med = float(np.nanmedian(tr["wpx"]))
    fwd_total = model.forward_m(P[-1] - P[0], float(P[:, 1].mean()), w_med, np.median(tr["dloc"], axis=0),
                                np.median(tr["nloc"], axis=0))
    res["forward_m"] = round(fwd_total, 2)
    if fwd_total < -U_TURN_M:
        # against the flow: a u-turn only if a sideways sweep turned the vehicle round; otherwise it is reversing or
        # driving the wrong way, which this stage does not judge
        if any(w["heading_deg"] >= U_TURN_DEG for w in sweeps):
            res["movement"], res["reason"] = "u_turn", "net movement against the flow after a sideways sweep"
            res["confidence"] = round(min(1.0, 0.4 + 0.1 * (-fwd_total - U_TURN_M)), 2)
        else:
            res["reason"] = "against_flow"
        return res
    if sweeps:
        best = max(sweeps, key=lambda w: (SEVERITY[w["kind"]], w["boundaries"], w["heading_deg"]))
        res["movement"] = best["kind"]
        res["reason"] = f"{best['boundaries']} boundar{'y' if best['boundaries'] == 1 else 'ies'} crossed " \
                        f"{best['dir']}, heading {best['heading_deg']:.0f} deg, {best['end']}"
        res["confidence"] = round(min(0.95, 0.35 + 0.15 * best["boundaries"] + min(0.3, best["after_s"] / 10)), 2)
        return res
    if abs(fwd_total) < STATIONARY_M:
        res["reason"] = "stationary"
        return res
    res["movement"], res["reason"] = "straight", "stayed in its lane"
    res["confidence"] = round(min(0.95, 0.4 + dur / 10), 2)
    return res


# =============================================================================================== stitching

def _group(cls):
    return CLASS_GROUPS.get(cls, cls)


def stitch(traces, models):
    """Join fragments of one vehicle. Returns the list of traces with fragments concatenated (key "tids" lists the
    original ids; "tid" is the first fragment's). Only unambiguous, mutually best pairs are joined."""
    by_view = defaultdict(list)
    for i, tr in enumerate(traces):
        by_view[tr["view"]].append(i)
    parent = list(range(len(traces)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for view, ids in by_view.items():
        model = models.get(view)
        if model is None or not model.ok:
            continue
        ends, starts = {}, {}
        for i in ids:
            tr = traces[i]
            if len(tr["t"]) < 3:
                continue
            k = min(5, len(tr["t"]))
            for key, sl in (("end", slice(-k, None)), ("start", slice(0, k))):
                p = np.array([np.median(tr["x"][sl]), np.median(tr["y"][sl])])
                s, wpx, _ = model.locate(p)
                if not np.isfinite(s[0]):
                    break
                (ends if key == "end" else starts)[i] = (p, float(s[0]), float(wpx[0]),
                                                         float(np.median(tr["w"][sl])))
        cand = defaultdict(list)
        for a, (pa, sa, wa, bwa) in ends.items():
            ta = traces[a]
            tail = ta["t"] >= ta["t"][-1] - 1.0
            vs = 0.0
            if tail.sum() >= 3 and np.isfinite(ta.get("s_slope", np.nan)):
                vs = ta["s_slope"]
            for b, (pb, sb, wb, bwb) in starts.items():
                if a == b:
                    continue
                tb = traces[b]
                dt = float(tb["t"][0] - ta["t"][-1])
                if not (0 < dt <= STITCH_GAP_S):
                    continue
                if _group(ta["cls"]) != _group(tb["cls"]) or not (STITCH_SIZE[0] <= bwb / max(bwa, 1) <= STITCH_SIZE[1]):
                    continue
                lat = abs(sb - (sa + vs * dt))
                fwd = abs(model.forward_m(pb - pa, 0.5 * (pa[1] + pb[1]), 0.5 * (wa + wb)))
                if lat > STITCH_LAT_LW or fwd > STITCH_FWD_M:
                    continue
                cost = math.hypot(lat / STITCH_LAT_LW, fwd / STITCH_FWD_M) + 0.3 * dt / STITCH_GAP_S
                cand[a].append((cost, b))
        best_out = {a: sorted(c)[:2] for a, c in cand.items()}
        into = defaultdict(list)
        for a, c in cand.items():
            for cost, b in c:
                into[b].append((cost, a))
        for a, c in best_out.items():
            cost, b = c[0]
            if len(c) > 1 and c[1][0] < STITCH_AMBIGUITY * cost:
                continue
            rev = sorted(into[b])
            if rev[0][1] != a or (len(rev) > 1 and rev[1][0] < STITCH_AMBIGUITY * rev[0][0]):
                continue
            parent[find(b)] = find(a)
    groups = defaultdict(list)
    for i in range(len(traces)):
        groups[find(i)].append(i)
    out = []
    for g in groups.values():
        g.sort(key=lambda i: traces[i]["t"][0])
        if len(g) == 1:
            tr = dict(traces[g[0]])
            tr["tids"] = [tr["tid"]]
            out.append(tr)
            continue
        parts = [traces[i] for i in g]
        merged = {k: np.concatenate([p[k] for p in parts]) for k in ("f", "t", "x", "y", "w", "h", "box")}
        o = np.argsort(merged["t"], kind="stable")
        merged = {k: v[o] for k, v in merged.items()}
        votes = defaultdict(int)
        for p in parts:
            votes[p["cls"]] += len(p["t"])
        merged.update({"tid": parts[0]["tid"], "cls": max(votes, key=lambda c: (votes[c], c)),
                       "view": parts[0]["view"], "W": parts[0]["W"], "H": parts[0]["H"],
                       "tids": [p["tid"] for p in parts]})
        out.append(merged)
    return out


# =============================================================================================== analysis

def analyse(cache_dir, opts=None):
    """Everything up to the per-track movement: {"models", "traces" (analysed), "movements" (list of dicts),
    "lane_source", "meta"}. Independent of any lane's `allowed`, so roadrules can call it before the rules exist."""
    opts = dict(opts or {})
    cache_dir = Path(cache_dir)
    meta = load_meta(cache_dir)
    motion = load_motion(cache_dir, opts)
    lanes_by_view, lane_source = lanes_from_files(cache_dir, opts)
    raw = build_traces(cache_dir, motion, meta, opts)
    size = (meta["width"], meta["height"])
    models = {}
    for v, lanes in lanes_by_view.items():
        models[v] = LaneModel.build(v, lanes, size, [tr for tr in raw if tr["view"] == v and len(tr["t"]) > 5])
    # per-trace lateral rate at the end, needed to predict where a fragment resumes
    for tr in raw:
        m = models.get(tr["view"])
        if m is None or not m.ok or len(tr["t"]) < 4:
            continue
        s, _, _ = m.locate(np.stack([tr["x"], tr["y"]], 1))
        ok = np.isfinite(s)
        tail = ok & (tr["t"] >= tr["t"][-1] - 1.0)
        if tail.sum() >= 3:
            tt = tr["t"][tail] - tr["t"][tail].mean()
            tr["s_slope"] = float((tt * (s[tail] - s[tail].mean())).sum() / max((tt * tt).sum(), 1e-9))
    traces = stitch(raw, models)
    analysed, movements = [], []
    for tr in traces:
        m = models.get(tr["view"])
        if m is None or not m.ok:
            res = {"tid": tr["tid"], "cls": tr["cls"], "view": tr["view"], "tids": tr.get("tids", [tr["tid"]]),
                   "f0": int(tr["f"][0]), "f1": int(tr["f"][-1]), "t0": round(float(tr["t"][0]), 3),
                   "t1": round(float(tr["t"][-1]), 3), "n": int(len(tr["t"])), "movement": "unknown",
                   "reason": "no_lane_model_for_view", "sweeps": [], "lanes": [], "confidence": 0.0}
            movements.append(res)
            continue
        a = analyse_trace(tr, m)
        res = classify(a, m)
        analysed.append(a)
        movements.append(res)
    return {"models": models, "traces": analysed, "movements": movements, "lane_source": lane_source, "meta": meta,
            "motion": motion, "virtual_lines": virtual_lines_from(cache_dir, opts)}


# =============================================================================================== V13

def _trace_for(analysis, mv):
    for a in analysis["traces"]:
        if a["tid"] == mv["tid"] and a["view"] == mv["view"] and a["f"][0] == mv["f0"]:
            return a
    return None


def _confidence(sw, tr, lane):
    occ = 0.4 + 0.6 * min(1.0, max(0.0, (sw["occupied_s"] - OCCUPY_MIN_S) / (OCCUPY_FULL_S - OCCUPY_MIN_S)))
    comp = {"offroad": 1.0, "edge": 0.95, "settled": 0.8, "continues": 0.75, "ended": 0.6}.get(sw["end"], 0.6)
    head = 0.4 + 0.6 * min(1.0, max(0.0, (sw["heading_deg"] - 10.0) / 30.0))
    bound = {1: 0.75, 2: 0.9}.get(sw["boundaries"], 1.0)
    length = min(1.0, max(0.3, (tr["t"][-1] - tr["t"][0]) / 6.0)) ** 0.5
    lane_c = 0.7 + 0.3 * min(1.0, lane.confidence)
    c = (occ ** 0.3) * (comp ** 0.3) * (head ** 0.2) * (bound ** 0.2) * length ** 0.2 * (lane_c ** 0.1)
    return round(float(min(0.99, c)), 3)


def _partial_cut(mv, tr, model):
    """Why-text for a track that may be the START of a prohibited cut but is not enough to call one: a single lane
    boundary crossed away from a lane that forbids that turn, off the lane direction (HEADING_TURN_DEG), and still moving sideways when
    the track ended (the clip or the track stops before the vehicle crosses the second line or leaves). Not an event:
    an ordinary lane change looks the same until the second line."""
    for w in mv["sweeps"]:
        if not w["kind"].startswith("lane_change") or w["end"] not in ("continues", "ended"):
            continue
        lane = model.lane_at(w["origin_k"])
        need = "left" if w["dir"] == "left" else "right"
        if lane is None or not lane.allowed or lane.source not in TRUSTED_SOURCES or need in lane.allowed:
            continue
        if w["occupied_s"] < OCCUPY_MIN_S or w["heading_deg"] < HEADING_TURN_DEG:
            continue
        if w["after_s"] <= 1.0 and abs(float(tr["v"][w["i1"]])) >= 2 * V_END:
            mv.setdefault("flags", []).append("possible_cut_in_progress")
            return (f"possible cut in progress: left {lane.id} ({'/'.join(lane.allowed)}) {w['dir']} across 1 line at "
                    f"{w['heading_deg']:.0f} deg and still moving when the track ended; not called a turn")
    return None


def _decide(mv, tr, model):
    """V13 decision for one classified trace: (event or None, why). The why is stored for the audit."""
    turns = [w for w in mv["sweeps"] if w["kind"].startswith("turn_")]
    if mv["movement"] == "u_turn":
        return None, "u_turn: no lane known to forbid it is checked at the sweep level"
    if not turns:
        cand = _partial_cut(mv, tr, model)
        if cand:
            return None, cand
        return None, f"movement {mv['movement']} is not a turn"
    best = max(turns, key=lambda w: (w["boundaries"], w["heading_deg"]))
    lane = model.lane_at(best["origin_k"])
    if lane is None:
        return None, "sweep started outside the lanes (no origin lane)"
    need = REQUIRED[best["kind"]]
    if not lane.allowed:
        return None, f"lane {lane.id} has no known purpose (allowed empty): nothing to enforce"
    if lane.source not in TRUSTED_SOURCES:
        return None, f"lane {lane.id} allowed={lane.allowed} comes from '{lane.source}', not from a marking"
    if need in lane.allowed:
        return None, f"lane {lane.id} allows {need}"
    if best["occupied_s"] < OCCUPY_MIN_S:
        return None, f"not established in {lane.id}: only {best['occupied_s']:.1f} s before the sweep (mid-manoeuvre)"
    near = lane.arrow_near_end()
    if near is not None:
        i = best["i_leave"]
        proj = float(tr["Ps"][i] @ lane.d)
        if proj < near[0] - ARROW_SLACK * near[1]:
            return None, f"left {lane.id} before the arrow (upstream of it)"
    i = best["i_leave"]
    conf = _confidence(best, tr, lane)
    p_idx = np.linspace(0, len(tr["t"]) - 1, min(PATH_POINTS, len(tr["t"]))).round().astype(int)
    path = [[round(float(tr["Ps"][j][0]), 1), round(float(tr["Ps"][j][1]), 1)] for j in p_idx]
    b = tr["box"][i]
    ev = {"code": "V13", "title": "Prohibited turn", "tid": int(mv["tid"]), "cls": mv["cls"], "f": int(tr["f"][i]),
          "t": round(float(tr["t"][i]), 3), "view": int(mv["view"]),
          "bbox": [round(float(v), 1) for v in _box_to_ref(tr, i)], "path": path, "confidence": conf,
          "details": {"origin_lane": lane.id, "allowed": list(lane.allowed), "lane_source": lane.source,
                      "movement": best["kind"], "boundaries_crossed": best["boundaries"],
                      "exit_side": best["exit_side"] or best["dir"], "sweep_end": best["end"],
                      "occupied_s": best["occupied_s"], "heading_deg": best["heading_deg"],
                      "sweep_t0": best["t0"], "sweep_t1": best["t1"], "tids": mv["tids"],
                      "track_s": [mv["t0"], mv["t1"]], "lanes": [r["lane"] for r in mv["lanes"]]}}
    return ev, "fired"


def _box_to_ref(tr, i):
    """The box at sample i in reference pixels: bottom-centre is already mapped, so shift the raw box by the same
    amount (translation part of the motion; scale changes of a few percent are below what a picture shows)."""
    x1, y1, x2, y2 = tr["box"][i]
    dx = tr["x"][i] - (x1 + x2) / 2
    dy = tr["y"][i] - y2
    return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)


def _same_vehicle(ta, tb, model):
    """True if two analysed traces follow one vehicle. Overlapping in time: they sit on top of each other (median
    lateral gap <= DUP_LAT_LW lane widths and along-lane gap <= DUP_FWD_M metres at the same instants; two real
    vehicles are a body length apart or a lane share apart). Not overlapping: the second resumes within MERGE_TIME_S
    close to where the first ended (what stitching would have joined, if it had not been ambiguous)."""
    lo, hi = max(ta["t"][0], tb["t"][0]), min(ta["t"][-1], tb["t"][-1])
    if hi - lo >= 0.3:
        tt = np.linspace(lo, hi, 12)
        pa = np.stack([np.interp(tt, ta["t"], ta["Ps"][:, 0]), np.interp(tt, ta["t"], ta["Ps"][:, 1])], 1)
        pb = np.stack([np.interp(tt, tb["t"], tb["Ps"][:, 0]), np.interp(tt, tb["t"], tb["Ps"][:, 1])], 1)
        sa, wa, da = model.locate(pa)
        sb, wb, _ = model.locate(pb)
        ok = np.isfinite(sa) & np.isfinite(sb)
        if ok.sum() < 3:
            return False
        lat = np.median(np.abs(sa[ok] - sb[ok]))
        fwd = np.median([abs(model.forward_m(pa[i] - pb[i], pa[i][1], wa[i], da[i])) for i in np.where(ok)[0]])
        return bool(lat <= DUP_LAT_LW and fwd <= DUP_FWD_M)
    first, second = (ta, tb) if ta["t"][0] <= tb["t"][0] else (tb, ta)
    gap = second["t"][0] - first["t"][-1]
    if gap > MERGE_TIME_S:
        return False
    pa, pb = np.array([first["x"][-1], first["y"][-1]]), np.array([second["x"][0], second["y"][0]])
    s, w, d = model.locate(np.stack([pa, pb]))
    return bool(np.all(np.isfinite(s)) and abs(s[0] - s[1]) <= STITCH_LAT_LW and
                abs(model.forward_m(pa - pb, pa[1], float(np.nanmean(w)), d[0])) <= STITCH_FWD_M)


def merge_events(pairs, analysis):
    """One vehicle, one event. `pairs` = [(event, analysed trace)]. Events whose tracks follow the same vehicle (see
    _same_vehicle) are merged: the most confident stays, the others' ids go to details.merged_tids."""
    pairs = sorted(pairs, key=lambda p: -p[0]["confidence"])
    kept = []
    for e, tr in pairs:
        model = analysis["models"].get(e["view"])
        dup = next((k for k, ktr in kept if k["view"] == e["view"] and model is not None and
                    _same_vehicle(ktr, tr, model)), None)
        if dup is None:
            kept.append((e, tr))
        else:
            m = dup["details"].setdefault("merged_tids", [])
            m += [t for t in e["details"]["tids"] if t not in dup["details"]["tids"] and t not in m]
    return sorted((k for k, _ in kept), key=lambda e: e["t"])


def detect(cache_dir, opts=None, analysis=None):
    """V13 events for a cache (list of dicts in the rules/events.json schema) and turns/movements.json.
    `analysis` may be passed in to reuse analyse()."""
    opts = dict(opts or {})
    cache_dir = Path(cache_dir)
    an = analysis or analyse(cache_dir, opts)
    pairs, audit = [], []
    for mv in an["movements"]:
        model = an["models"].get(mv["view"])
        tr = _trace_for(an, mv) if model is not None else None
        why, ev = mv.get("reason") or "not analysed", None
        if tr is not None:
            ev, why = _decide(mv, tr, model)           # may add mv["flags"]
        entry = dict(mv)
        entry["v13"] = {"fired": ev is not None, "why": why}
        if ev:
            pairs.append((ev, tr))
        audit.append(entry)
    events = merge_events(pairs, an)
    fired = {(e["tid"], e["view"]) for e in events}
    merged_away = {t for e in events for t in e["details"].get("merged_tids", [])}
    for entry in audit:
        if entry["v13"]["fired"] and (entry["tid"], entry["view"]) not in fired:
            entry["v13"] = {"fired": False, "why": "duplicate of a stronger event for the same vehicle"}
    out_dir = cache_dir / "turns"
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(int)
    for e in audit:
        counts[e["movement"]] += 1
    views = {}
    for v_id, m in an["models"].items():
        v = v_id
        views[str(v)] = {"lanes": [{"order": k, "id": ln.id, "allowed": ln.allowed, "source": ln.source}
                                   for k, ln in enumerate(m.lanes)] if m.ok else [],
                         "horizon_y": m.horizon_y if m.ok else None,
                         "virtual_lines": [v["id"] for v in an.get("virtual_lines", {}).get(v_id, [])],
                         "forward": [round(float(x), 3) for x in m.forward] if m.ok else None}
    doc = {"version": VERSION, "lane_source": an["lane_source"], "views": views, "counts": dict(counts),
           "events": len(events), "merged_away_tids": sorted(merged_away),
           "params": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))},
           "tracks": audit}
    (out_dir / "movements.json").write_text(json.dumps(doc, indent=1, default=_json_default) + "\n")
    return events


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# =============================================================================================== pictures

COLORS = {"straight": (140, 200, 140), "lane_change_left": (255, 160, 40), "lane_change_right": (255, 160, 40),
          "turn_left": (40, 40, 255), "turn_right": (255, 40, 255), "u_turn": (0, 200, 255),
          "unknown": (130, 130, 130)}


def _open_video(cache_dir, meta, opts):
    from .video import VideoReader
    cache_dir = Path(cache_dir)
    cands = [opts.get("video"), meta.get("video"), cache_dir.parent.parent / (cache_dir.name + ".mp4")]
    for c in cands:
        if c and Path(c).exists():
            return VideoReader(str(c))
    return None


def _base_picture(cache_dir, an, view, f, opts):
    """(image at preview size, scale) for view `view`: the decoded frame f, or the view's background picture, or a
    grey canvas when no video is reachable."""
    import cv2
    meta = an["meta"]
    W, H = meta["width"], meta["height"]
    sc = 1920.0 / W
    vr = _open_video(cache_dir, meta, opts)
    if vr is not None:
        try:
            with vr:
                fr = vr.read_at(int(f))
            if fr is not None:
                return cv2.resize(fr, (1920, int(round(H * sc))), interpolation=cv2.INTER_AREA), sc
        except Exception:
            pass
    return np.full((int(round(H * sc)), 1920, 3), 70, np.uint8), sc


def _draw_lanes(img, model, sc, ref_to_img=None):
    import cv2
    for k, ln in enumerate(model.lanes):
        pts = ln.poly if ref_to_img is None else ref_to_img(ln.poly)
        pts = (np.asarray(pts) * sc).astype(np.int32)
        col = (0, 220, 255) if ln.allowed else (200, 200, 200)
        cv2.polylines(img, [pts], True, col, 2)
        label = f"{ln.id} {'/'.join(ln.allowed) if ln.allowed else '?'}"
        cv2.putText(img, label, (int(pts[:, 0].mean()) - 60, img.shape[0] - 14 - 22 * (k % 2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)


def _draw_virtual(img, lines, sc, ref_to_img=None):
    import cv2
    for vl in lines or []:
        pts = np.asarray(vl["points"], float)
        pts = ref_to_img(pts) if ref_to_img else pts
        a, b = (pts * sc).astype(int)
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 200, 0), 2, cv2.LINE_AA)


def render(cache_dir, opts=None, analysis=None, events=None):
    """turns/overview_v<view>.jpg (all tracks coloured by movement) and turns/evidence_<tid>_f<f>.jpg (one per event:
    the path over the frame at the moment the vehicle left its lane, lanes drawn). Returns the file names."""
    import cv2
    opts = dict(opts or {})
    cache_dir = Path(cache_dir)
    an = analysis or analyse(cache_dir, opts)
    if events is None:
        events = detect(cache_dir, opts, an)
    out_dir = cache_dir / "turns"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for view, model in an["models"].items():
        if not model.ok:
            continue
        trs = [a for a in an["traces"] if a["view"] == view]
        ref_f = int(opts["overview_frame"]) if opts.get("overview_frame") else int(np.median([a["f"][len(a["f"]) // 2]
                                                                                              for a in trs])) if trs else 0
        img, sc = _base_picture(cache_dir, an, view, ref_f, opts)
        img = (img * 0.55).astype(np.uint8)
        _draw_lanes(img, model, sc)
        _draw_virtual(img, an.get("virtual_lines", {}).get(view), sc)
        mv_by = {(m["tid"], m["view"], m["f0"]): m for m in an["movements"]}
        for a in trs:
            mv = mv_by.get((a["tid"], a["view"], int(a["f"][0])))
            if mv is None:
                continue
            col = COLORS.get(mv["movement"], (130, 130, 130))
            pts = (a["Ps"] * sc).astype(np.int32)
            cv2.polylines(img, [pts], False, col, 3 if mv["movement"].startswith("turn") else 2)
            cv2.circle(img, tuple(pts[0]), 5, (0, 255, 0), -1)
            cv2.circle(img, tuple(pts[-1]), 5, (0, 0, 255), -1)
            if mv["movement"] not in ("straight", "unknown"):
                cv2.putText(img, str(a["tid"]), tuple(pts[-1] + [6, 6]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        y = 28
        for name in ("straight", "lane_change_left", "turn_left", "turn_right", "u_turn", "unknown"):
            cv2.putText(img, name, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[name], 2)
            y += 28
        fn = out_dir / f"overview_v{view}.jpg"
        cv2.imwrite(str(fn), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        written.append(fn.name)
    for e in events:
        model = an["models"].get(e["view"])
        if model is None:
            continue
        img, sc = _base_picture(cache_dir, an, e["view"], e["f"], opts)
        inv = None
        if not isinstance(an["motion"], IdentityMotion):
            def inv(P, f=e["f"], mo=an["motion"]):
                q = inverse_affine(mo, f, P)
                return P if q is None else q
        _draw_lanes(img, model, sc, inv)
        _draw_virtual(img, an.get("virtual_lines", {}).get(e["view"]), sc, inv)
        path = np.asarray(e["path"], float)
        path = inv(path) if inv else path
        pts = (path * sc).astype(np.int32)
        cv2.polylines(img, [pts], False, (0, 0, 255), 4)
        cv2.circle(img, tuple(pts[0]), 8, (0, 255, 0), -1)
        cv2.arrowedLine(img, tuple(pts[-2]), tuple(pts[-1]), (0, 0, 255), 4, tipLength=0.5) if len(pts) > 1 else None
        b = np.asarray(e["bbox"], float).reshape(2, 2)
        b = (inv(b) if inv else b) * sc
        cv2.rectangle(img, tuple(b[0].astype(int)), tuple(b[1].astype(int)), (0, 255, 255), 3)
        d = e["details"]
        txt = f"V13 tid {e['tid']} {e['cls']} t={e['t']:.1f}s conf {e['confidence']:.2f} | {d['origin_lane']} " \
              f"{'/'.join(d['allowed'])} -> {d['movement']} ({d['boundaries_crossed']} lines)"
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        fn = out_dir / f"evidence_{e['tid']}_f{e['f']}.jpg"
        cv2.imwrite(str(fn), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        written.append(fn.name)
    return written


def run(cache_dir, opts=None):
    """Stand-alone stage: detect + render, small summary. (The rules stage calls detect() itself.)"""
    opts = dict(opts or {})
    an = analyse(cache_dir, opts)
    events = detect(cache_dir, opts, an)
    pics = render(cache_dir, opts, an, events) if opts.get("render", "1") != "0" else []
    return {"events": len(events), "tracks": len(an["movements"]), "pictures": pics,
            "counts": {m: sum(1 for x in an["movements"] if x["movement"] == m) for m in SEVERITY}}


if __name__ == "__main__":
    # python -m surveillance.fieldtest.turns CACHE [key=value ...]   (keys as in the module docstring, plus video=)
    cache = sys.argv[1]
    kv = dict(a.split("=", 1) for a in sys.argv[2:])
    print(json.dumps(run(cache, kv), indent=1))
