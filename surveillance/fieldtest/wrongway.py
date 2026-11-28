"""V4 "Wrong-way driving": a vehicle that travels against the direction most vehicles travel in that part of the road.

THE LIVE RULE THIS PORTS. violations/wrong_side.py (the website's V4) takes a per-camera map that says which way each
carriageway may be driven, and fires when a vehicle moves against it: at least 8 m net, for 1 s or more, in a fairly straight
line (net / path length >= 0.75), at 5 km/h or more (slower = someone pushing a bike), never above 120 km/h between two
samples (a faster jump is a tracker ID switch), ignoring the stretch where measurement is unreliable.

WHAT IS DIFFERENT HERE. There is no map of allowed directions and no metric calibration, so both are learned from the
footage itself:

1. DIRECTION FIELD. The owner's rule: "the direction most vehicles travel on each carriageway is the legal one". Every
   moving vehicle gives short velocity pieces (1 s regression of its road-contact point, the bottom centre of its box). The
   pieces are binned by heading into a grid of ground cells; a Gaussian neighbourhood smooths it. A cell is JUDGED only when
   enough vehicles passed near it, one half-plane of headings holds at least MIN_SHARE of them, and those headings agree
   (MIN_COHERENCE). Two-way meeting zones, median gaps and junctions have mixed or weak flow and are NOT judged. The field
   is local, so the other carriageway seen at the edge of a view (opposite direction, legal) gets its own, opposite
   direction and is never flagged. Vehicles are counted per cell, not per frame (a crawling vehicle does not outvote ten
   passing ones), every class counts equally, people and hand carts never (NOT_VEHICLES). No lane line or lane
   discipline is used anywhere: Bangladeshi traffic weaves, only the majority heading counts.

2. LOCAL SCALE FROM THE VEHICLES. The width of a car box (Car, MPV, Pickup: 1.8 m; other classes with nominal widths
   when a view has too few cars) is fitted as a straight line of image row, width = m (y - y_h): exact for a camera with
   no roll over a flat road, and the row where it reaches zero is the horizon y_h. That gives lateral pixels per metre at
   every row, s_x = a (y - y_h), a = m / 1.8. Along the road the picture is foreshortened (a pixel of row is many metres far
   away) and that cannot be read from widths: distance along the road is D = F / s_x with F = FOCAL_SHORT_SIDES x the short
   frame side, the one assumption (see below). The ground point of a row/column is then (X, D) = ((x - x_c) / s_x, F / s_x):
   metres, good to a factor of ~1.5 along the road, better sideways. Headings and "against the flow" do not depend on F
   (an opposite direction stays opposite); only the metre and km/h gates do. When the width fit is not usable (a
   telephoto view with almost no perspective, too few cars) the view falls back to a constant lateral scale and a fixed
   foreshortening (CONST_R), and its events are marked `scale: constant` and get lower confidence.

   Why F = 1.8 short sides (about 7,800 px on these 8K phone clips): the width fit gives an effective camera height
   1/a of 8-9 m on three different roads, as a footbridge should; that and the horizon row put the focal length near
   6,000-9,000 px. Check made, not a tuning target: with this F the median free-flowing car in the four caches goes
   33-47 km/h, whereas the 5.6 short sides that turns.py assumes would give 100-150 km/h. The per-view median is
   written to rules/wrongway.json so a bad F shows up.

JUDGING A VEHICLE. Per track and view, the velocity pieces are looked up in the field. Inside each block of consecutive
judged pieces the interval with the largest travel against the local flow that passes all of the live rule's gates is the
candidate: travel against the flow >= MIN_TRAVEL_M, duration >= MIN_SEC, straightness (against-flow travel / path length)
>= STRAIGHTNESS, net speed >= MIN_KPH, no piece above MAX_KPH, and at least MIN_PIECES velocity windows (a deliberate
tightening of the live rule: one window of far-away box jitter looked like a 15 m wrong-way run). Samples with the box cut by the frame edge, or farther than
the reliable range (a car box narrower than MIN_CAR_FRAC x the short frame side, minus EDGE_M), are not used. A U-turn inside a mixed zone is
never judged; a vehicle that U-turns and then drives against a judged flow is flagged for the part after the turn.
Duplicate tracks of one vehicle (two IDs on the same path at the same time) are merged, the stronger kept.

FALSE ALARMS SEEN BY EYE (2026-11-17, 19 events: 14 real, 2 marginal, 3 false) AND WHAT STOPS THEM:
- a track whose box hops more than JUMP_REJECT_BOXES box widths between two observations <= JUMP_MAX_DT apart is an ID switch: the
  WHOLE track is dropped (not just cut), from the field as well as from judging (has_id_switch);
- jam jitter: the travel against the flow must be at least MIN_LENGTHS of the vehicle's own lengths (min_travel_m: a car 11 m, a
  motorbike the live rule's 8 m, never above MIN_TRAVEL_CAP_M) and the net speed at least min_speed_kph; far from the camera one pixel is
  more than a metre, so the contact point must also have moved MIN_NET_BOXES box widths in the picture (moved_enough_px);
- a box whose bottom edge runs while its top edge stays (a car nosing into the frame, a class flip, an occluder) is not a vehicle
  moving (box_rigid).
Every view's audit says "status": "ran" or "abstained" with a reason (view_status), and `rejected` counts the candidates by gate.

CONFIDENCE (0.3 .. 1.0): how far (against-flow metres), how straight, how fast the vehicle went, and how strong the local
majority was; x CONST_FACTOR when the scale is the constant fallback.

INPUTS (all the cache's own files): meta.json, tracks.jsonl, background/ (views.json, motion.jsonl: absent = one static
view). opts values are strings: motion= (motion.jsonl path), debug=0 (no picture), focal=<short sides>.
OUTPUTS: events from detect() (rules/events.json schema, code "V4"); rules/wrongway.json (per view: scale fit, field
cells, speed check, candidates rejected by which gate); rules/wrongway_view<N>.jpg (learned direction field as arrows on the
view's background picture, flagged paths in red; a grey x marks cells with traffic whose flow is mixed = not judged).
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .cache import load_meta, track_class, tracks_by_id

VERSION = 1
CODE, TITLE = "V4", "Wrong-way driving"

# ---- the live rule (violations/wrong_side.py)
MIN_TRAVEL_M = 8.0        # net distance against the flow
MIN_SEC = 1.0
MIN_PIECES = 2            # ...and at least two velocity windows: one window is one measurement and cannot show the vehicle
#                           kept going (all of the false alarms seen on far-away jitter were single windows)
STRAIGHTNESS = 0.75       # against-flow travel / path length: rejects jitter and ID-switch zigzags
MIN_KPH = 5.0             # slower is someone pushing a bike / walking, not driving against traffic
MAX_KPH = 120.0           # a faster piece means the track ID switched to another vehicle
EDGE_M = 4.0              # the last metres of the reliable range are the noisiest: not used

# ---- scaled to the vehicle (a fixed 8 m / 5 km/h is a lot for a motorbike and little for a bus; jam jitter on a car looks like 9-10 m)
NOMINAL_LENGTH_M = {"Car": 4.5, "MPV": 4.8, "Pickup": 5.3, "Bus": 11.0, "Truck": 8.0, "CNG": 2.6, "Leguna": 3.5,
                    "Bhotbhoti": 3.5, "PowerTiller": 3.0, "Easybike": 2.6, "Rickshaw": 2.5, "Van": 3.0, "Motorbike": 1.9,
                    "Bicycle": 1.8}
MIN_LENGTHS = 2.5         # net travel against the flow must be at least this many of the vehicle's own lengths ...
MIN_TRAVEL_CAP_M = 20.0   # ... but never more than this (a bus that has driven 20 m the wrong way is wrong way)
SPEED_LENGTHS_PER_SEC = 0.5   # and its net speed at least this many lengths a second (a car: 8 km/h; creeping in a jam is not driving) ...
MIN_KPH_CAP = 10.0        # ... capped here
MIN_NET_BOXES = 0.5       # the contact point must have moved at least this x the box width IN THE PICTURE (1.2 to 40 on the real events
#                           seen, 0.06 on a parked CNG whose far-away box bottom flickered by 7 px = "8 m"): metres far from the camera
#                           are a few pixels each, so a metric distance alone cannot be trusted there
RIGID_MIN_MOVE = 0.25     # the box bottom must have moved more than this x box width before the box shape is looked at ...
RIGID_MIN_RATIO = 0.3     # ... and then the box TOP must have moved at least this share of what the bottom moved: a vehicle that
#                           really drives against the flow moves its whole box (the top moves 60-80% of the bottom); a bottom edge
#                           that runs away while the top stays is a box that changed size (a car nosing into the frame, a
#                           class flip, an occluder), not a vehicle that moved

# ---- which tracks, which samples
NOT_VEHICLES = ("Pedestrian", "Wheelbarrow")      # people, and a cart a person pushes
MIN_SAMPLES = 8           # shorter tracks have no direction
MAX_GAP_SEC = 1.0         # a hole in the track longer than this starts a new segment (ID may have changed)
JUMP_BOXES = 0.8          # a step of more than this x box width between two samples = track ID switch (a vehicle cannot)
JUMP_REJECT_BOXES = 1.0   # a step of more than this x box width between two observations <= JUMP_MAX_DT apart: the track hopped
JUMP_MAX_DT = 0.25        # onto another vehicle, so the WHOLE track is dropped (not just cut): nothing on it can be trusted
EDGE_PX = 3               # a box this close to the frame border is cut
SMOOTH_SAMPLES = 5        # centred median of the contact point (box bottom jitters when partly hidden)
MIN_SEG_SEC = 0.6         # a segment shorter than this has no velocity

# ---- scale from the vehicles
CAR_CLASSES = ("Car", "MPV", "Pickup")            # ~1.8 m wide; "Van" in this dataset is often a cycle-van, narrower
CAR_WIDTH_M = 1.8
NOMINAL_WIDTH_M = {"Car": 1.8, "MPV": 1.85, "Pickup": 1.85, "Bus": 2.5, "Truck": 2.5, "CNG": 1.35, "Leguna": 1.4,
                   "Bhotbhoti": 1.5, "PowerTiller": 1.5, "Easybike": 1.2, "Rickshaw": 1.2, "Van": 1.3, "Motorbike": 0.8,
                   "Bicycle": 0.6}                 # fallback only, when a view has too few cars
FIT_BINS = 14             # row bins of the width-vs-row fit
FIT_MIN_BIN = 10          # samples a bin needs
FIT_MIN_BINS = 6
FIT_STRIDE = 5            # every n-th sample of a track (long queues do not dominate)
FIT_MAX_RESID = 0.25      # median relative residual of the bins from the line
FIT_MIN_GROWTH = 1.5      # width at the bottom bin / top bin: less = no perspective, the fit is ill-conditioned
MIN_HORIZON_GAP_PX = 10   # the line must give the top bin a width of at least this many px (horizon above the data)
FOCAL_SHORT_SIDES = 1.8   # F = this x short frame side, px: see the module docstring
CONST_R = 0.2             # fallback foreshortening (along-road px per m / lateral px per m): ~12 deg depression
CONST_FACTOR = 0.8        # confidence factor for the constant-scale fallback
MIN_CAR_FRAC = 0.025      # a car box narrower than this x the short frame side (~108 px on 8K) is too far to measure: its
#                           bottom edge jitters by metres and its track flips between vehicles: samples there are not used

# ---- direction field
CELL_X_M, CELL_D_M = 2.0, 6.0      # ground cell: across the road / along it
SIGMA_X, SIGMA_D = 1.0, 1.5        # neighbourhood smoothing in cells
RADIUS_X, RADIUS_D = 2, 3
N_BINS = 8                # heading bins (45 deg); a half-plane = 4 consecutive bins
WIN_SEC = 1.0             # velocity piece length
MIN_PIECE_SAMPLES = 6
TRAIN_MIN_KPH = 3.0       # slower pieces carry no heading (queues still count, a standing vehicle does not)
FULL_WEIGHT_M = 2.0       # a piece that moved less than this counts proportionally less (noise-limited heading)
MIN_CELL_WEIGHT = 8.0     # smoothed vehicle-passes needed before a cell is judged
MIN_SHARE = 0.75          # of those, the share inside the winning half-plane
MIN_COHERENCE = 0.6       # mean resultant length of the headings in that half-plane (1 = all identical)

# ---- confidence
FAR_M, FAR_FULL_M = MIN_TRAVEL_M, 30.0       # against-flow metres: 8 m scores 0, 30 m or more scores 1
STRAIGHT_FULL = 0.95
KPH_FULL = 15.0
SHARE_FULL = 0.95
CONF_BASE = 0.3
DUP_M = 2.5               # two events whose paths stay this close (median, over the common time) are one vehicle
PATH_POINTS = 60
BOX_COLOUR = (0, 0, 255)


# =============================================================================================== motion / views

class _IdentityMotion:
    """No background stage: one static view, reference = frame pixels."""

    def to_ref(self, f, xy):
        return 0, (float(xy[0]), float(xy[1]))


def load_motion(cache_dir, opts):
    """turns.load_motion (opts motion=, background.load_motion, motion.jsonl, identity) when turns can be imported; the
    identity otherwise. Same objects, so camera pans are handled exactly as V13 handles them."""
    try:
        from .turns import load_motion as turns_load
    except ImportError:
        return _IdentityMotion()
    return turns_load(cache_dir, opts)


def load_views(cache_dir, size):
    """{view_id: {"scale": float, "image": path|None, "size": (w, h) reference px}} from background/views.json; a single
    view 0 with no picture when the file is absent."""
    p = Path(cache_dir) / "background" / "views.json"
    out = {}
    if p.is_file():
        for v in json.loads(p.read_text()).get("views", []):
            sc = float(v.get("scale") or 1.0)
            wh = v.get("size") or [size[0] * sc, size[1] * sc]
            out[int(v["id"])] = {"scale": sc, "image": Path(cache_dir) / v["image"] if v.get("image") else None,
                                 "size": (float(wh[0]) / sc, float(wh[1]) / sc)}
    return out or {0: {"scale": 1.0, "image": None, "size": (float(size[0]), float(size[1]))}}


# =============================================================================================== one track in reference space

def _median_smooth(a, n=SMOOTH_SAMPLES):
    """Centred running median; the ends repeat their edge value."""
    a = np.asarray(a, float)
    if len(a) < 3 or n <= 1:
        return a
    h = n // 2
    pad = np.pad(a, h, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * h + 1), axis=1)


class FrameAffines:
    """frame -> (view, 2x3 matrix frame px -> reference px), taken from motion.to_ref() of three points (so any motion
    object works) and cached: a cache holds thousands of tracks but only one transform per frame."""

    def __init__(self, motion):
        self.motion, self.cache = motion, {}

    def get(self, f):
        if f not in self.cache:
            v, p0 = self.motion.to_ref(f, (0.0, 0.0))
            if v < 0 or p0 is None:
                self.cache[f] = (-1, None)
            else:
                _, p1 = self.motion.to_ref(f, (1.0, 0.0))
                _, p2 = self.motion.to_ref(f, (0.0, 1.0))
                self.cache[f] = (v, np.array([[p1[0] - p0[0], p2[0] - p0[0], p0[0]], [p1[1] - p0[1], p2[1] - p0[1], p0[1]]]))
        return self.cache[f]


def contact_rows(samples, affines, frame_size):
    """{view: arrays f, t, x, y, w, box} of the road-contact point (bottom centre of the box) in reference pixels, w =
    box width in reference pixels. Boxes cut at the bottom or on both sides are dropped; one cut at a side gets its
    centre from the uncut edge and the track's typical width (a bus half out of the picture is not centred on what is
    visible). Frames while the camera moves between views are dropped."""
    W, H = frame_size
    f = np.array([s[0] for s in samples], int)
    t = np.array([s[1] for s in samples], float)
    b = np.array([s[2].box for s in samples], float).reshape(-1, 4)
    x1, y1, x2, y2 = b.T
    w = x2 - x1
    left, right = x1 <= EDGE_PX, x2 >= W - EDGE_PX
    full = ~left & ~right
    ok = (y2 < H - EDGE_PX) & ~(left & right)
    w_typ = float(np.median(w[full])) if full.any() else None
    cx = (x1 + x2) / 2
    if w_typ is None:
        ok &= full
    else:
        cut = left | right
        w = np.where(cut, np.maximum(w, w_typ), w)
        cx = np.where(left, x2 - w / 2, np.where(right, x1 + w / 2, cx))
    out = {}
    views = np.full(len(f), -1)
    M = np.zeros((len(f), 6))
    for i in np.flatnonzero(ok):
        v, m = affines.get(int(f[i]))
        if v >= 0:
            views[i], M[i] = v, m.ravel()
    for v in np.unique(views[views >= 0]):
        sel = views == v
        a, bb, tx, c, d, ty = M[sel].T
        xl, xr, yy = cx[sel] - w[sel] / 2, cx[sel] + w[sel] / 2, y2[sel]
        pxl, pyl = a * xl + bb * yy + tx, c * xl + d * yy + ty
        pxr, pyr = a * xr + bb * yy + tx, c * xr + d * yy + ty
        out[int(v)] = {"f": f[sel], "t": t[sel], "x": (pxl + pxr) / 2, "y": (pyl + pyr) / 2,
                       "w": np.hypot(pxr - pxl, pyr - pyl), "box": b[sel]}
    return out


def split_segments(r):
    """Index ranges [(i0, i1)] of one track's rows without a hole longer than MAX_GAP_SEC and without a jump larger than
    JUMP_BOXES x the box width (an ID switch: the track now follows another vehicle)."""
    t, x, y, w = r["t"], r["x"], r["y"], r["w"]
    cut = [0]
    for i in range(1, len(t)):
        step = max(abs(x[i] - x[i - 1]), abs(y[i] - y[i - 1]))
        if t[i] - t[i - 1] > MAX_GAP_SEC or step > JUMP_BOXES * max(w[i], w[i - 1]):
            cut.append(i)
    cut.append(len(t))
    return [(a, b) for a, b in zip(cut[:-1], cut[1:]) if b - a >= MIN_SAMPLES]


def has_id_switch(r):
    """True when the track's box centre (or road-contact point) jumps by more than JUMP_REJECT_BOXES box widths between two
    observations at most JUMP_MAX_DT apart: no vehicle does that, so the tracker followed another vehicle from there on and the
    whole track is unreliable (its pieces would draw a fan of fake trails)."""
    t, w = r["t"], r["w"]
    if len(t) < 2:
        return False
    b = r["box"]
    cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
    step = np.maximum(np.hypot(np.diff(cx), np.diff(cy)), np.hypot(np.diff(r["x"]), np.diff(r["y"])))
    near = np.diff(t) <= JUMP_MAX_DT
    return bool(np.any(near & (step > JUMP_REJECT_BOXES * np.maximum(w[1:], w[:-1]))))


def min_travel_m(cls):
    """Least net travel against the flow that counts for this class: MIN_LENGTHS vehicle lengths, between the live rule's 8 m and
    MIN_TRAVEL_CAP_M. Unknown class: the live rule's 8 m."""
    return float(min(MIN_TRAVEL_CAP_M, max(MIN_TRAVEL_M, MIN_LENGTHS * NOMINAL_LENGTH_M.get(cls, 0.0))))


def min_speed_kph(cls):
    """Least net speed that counts: SPEED_LENGTHS_PER_SEC lengths a second, between the live rule's 5 km/h and MIN_KPH_CAP."""
    return float(min(MIN_KPH_CAP, max(MIN_KPH, 3.6 * SPEED_LENGTHS_PER_SEC * NOMINAL_LENGTH_M.get(cls, 0.0))))


def box_rigid(r, t0, t1):
    """(ok, ratio) for the stretch [t0, t1] of one view's rows: did the whole box move, or only its bottom edge? The first and last
    third of the stretch give a median bottom edge and top edge (frame pixels). When the bottom moved by more than RIGID_MIN_MOVE
    box widths the top must have moved the same way by at least RIGID_MIN_RATIO of it. Not judged (ok) when the top edge is cut
    by the frame border or there are too few rows."""
    sel = np.flatnonzero((r["t"] >= t0 - 1e-6) & (r["t"] <= t1 + 1e-6))
    if len(sel) < 6:
        return True, None
    b = r["box"][sel]
    if (b[:, 1] <= EDGE_PX).any():
        return True, None
    k = max(2, len(sel) // 3)
    d_bot = float(np.median(b[-k:, 3]) - np.median(b[:k, 3]))
    d_top = float(np.median(b[-k:, 1]) - np.median(b[:k, 1]))
    wmed = float(np.median(b[:, 2] - b[:, 0]))
    if abs(d_bot) <= RIGID_MIN_MOVE * wmed:
        return True, None
    ratio = d_top / d_bot                      # same sign and >= RIGID_MIN_RATIO
    return ratio >= RIGID_MIN_RATIO, round(float(ratio), 2)


def moved_enough_px(r, pcs, ks):
    """(ok, net / box width): did the contact point really travel across the picture between the first and the last piece of
    the candidate (medians of each piece's positions, reference px) by at least MIN_NET_BOXES box widths?"""
    first, last = pcs[ks[0]], pcs[ks[-1]]
    net = math.hypot(float(np.median(last["xs"]) - np.median(first["xs"])), float(np.median(last["ys"]) - np.median(first["ys"])))
    sel = (r["t"] >= first["t0"] - 1e-6) & (r["t"] <= last["t1"] + 1e-6)
    w = float(np.median(r["w"][sel])) if sel.any() else float(np.median(r["w"]))
    ratio = net / max(w, 1e-9)
    return ratio >= MIN_NET_BOXES, ratio


# =============================================================================================== scale from the vehicles

class Ground:
    """Maps a reference pixel to ground metres (X across, D away from the camera) for one view.

    model "perspective": s_x(y) = a (y - y_h) lateral px/m, D = F / s_x.   model "constant": s_x = s0 everywhere,
    D = (y_ref - y) / (s0 CONST_R) (rows farther up the picture are farther away in both models, so the sign of D
    means the same). X = (x - x_c) / s_x."""

    def __init__(self, model, size, F, a=None, y_h=None, s0=None, y_ref=None, fit=None):
        self.model, self.size, self.F = model, size, float(F)
        self.a, self.y_h, self.s0, self.y_ref = a, y_h, s0, y_ref
        self.x_c = size[0] / 2.0
        self.fit = fit or {}
        if model == "perspective":
            self.min_px_per_m = MIN_CAR_FRAC * min(size) / CAR_WIDTH_M
            self.y_far = y_h + self.min_px_per_m / a              # rows above this are too far to measure
            self.d_far = F / self.min_px_per_m
        else:
            self.y_far = -1e9
            self.d_far = 1e9
        self.d_edge = self.d_far - EDGE_M if model == "perspective" else 1e9

    def sx(self, y):
        y = np.asarray(y, float)
        if self.model == "perspective":
            return np.maximum(self.a * (y - self.y_h), 1e-6)
        return np.full(y.shape, self.s0)

    def D(self, y):
        y = np.asarray(y, float)
        if self.model == "perspective":
            return self.F / self.sx(y)
        return (self.y_ref - y) / (self.s0 * CONST_R)

    def valid(self, y):
        """Rows inside the reliable range."""
        y = np.asarray(y, float)
        if self.model == "perspective":
            return (y > self.y_far) & (self.D(y) <= self.d_edge)
        return np.ones(y.shape, bool)

    def to_ground(self, x, y):
        s = self.sx(y)
        return (np.asarray(x, float) - self.x_c) / s, self.D(y)

    def to_image(self, X, D):
        D = np.asarray(D, float)
        if self.model == "perspective":
            s = self.F / np.maximum(D, 1e-6)
            y = self.y_h + s / self.a
        else:
            s = np.full(D.shape, self.s0)
            y = self.y_ref - D * self.s0 * CONST_R
        return self.x_c + s * np.asarray(X, float), y


def _theil_sen(x, y):
    sl = [(y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x)) if x[j] != x[i]]
    if not sl:
        return None
    m = float(np.median(sl))
    return m, float(np.median(np.asarray(y) - m * np.asarray(x)))


def fit_width_line(ys, ws, size):
    """(m, y_h, info): width_px = m (y - y_h) from bin medians, or (None, None, info) with the reason. Theil-Sen over
    row-bin medians, so a few wide vehicles (buses, boxes joined by the detector) do not bend it."""
    info = {"n": int(len(ys))}
    ys, ws = np.asarray(ys, float), np.asarray(ws, float)
    if len(ys) < FIT_BINS * FIT_MIN_BIN:
        info["why"] = "too few samples"
        return None, None, info
    q = np.quantile(ys, np.linspace(0, 1, FIT_BINS + 1))
    pts = []
    for a, b in zip(q[:-1], q[1:]):
        m = (ys >= a) & (ys <= b)
        if m.sum() >= FIT_MIN_BIN:
            pts.append((float(np.median(ys[m])), float(np.median(ws[m]))))
    if len(pts) < FIT_MIN_BINS:
        info["why"] = "too few row bins"
        return None, None, info
    P = np.array(pts)
    fit = _theil_sen(P[:, 0], P[:, 1])
    if fit is None or fit[0] <= 0:
        info["why"] = "width does not grow with row"
        return None, None, info
    m, c = fit
    y_h = -c / m
    pred = m * (P[:, 0] - y_h)
    resid = float(np.median(np.abs(P[:, 1] - pred) / np.maximum(pred, 1.0)))
    growth = float(pred[-1] / max(pred[0], 1e-6))
    info.update(bins=len(P), slope=round(m, 4), y_h=round(y_h, 1), resid=round(resid, 3), growth=round(growth, 2))
    if resid > FIT_MAX_RESID:
        info["why"] = "bins do not follow a line"
        return None, None, info
    if growth < FIT_MIN_GROWTH or not (-3.0 * size[1] < y_h < P[0, 0] - MIN_HORIZON_GAP_PX / m):
        info["why"] = "no usable perspective (horizon not found)"
        return None, None, info
    return m, y_h, info


def fit_ground(rows_by_view, view, size, focal):
    """Ground model of one view from the boxes of the vehicles in it. rows_by_view: {view: [(cls, rows dict), ...]}."""
    F = focal * min(size)
    items = rows_by_view.get(view, [])

    def collect(selector):
        ys, ws = [], []
        for cls, r in items:
            wm = selector(cls)
            if not wm:
                continue
            sel = slice(None, None, FIT_STRIDE)
            ys.append(r["y"][sel])
            ws.append(r["w"][sel] * (CAR_WIDTH_M / wm))        # normalised to a 1.8 m vehicle
        return (np.concatenate(ys), np.concatenate(ws)) if ys else (np.zeros(0), np.zeros(0))

    ys, ws = collect(lambda c: CAR_WIDTH_M if c in CAR_CLASSES else None)
    m, y_h, info = fit_width_line(ys, ws, size)
    source = "cars"
    if m is None:
        info_cars = info
        ys, ws = collect(lambda c: NOMINAL_WIDTH_M.get(c))
        m, y_h, info = fit_width_line(ys, ws, size)
        source = "all classes (nominal widths)"
        info["cars_failed"] = info_cars.get("why")
    info["source"] = source
    if m is not None:
        return Ground("perspective", size, F, a=m / CAR_WIDTH_M, y_h=y_h, fit=info)
    # constant lateral scale from the median normalised width of everything seen, if there is anything
    if len(ws) >= 30:
        s0 = float(np.median(ws)) / CAR_WIDTH_M
        y_ref = float(np.median(ys))
        info["source"] = "constant scale, median of all vehicles"
        return Ground("constant", size, F, s0=s0, y_ref=y_ref, fit=info)
    return None


# =============================================================================================== velocity pieces

def build_pieces(r, i0, i1, ground):
    """Velocity pieces of one segment: list of dicts. The contact point is median-smoothed in pixels, mapped to ground
    metres, and cut into windows of ~WIN_SEC (the reliable range only); each window gives a mean position and a
    regression velocity, so jitter of the box bottom averages out."""
    t, f, box = r["t"][i0:i1], r["f"][i0:i1], r["box"][i0:i1]
    x, y = _median_smooth(r["x"][i0:i1]), _median_smooth(r["y"][i0:i1])
    ok = ground.valid(y)
    X, D = ground.to_ground(x, y)
    pieces = []
    n = len(t)
    i = 0
    while i < n:                               # contiguous reliable stretches
        if not ok[i]:
            i += 1
            continue
        j = i
        while j < n and ok[j] and (j == i or t[j] - t[j - 1] <= MAX_GAP_SEC):
            j += 1
        pieces.extend(_windows(t[i:j], f[i:j], x[i:j], y[i:j], X[i:j], D[i:j], box[i:j]))
        i = j
    return pieces


def _windows(t, f, x, y, X, D, box):
    span = t[-1] - t[0] if len(t) else 0.0
    if len(t) < MIN_PIECE_SAMPLES or span < MIN_SEG_SEC:
        return []
    n_win = max(1, int(round(span / WIN_SEC)))
    edges = np.linspace(t[0], t[-1], n_win + 1)
    out = []
    for k in range(n_win):
        sel = np.flatnonzero((t >= edges[k]) & ((t <= edges[k + 1]) if k == n_win - 1 else (t < edges[k + 1])))
        if len(sel) < MIN_PIECE_SAMPLES:
            continue
        tt = t[sel] - t[sel].mean()
        den = float((tt * tt).sum())
        if den <= 0:
            continue
        vX = float((tt * (X[sel] - X[sel].mean())).sum() / den)
        vD = float((tt * (D[sel] - D[sel].mean())).sum() / den)
        mid = sel[len(sel) // 2]
        out.append({"t0": float(t[sel[0]]), "t1": float(t[sel[-1]]), "tm": float(t[sel].mean()),
                    "dt": float(t[sel[-1]] - t[sel[0]]) or WIN_SEC, "X": float(X[sel].mean()), "D": float(D[sel].mean()),
                    "x": float(x[sel].mean()), "y": float(y[sel].mean()), "vX": vX, "vD": vD,
                    "kph": 3.6 * math.hypot(vX, vD), "f": int(f[mid]), "box": box[mid].tolist(), "xs": x[sel], "ys": y[sel],
                    "ts": t[sel]})
    return out


# =============================================================================================== direction field

class Field:
    """Local majority heading on a grid of ground cells. add_track() per vehicle, finish() once, then lookup()."""

    def __init__(self):
        self.cells = defaultdict(lambda: np.zeros((N_BINS, 3)))      # (ix, id) -> per heading bin: weight, sum ux, sum uD
        self.tracks = 0

    @staticmethod
    def cell_of(X, D):
        return int(math.floor(X / CELL_X_M)), int(math.floor(D / CELL_D_M))

    def add_track(self, pieces):
        """One vehicle's moving pieces; each (vehicle, cell) pair counts at most 1."""
        mine = defaultdict(lambda: np.zeros((N_BINS, 3)))
        for p in pieces:
            if p["kph"] < TRAIN_MIN_KPH or p["kph"] > MAX_KPH:
                continue
            sp = math.hypot(p["vX"], p["vD"])
            ux, ud = p["vX"] / sp, p["vD"] / sp
            b = int(((math.atan2(ud, ux) + math.pi) / (2 * math.pi) * N_BINS)) % N_BINS
            w = p["dt"] * min(1.0, sp * p["dt"] / FULL_WEIGHT_M)
            c = mine[self.cell_of(p["X"], p["D"])]
            c[b] += (w, w * ux, w * ud)
        for key, acc in mine.items():
            tot = acc[:, 0].sum()
            if tot > 0:
                self.cells[key] += acc * (min(1.0, tot) / tot)
        if mine:
            self.tracks += 1

    def finish(self):
        """Smooth the histograms and decide which cells are judged. Sets arrays over the occupied bounding box."""
        self.judged = None
        if not self.cells:
            self.ix0 = self.id0 = 0
            self.shape = (0, 0)
            self.judged = np.zeros((0, 0), bool)
            return self
        keys = np.array(list(self.cells))
        self.ix0, self.id0 = int(keys[:, 0].min()) - RADIUS_X, int(keys[:, 1].min()) - RADIUS_D
        nx = int(keys[:, 0].max()) + RADIUS_X - self.ix0 + 1
        nd = int(keys[:, 1].max()) + RADIUS_D - self.id0 + 1
        raw = np.zeros((nx, nd, N_BINS, 3))
        for (ix, idd), acc in self.cells.items():
            raw[ix - self.ix0, idd - self.id0] = acc
        self.raw_weight = raw[..., 0].sum(-1)
        padded = np.pad(raw, ((RADIUS_X, RADIUS_X), (RADIUS_D, RADIUS_D), (0, 0), (0, 0)))
        sm = np.zeros_like(raw)
        for dx in range(-RADIUS_X, RADIUS_X + 1):
            for dd in range(-RADIUS_D, RADIUS_D + 1):
                k = math.exp(-0.5 * ((dx / SIGMA_X) ** 2 + (dd / SIGMA_D) ** 2))
                sm += k * padded[RADIUS_X + dx:RADIUS_X + dx + nx, RADIUS_D + dd:RADIUS_D + dd + nd]
        self.shape = (nx, nd)
        total = sm[..., 0].sum(-1)
        # best half-plane: 4 consecutive bins
        idx = (np.arange(N_BINS)[:, None] + np.arange(N_BINS // 2)[None, :]) % N_BINS            # (start, 4)
        half_w = sm[..., idx, 0].sum(-1)                                                          # (nx, nd, start)
        start = half_w.argmax(-1)
        sel = idx[start]                                                                          # (nx, nd, 4)
        g = np.take_along_axis
        w_major = g(sm[..., 0], sel, axis=2).sum(-1)
        sx = g(sm[..., 1], sel, axis=2).sum(-1)
        sy = g(sm[..., 2], sel, axis=2).sum(-1)
        R = np.hypot(sx, sy)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.share = np.where(total > 0, w_major / total, 0.0)
            self.coh = np.where(w_major > 0, R / w_major, 0.0)
            self.dir = np.stack([np.where(R > 0, sx / R, 0.0), np.where(R > 0, sy / R, 0.0)], -1)
        self.weight = total
        self.judged = (total >= MIN_CELL_WEIGHT) & (self.share >= MIN_SHARE) & (self.coh >= MIN_COHERENCE) & (R > 0)
        return self

    def lookup(self, X, D):
        """(judged, dir (2,), share, coherence) at a ground point; judged False outside the grid."""
        if self.judged is None or self.judged.size == 0:
            return False, None, 0.0, 0.0
        ix, idd = self.cell_of(X, D)
        i, j = ix - self.ix0, idd - self.id0
        if not (0 <= i < self.shape[0] and 0 <= j < self.shape[1]) or not self.judged[i, j]:
            return False, None, 0.0, 0.0
        return True, self.dir[i, j], float(self.share[i, j]), float(self.coh[i, j])

    def summary(self):
        if self.judged is None or self.judged.size == 0:
            return {"cells_with_traffic": 0, "cells_judged": 0}
        seen = self.weight >= 1.0
        return {"cells_with_traffic": int(seen.sum()), "cells_judged": int(self.judged.sum()),
                "cell_m": [CELL_X_M, CELL_D_M], "vehicles_in_field": self.tracks}


# =============================================================================================== judging one vehicle

def _clip01(v):
    return float(min(1.0, max(0.0, v)))


def confidence(wrong_m, straight, kph, share, const_scale):
    c = CONF_BASE + (1 - CONF_BASE) * (0.30 * _clip01((wrong_m - FAR_M) / (FAR_FULL_M - FAR_M))
                                      + 0.25 * _clip01((straight - STRAIGHTNESS) / (STRAIGHT_FULL - STRAIGHTNESS))
                                      + 0.15 * _clip01((kph - MIN_KPH) / (KPH_FULL - MIN_KPH))
                                      + 0.30 * _clip01((share - MIN_SHARE) / (SHARE_FULL - MIN_SHARE)))
    return c * (CONST_FACTOR if const_scale else 1.0)


def judge_pieces(pieces, field, cls=None):
    """-> (candidate dict or None, reject reason). Looks every piece up in the field, cuts the track into blocks of
    consecutive judged pieces and takes, inside each, the interval with the most travel against the flow that passes the
    live rule's gates. With `cls` the travel and speed gates grow with the vehicle's size (min_travel_m, min_speed_kph)."""
    need_m, need_kph = min_travel_m(cls), min_speed_kph(cls)
    info = []
    for p in pieces:
        ok, d, share, coh = field.lookup(p["X"], p["D"])
        info.append((ok, d, share, coh))
    best, why = None, "never in a judged cell"
    i = 0
    n = len(pieces)

    def usable(k):
        return info[k][0] and pieces[k]["kph"] <= MAX_KPH

    while i < n:
        if not usable(i):
            if info[i][0]:
                why = "speed jump (ID switch)" if why == "never in a judged cell" else why
            i += 1
            continue
        j = i
        while j < n and usable(j) and (j == i or pieces[j]["t0"] - pieces[j - 1]["t1"] <= MAX_GAP_SEC):
            j += 1
        blk = list(range(i, j))
        i = j
        against = np.array([-(pieces[k]["vX"] * info[k][1][0] + pieces[k]["vD"] * info[k][1][1]) * pieces[k]["dt"]
                            for k in blk])
        length = np.array([math.hypot(pieces[k]["vX"], pieces[k]["vD"]) * pieces[k]["dt"] for k in blk])
        if against.clip(0).sum() < need_m:
            if against.clip(0).sum() >= MIN_TRAVEL_M:
                why = "moved less than a few of its own lengths (jam jitter)"
            elif why in ("never in a judged cell", "speed jump (ID switch)"):
                why = "never far enough against the flow"
            continue
        ca, cl = np.r_[0, np.cumsum(against)], np.r_[0, np.cumsum(length)]
        for a in range(len(blk)):
            for b in range(a, len(blk)):
                A, L = ca[b + 1] - ca[a], cl[b + 1] - cl[a]
                dur = pieces[blk[b]]["t1"] - pieces[blk[a]]["t0"]
                if A < need_m or (best and A <= best["wrong_m"]):
                    continue
                if dur < MIN_SEC or b - a + 1 < MIN_PIECES:
                    why = "too short in time"
                    continue
                if A / L < STRAIGHTNESS:
                    why = "not straight enough"
                    continue
                if A / dur * 3.6 < need_kph:
                    why = "too slow (pushed / walking / creeping)"
                    continue
                ks = blk[a:b + 1]
                wts = np.array([pieces[k]["dt"] for k in ks])
                best = {"pieces": ks, "wrong_m": float(A), "length_m": float(L), "straight": float(A / L), "dur": float(dur),
                        "kph": float(A / dur * 3.6),
                        "share": float(np.average([info[k][2] for k in ks], weights=wts)),
                        "coh": float(np.average([info[k][3] for k in ks], weights=wts)),
                        "flow": np.mean([info[k][1] for k in ks], axis=0)}
    return best, (None if best else why)


def _path_of(pieces, ks):
    xs = np.concatenate([pieces[k]["xs"] for k in ks])
    ys = np.concatenate([pieces[k]["ys"] for k in ks])
    pts = np.column_stack([xs, ys])
    if len(pts) > PATH_POINTS:
        pts = pts[np.linspace(0, len(pts) - 1, PATH_POINTS).astype(int)]
    return [[round(float(a), 1), round(float(b), 1)] for a, b in pts]


def _flow_words(d):
    """Plain words for the learned flow direction (ground: +D = away from the camera)."""
    if abs(d[1]) >= 0.5:
        return "towards the camera" if d[1] < 0 else "away from the camera"
    return "sideways across the picture (" + ("right" if d[0] > 0 else "left") + ")"


# =============================================================================================== analysis

def analyse(cache_dir, opts=None):
    """Everything: {"events": [...], "views": {view: audit dict}, "grounds", "fields", "meta"}."""
    opts = dict(opts or {})
    cache_dir = Path(cache_dir)
    meta = load_meta(cache_dir)
    size = (int(meta["width"]), int(meta["height"]))
    affines = FrameAffines(load_motion(cache_dir, opts))
    views = load_views(cache_dir, size)
    focal = float(opts.get("focal") or FOCAL_SHORT_SIDES)
    tracks = tracks_by_id(cache_dir)

    # ---- trace rows per track and view
    traces = []              # (tid, cls, view, rows, segments)
    by_view = defaultdict(list)
    id_switched = defaultdict(int)      # view -> tracks dropped because the box hopped onto another vehicle
    for tid, samples in tracks.items():
        cls = track_class(samples)
        if cls in NOT_VEHICLES or len(samples) < MIN_SAMPLES:
            continue
        for v, r in contact_rows(samples, affines, size).items():
            if len(r["t"]) < MIN_SAMPLES:
                continue
            if has_id_switch(r):
                id_switched[v] += 1
                continue
            by_view[v].append((cls, r))
            segs = split_segments(r)
            if segs:
                traces.append((tid, cls, v, r, segs))
    audit = {}
    grounds, fields, events = {}, {}, []
    for v in sorted(set(by_view) | set(id_switched)):
        if v not in by_view:
            audit[v] = {"scale": {"status": "not judged: no usable vehicle tracks in this view"}, "field": None,
                        "vehicles": 0, "candidates": 0, "rejected": {}, "events": 0,
                        "id_switch_tracks_dropped": id_switched[v]}
    for v in sorted(by_view):
        vs = views.get(v, {"size": size})
        gsize = tuple(vs.get("size") or size)
        g = fit_ground(by_view, v, gsize, focal)
        a = {"scale": None, "field": None, "vehicles": len(by_view[v]), "candidates": 0, "rejected": {}, "events": 0,
             "id_switch_tracks_dropped": id_switched.get(v, 0)}
        audit[v] = a
        if g is None:
            a["scale"] = {"status": "not judged: no usable vehicle-size scale in this view"}
            continue
        grounds[v] = g
        a["scale"] = {"status": "ok", "model": g.model, "F_px": round(g.F, 0), **{k: val for k, val in g.fit.items()}}
        if g.model == "perspective":
            a["scale"].update(a_per_m=round(g.a, 5), camera_height_eff_m=round(1.0 / g.a, 2), d_far_m=round(g.d_far, 1))
        else:
            a["scale"].update(px_per_m=round(g.s0, 1), foreshortening=CONST_R)
        # ---- pieces and the field
        field = Field()
        per_track = []
        for tid, cls, tv, r, segs in traces:
            if tv != v:
                continue
            pcs = []
            for i0, i1 in segs:
                pcs.append(build_pieces(r, i0, i1, g))
            per_track.append((tid, cls, r, pcs))
            for pc in pcs:
                field.add_track(pc)
        field.finish()
        fields[v] = field
        a["field"] = field.summary()
        speeds = [p["kph"] for tid, cls, r, pcs in per_track if cls in CAR_CLASSES for pc in pcs for p in pc
                  if TRAIN_MIN_KPH <= p["kph"] <= MAX_KPH]
        if speeds:
            a["speed_check"] = {"cars_median_kph": round(float(np.median(speeds)), 1), "n_pieces": len(speeds),
                                "note": "plausible road speed; a value far from it means F (focal) is off"}
        # ---- judge
        cands = []
        for tid, cls, r, pcs in per_track:
            best = None
            for pc in pcs:
                cand, why = judge_pieces(pc, field, cls)
                if cand is not None:
                    t_a, t_b = pc[cand["pieces"][0]]["t0"], pc[cand["pieces"][-1]]["t1"]
                    rigid, ratio = box_rigid(r, t_a, t_b)
                    if not rigid:
                        cand, why = None, "box changed size instead of moving (top edge stayed while the bottom ran)"
                    elif not moved_enough_px(r, pc, cand["pieces"])[0]:
                        cand, why = None, "barely moved in the picture (far-away box flicker, not a vehicle moving)"
                if cand is None:
                    if why and pc:
                        a["rejected"][why] = a["rejected"].get(why, 0) + 1
                    continue
                cand["pcs"] = pc
                if best is None or cand["wrong_m"] > best["wrong_m"]:
                    best = cand
            if best is None:
                continue
            ks = best["pieces"]
            pcs_b = best["pcs"]
            mid = pcs_b[ks[len(ks) // 2]]
            conf = confidence(best["wrong_m"], best["straight"], best["kph"], best["share"], g.model == "constant")
            ts = np.concatenate([pcs_b[k]["ts"] for k in ks])
            Xg = np.array([pcs_b[k]["X"] for k in ks])
            Dg = np.array([pcs_b[k]["D"] for k in ks])
            ev = {"code": CODE, "title": TITLE, "confidence": round(float(min(max(conf, 0.0), 1.0)), 3), "tid": int(tid),
                  "cls": cls, "f": int(mid["f"]), "t": round(float(mid["tm"]), 3), "view": int(v),
                  "bbox": [round(float(b), 1) for b in mid["box"]], "path": _path_of(pcs_b, ks),
                  "details": {"wrong_m": round(best["wrong_m"], 1), "kph": round(best["kph"], 1),
                              "straightness": round(best["straight"], 2), "duration_s": round(best["dur"], 1),
                              "t0": round(float(pcs_b[ks[0]]["t0"]), 2), "t1": round(float(pcs_b[ks[-1]]["t1"]), 2),
                              "local_share": round(best["share"], 2), "coherence": round(best["coh"], 2),
                              "flow": _flow_words(best["flow"]), "scale": g.model,
                              "note": "metres and km/h come from vehicle widths and an assumed focal length (about "
                                      "1.5x accuracy along the road)"}}
            cands.append((ev, (np.array([pcs_b[k]["tm"] for k in ks]), Xg, Dg)))
        a["candidates"] = len(cands)
        events.extend(_merge_duplicates(cands))
    for ev in events:
        audit[ev["view"]]["events"] += 1
    for a in audit.values():
        a.update(view_status(a))
    events.sort(key=lambda e: (e["t"], e["tid"]))
    return {"events": events, "views": audit, "grounds": grounds, "fields": fields, "meta": meta, "view_info": views}


def view_status(a):
    """{"status": "ran" | "abstained", "reason": plain words} for one view's audit dict: V4 says why it judged nothing instead of
    silently reporting zero events."""
    scale = a.get("scale") or {}
    if not a.get("vehicles"):
        return {"status": "abstained", "reason": "no usable vehicle tracks in this view"
                + (f" ({a['id_switch_tracks_dropped']} dropped because the tracker kept jumping between vehicles)"
                   if a.get("id_switch_tracks_dropped") else "")}
    if scale.get("status") != "ok":
        return {"status": "abstained", "reason": "too few cars seen to measure vehicle sizes, so distances cannot be judged"}
    field = a.get("field") or {}
    if not field.get("cells_judged"):
        return {"status": "abstained", "reason": "too few vehicles passed (or they went both ways) to learn a majority direction "
                f"({field.get('cells_with_traffic', 0)} road cells had traffic, none with a clear majority)"}
    return {"status": "ran", "reason": None}


def _merge_duplicates(cands):
    """Two events whose ground paths stay within DUP_M over the time they share are one vehicle with two tracker IDs: keep
    the stronger, list the other's id."""
    cands = sorted(cands, key=lambda c: -c[0]["confidence"])
    kept = []
    for ev, (t, X, D) in cands:
        dup = None
        for k_ev, (kt, kX, kD) in kept:
            lo, hi = max(t[0], kt[0]), min(t[-1], kt[-1])
            if hi < lo:
                continue
            grid = np.linspace(lo, hi, 8)
            d = np.hypot(np.interp(grid, t, X) - np.interp(grid, kt, kX), np.interp(grid, t, D) - np.interp(grid, kt, kD))
            if float(np.median(d)) < DUP_M:
                dup = k_ev
                break
        if dup is not None:
            dup["details"].setdefault("merged_tids", []).append(ev["tid"])
        else:
            kept.append((ev, (t, X, D)))
    return [k[0] for k in kept]


# =============================================================================================== debug picture

def render_view(cache_dir, an, view, out_path):
    """The learned direction field on the view's background picture (arrows, green = strong majority, amber = weaker; a grey
    x = traffic seen but the flow is mixed so the cell is not judged) and flagged paths in red."""
    info = an["view_info"].get(view) or {}
    img = None
    if info.get("image") and Path(info["image"]).is_file():
        img = cv2.imread(str(info["image"]))
    sc = float(info.get("scale") or 1.0)
    if img is None:
        sz = info.get("size") or (an["meta"]["width"], an["meta"]["height"])
        img = np.full((int(sz[1] * sc), int(sz[0] * sc), 3), 90, np.uint8)
    img = (img * 0.65).astype(np.uint8)
    h, w = img.shape[:2]
    g, field = an["grounds"].get(view), an["fields"].get(view)
    n_judged = n_seen = 0
    thick = max(2, w // 450)
    if g is not None and field is not None and field.judged is not None and field.judged.size:
        # arrows on a picture lattice (a ground cell is a few pixels wide far away: one arrow per cell would be a carpet)
        alen = min(w, h) / 22.0                       # arrow length; the lattice is a bit wider so arrows do not touch
        for py in np.arange(alen, h, 1.4 * alen):
            for px in np.arange(alen / 2, w, 1.4 * alen):
                X, D = g.to_ground(px / sc, py / sc)
                X, D = float(X), float(D)
                if g.model == "perspective" and (D > g.d_edge or py / sc <= g.y_far):
                    continue
                ix, idd = field.cell_of(X, D)
                i, j = ix - field.ix0, idd - field.id0
                if not (0 <= i < field.shape[0] and 0 <= j < field.shape[1]) or field.weight[i, j] < 1.0:
                    continue
                n_seen += 1
                if not field.judged[i, j]:
                    s = max(4, w // 160)
                    cv2.line(img, (int(px - s), int(py - s)), (int(px + s), int(py + s)), (170, 170, 170), 2, cv2.LINE_AA)
                    cv2.line(img, (int(px - s), int(py + s)), (int(px + s), int(py - s)), (170, 170, 170), 2, cv2.LINE_AA)
                    continue
                n_judged += 1
                d = field.dir[i, j]
                ex, ey = g.to_image(np.array([X + 4.0 * d[0]]), np.array([D + 4.0 * d[1]]))
                v = np.array([float(ex[0]) * sc - px, float(ey[0]) * sc - py])
                n = np.hypot(*v)
                if n < 1e-6:
                    continue
                v = v / n * alen
                strong = field.share[i, j] >= 0.9 and field.coh[i, j] >= 0.8
                col = (60, 220, 60) if strong else (0, 190, 255)
                p0 = (int(px - v[0] / 2), int(py - v[1] / 2))
                p1 = (int(px + v[0] / 2), int(py + v[1] / 2))
                cv2.arrowedLine(img, p0, p1, (0, 0, 0), thick + 2, cv2.LINE_AA, tipLength=0.4)
                cv2.arrowedLine(img, p0, p1, col, thick, cv2.LINE_AA, tipLength=0.4)
    flagged = [e for e in an["events"] if e["view"] == view]
    for e in flagged:
        pts = np.int32(np.array(e["path"], float) * sc)
        if len(pts) >= 2:
            cv2.polylines(img, [pts], False, (0, 0, 0), thick + 3, cv2.LINE_AA)
            cv2.polylines(img, [pts], False, BOX_COLOUR, thick + 1, cv2.LINE_AA)
            cv2.arrowedLine(img, tuple(int(c) for c in pts[-2]), tuple(int(c) for c in pts[-1]), BOX_COLOUR, thick + 1,
                            cv2.LINE_AA, tipLength=0.9)
        cv2.putText(img, f"#{e['tid']}", (int(pts[-1][0]) + 6, int(pts[-1][1])), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * w / 1350 + 0.3,
                    BOX_COLOUR, 2, cv2.LINE_AA)
    model = g.model if g is not None else "no scale"
    txt = f"view {view}: arrows = learned flow (green strong, amber weaker), x = traffic but mixed flow, red = wrong-way ({len(flagged)}); {model}"
    cv2.rectangle(img, (0, 0), (w, int(34 * w / 1350 + 8)), (0, 0, 0), -1)
    cv2.putText(img, txt, (8, int(26 * w / 1350 + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * w / 1350 + 0.2, (255, 255, 255), 1,
                cv2.LINE_AA)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 82])


# =============================================================================================== API

def detect(cache_dir, opts=None, analysis=None):
    """V4 events for a cache (rules/events.json schema). Also writes rules/wrongway.json and, unless opts debug=0,
    rules/wrongway_view<N>.jpg for every view that has a scale."""
    opts = dict(opts or {})
    cache_dir = Path(cache_dir)
    an = analysis or analyse(cache_dir, opts)
    out = cache_dir / "rules"
    out.mkdir(parents=True, exist_ok=True)
    doc = {"version": VERSION, "events": len(an["events"]),
           "views": {str(k): v for k, v in an["views"].items()},
           "params": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))}}
    (out / "wrongway.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    if str(opts.get("debug", "1")) != "0":
        for v in an["grounds"]:
            render_view(cache_dir, an, v, out / f"wrongway_view{v}.jpg")
    return an["events"]


def run(cache_dir, opts=None):
    """Stand-alone: detect + a small summary (the rules stage calls detect() itself)."""
    events = detect(cache_dir, opts)
    return {"events": len(events)}
