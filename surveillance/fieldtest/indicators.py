"""Turn-indicator lamps: harvest amber/red lamp evidence per vehicle, then decide who was blinking, and on which side.

Two halves, like plates.py and background.py:

  IndicatorHarvester (consumer, one pass over the video)
      For every motorised vehicle that is big enough, on every processed frame: the box crop is shrunk to 96x60, scored
      for AMBER (turn lamp) and RED (brake lamp) with a hue/saturation/value window, and max-pooled to a 32x20 grid.
      That is 2 x 640 bytes per vehicle per frame (compressed, sparse: a few hundred KB per minute of video), written
      to <cache>/indicators/part_NNNN.npz. The picture itself is not kept: the evidence grid is what the detector
      needs, and the strips are re-rendered from the video on demand. Max-pooling (not averaging) keeps a small lit
      lamp visible, and makes the grid insensitive to the +-3 % jitter of the tracker box.

  signal_state(cache_dir, tid, t0, t1)   (what rules.py asks)
      -> {"left": bool|None, "right": bool|None, "hazard": bool, "confidence": float, "n": int, ...}
      left/right are the VEHICLE's own sides (not the image's), None = could not tell. The mapping needs to know which
      way the vehicle faces: video 1 sees vehicles from the front, video 2 from behind, and the track's motion in the
      image tells (down the image = coming towards the camera = we see its front: image-left is its RIGHT side).

  run(cache_dir, opts)   (the post stage)
      <cache>/indicators/summary.json (per track: blinking / side / time spans / why not judged) and
      <cache>/indicators/strips/<tid>.jpg for a handful of tracks, so a human can check the verdicts by eye.

HOW A BLINK IS RECOGNISED. Per side (the outer third of the box width on the image-left and image-right), per colour:
the per-cell "off level" (a low percentile over the window) is subtracted, so a steadily amber body or a steady brake lamp
disappears; the cell with the most left-over energy is the lamp; its +-2-cell neighbourhood maximum over time is the lamp
signal (jitter-proof); a 3-sample median kills one-frame glints; a hysteresis threshold turns it into pulses; the pulses
must be 0.12-0.9 s long and repeat 0.35-1.4 s apart (1-2 Hz, with one missed pulse tolerated), at least twice. One side
only = that side's indicator; both sides in step = hazard lamps; both sides but not in step = ambiguous = None.
Brake lamps are steady (no repeating pulses) so they are not blinks; red-lamp blinking is accepted only on ONE side
(a car whose turn lamp is red), because a symmetric red pulse train could just as well be brake pumping.

HONESTY RULES. None (could not tell) when: the cache is sampled too coarsely, too few samples in the window, the
vehicle is too small for its lamps to be a few pixels wide, the box is not shaped like a front/rear view (a flat strip is a
side view or a fragment), the side's outer third is hidden by nearer vehicles (measured per third of the box, not per box:
a car half behind another one still shows its other lamp) or cut by the frame edge, or the class has no indicators.
"No blinking" (False) is only claimed for a side seen well: at least NO_BLINK_MIN_VALID of the window's samples, over at
least NO_BLINK_MIN_SPAN seconds, without a hole longer than ABSENCE_MAX_GAP (a blink falling in a hole is not "no blink"),
and with no yellow/red paint at the lamp spot (a tan SUV, a red car: a lit lamp could not be told from the paint, and the
paint's own jitter must not pass for a blink: the lamp cell has to go DARK at some point, OFF_RAW_MAX). A blink that IS
found is reported even when the view is poor, because a false "no indicator" is the costly error here.
"""

import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .cache import load_meta

# ---- which vehicles are judged ---------------------------------------------------------------------------------
INDICATOR_CLASSES = ("Bus", "Car", "CNG", "Leguna", "Motorbike", "MPV", "Pickup", "Truck")   # fitted with turn lamps
NO_INDICATOR_CLASSES = ("Bicycle", "Rickshaw", "Van", "Wheelbarrow", "Pedestrian", "Easybike", "PowerTiller",
                        "Bhotbhoti")        # pedal / hand / e-rickshaw / tractor-like: no lamps to judge, never V12

# ---- harvest ---------------------------------------------------------------------------------------------------
GRID_W, GRID_H = 32, 20          # evidence grid kept per sample
WORK_W, WORK_H = 96, 60          # crop is shrunk to this before scoring (3x3 max-pool gives the grid)
MIN_HARVEST_W, MIN_HARVEST_H = 40, 30      # px, full resolution: smaller boxes cannot show a lamp, not stored
FLUSH_EVERY = 4000               # samples per part file: bounds memory, parts compress well
EDGE_PX = 3                      # a box edge within this of the frame border is "cut by the frame"
PART_PREFIX = "part_"
# amber lamp (measured on a lit rear indicator: H 12-30 / S 110-255 / V 150-255 in OpenCV units) and brake lamp
# (lit red: H <= 6 or >= 172, S ~160, V ~150, dimmer than the amber)
AMBER_H = ((6, 0.0), (11, 1.0), (27, 1.0), (33, 0.0))        # hue (0-179) -> weight, piecewise linear
RED_H_LOW = ((0, 1.0), (6, 1.0), (10, 0.0))
RED_H_HIGH = ((168, 0.0), (173, 1.0), (179, 1.0))
SAT_RAMP = ((80, 0.0), (170, 1.0))
VAL_RAMP_AMBER = ((110, 0.0), (200, 1.0))
VAL_RAMP_RED = ((90, 0.0), (160, 1.0))

# ---- facing ----------------------------------------------------------------------------------------------------
FACING_MIN_REL_DISP = 0.2        # the box centre must move 20 % of the box height to call the direction of travel
FACING_MIN_SAMPLES = 8
FACING_MIN_SECONDS = 1.0
FACING_PRIOR_SHARE = 0.7         # share of the (weighted) votes the majority direction needs to become the video prior

# ---- judging ---------------------------------------------------------------------------------------------------
MIN_FPS = 6.0                    # below this, 2 Hz blinking cannot be resolved (needs > 2 samples per half period)
MIN_JUDGE_W = 90                 # px of box width; a lamp is ~9 % of a car's width, below ~8 px it is mush
MIN_ASPECT, MAX_ASPECT = 0.5, 2.2   # box width/height of a vehicle seen from the front or rear (cars ~1.0-1.7, motorbikes
                                 # ~0.6-0.9); a flat wide box (5-6) is a side view or a fragment of a vehicle: no lamps in it
OCC_MAX = 0.35                   # samples covered more than this by nearer boxes are not used
MIN_VALID_FRAC = 0.5             # a side needs this share of its window samples to be valid
MIN_SAMPLES = 8
SIDE_FRAC = 1 / 3                # the outer third of the box width on each side holds the lamps (centre: plate, stop lamp)
NEIGHBOUR = 2                    # lamp signal = max over this many cells around the lamp cell: absorbs box jitter
BASE_PCT = 20                    # per-cell off level = this percentile over the window
HI_PCT = 92                      # on level = this percentile
AMP_MIN_AMBER = 70               # of 255: a lit lamp pulses by ~150-250, noise and washed-out lamps by < 50
AMP_MIN_RED = 60
PAINT_CELLS_MAX = 4              # ... and if this many cells of the side are steadily amber/red, the vehicle is painted that
                                 # colour there (tan SUV, red car): a lit lamp could not be told from the paint either
OFF_RAW_MAX = 110                # of 255: a lamp is DARK (or at least not amber/red) between blinks; the lamp cell's raw
                                 # evidence must fall below this at least a fifth of the time, else it is paint, not a lamp
ON_FRAC, OFF_FRAC = 0.55, 0.35   # hysteresis between the off and on level
MIN_ON, MAX_ON = 0.12, 0.9       # s: a blink's lit time (glints are shorter, steady lamps longer)
MIN_PERIOD, MAX_PERIOD = 0.35, 1.4     # s between successive lit starts (60-120/min with margin)
MIN_BLINKS = 2                   # complete pulses needed
MAX_REL_JITTER = 0.4             # std/mean of the intervals between pulses
GAP_FACTOR = 3.5                 # a pause of more than this many sample intervals breaks a pulse
SYNC_MIN_CORR = 0.5              # both sides blinking in step above this correlation = hazard lamps
DOMINANCE = 1.5                  # when both sides blink out of step, the stronger one must win by this factor
NO_BLINK_MIN_SPAN = 2.0          # s of good view before "not blinking" may be said
NO_BLINK_MIN_VALID = 0.7         # ...from at least this share of the window's samples,
BOTTOM_CUT_MAX = 0.3             # ...and with the bottom of the box on the frame edge in less than this share of the samples
                                 # (rear lamps sit low: a vehicle cut off at the bottom may have its lamps outside the picture)
ABSENCE_MAX_GAP = 0.35           # ...with no hole in the good samples longer than this (a lit blink lasts >= 0.25 s: every
                                 # pulse must have a good sample, or the "no blinking" is a statement about the holes)
NO_BLINK_CONF_CAP = 0.85         # never fully sure that nothing blinked

# ---- summary / strips ------------------------------------------------------------------------------------------
WINDOW_SEC, STRIDE_SEC = 4.0, 1.0      # sliding window for the per-track summary
SPAN_MERGE_SEC = 1.6             # pulses closer than this belong to one blinking episode
STRIP_THUMB = (150, 100)
STRIP_COLS = 10
STRIP_SEC = 4.0

_LOOKUPS = {}


def _lut(points):
    return np.interp(np.arange(256), [p[0] for p in points], [p[1] for p in points]).astype(np.float32)


def _luts():
    if not _LOOKUPS:
        _LOOKUPS.update(amber_h=_lut(AMBER_H), red_h=np.maximum(_lut(RED_H_LOW), _lut(RED_H_HIGH)),
                        sat=_lut(SAT_RAMP), val_a=_lut(VAL_RAMP_AMBER), val_r=_lut(VAL_RAMP_RED))
    return _LOOKUPS


# ============================================================ harvesting

def crop_scores(crop):
    """(amber, red): two (GRID_H, GRID_W) uint8 maps for one vehicle crop (BGR, any size).

    The crop is first thinned by an integer stride (cheap on 8K: a 1500 px crop is read 1 in 4 pixels), then area-averaged
    to WORK_W x WORK_H, scored per pixel and max-pooled 3x3."""
    h, w = crop.shape[:2]
    s = max(1, min(w // (WORK_W * 3), h // (WORK_H * 3)))
    if s > 1:
        crop = crop[::s, ::s]
    small = cv2.resize(np.ascontiguousarray(crop), (WORK_W, WORK_H), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    L = _luts()
    amber = L["amber_h"][hue] * L["sat"][sat] * L["val_a"][val]
    red = L["red_h"][hue] * L["sat"][sat] * L["val_r"][val]
    ky, kx = WORK_H // GRID_H, WORK_W // GRID_W
    pool = lambda m: (m.reshape(GRID_H, ky, GRID_W, kx).max(axis=(1, 3)) * 255 + 0.5).astype(np.uint8)
    return pool(amber), pool(red)


def occlusion(box, others):
    """Fraction of `box` hidden by nearer boxes (bottom edge lower in the image = nearer to the camera, true for both
    videos: the camera looks along the road from above). Overlaps are added and clipped, an upper bound."""
    x1, y1, x2, y2 = box
    area = max((x2 - x1) * (y2 - y1), 1e-6)
    cover = 0.0
    for ox1, oy1, ox2, oy2 in others:
        if oy2 <= y2:
            continue
        iw, ih = min(x2, ox2) - max(x1, ox1), min(y2, oy2) - max(y1, oy1)
        if iw > 0 and ih > 0:
            cover += iw * ih / area
    return min(cover, 1.0)


def occlusion_cols(box, others, n=3):
    """Like occlusion() but per vertical slice of the box (n=3: left third, middle, right third): the lamps are in the
    outer thirds, and a car beside/behind-left of another is hidden on one side only. -> n floats 0..1."""
    x1, y1, x2, y2 = box
    w = max(x2 - x1, 1e-6)
    out = []
    for k in range(n):
        a, b = x1 + w * k / n, x1 + w * (k + 1) / n
        area = max((b - a) * (y2 - y1), 1e-6)
        cover = 0.0
        for ox1, oy1, ox2, oy2 in others:
            if oy2 <= y2:
                continue
            iw, ih = min(b, ox2) - max(a, ox1), min(y2, oy2) - max(y1, oy1)
            if iw > 0 and ih > 0:
                cover += iw * ih / area
        out.append(min(cover, 1.0))
    return out


class IndicatorHarvester:
    """Consumer: see the module docstring. Cheap per frame (a handful of tiny crops), writes parts as it goes."""

    name = "indicators"

    def start(self, meta, out_dir):
        self.dir = Path(out_dir) / "indicators"
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in self.dir.glob(PART_PREFIX + "*.npz"):
            old.unlink()
        self.W, self.H = int(meta["width"]), int(meta["height"])
        self.meta = {k: meta[k] for k in ("fps", "step", "width", "height") if k in meta}
        self.parts, self.n_total, self.seen = [], 0, set()
        self._reset()

    def _reset(self):
        self.buf = {k: [] for k in ("f", "tid", "t", "box", "occ", "edge", "cls", "A", "R")}

    def on_frame(self, frame, f, t, objs):
        boxes = [o.box for o in objs]
        for o in objs:
            if o.cls not in INDICATOR_CLASSES:
                continue
            x1, y1, x2, y2 = o.box
            if x2 - x1 < MIN_HARVEST_W or y2 - y1 < MIN_HARVEST_H:
                continue
            crop = frame[int(y1):int(math.ceil(y2)), int(x1):int(math.ceil(x2))]
            if crop.size == 0:
                continue
            amber, red = crop_scores(crop)
            edge = (x1 <= EDGE_PX) | ((x2 >= self.W - EDGE_PX) << 1) | ((y1 <= EDGE_PX) << 2) \
                | ((y2 >= self.H - EDGE_PX) << 3)
            b = self.buf
            b["f"].append(f), b["tid"].append(o.tid), b["t"].append(t), b["box"].append(o.box)
            b["occ"].append([int(round(255 * v)) for v in occlusion_cols(o.box, boxes)]), b["edge"].append(edge)
            b["cls"].append(INDICATOR_CLASSES.index(o.cls)), b["A"].append(amber), b["R"].append(red)
        if len(self.buf["f"]) >= FLUSH_EVERY:
            self._flush()

    def _flush(self):
        n = len(self.buf["f"])
        if not n:
            return
        b = self.buf
        name = f"{PART_PREFIX}{len(self.parts):04d}.npz"
        np.savez_compressed(
            self.dir / name, f=np.int32(b["f"]), tid=np.int32(b["tid"]), t=np.float32(b["t"]),
            box=np.float32(b["box"]).reshape(n, 4), occ=np.uint8(b["occ"]).reshape(n, 3), edge=np.uint8(b["edge"]),
            cls=np.uint8(b["cls"]), A=np.uint8(b["A"]).reshape(n, GRID_H, GRID_W),
            R=np.uint8(b["R"]).reshape(n, GRID_H, GRID_W))
        self.parts.append(name)
        self.n_total += n
        self.seen.update(b["tid"])
        self._reset()

    def finish(self):
        self._flush()
        index = {"version": 1, "grid": [GRID_W, GRID_H], "classes": list(INDICATOR_CLASSES), "parts": self.parts,
                 "n_samples": self.n_total, "n_tracks": len(self.seen), **self.meta}
        (self.dir / "index.json").write_text(json.dumps(index, indent=1) + "\n")


# ============================================================ loading

class TrackData:
    """One vehicle's harvested samples, in frame order. Arrays share the first axis."""

    __slots__ = ("tid", "f", "t", "box", "occ", "edge", "A", "R", "cls")

    def __init__(self, tid, f, t, box, occ, edge, A, R, cls):
        self.tid, self.f, self.t, self.box, self.occ, self.edge, self.A, self.R, self.cls = \
            tid, f, t, box, occ, edge, A, R, cls

    def __len__(self):
        return len(self.f)


def load_samples(cache_dir):
    """({tid: TrackData}, index dict) from <cache>/indicators/. ({}, None) when nothing was harvested."""
    d = Path(cache_dir) / "indicators"
    idx_path = d / "index.json"
    if not idx_path.exists():
        return {}, None
    index = json.loads(idx_path.read_text())
    cols = {k: [] for k in ("f", "tid", "t", "box", "occ", "edge", "cls", "A", "R")}
    for name in index["parts"]:
        with np.load(d / name) as z:
            for k in cols:
                cols[k].append(z[k])
    if not cols["f"]:
        return {}, index
    cat = {k: np.concatenate(v) for k, v in cols.items()}
    if cat["occ"].ndim == 1:                    # older harvests: one occlusion number per box
        cat["occ"] = np.repeat(cat["occ"][:, None], 3, axis=1)
    order = np.lexsort((cat["f"], cat["tid"]))
    cat = {k: v[order] for k, v in cat.items()}
    tracks = {}
    bounds = np.flatnonzero(np.diff(cat["tid"])) + 1
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(order)]):
        tid = int(cat["tid"][lo])
        tracks[tid] = TrackData(tid, *(cat[k][lo:hi] for k in ("f", "t", "box", "occ", "edge", "A", "R", "cls")))
    return tracks, index


def _track_classes(cache_dir):
    """{tid: majority class over ALL cached frames}: the harvester only stores indicator-capable classes, but a
    rickshaw that the detector calls 'Car' for a few frames must still be a rickshaw."""
    from .cache import iter_frames
    votes = {}
    for _, _, objs in iter_frames(cache_dir):
        for o in objs:
            votes.setdefault(o.tid, Counter())[o.cls] += 1
    return {tid: c.most_common(1)[0][0] for tid, c in votes.items()}


# ============================================================ facing

def track_facing(t, box, min_rel=FACING_MIN_REL_DISP):
    """(+1 | -1 | 0, rel): +1 = coming towards the camera (we see the front), -1 = going away (we see the back), 0 = could
    not tell. Both cameras look along the road from above, so towards the camera = down the image. `rel` is the signed
    movement of the box centre as a fraction of the box height (the vote weight in video_facing)."""
    t, box = np.asarray(t, float), np.asarray(box, float)
    if len(t) < FACING_MIN_SAMPLES or t[-1] - t[0] < FACING_MIN_SECONDS:
        return 0, 0.0
    cy = (box[:, 1] + box[:, 3]) / 2
    slope = np.polyfit(t - t[0], cy, 1)[0]
    rel = slope * (t[-1] - t[0]) / max(float(np.median(box[:, 3] - box[:, 1])), 1.0)
    return (0 if abs(rel) < min_rel else (1 if rel > 0 else -1)), float(rel)


def video_facing(rels):
    """Direction most vehicles in this video travel: +1/-1, or 0 when it is not clear. rels: signed `rel` values."""
    rels = [r for r in rels if r]
    if not rels:
        return 0
    w = sum(min(abs(r), 1.0) for r in rels)
    up = sum(min(abs(r), 1.0) for r in rels if r > 0) / w
    return 1 if up >= FACING_PRIOR_SHARE else (-1 if 1 - up >= FACING_PRIOR_SHARE else 0)


def vehicle_side(image_side, facing):
    """The vehicle's own side ("left"/"right") for an image side, given what we see of it: +1 front, -1 rear, 0 unknown
    -> None. From behind, image-left is the vehicle's left; from the front it is its right."""
    if not facing or image_side not in ("left", "right"):
        return None
    flip = facing > 0
    return {"left": "right", "right": "left"}[image_side] if flip else image_side


# ============================================================ blink detector (pure numpy, tested on synthetic signals)

def _median3(x):
    if len(x) < 3:
        return x
    y = x.copy()
    y[1:-1] = np.median(np.stack([x[:-2], x[1:-1], x[2:]]), axis=0)
    return y


def pulses_of(x, t, amp_min, dt):
    """Hysteresis threshold of one lamp signal -> (lo, hi, pulses). A pulse is {"on": t_on, "off": t_off | None,
    "clean": bool}: `clean` = it began after an off sample and ended before the window did (a complete pulse).
    A pause longer than GAP_FACTOR sample intervals abandons the open pulse (we cannot know it was still lit)."""
    lo, hi = np.percentile(x, [BASE_PCT, HI_PCT])
    amp = hi - lo
    if amp < amp_min:
        return float(lo), float(hi), []
    on_thr, off_thr = lo + ON_FRAC * amp, lo + OFF_FRAC * amp
    pulses, open_p, seen_off = [], None, False
    for i in range(len(x)):
        if i and t[i] - t[i - 1] > GAP_FACTOR * dt:
            open_p, seen_off = None, False
        if open_p is None:
            if x[i] <= off_thr:
                seen_off = True
            elif x[i] >= on_thr:
                open_p = {"on": float(t[i]), "off": None, "clean": seen_off}
        elif x[i] <= off_thr:
            open_p["off"] = float(t[i])
            pulses.append(open_p)
            open_p, seen_off = None, True
    if open_p is not None:
        pulses.append(open_p)
    return float(lo), float(hi), pulses


def blink_chain(pulses, dt):
    """The best run of complete pulses that look like an indicator -> dict(n, period, jitter, pulses) or None.
    Pulses must be MIN_ON..MAX_ON long; consecutive starts MIN_PERIOD..MAX_PERIOD apart (one missed pulse = an interval
    of two periods is tolerated once per chain, because a lamp half-hidden for a moment drops a pulse)."""
    good = [p for p in pulses if p["clean"] and p["off"] is not None and MIN_ON - 0.5 * dt <= p["off"] - p["on"] <= MAX_ON]
    best, chain, misses = None, [], 0

    def score(c):
        return len(c) - 0.01 * len(c)

    for p in good:
        if chain:
            gap = p["on"] - chain[-1]["on"]
            if MIN_PERIOD <= gap <= MAX_PERIOD:
                chain.append(p)
                continue
            if 2 * MIN_PERIOD <= gap <= 2 * MAX_PERIOD and misses < 1:
                chain.append(p)
                misses += 1
                continue
        if chain and (best is None or score(chain) > score(best)):
            best = chain
        chain, misses = [p], 0
    if chain and (best is None or score(chain) > score(best)):
        best = chain
    if not best or len(best) < MIN_BLINKS:
        return None
    gaps = np.diff([p["on"] for p in best])
    period = float(np.median(gaps))
    units = np.maximum(np.round(gaps / max(period, 1e-6)), 1)
    jitter = float(np.std(gaps / units) / max(period, 1e-6))
    if jitter > MAX_REL_JITTER:
        return None
    return {"n": len(best), "period": period, "jitter": jitter, "pulses": best}


def lamp_signal(grid, cols):
    """(signal (n,), cell (y, x), energy, raw (n,)): the lamp of one side from an evidence stack (n, GRID_H, GRID_W) and the
    column range `cols` = (c0, c1). Off level removed per cell; the cell with the highest spread between its on and off
    level (smoothed over 3x3, so a lamp wider than a cell wins as a whole) is the lamp; its neighbourhood maximum is the
    signal. `raw` is the same neighbourhood maximum WITHOUT the off level removed: how amber (red) that spot really is."""
    g = grid[:, :, cols[0]:cols[1]].astype(np.float32)
    base = np.percentile(g, BASE_PCT, axis=0)
    dev = np.maximum(g - base, 0)
    spread = np.percentile(dev, HI_PCT, axis=0)
    score = cv2.blur(spread, (3, 3))
    y, x = np.unravel_index(int(np.argmax(score)), score.shape)
    y0, y1 = max(y - NEIGHBOUR, 0), min(y + NEIGHBOUR + 1, dev.shape[1])
    x0, x1 = max(x - NEIGHBOUR, 0), min(x + NEIGHBOUR + 1, dev.shape[2])
    sig = dev[:, y0:y1, x0:x1].max(axis=(1, 2))
    raw = g[:, y0:y1, x0:x1].max(axis=(1, 2))
    return sig, (int(y), int(x + cols[0])), float(score[y, x]), raw


def _on_grid(pulses, t0, t1, dt):
    """0/1 lit-state of a pulse list on a regular time grid, for the sync test."""
    grid = np.arange(t0, t1, dt)
    on = np.zeros(len(grid))
    for p in pulses:
        end = p["off"] if p["off"] is not None else t1
        on[(grid >= p["on"]) & (grid < end)] = 1.0
    return on


def analyse_side(grid, t, cols, amp_min, dt):
    """One side, one colour -> {"found", "chain", "amp", "cell", "signal", "pulses", "lo", "hi", "body"}.

    body = True when the lamp cell never goes dark (its off level is above OFF_RAW_MAX), or several cells of the side
    never do: a yellow or red PAINTED panel there. A blink is accepted only when the chosen lamp cell itself does go dark;
    `body` additionally forbids the claim "not blinking" (a lit lamp could not be told from the paint). Fluctuations of such a cell (box jitter, shade) are not blinking, and a real lamp on it could not be seen
    either, so the side is neither "blinking" nor "not blinking" (the caller turns it into None)."""
    if len(t) < MIN_SAMPLES:
        return {"found": False, "chain": None, "amp": 0.0, "cell": None, "signal": np.zeros(len(t)), "pulses": [],
                "body": False}
    sig, cell, _, raw = lamp_signal(grid, cols)
    sig = _median3(sig)
    lo, hi, pulses = pulses_of(sig, t, amp_min, dt)
    steady = int((np.percentile(grid[:, :, cols[0]:cols[1]], BASE_PCT, axis=0) > OFF_RAW_MAX).sum())
    lamp_is_paint = bool(np.percentile(raw, BASE_PCT) > OFF_RAW_MAX)
    chain = blink_chain(pulses, dt) if pulses and not lamp_is_paint else None
    return {"found": chain is not None, "chain": chain, "amp": hi - lo, "cell": cell, "signal": sig, "pulses": pulses,
            "lo": lo, "hi": hi, "body": lamp_is_paint or steady >= PAINT_CELLS_MAX}


def chain_confidence(res):
    """0..1 for a found blink: contrast, number of pulses and regularity."""
    ch = res["chain"]
    contrast = min(res["amp"] / 160.0, 1.0)
    count = min(ch["n"] / 4.0, 1.0)
    regular = 1.0 - min(ch["jitter"] / MAX_REL_JITTER, 1.0) * 0.5
    return float(round(0.15 + 0.85 * contrast * (0.4 + 0.6 * count) * regular, 3))


def judge(td, t0, t1, facing=0, frame_dt=None, min_width=MIN_JUDGE_W):
    """The signalling state of one vehicle in [t0, t1]. td: TrackData; facing: +1 front, -1 rear, 0 unknown.

    Returns {"left", "right", "hazard", "confidence", "n", "reason", "facing", "image": {"left": {...}, "right": {...}}}
    where left/right are the VEHICLE's sides (True / False / None = could not tell)."""
    out = {"left": None, "right": None, "hazard": False, "confidence": 0.0, "n": 0, "reason": "", "facing": facing,
           "image": {}}
    sel = np.flatnonzero((td.t >= t0) & (td.t <= t1))
    out["n"] = int(len(sel))
    if frame_dt is None:
        frame_dt = float(np.median(np.diff(td.t))) if len(td) > 1 else 1.0
    if frame_dt > 1.0 / MIN_FPS:
        out["reason"] = f"sampling too coarse ({1 / frame_dt:.1f} fps)"
        return out
    if len(sel) < MIN_SAMPLES:
        out["reason"] = "too few samples in the window"
        return out
    width = float(np.median(td.box[sel, 2] - td.box[sel, 0]))
    if width < min_width:
        out["reason"] = f"vehicle too small ({width:.0f}px wide)"
        return out
    aspect = float(np.median((td.box[sel, 2] - td.box[sel, 0]) / np.maximum(td.box[sel, 3] - td.box[sel, 1], 1.0)))
    if not MIN_ASPECT <= aspect <= MAX_ASPECT:
        out["reason"] = f"box shape {aspect:.1f} is not a front/rear view of a vehicle"
        return out
    c = int(round(GRID_W * SIDE_FRAC))
    sides = {"left": (0, c), "right": (GRID_W - c, GRID_W)}
    cut_bit, occ_col = {"left": 1, "right": 2}, {"left": 0, "right": 2}
    hidden = {side: td.occ[sel, occ_col[side]] > OCC_MAX * 255 for side in sides}
    if min(h.mean() for h in hidden.values()) > 1 - MIN_VALID_FRAC:
        out["reason"] = f"occluded ({min(h.mean() for h in hidden.values()):.0%} of the samples)"
        return out
    res = {}
    for side, cols in sides.items():
        ok = ~hidden[side] & ((td.edge[sel] & cut_bit[side]) == 0)
        use = sel[ok]
        valid = float(ok.mean())
        tu = td.t[use].astype(float)
        gaps = np.diff(tu).tolist() + [tu[0] - td.t[sel[0]], td.t[sel[-1]] - tu[-1]] if len(use) else [1e9]
        r = {"valid": valid, "span": float(tu[-1] - tu[0]) if len(use) > 1 else 0.0, "n": int(len(use)),
             "max_gap": float(max(gaps)), "bottom_cut": float(((td.edge[sel] & 8) != 0).mean())}
        if valid >= MIN_VALID_FRAC:
            r["amber"] = analyse_side(td.A[use], tu, cols, AMP_MIN_AMBER, frame_dt)
            r["red"] = analyse_side(td.R[use], tu, cols, AMP_MIN_RED, frame_dt)
        res[side] = r
    notes = {}                    # why a side could (not) be judged, by IMAGE side: the audit trail for "undetermined"
    for side, r in res.items():
        if r["valid"] < MIN_VALID_FRAC:
            notes[side] = f"hidden or cut by the frame in {1 - r['valid']:.0%} of the samples"
        elif "amber" in r and r["amber"]["body"]:
            notes[side] = "yellow/red paint at the lamp spot"
        elif r["bottom_cut"] > BOTTOM_CUT_MAX:
            notes[side] = "bottom of the vehicle cut off by the frame: its lamps may be outside the picture"
        elif r["span"] < NO_BLINK_MIN_SPAN or r["max_gap"] > ABSENCE_MAX_GAP or r["valid"] < NO_BLINK_MIN_VALID:
            notes[side] = "view too sparse or too short to rule out a blink"
        else:
            notes[side] = "clear view"
    out["side_notes"] = notes
    out["image"] = {s: {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items()
                                                                  if kk in ("found", "amp", "cell", "lo", "hi", "body")})
                        for k, v in r.items()} for s, r in res.items()}

    def found(side, colour):
        r = res[side].get(colour)
        return bool(r and r["found"])

    def can_rule_out(side):
        """May "this side did not blink" be said? Only for a good, long, hole-free view of an unpainted, uncut lamp spot."""
        r = res[side]
        return bool("amber" in r and r["span"] >= NO_BLINK_MIN_SPAN and r["valid"] >= NO_BLINK_MIN_VALID
                    and r["max_gap"] <= ABSENCE_MAX_GAP and r["bottom_cut"] <= BOTTOM_CUT_MAX and not r["amber"]["body"])

    amber_l, amber_r = found("left", "amber"), found("right", "amber")
    red_l, red_r = found("left", "red"), found("right", "red")
    judged = {s for s in res if "amber" in res[s]}
    if not judged:
        out["reason"] = "both sides cut by the frame edge or occluded"
        return out

    state = {"left": None, "right": None}
    conf, hazard, channel, why = 0.0, False, "amber", ""
    if amber_l and amber_r:
        L, R = res["left"]["amber"], res["right"]["amber"]
        g0, g1 = float(td.t[sel[0]]), float(td.t[sel[-1]])
        a, b = _on_grid(L["pulses"], g0, g1, frame_dt), _on_grid(R["pulses"], g0, g1, frame_dt)
        corr = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
        if corr >= SYNC_MIN_CORR:
            hazard, state, conf = True, {"left": True, "right": True}, min(chain_confidence(L), chain_confidence(R))
            why = "both sides blinking in step"
        else:
            cl, cr = chain_confidence(L), chain_confidence(R)
            if max(cl, cr) >= DOMINANCE * min(cl, cr):
                side = "left" if cl > cr else "right"
                state[side], conf, why = True, max(cl, cr) * 0.8, "both sides blinked out of step, stronger side taken"
                other = "right" if side == "left" else "left"
                state[other] = None
            else:
                why = "both sides blinked out of step: ambiguous"
    elif amber_l or amber_r:
        side = "left" if amber_l else "right"
        other = "right" if side == "left" else "left"
        state[side], conf = True, chain_confidence(res[side]["amber"])
        if other in judged and not found(other, "red") and can_rule_out(other):
            state[other] = False
        why = f"amber blinking on the image {side}"
    elif red_l != red_r:
        side = "left" if red_l else "right"
        other = "right" if side == "left" else "left"
        state[side], channel, conf = True, "red", chain_confidence(res[side]["red"]) * 0.7
        state[other] = False if other in judged and can_rule_out(other) else None
        why = f"red lamp blinking on the image {side} (turn lamp inside the brake lamp)"
    elif red_l and red_r:
        why = "both red lamps pulse: brake pumping or hazard lamps, cannot tell"
    else:
        # nothing blinked: say "not blinking" only for sides we could see well enough for long enough
        for side in judged:
            r = res[side]
            state[side] = False if can_rule_out(side) else None
        if all(state[s] is None for s in judged):
            why = ("no blinking seen, but yellow/red paint sits where the lamp is" if any(res[s]["amber"]["body"] for s in judged)
                   else "no blinking seen, but the view was too short to say it did not blink")
        else:
            quality = min(1.0, width / (3.0 * MIN_JUDGE_W)) * min(res[s]["valid"] for s in judged if state[s] is False) \
                * min(1.0, min(res[s]["span"] for s in judged if state[s] is False) / (2 * NO_BLINK_MIN_SPAN))
            conf = min(NO_BLINK_CONF_CAP, quality)
            why = "no blinking seen"
    # image side -> vehicle side
    if hazard:
        out.update(left=True, right=True, hazard=True)
    elif facing:
        left_img, right_img = state["left"], state["right"]
        out.update(left=(left_img if facing < 0 else right_img), right=(right_img if facing < 0 else left_img))
    else:
        if any(v for v in state.values()):
            why += " (which way the vehicle faces is unknown, so the side is not given)"
    out.update(confidence=round(float(conf), 3), reason=f"{why} [{channel}]")
    out["any"] = bool(hazard or any(v for v in state.values()))
    out["_image_state"] = dict(state)
    # the pulses behind the verdict, for the summary spans and the strips: the colour that was used (amber, or red for a
    # red turn lamp); only the sides that were actually found blinking contribute a chain
    colour = "red" if channel == "red" else "amber"
    out["_pulses"] = {s: [(p["on"], p["off"]) for p in res[s][colour]["pulses"]] for s in judged if colour in res[s]}
    out["_chain"] = {s: [(p["on"], p["off"]) for p in res[s][colour]["chain"]["pulses"]]
                     for s in judged if res[s].get(colour) and res[s][colour]["chain"] and state[s]}
    if hazard:
        out["_chain"] = {s: [(p["on"], p["off"]) for p in res[s]["amber"]["chain"]["pulses"]] for s in ("left", "right")}
    return out


# ============================================================ per-cache access

class IndicatorData:
    """Everything signal_state needs from one cache, loaded once."""

    def __init__(self, cache_dir, facing_opt=None):
        self.cache_dir = Path(cache_dir)
        self.tracks, self.index = load_samples(self.cache_dir)
        self.classes = _track_classes(self.cache_dir) if self.tracks else {}
        meta = load_meta(self.cache_dir)
        self.frame_dt = meta["step"] / meta["fps"]
        self.size = (meta["width"], meta["height"])
        self._facing = {}
        rels = {}
        for tid, td in self.tracks.items():
            d, rel = track_facing(td.t, td.box)
            self._facing[tid] = (d, rel)
            rels[tid] = rel
        self.prior = {"front": 1, "rear": -1}.get(facing_opt) if facing_opt in ("front", "rear") \
            else video_facing(list(rels.values()))

    def facing(self, tid):
        """(+1 front | -1 rear | 0 unknown, basis "track" | "video" | "none")."""
        d, _ = self._facing.get(tid, (0, 0.0))
        if d:
            return d, "track"
        return (self.prior, "video") if self.prior else (0, "none")

    def state(self, tid, t0, t1):
        base = {"left": None, "right": None, "hazard": False, "confidence": 0.0, "n": 0}
        td = self.tracks.get(tid)
        cls = self.classes.get(tid)
        if cls in NO_INDICATOR_CLASSES or (cls is not None and cls not in INDICATOR_CLASSES):
            return {**base, "reason": f"class {cls} has no indicators", "facing": 0, "judged": False}
        if td is None:
            return {**base, "reason": "no lamp samples for this track (too small or never harvested)", "facing": 0,
                    "judged": False}
        facing, basis = self.facing(tid)
        r = judge(td, t0, t1, facing, self.frame_dt)
        r["facing_basis"] = basis
        r["judged"] = True
        for k in [k for k in r if k.startswith("_")]:
            del r[k]
        return r


_DATA = {}


def get_data(cache_dir, facing_opt=None, reload=False):
    key = (str(Path(cache_dir).resolve()), facing_opt)
    idx = Path(cache_dir) / "indicators" / "index.json"
    stamp = idx.stat().st_mtime if idx.exists() else None
    if reload or key not in _DATA or _DATA[key][0] != stamp:
        _DATA[key] = (stamp, IndicatorData(cache_dir, facing_opt))
    return _DATA[key][1]


def signal_state(cache_dir, tid, t0, t1, facing=None):
    """What the vehicle's lamps did in [t0, t1] seconds: {"left": bool|None, "right": bool|None, "hazard": bool,
    "confidence": float, "n": int, plus "reason", "facing", ...}. left/right are the vehicle's OWN sides. None = could
    not tell (small, far, occluded, cut by the frame, too short a view, class without indicators, no samples).
    `facing`: "front" | "rear" to override the direction inferred from the motion."""
    return get_data(cache_dir, facing).state(int(tid), float(t0), float(t1))


def facing_of(cache_dir, tid, facing=None):
    """(+1 | -1 | 0, basis) for a track, as signal_state uses it."""
    return get_data(cache_dir, facing).facing(int(tid))


# ============================================================ stage: summary + strips

def summarise_track(td, data, cls):
    """Slide a window over one track: {"blinking": True|False|None, "side", "spans", ...}."""
    facing, basis = data.facing(td.tid)
    out = {"cls": cls, "facing": {1: "front", -1: "rear", 0: "unknown"}[facing], "facing_basis": basis,
           "n_samples": int(len(td)), "t0": float(td.t[0]), "t1": float(td.t[-1]),
           "width_px": round(float(np.median(td.box[:, 2] - td.box[:, 0])), 1)}
    wins, pulse_set, best = 0, {}, None
    clear = unknown = 0
    t = float(td.t[0])
    while t <= td.t[-1] - 1.0 or t == float(td.t[0]):
        r = judge(td, t, t + WINDOW_SEC, facing, data.frame_dt)
        if r.get("any"):
            for side, pulses in r["_chain"].items():
                for on, off in pulses:      # windows overlap: the same pulse is seen several times, keep it once
                    key = (side, round(on / 0.1), r["hazard"])
                    old = pulse_set.get(key)
                    if old is None or r["confidence"] > old[3]:
                        pulse_set[key] = (on, off if off is not None else on + 0.3, side, r["confidence"], r["hazard"])
            if best is None or r["confidence"] > best[1]["confidence"]:
                best = (t, r)
            wins += 1
        elif r["left"] is False or r["right"] is False:
            clear += 1
        else:
            unknown += 1
        t += STRIDE_SEC
    spans = []
    for on, off, side, conf, hazard in sorted(pulse_set.values()):
        label = "hazard" if hazard else (vehicle_side(side, facing) or f"image_{side}")
        if spans and spans[-1]["side"] == label and on - spans[-1]["t1"] <= SPAN_MERGE_SEC:
            spans[-1]["t1"] = max(spans[-1]["t1"], off)
            spans[-1]["pulses"] += 1
            spans[-1]["confidence"] = max(spans[-1]["confidence"], conf)
        else:
            spans.append({"t0": on, "t1": off, "side": label, "pulses": 1, "confidence": conf})
    for s in spans:
        s["t0"], s["t1"] = round(s["t0"], 2), round(s["t1"], 2)
    out["blinking"] = True if spans else (False if clear else None)
    out["side"] = max(spans, key=lambda s: s["confidence"])["side"] if spans else None
    out["spans"] = spans
    out["windows"] = {"blink": wins, "clear": clear, "unknown": unknown}
    out["confidence"] = round(max((s["confidence"] for s in spans), default=0.0), 3)
    out["best_window"] = [round(best[0], 2), round(best[0] + WINDOW_SEC, 2)] if best else None
    return out


def _font_text(img, text, org, scale=0.4, colour=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def render_strip(td, data, window, out_path, video=None, facing=0):
    """A contact sheet of the vehicle over `window` = (t0, t1): thumbnails (from the video when it is reachable, else the
    amber/red evidence grids), a lit/unlit marker per image side, and the two lamp signals plotted underneath."""
    t0, t1 = window
    sel = np.flatnonzero((td.t >= t0) & (td.t <= t1))
    if len(sel) < 2:
        return None
    r = judge(td, t0, t1, facing, data.frame_dt, min_width=0)
    tw, th = STRIP_THUMB
    thumbs = {}
    if video is not None and Path(video).is_file():
        from .video import VideoReader
        want = {int(td.f[i]): i for i in sel}
        step = int(data.index.get("step", 1)) if data.index else 1
        with VideoReader(video) as rd:
            for f, _, frame in rd.frames(min(want), max(want) + 1, step):
                if f in want:
                    i = want[f]
                    x1, y1, x2, y2 = td.box[i]
                    px, py = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
                    crop = frame[max(int(y1 - py), 0):int(y2 + py), max(int(x1 - px), 0):int(x2 + px)]
                    if crop.size:
                        thumbs[i] = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
    pulses = r.get("_pulses", {})

    def lit(side, tt):
        return any(on <= tt <= (off if off is not None else on + 0.3) for on, off in pulses.get(side, []))

    rows = math.ceil(len(sel) / STRIP_COLS)
    sheet = np.full((rows * th + 150, STRIP_COLS * tw, 3), 30, np.uint8)
    for k, i in enumerate(sel):
        y, x = divmod(k, STRIP_COLS)
        if i in thumbs:
            cell = thumbs[i].copy()
        else:
            a = cv2.resize(td.A[i], (tw, th), interpolation=cv2.INTER_NEAREST)
            rd_ = cv2.resize(td.R[i], (tw, th), interpolation=cv2.INTER_NEAREST)
            cell = np.dstack([np.zeros_like(a), a, np.maximum(a, rd_)])
        for side, x0 in (("left", 0), ("right", tw - 14)):
            if lit(side, float(td.t[i])):
                cv2.rectangle(cell, (x0, 0), (x0 + 13, 13), (0, 200, 255), -1)
        for k, x0 in ((0, 0), (2, 2 * tw // 3)):               # red bar under a hidden outer third of the box
            if td.occ[i, k] > OCC_MAX * 255:
                cv2.rectangle(cell, (x0, th - 4), (x0 + tw // 3 - 1, th - 1), (0, 0, 255), -1)
        _font_text(cell, f"{td.t[i]:.2f}", (3, th - 8), 0.35)
        sheet[y * th:(y + 1) * th, x * tw:(x + 1) * tw] = cell
    # signal plot: the image-left and image-right lamp signals of the chosen window
    y0 = rows * th
    use = sel[(td.occ[sel][:, [0, 2]] <= OCC_MAX * 255).any(axis=1)]
    h = 140
    plot = sheet[y0 + 5:y0 + 5 + h]
    span = max(t1 - t0, 1e-6)
    c = int(round(GRID_W * SIDE_FRAC))
    for side, cols, colour in (("left", (0, c), (255, 160, 60)), ("right", (GRID_W - c, GRID_W), (80, 220, 80))):
        if len(use) >= MIN_SAMPLES:
            sig, _, _, _ = lamp_signal(td.A[use], cols)
            pts = np.array([[(float(td.t[j]) - t0) / span * (sheet.shape[1] - 1), h - 4 - sig[k] / 255 * (h - 8)]
                            for k, j in enumerate(use)], np.int32)
            cv2.polylines(plot, [pts.reshape(-1, 1, 2)], False, colour, 2, cv2.LINE_AA)
            for on, off in pulses.get(side, []):
                xa = int((on - t0) / span * (sheet.shape[1] - 1))
                xb = int(((off if off is not None else on + 0.3) - t0) / span * (sheet.shape[1] - 1))
                cv2.rectangle(plot, (xa, 0 if side == "left" else h - 6), (xb, 6 if side == "left" else h - 1), colour, -1)
    _font_text(sheet, f"track {td.tid}  {t0:.1f}-{t1:.1f}s  facing {'front' if facing > 0 else 'rear' if facing < 0 else '?'}"
                      f"  L={r['left']} R={r['right']} hazard={r['hazard']}  conf {r['confidence']}", (6, y0 + h + 22), 0.5)
    _font_text(sheet, "blue = image-left lamp signal, green = image-right; bars = detected lit; amber square in a thumbnail = lit",
               (6, y0 + h + 42), 0.4)
    _font_text(sheet, r["reason"][:170], (6, y0 + h + 62), 0.4)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(out_path)


def run(cache_dir, opts):
    """Post stage. opts: video=<path> (override meta.json's), strips=<n> (default 10), facing=front|rear (override the
    direction inferred from motion)."""
    cache_dir = Path(cache_dir)
    out_dir = cache_dir / "indicators"
    data = get_data(cache_dir, opts.get("facing"), reload=True)
    if not data.tracks:
        summary = {"version": 1, "skipped": "no lamp samples (the indicators consumer did not run on this cache)"}
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        return summary
    meta = load_meta(cache_dir)
    video = opts.get("video") or meta.get("video")
    per = {}
    for tid, td in sorted(data.tracks.items()):
        cls = data.classes.get(tid, "?")
        if cls in NO_INDICATOR_CLASSES or cls not in INDICATOR_CLASSES:
            per[tid] = {"cls": cls, "blinking": None, "side": None, "spans": [], "reason": "class without indicators"}
            continue
        per[tid] = summarise_track(td, data, cls)
    n_strips = int(opts.get("strips", 10))
    chosen = []
    blink = sorted((t for t, s in per.items() if s.get("blinking")), key=lambda t: -per[t]["confidence"])
    clear = sorted((t for t, s in per.items() if s.get("blinking") is False), key=lambda t: -per[t]["width_px"])
    unk = sorted((t for t, s in per.items() if s.get("blinking") is None and "windows" in s), key=lambda t: -per[t]["width_px"])
    chosen = blink[:max(n_strips - 4, 1)] + clear[:3] + unk[:1]
    strips, strip_error = {}, None
    for tid in chosen[:n_strips]:
        s = per[tid]
        td = data.tracks[tid]
        if s.get("best_window"):
            w0, w1 = s["best_window"]
        else:
            mid = float(td.t[len(td) // 2])
            w0, w1 = mid - STRIP_SEC / 2, mid + STRIP_SEC / 2
        try:
            p = render_strip(td, data, (w0, w1), out_dir / "strips" / f"{tid}.jpg", video, data.facing(tid)[0])
        except Exception as e:      # a missing video must not lose the verdicts
            strip_error = f"{type(e).__name__}: {e}"
            p = None
        if p:
            strips[tid] = f"indicators/strips/{tid}.jpg"
            s["strip"] = strips[tid]
    counts = Counter("blinking" if s.get("blinking") else "not_blinking" if s.get("blinking") is False else "undetermined"
                     for s in per.values())
    summary = {"version": 1, "grid": [GRID_W, GRID_H], "frame_dt": round(data.frame_dt, 4),
               "facing_prior": {1: "front", -1: "rear", 0: "unknown"}[data.prior], "n_tracks": len(per),
               "counts": dict(counts), "strips": strips, "strip_error": strip_error,
               "tracks": {str(t): s for t, s in per.items()}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return {k: v for k, v in summary.items() if k != "tracks"}
