"""Painted road markings read ONCE from the vehicle-free picture of each view (surveillance/fieldtest/background.py).

WHY. A vehicle hides lane paint in some frames, so lines and arrows are recognised on the background picture, not frame
by frame, and then classified: lane lines SOLID (must not be crossed) or DASHED (may be crossed), arrows by direction,
lanes as the regions between neighbouring lines with what they allow. No neural model: classical image processing only.

PIPELINE per view (picture coordinates = full-resolution reference px * scale; everything is written back in
full-resolution reference px):
  1 road region   footprint of the tracks' bottom-centre points (in reference coordinates), widened by ~1.1 vehicle
                  widths each side and closed: kerbs, railings, bridge beams and buildings are outside it.
  2 paint mask    white/yellow paint = brighter than the asphalt around it (top-hat of the lightness with a kernel wider
                  than any marking, hysteresis threshold taken from the picture's own noise) and not coloured;
                  pixels with coverage < MIN_COV are UNKNOWN and never vote (not paint, not gap).
  3 stop lines    long bars across the flow are removed first (they would glue lane lines into one blob).
  4 pieces        each connected component: a thin elongated one is a line piece (centreline by slicing along its
                  principal axis, so it can follow a curve); a thicker/stubbier one is a marking (arrow, ...).
  5 lines         pieces whose ends line up (angle, lateral offset, gap short relative to the dash) are chained into one
                  polyline per physical line; two lines are never joined because their lateral offset is larger than a
                  line width. Gaps that lie in unknown (occluded) stretches are excused.
  5b paint test   every built line must pass linepaint.is_paint (the one test rules.py and roadrules.py share): a ridge brighter than
                  the asphalt on BOTH sides, white or yellow, not zig-zag. A shadow EDGE (flyover, bus) is a step, not a ridge, and is
                  thrown away; such lines are listed under `rejected_lines` of the view. Dash pieces whose fitted axes both run
                  along the gap between them (LINK_AXIS_ANGLE) are chained into one line even when their end tangents are noisy.
  6 solid/dashed  along each polyline the paint / gap / unknown profile is cut into runs (1 px steps). Gaps shorter
                  than GAP_MIN_W line widths are worn-paint holes and are filled. DASHED needs >= MIN_GAPS consecutive
                  gaps of similar length (gap lengths and dash lengths follow one smooth trend along the line, DASH_FIT_TOL:
                  perspective makes them shrink smoothly, so only the NEIGHBOUR ratio is tested, not an absolute length);
                  a stretch with long paint runs is SOLID; a stretch with only coverage-0 pixels is UNKNOWN, as is a
                  stretch with gaps but too few to call it a pattern. One line may give several segments.
  7 arrows        a marking blob whose width profile along its axis shows a wide head and a narrow shaft: the head end
                  is the end where the width grows from the tip, the pointing direction is tip minus the centroid of the
                  head region, and it is compared with the travel direction of the lane (local line direction, sign
                  from the tracks): within ARROW_STRAIGHT_DEG = straight, beyond it left / right. Two heads (a branch)
                  give the combined forms. A confidence comes from how arrow-like the profile is; below ARROW_MIN_CONF
                  the marking stays kind "unknown".
  8 lanes         between lines that are neighbours across the road (ordered by the lateral coordinate at ~40 positions
                  along the flow); LEFT / RIGHT ARE AS SEEN BY A DRIVER TRAVELLING IN THAT LANE: the flow direction is
                  the mean displacement of the tracks inside the lane (global one if none), "left" is the line on the
                  side of (dy, -dx) in image coordinates for travel (dx, dy). A lane's `allowed` is the union of the
                  arrows inside it (source "arrows"), else [] (source "default" = unknown, enforce nothing).

Writes <cache>/roadmarks/roadmarks.json (contract in the common brief; extra keys are only additions), the crop of
every marking roadmarks/view<k>_<id>.jpg and the overlay roadmarks/view<k>_overlay.jpg: solid red, dashed green,
unknown grey, markings outlined cyan with their label, lanes tinted and labelled, coverage < MIN_COV hatched.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import linepaint
from .background import load_motion
from .cache import iter_frames, load_meta

MIN_COV = 3                # a pixel counts as seen bare only with this many unoccluded samples
FOOT_HALF_W = 1.6          # road region: half-width of the bar drawn per footprint point, in vehicle widths (lines sit ~1 width from a lane centre, edge/merge lines up to 1.5)
FOOT_UP = 0.5              # ... and how far above the bottom-centre it reaches (vehicle widths)
SKIP_CLASSES = ("Pedestrian", "Wheelbarrow")
TOPHAT_FRAC = 0.045        # top-hat kernel = this fraction of the long side: wider than the widest marking (arrow head)
T_HI_MIN, T_LO_MIN = 34.0, 17.0     # lightness contrast: seed / grow thresholds (grey levels), floors under the texture-based ones
TEXTURE_CLIP = 60.0        # top-hat values above this are paint, not asphalt texture: clipped before averaging
TEXTURE_WIN_FRAC = 0.12    # window (fraction of the long side) over which the asphalt texture strength is averaged
SEED_K, GROW_K = 2.6, 1.6  # seed / grow thresholds = this multiple of the local asphalt texture (+ a small offset)
CHROMA_MAX = 30.0          # white paint is neutral: LAB chroma above this is not white (brick, vegetation, cars)
YELLOW_B = 16.0            # yellow paint: LAB b* excess over the local asphalt
MIN_AREA = 10              # px: smaller specks are noise
MAX_LINE_W_FRAC = 0.018    # widest lane line / stop line, fraction of the long side
PIECE_ASPECT = 1.3         # length / mean width of a line piece (far dashes are short and stubby) ...
STUBBY_MAX_FRAC = 0.04     # ... but a piece with aspect below 2.2 must be shorter than this fraction of the long side (else it is a blob)
PIECE_WIDTH_CV = 0.45      # a line piece has a steady width: ragged components (kerb stripes, foliage) are not lines
STOP_MIN_FRAC = 0.10       # a bar across the flow at least this long (fraction of the long side) is a stop line
STOP_TILT = 32.0           # ... and may be this many degrees off the perpendicular of the mean flow (= 90 - LINE_MAX_ANGLE: anything flatter is no lane line anyway)
STOP_STEP = 2.5            # degrees between the bar directions tried (a bar of ~3 reduced px holds a 48 px run within ~3 degrees)
STOP_KERNEL_PX = 48        # length of the bar kernel on the reduced copy, px
STOP_LEN_FACTOR = 1.5      # the tilted search also finds short diagonal strokes of fat markings (the branch of a turn arrow): a bar must be this many times longer than the kernel
LINE_MAX_ANGLE = 58.0      # lane lines are within this many degrees of the flow
MIN_LINE_FRAC = 0.04       # a line must be at least this long (fraction of the long side) or made of >= 2 pieces
LINK_ANGLE = 16.0          # degrees: gap direction vs piece end direction
LINK_AXIS_ANGLE = 10.0     # degrees: the same test with each piece's FITTED axis (a stubby far dash has too few points for a steady
#                            end tangent, so dashes of one line failed to join): both pieces must point along the gap
LINK_GAP_LEN = 3.5         # a gap may be this many times the SHORTER piece's length (+ excused unknown length)
LINK_OFFSET_W = 1.3        # lateral offset allowed between neighbouring ends, in line widths (at least 3 px)
GAP_MIN_W = 2.5            # gaps shorter than this many line widths are holes in worn paint, not dash gaps
MIN_SEG_PX = 10            # segments shorter than this (picture px) are absorbed by their neighbour
MIN_GAPS = 3               # dashed = at least this many gaps of regular length
DASH_FIT_TOL = 0.45        # ln-length of every gap (and observed dash) within this of one smooth trend along the line (ratio ~1.57)
DASH_MAX_RATIO = 4.0       # a dash is at most this many times the neighbouring gap: a longer paint run is solid, not a dash
UNKNOWN_MIN_W = 4.0        # a coverage-0 stretch longer than this many line widths is its own "unknown" segment
ARROW_STRAIGHT_DEG = 22.0  # pointing within this angle of the lane direction = straight
ARROW_MIN_CONF = 0.45
UNKNOWN_KEEP_CONF = 0.3    # an unclassified marking is kept (with its crop) only if its arrow score reached this
ARROW_ALLOWED_CONF = 0.55  # only arrows at least this sure fill a lane's `allowed` (it feeds enforcement)
ARROW_MIN_SOLIDITY = 0.45  # ... and a ragged region (foliage, a car's outline) is far from solid
ARROW_MIN_CONTRAST = 0.2   # head score minus tail score: a head end must differ clearly from the other end
ARROW_MAX_SOLIDITY = 0.90  # blob area / convex hull area: an arrow outline is notched, a roof or a bright patch is not
NO_LANE_PENALTY = 0.7      # an arrow that lies in no known lane has its confidence multiplied by this
ARROW_MIN_SIDE_FRAC, ARROW_MAX_SIDE_FRAC = 0.012, 0.25   # marking bounding box long side / picture long side
CROP_MARGIN = 0.25
RING_CHROMA = 30.0         # a real marking lies on asphalt: the ground beside it must be neutral (kerbs next to brick/grass are not)
RING_MIN_KNOWN = 0.4       # a marking blob must be surrounded by at least this share of bare (coverage >= MIN_COV) pixels
RING_MIN_FRAC = 0.6        # share of valid ring samples (each side separately) that must be neutral
ARROW_SIZE_RANGE = (0.12, 1.3)   # arrow bounding-box long side relative to the width of the lane it lies in
ARROW_MIN_SIDE_PX_FRAC = 0.02    # ... and, without a lane, never shorter than this fraction of the picture's long side
ARROW_MAX_AXIS_DEG = 62.0  # an arrow's axis lies along the lane: more than this off the flow it is something else


# ------------------------------------------------------------------ small geometry helpers

def _odd(n):
    n = int(n)
    return n + 1 if n % 2 == 0 else n


def _unit(v):
    v = np.asarray(v, np.float64)
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else v


def _angle_deg(a, b):
    """Unsigned angle between two vectors."""
    a, b = _unit(a), _unit(b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


def _left_of(d):
    """Unit vector pointing to the LEFT of a driver travelling along d (image coordinates, y down)."""
    d = _unit(d)
    return np.array([d[1], -d[0]])


def _runs(state):
    """[(value, a, b)] runs of an integer array, b exclusive."""
    state = np.asarray(state)
    if len(state) == 0:
        return []
    cut = np.flatnonzero(np.diff(state)) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(state)]])
    return [(int(state[a]), int(a), int(b)) for a, b in zip(starts, ends)]


# ------------------------------------------------------------------ tracks in reference coordinates

def view_tracks(cache_dir, motion, meta):
    """{view_id: {"pts": (N,2) ref full-res bottom-centre, "w": (N,) widths, "tid": (N,), "f": (N,)}} of the vehicles
    that drive (pedestrians excluded). Boxes cut by the frame border are skipped: their bottom/centre is not real."""
    W, H = meta["width"], meta["height"]
    rows = defaultdict(lambda: ([], [], [], []))
    for f, t, objs in iter_frames(cache_dir):
        v = motion.view_of(f)
        if v < 0:
            continue
        M = motion.matrix(f)
        zoom = math.sqrt(abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]))
        pts, ws, tids, fs = rows[v]
        for o in objs:
            if o.cls in SKIP_CLASSES:
                continue
            x1, y1, x2, y2 = o.box
            if x1 <= 2 or y2 >= H - 3 or x2 >= W - 3 or (x2 - x1) < 8:
                continue
            x, y = (x1 + x2) / 2, y2
            pts.append((M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]))
            ws.append((x2 - x1) * zoom)
            tids.append(o.tid)
            fs.append(f)
    return {v: {"pts": np.array(p, np.float64).reshape(-1, 2), "w": np.array(w, np.float64), "tid": np.array(t),
                "f": np.array(f)} for v, (p, w, t, f) in rows.items()}


def moving_tracks(tr, min_disp_w=0.6):
    """[(tid, first_xy, last_xy, mean_w)] of tracks whose net displacement is at least min_disp_w vehicle widths."""
    out = []
    for tid in np.unique(tr["tid"]):
        m = tr["tid"] == tid
        if m.sum() < 4:
            continue
        p, w = tr["pts"][m], tr["w"][m]
        order = np.argsort(tr["f"][m])
        a, b = p[order[0]], p[order[-1]]
        if np.hypot(*(b - a)) >= min_disp_w * float(np.median(w)):
            out.append((int(tid), a, b, float(np.median(w))))
    return out


def global_flow(tr):
    """Unit travel direction of the view (image coordinates) and where it came from."""
    mv = moving_tracks(tr)
    if mv:
        v = sum(_unit(b - a) * np.hypot(*(b - a)) for _, a, b, _ in mv)
        if np.hypot(*v) > 1e-6:
            return _unit(v), f"{len(mv)} moving tracks"
    return np.array([0.0, -1.0]), "default (up the picture)"


def road_region(shape, scale, tr):
    """uint8 mask (255 = road) from the footprints of the tracks."""
    h, w = shape
    occ = np.zeros((h, w), np.uint8)
    if len(tr["pts"]) == 0:
        return occ
    pts = tr["pts"] * scale
    ws = tr["w"] * scale
    for (x, y), bw in zip(pts, ws):
        cv2.rectangle(occ, (int(x - FOOT_HALF_W * bw), int(y - FOOT_UP * bw)), (int(x + FOOT_HALF_W * bw), int(y + 0.05 * bw)),
                      255, -1)
    k = _odd(max(5, 0.25 * float(np.median(ws))))
    return cv2.morphologyEx(occ, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


# ------------------------------------------------------------------ paint mask

def paint_mask(img, cov, road, min_cov=MIN_COV):
    """(paint uint8 0/255, info). Top-hat of the lightness with hysteresis + colour test, inside road, coverage >= min_cov."""
    h, w = cov.shape
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0).astype(np.float32)
    B = cv2.GaussianBlur(lab[..., 2], (0, 0), 1.5).astype(np.float32)
    A = cv2.GaussianBlur(lab[..., 1], (0, 0), 1.5).astype(np.float32)
    k = _odd(TOPHAT_FRAC * max(h, w))
    rect = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    thL = L - cv2.morphologyEx(L, cv2.MORPH_OPEN, rect)
    thB = B - cv2.morphologyEx(B, cv2.MORPH_OPEN, rect)
    chroma = np.hypot(A - 128.0, B - 128.0)
    ok = (road > 0) & (cov >= min_cov)
    if int(ok.sum()) < 100:
        return np.zeros((h, w), np.uint8), {"t_hi": None, "t_lo": None, "texture": None}
    # asphalt texture differs a lot between near (coarse, noisy) and far (smooth): measure it locally as the mean of the
    # top-hat with paint-strength values clipped away, and put the thresholds a fixed multiple above it
    clipped = np.where(ok, np.minimum(thL, TEXTURE_CLIP), 0).astype(np.float32)
    kb = _odd(TEXTURE_WIN_FRAC * max(h, w))
    texture = cv2.blur(clipped, (kb, kb)) / np.maximum(cv2.blur(ok.astype(np.float32), (kb, kb)), 0.05)
    t_hi = np.maximum(T_HI_MIN, SEED_K * texture + 8.0)
    t_lo = np.maximum(T_LO_MIN, GROW_K * texture + 4.0)
    white = chroma <= CHROMA_MAX
    yellow = (thB >= YELLOW_B) & (B - 128.0 >= 14.0)
    seed = ok & (((thL >= t_hi) & white) | (yellow & (thL >= t_lo)))
    weak = ok & (((thL >= t_lo) & white) | (yellow & (thL >= 0.5 * t_lo)))
    n, lab_cc = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    has_seed = np.zeros(n, bool)
    has_seed[np.unique(lab_cc[seed])] = True
    has_seed[0] = False
    P = (has_seed[lab_cc]).astype(np.uint8) * 255
    return P, {"t_hi_median": round(float(np.median(t_hi[ok])), 1), "t_lo_median": round(float(np.median(t_lo[ok])), 1),
               "texture_median": round(float(np.median(texture[ok])), 1), "kernel": k}


def split_stop_lines(P, flow, min_len):
    """(P without stop bars, stop-bar mask). A bar = something that holds a straight run of min_len px across the flow.
    "Across" is searched over +-STOP_TILT degrees: the mean flow averages lanes that converge in perspective, so a stop
    line that is square to the road can be 10-30 degrees off the perpendicular of that mean (one kernel at exactly 90
    degrees misses it, the bar stays glued to the lane lines it touches and the whole thing is rejected as one blob).
    Done on a reduced copy (a bar is thick, the kernel only needs ~STOP_KERNEL_PX px) so the angle sweep stays cheap."""
    h, w = P.shape
    ds = max(1, int(round(min_len / STOP_KERNEL_PX)))
    small = (cv2.resize(P, (max(1, w // ds), max(1, h // ds)), interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8)
    size = _odd(min_len / ds)
    c = size // 2
    a0 = math.atan2(-flow[0], flow[1])                 # direction across the flow, image coordinates
    bars_s = np.zeros_like(small)
    for da in np.arange(-STOP_TILT, STOP_TILT + 1e-6, STOP_STEP):
        d = (math.cos(a0 + math.radians(da)), math.sin(a0 + math.radians(da)))
        kern = np.zeros((size, size), np.uint8)
        cv2.line(kern, (int(round(c - d[0] * c)), int(round(c - d[1] * c))),
                 (int(round(c + d[0] * c)), int(round(c + d[1] * c))), 1, 1)
        bars_s |= cv2.morphologyEx(small, cv2.MORPH_OPEN, kern)
    bars = cv2.resize(bars_s * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    bars = cv2.dilate(bars, np.ones((5, 5), np.uint8))
    bars = cv2.bitwise_and(bars, P)
    n, lab = cv2.connectedComponents(bars, connectivity=8)
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if max(cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))[1]) < STOP_LEN_FACTOR * min_len:
            bars[lab == i] = 0
    return cv2.bitwise_and(P, cv2.bitwise_not(cv2.dilate(bars, np.ones((3, 3), np.uint8)))), bars


def chroma_image(img):
    """LAB chroma (distance from neutral) of the picture, smoothed a little."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    A = cv2.GaussianBlur(lab[..., 1], (0, 0), 1.5).astype(np.float32)
    B = cv2.GaussianBlur(lab[..., 2], (0, 0), 1.5).astype(np.float32)
    return np.hypot(A - 128.0, B - 128.0)


def piece_on_asphalt(p, chroma, cov, min_cov):
    """True unless the ground on either side of the piece is clearly not asphalt (brick, grass, ...): this is what
    separates a painted lane line from the white edge of a kerb or a pole."""
    h, w = chroma.shape
    pts = p.pts
    if len(pts) < 2:
        return True
    d = 2.5 * p.w_med + 6.0
    idx = np.unique(np.linspace(0, len(pts) - 1, min(len(pts), 12)).astype(int))
    known_frac = []
    for side in (1.0, -1.0):
        ok = tot = n_all = 0
        for i in idx:
            j0, j1 = max(0, i - 1), min(len(pts) - 1, i + 1)
            t = _unit(pts[j1] - pts[j0])
            q = pts[i] + side * d * np.array([-t[1], t[0]])
            x, y = int(round(q[0])), int(round(q[1]))
            if 0 <= x < w and 0 <= y < h:
                n_all += 1
                if cov[y, x] >= min_cov:
                    tot += 1
                    ok += chroma[y, x] <= RING_CHROMA
        known_frac.append(tot / max(n_all, 1))
        if tot >= 2 and ok / tot < RING_MIN_FRAC:
            return False
    # a bright fragment whose both sides are unknown (edge of a vehicle baked into the picture) is not a lane line
    return max(known_frac) >= RING_MIN_KNOWN


def blob_on_asphalt(mask_full, bbox, chroma, cov, min_cov):
    """Same test for a marking blob: the ring around it (not under other paint) is neutral."""
    x, y, bw, bh = bbox
    m = max(4, int(0.3 * max(bw, bh)))
    h, w = chroma.shape
    x1, y1, x2, y2 = max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m)
    sub = mask_full[y1:y2, x1:x2]
    ring_all = cv2.dilate(sub, np.ones((5, 5), np.uint8)) == 0
    ring = ring_all & (cov[y1:y2, x1:x2] >= min_cov)
    if int(ring.sum()) < 30 or ring.sum() < RING_MIN_KNOWN * ring_all.sum():
        return False                      # seen only through a gap between vehicles: cannot be told from a car fragment
    return float((chroma[y1:y2, x1:x2][ring] <= RING_CHROMA).mean()) >= 0.7


def local_vehicle_width(centre, tr, scale):
    """Median width (picture px) of the vehicles whose footprints are nearest to `centre`; None without tracks."""
    if len(tr["pts"]) == 0:
        return None
    d = np.hypot(*(tr["pts"] * scale - centre).T)
    near = np.argsort(d)[:40]
    return float(np.median(tr["w"][near])) * scale



def width_profile(pts):
    """Cross-section width along the principal axis of a blob: (centre, u, n, s, L, profile). profile[i] = pixels in the
    1-px slice i along u (slice 0 at the lowest s), lightly smoothed."""
    c, u, n = _pca(pts)
    s = (pts - c) @ u
    s0 = float(s.min())
    L = float(s.max() - s0 + 1)
    nb = max(2, int(L))
    prof = np.bincount(np.clip(np.floor(s - s0).astype(int), 0, nb - 1), minlength=nb).astype(np.float64)
    k = max(3, nb // 30)
    return c, u, n, s, L, np.convolve(prof, np.ones(k) / k, mode="same")


def head_features(prof):
    """Where is the arrow head? For each end of the profile: the widest slice in the first 55 % from that end (the head
    base), RISE = how much narrower the extreme end is than that peak (a tip), DROP = how much narrower the profile gets
    after the peak (the shaft is thinner than the head). A real head end has both; a plain shaft end has neither (a
    shaft that widens towards the camera has no rise at its near end). Returns (head_end, score_head, score_tail, ratio,
    peak position as a fraction of the length from the head end)."""
    nb = len(prof)
    res = []
    for end in (0, 1):
        p = prof if end == 0 else prof[::-1]
        lo, hi = max(1, int(0.03 * nb)), max(3, int(0.55 * nb))
        pk = lo + int(np.argmax(p[lo:hi]))
        pw = max(float(p[pk]), 1.0)
        end_w = float(p[1:max(2, int(0.04 * nb)) + 1].mean())
        rise = max(0.0, (pw - end_w) / pw)
        after = p[pk:min(nb, pk + int(0.35 * nb)) + 1]
        drop = max(0.0, (pw - float(after.min())) / pw)
        shaft = p[pk + int(0.15 * nb):]
        ratio = pw / max(float(np.median(shaft)) if len(shaft) > 2 and (shaft > 0).any() else 1.0, 1.0)
        res.append((min(rise, drop), ratio, pk / nb))
    head_end = 0 if res[0][0] >= res[1][0] else 1
    h, t = res[head_end], res[1 - head_end]
    return head_end, h[0], t[0], h[1], h[2]


def arrow_like(pts):
    """Quick test used to decide whether a component is a marking (arrow-shaped) rather than a line piece."""
    if len(pts) < 60:
        return False
    _, _, _, _, L, prof = width_profile(pts)
    if L < 20:
        return False
    he, sh, st, ratio, _ = head_features(prof)
    return sh >= 0.3 and ratio >= 1.3 and sh - st >= 0.2


# ------------------------------------------------------------------ components -> pieces and blobs

class Piece:
    """A thin elongated paint component: a centreline (ordered points), a width per point."""
    __slots__ = ("label", "pts", "w", "length", "w_med", "axis", "area", "bbox", "ends")

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _pca(pts):
    c = pts.mean(0)
    cv = np.cov((pts - c).T) if len(pts) > 2 else np.eye(2)
    vals, vecs = np.linalg.eigh(cv)
    u = vecs[:, 1]
    return c, u, np.array([-u[1], u[0]])


def _make_piece(label, pts, area, bbox, step=6.0):
    c, u, n = _pca(pts)
    s = (pts - c) @ u
    t = (pts - c) @ n
    s0, s1 = float(s.min()), float(s.max())
    L = s1 - s0 + 1.0
    nb = max(2, int(round(L / step)))
    edges = np.linspace(s0, s1 + 1e-6, nb + 1)
    idx = np.clip(np.digitize(s, edges) - 1, 0, nb - 1)
    xs, ws = [], []
    for b in range(nb):
        m = idx == b
        if m.sum() < 2:
            continue
        tb = t[m]
        sb = float(s[m].mean())
        xs.append(c + sb * u + float(np.median(tb)) * n)
        ws.append(float(m.sum()) / max(edges[b + 1] - edges[b], 1.0))
    if len(xs) < 2:
        return None
    pts_c = np.array(xs)
    # make sure the polyline's ends reach the component ends along the axis
    if ((pts_c[0] - c) @ u) > s0 + 1.0:
        pts_c = np.vstack([c + s0 * u + ((pts_c[0] - c) @ n) * n, pts_c])
        ws.insert(0, ws[0])
    if ((pts_c[-1] - c) @ u) < s1 - 1.0:
        pts_c = np.vstack([pts_c, c + s1 * u + ((pts_c[-1] - c) @ n) * n])
        ws.append(ws[-1])
    return Piece(label=label, pts=pts_c, w=np.array(ws), length=L, w_med=float(np.median(ws)), axis=u, area=area,
                 bbox=bbox, ends=None)


def components(P, flow, min_cov_img=None):
    """(pieces, blobs). blobs: dicts with label, bbox, area, pts (N,2 pixel coords)."""
    h, w = P.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(P, connectivity=8)
    side = max(h, w)
    max_w = MAX_LINE_W_FRAC * side
    pieces, blobs = [], []
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area < MIN_AREA:
            continue
        ys, xs = np.nonzero(lab[y:y + bh, x:x + bw] == i)
        pts = np.stack([xs + x, ys + y], 1).astype(np.float64)
        c, u, nv = _pca(pts)
        s = (pts - c) @ u
        L = float(s.max() - s.min() + 1)
        T = area / L
        is_piece = (L >= 8 and L / T >= PIECE_ASPECT and T <= max_w and not (L / T < 5.0 and arrow_like(pts))
                    and (L / T >= 2.2 or L <= STUBBY_MAX_FRAC * side))
        if is_piece:
            p = _make_piece(i, pts, area, (x, y, bw, bh))
            if p is not None and (len(p.w) < 4 or float(np.std(p.w[1:-1]) / max(np.mean(p.w[1:-1]), 1e-6)) <= PIECE_WIDTH_CV):
                pieces.append(p)
                continue
        long_side = max(bw, bh)
        if ARROW_MIN_SIDE_FRAC * side <= long_side <= ARROW_MAX_SIDE_FRAC * side and area >= 60:
            blobs.append({"label": i, "bbox": (x, y, bw, bh), "area": area, "pts": pts})
    return pieces, blobs, lab


# ------------------------------------------------------------------ chaining pieces into lines

def _end_dirs(p, m=3):
    """Outward unit tangents at the two ends of a piece (end 0 = pts[0], end 1 = pts[-1])."""
    k = min(m, len(p.pts) - 1)
    return [_unit(p.pts[0] - p.pts[k]), _unit(p.pts[-1] - p.pts[-1 - k])]


def _unknown_len(cov, a, b, min_cov):
    """Length of the stretch of segment a-b that lies on coverage < min_cov pixels."""
    n = int(max(2, np.hypot(*(b - a))))
    xs = np.clip(np.round(np.linspace(a[0], b[0], n)).astype(int), 0, cov.shape[1] - 1)
    ys = np.clip(np.round(np.linspace(a[1], b[1], n)).astype(int), 0, cov.shape[0] - 1)
    return float((cov[ys, xs] < min_cov).sum()) * (np.hypot(*(b - a)) / n)


def chain_pieces(pieces, cov, min_cov, flow, side):
    """Chains = lists of (piece, reversed?) in order along the line."""
    usable = [p for p in pieces if _angle_axis(p.axis, flow) <= LINE_MAX_ANGLE]
    ends = [(_end_dirs(p)) for p in usable]
    cand = []
    for i, p in enumerate(usable):
        for j in range(i + 1, len(usable)):
            q = usable[j]
            for a in (0, 1):
                ea = p.pts[0] if a == 0 else p.pts[-1]
                da = ends[i][a]
                for b in (0, 1):
                    eb = q.pts[0] if b == 0 else q.pts[-1]
                    db = ends[j][b]
                    g = eb - ea
                    dist = float(np.hypot(*g))
                    if dist > 0.5 * side:
                        continue
                    wl = max(p.w_med, q.w_med)
                    unk = _unknown_len(cov, ea, eb, min_cov) if dist > 3 else 0.0
                    if dist - unk > LINK_GAP_LEN * min(p.length, q.length) + 3 * wl:
                        continue
                    if dist > 1.5 * wl:                    # touching ends have no meaningful direction
                        gu = g / dist
                        if _angle_deg(da, gu) <= LINK_ANGLE and _angle_deg(db, -gu) <= LINK_ANGLE:
                            off = max(abs(float(g[0] * da[1] - g[1] * da[0])), abs(float(g[0] * db[1] - g[1] * db[0])))
                        elif _angle_axis(p.axis, gu) <= LINK_AXIS_ANGLE and _angle_axis(q.axis, gu) <= LINK_AXIS_ANGLE:
                            # collinear dash pieces: both fitted axes run along the gap, and the offset is the sideways distance of
                            # each piece's end from the other's axis line (a different lane line is a lane width away, far more
                            # than the line width allowed below)
                            off = max(abs(float(g[0] * p.axis[1] - g[1] * p.axis[0])),
                                      abs(float(g[0] * q.axis[1] - g[1] * q.axis[0])))
                        else:
                            continue
                    else:
                        off = 0.0
                    if off > max(3.0, LINK_OFFSET_W * wl):
                        continue
                    cand.append((dist - 0.5 * unk + 4.0 * off, i, a, j, b))
    cand.sort()
    used = set()
    link = {}
    for cost, i, a, j, b in cand:
        if (i, a) in used or (j, b) in used:
            continue
        used.add((i, a))
        used.add((j, b))
        link[(i, a)] = (j, b)
        link[(j, b)] = (i, a)
    seen, chains = set(), []
    for i in range(len(usable)):
        if i in seen:
            continue
        # walk to one end of the chain
        cur, ent = i, None
        for a in (0, 1):
            if (cur, a) not in link:
                ent = a
        if ent is None:                                         # a loop: start anywhere
            ent = 0
        chain = []
        node, enter = i, ent                                    # enter = the end we start from
        while node not in seen:
            seen.add(node)
            leave = 1 - enter
            chain.append((usable[node], enter == 1))            # reversed if entering by the far end
            nxt = link.get((node, leave))
            if nxt is None:
                break
            node, enter = nxt
        chains.append(chain)
    return chains


def _angle_axis(u, flow):
    """Angle (0-90) between an undirected axis and the flow direction."""
    a = _angle_deg(u, flow)
    return min(a, 180.0 - a)


# ------------------------------------------------------------------ lines: polyline, profile, solid / dashed

def line_polyline(chain):
    """(points (N,2), widths (N,), piece index per point)."""
    pts, ws, pid = [], [], []
    for k, (p, rev) in enumerate(chain):
        pp, ww = (p.pts[::-1], p.w[::-1]) if rev else (p.pts, p.w)
        pts.append(pp)
        ws.append(ww)
        pid.extend([k] * len(pp))
    return np.vstack(pts), np.concatenate(ws), np.array(pid)


def profile_along(pts, ws, paint, cov, min_cov):
    """Sample the polyline every 1 px: (state array 0 gap / 1 paint / 2 unknown, width per sample, arclength of the
    polyline vertices, xy per sample)."""
    seg = np.hypot(*(np.diff(pts, axis=0).T))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    n = int(cum[-1]) + 1
    s = np.arange(n, dtype=np.float64)
    x = np.interp(s, cum, pts[:, 0])
    y = np.interp(s, cum, pts[:, 1])
    wv = np.interp(s, cum, ws)
    h, w = paint.shape
    xi = np.clip(np.round(x).astype(int), 0, w - 1)
    yi = np.clip(np.round(y).astype(int), 0, h - 1)
    is_paint = paint[yi, xi] > 0
    unknown = (cov[yi, xi] < min_cov) & ~is_paint
    state = np.where(is_paint, 1, np.where(unknown, 2, 0)).astype(np.int8)
    return state, wv, cum, np.stack([x, y], 1)


def classify_profile(state, wv, min_gaps=MIN_GAPS):
    """Cut the 1-px profile into segments: [(a, b, type, paint_fraction, confidence)] with b exclusive.
    This is the rules-of-evidence part, see the module docstring."""
    st = state.copy()
    n = len(st)
    # worn paint: short gaps between paint are holes, not dash gaps
    for val, a, b in _runs(st):
        if a == 0 or b == n:
            continue
        w_here = float(np.median(wv[a:b]))
        if val == 0 and (b - a) < GAP_MIN_W * w_here and st[a - 1] == 1 and st[b] == 1:
            st[a:b] = 1
    runs = _runs(st)
    # fully observed gaps: paint on both sides (a gap next to an unknown stretch or the line's end may be truncated)
    gap_idx = [i for i, (v, a, b) in enumerate(runs) if v == 0 and 0 < i < len(runs) - 1
               and runs[i - 1][0] == 1 and runs[i + 1][0] == 1]
    chains, cur = [], []
    for gi in gap_idx:
        if cur and not _chain_ok(runs, cur + [gi]):
            chains.append(cur)
            cur = []
        cur.append(gi)
    if cur:
        chains.append(cur)
    dashed = [c for c in chains if len(c) >= min_gaps]
    segs, pos = [], 0
    for chain in dashed:
        g0, g1 = chain[0], chain[-1]
        dl = [runs[i][2] - runs[i][1] for i in range(g0 + 1, g1) if runs[i][0] == 1]
        med_dash = float(np.median(dl)) if dl else float(runs[g0 + 1][2] - runs[g0 + 1][1])
        a = runs[g0][1] - int(min(runs[g0 - 1][2] - runs[g0 - 1][1], 1.3 * med_dash))
        b = runs[g1][2] + int(min(runs[g1 + 1][2] - runs[g1 + 1][1], 1.3 * med_dash))
        a, b = max(a, pos), min(b, n)
        if a - pos < 0.5 * med_dash:                  # a sliver before the pattern belongs to it
            a = pos
        if n - b < 0.5 * med_dash:
            b = n
        if a > pos:
            segs += _solid_or_unknown(st, wv, pos, a)
        gl = np.array([runs[i][2] - runs[i][1] for i in chain], float)
        res = _log_fit_residual(np.array([(runs[i][1] + runs[i][2]) / 2 for i in chain]), gl)
        seg_state = st[a:b]
        pf = float((seg_state == 1).sum() / max(1, (seg_state != 2).sum()))
        unknown_share = float((seg_state == 2).mean())
        conf = min(1.0, len(chain) / 6.0) * max(0.0, 1.0 - res / DASH_FIT_TOL) * (1.0 - unknown_share)
        segs.append((a, b, "dashed", pf, round(conf, 3)))
        pos = b
    if pos < n:
        segs += _solid_or_unknown(st, wv, pos, n)
    return _merge(segs)


def _log_fit_residual(x, y):
    """Largest |ln(y) - fit| of a least-squares straight line through (x, ln y): perspective makes dash and gap lengths
    change smoothly with the position along the line, so a regular pattern follows such a trend and a worn line does not."""
    ly = np.log(np.maximum(y, 1.0))
    if len(x) < 3 or np.ptp(x) < 1e-6:
        return float(np.ptp(ly)) if len(ly) else 0.0
    A = np.stack([x, np.ones_like(x)], 1)
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    return float(np.abs(ly - A @ coef).max())


def _chain_ok(runs, chain):
    """Whether the gaps (run indices) in `chain` can belong to ONE dash pattern: the stretch between neighbouring gaps
    is a dash, not a long solid run (dash <= DASH_MAX_RATIO x the larger gap; unknown stretches in between are excused),
    and the gap lengths and the fully observed dash lengths follow one smooth trend."""
    gl = np.array([runs[i][2] - runs[i][1] for i in chain], float)
    gx = np.array([(runs[i][1] + runs[i][2]) / 2 for i in chain])
    for k in range(len(chain) - 1):
        a, b = chain[k], chain[k + 1]
        between = runs[a + 1:b]
        paint = sum(r[2] - r[1] for r in between if r[0] == 1)
        if paint > DASH_MAX_RATIO * max(gl[k], gl[k + 1]):
            return False
    if _log_fit_residual(gx, gl) > DASH_FIT_TOL:
        return False
    dx, dl = [], []
    for k in range(len(chain) - 1):
        if chain[k + 1] - chain[k] == 2:                       # exactly one paint run between: a fully observed dash
            r = runs[chain[k] + 1]
            dx.append((r[1] + r[2]) / 2)
            dl.append(r[2] - r[1])
    if len(dl) >= 3 and _log_fit_residual(np.array(dx), np.array(dl, float)) > DASH_FIT_TOL:
        return False
    return True


def _solid_or_unknown(st, wv, a, b):
    """Segments for st[a:b] that is not part of a dashed pattern."""
    out = []
    sub = st[a:b]
    wl = float(np.median(wv[a:b])) if b > a else 1.0
    # split on long unknown stretches
    pieces, cur = [], a
    for val, ra, rb in _runs(sub):
        ra, rb = ra + a, rb + a
        if val == 2 and (rb - ra) >= max(12.0, UNKNOWN_MIN_W * wl):
            if ra > cur:
                pieces.append((cur, ra, "x"))
            pieces.append((ra, rb, "unknown"))
            cur = rb
    if cur < b:
        pieces.append((cur, b, "x"))
    for pa, pb, kind in pieces:
        if kind == "unknown":
            out.append((pa, pb, "unknown", 0.0, 0.0))
            continue
        s = st[pa:pb]
        obs = int((s != 2).sum())
        if pb - pa < max(10.0, 3.0 * wl) or obs == 0:
            out.append((pa, pb, "unknown", 0.0, 0.0))
            continue
        paint = int((s == 1).sum())
        pf = paint / obs
        big_gaps = [(v, x, y) for v, x, y in _runs(s) if v == 0 and (y - x) >= GAP_MIN_W * wl]
        if big_gaps:     # gaps, but not enough of them to call it a pattern: do not claim solid
            out.append((pa, pb, "unknown", pf, round(0.2, 3)))
        else:
            conf = min(1.0, (pb - pa) / (12.0 * wl)) * min(1.0, pf / 0.9) * (obs / (pb - pa))
            out.append((pa, pb, "solid", pf, round(conf, 3)))
    return out


def _merge(segs):
    """Join neighbouring segments of the same type (keep paint_fraction as the length-weighted mean) and absorb slivers
    shorter than MIN_SEG_PX into their neighbour: a few pixels of "unknown" between two solid pieces is not a finding."""
    segs = list(segs)
    i = 0
    while len(segs) > 1 and i < len(segs):
        a, b, t, pf, c = segs[i]
        if b - a < MIN_SEG_PX:
            j = i - 1 if i > 0 else i + 1
            na, nb_, nt, npf, nc = segs[j]
            segs[j] = (min(a, na), max(b, nb_), nt, npf, nc)
            del segs[i]
            i = max(0, i - 1)
        else:
            i += 1
    out = []
    for a, b, t, pf, c in segs:
        if out and out[-1][2] == t and out[-1][1] == a and t != "dashed":
            pa, pb, pt, ppf, pc = out[-1]
            la, lb = pb - pa, b - a
            out[-1] = (pa, b, t, (ppf * la + pf * lb) / (la + lb), (pc * la + c * lb) / (la + lb))
        else:
            out.append((a, b, t, pf, c))
    return out


def line_colour(img, mask):
    """"yellow" when the paint's mean colour has a clear yellow cast (b* well above neutral), else "white"."""
    if not mask.any():
        return "white"
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    return "yellow" if float(lab[..., 2][mask].mean()) - 128.0 > 20.0 else "white"


def build_line(lid, chain, lab_img, P, cov, img, min_cov, scale):
    pts, ws, pid = line_polyline(chain)
    labels = [p.label for p, _ in chain]
    own = np.isin(lab_img, labels).astype(np.uint8) * 255
    own = cv2.dilate(own, np.ones((3, 3), np.uint8))
    state, wv, cum, xy = profile_along(pts, ws, own, cov, min_cov)
    segs = classify_profile(state, wv)
    # segment boundaries become polyline vertices (a bridged gap or a long piece would otherwise stretch a segment over a
    # neighbour's stretch): insert a vertex at every boundary arclength, then segments are exact vertex ranges
    cuts = sorted({float(v) for sg in segs for v in (sg[0], sg[1]) if 0.0 < v < cum[-1]})
    cum2 = np.unique(np.concatenate([cum, cuts]))
    pts = np.stack([np.interp(cum2, cum, pts[:, 0]), np.interp(cum2, cum, pts[:, 1])], 1)
    ws = np.interp(cum2, cum, ws)
    cum = cum2
    out_segs = []
    for a, b, t, pf, c in segs:
        i0 = int(np.searchsorted(cum, min(a, cum[-1]), side="left"))
        i1 = int(np.searchsorted(cum, min(float(b), cum[-1]), side="left"))
        out_segs.append({"i0": i0, "i1": min(len(pts) - 1, max(i1, i0)), "type": t,
                         "paint_fraction": round(float(pf), 3), "confidence": round(float(c), 3)})
    mask = own > 0
    return {"id": lid, "points": [[round(float(x) / scale, 1), round(float(y) / scale, 1)] for x, y in pts],
            "color": line_colour(img, mask), "width_px": round(float(np.median(wv)) / scale, 2), "segments": out_segs,
            "_pic_pts": pts, "_len": float(cum[-1]), "_wv": float(np.median(wv)), "_state": state}


# ------------------------------------------------------------------ arrows

def local_direction(centre, lines, flow):
    """Travel direction near `centre`: mean tangent of the (up to) two nearest lines, signed along the global flow."""
    best = []
    for ln in lines:
        p = ln["_pic_pts"]
        d = np.hypot(*(p - centre).T)
        i = int(d.argmin())
        j0, j1 = max(0, i - 3), min(len(p) - 1, i + 3)
        t = p[j1] - p[j0]
        if np.hypot(*t) < 1e-6:
            continue
        t = _unit(t)
        if float(t @ flow) < 0:
            t = -t
        if _angle_deg(t, flow) <= LINE_MAX_ANGLE:
            best.append((float(d[i]), t))
    best.sort(key=lambda x: x[0])
    if not best:
        return flow
    return _unit(sum(t for _, t in best[:2]))


def classify_arrow(pts, direction):
    """Shape analysis of one marking blob. pts: (N,2) pixel coordinates; direction: unit travel direction of the lane.
    Returns {"kind", "arrow", "confidence", "details"}; kind "unknown" (arrow None) when the shape is not convincing."""
    c, u, n = _pca(pts)
    s = (pts - c) @ u
    t = (pts - c) @ n
    s0, s1 = float(s.min()), float(s.max())
    L = s1 - s0 + 1
    T = float(t.max() - t.min() + 1)
    det = {"length": round(L, 1), "width": round(T, 1)}
    if L < 20 or L / max(T, 1) < 1.35:
        return {"kind": "unknown", "arrow": None, "confidence": 0.0, "details": dict(det, why="not elongated")}
    ax = _angle_deg(u, direction)
    if min(ax, 180.0 - ax) > ARROW_MAX_AXIS_DEG:
        return {"kind": "unknown", "arrow": None, "confidence": 0.0, "details": dict(det, why="axis across the lane")}
    _, _, _, _, _, prof = width_profile(pts)
    head_end, sh, st, ratio, peak_pos = head_features(prof)
    contrast = sh - st
    det.update(head_end=head_end, head_score=round(sh, 2), tail_score=round(st, 2), head_ratio=round(ratio, 2),
               peak_pos=round(peak_pos, 2))
    head_ratio = ratio
    sgn = -1.0 if head_end == 0 else 1.0                          # the head end lies at -u (end 0) or +u (end 1)
    toward_head = sgn * u
    proj = pts @ toward_head
    tip = pts[int(proj.argmax())]
    head_region = pts[np.hypot(*(pts - tip).T) <= 0.4 * L]
    c_head = head_region.mean(0) if len(head_region) else c
    d_head = _unit(tip - c_head)
    left = _left_of(direction)
    theta = math.degrees(math.atan2(float(d_head @ left), float(d_head @ _unit(direction))))   # + = to the driver's left
    det["head_deg"] = round(theta, 1)
    s1_ = float(np.clip(sh / 0.6, 0, 1))
    s2_ = float(np.clip((head_ratio - 1.2) / 0.6, 0, 1))
    conf = (0.1 + 0.9 * math.sqrt(s1_ * s2_)) * (0.8 + 0.2 * float(np.clip(contrast / 0.4, 0, 1)))
    if abs(theta) > 150:
        return {"kind": "unknown", "arrow": None, "confidence": round(conf * 0.4, 3),
                "details": dict(det, why="points against the travel direction")}
    if abs(theta) <= ARROW_STRAIGHT_DEG:
        word = "straight"
    elif theta > 0:
        word = "left"
    else:
        word = "right"
    if contrast < ARROW_MIN_CONTRAST:
        return {"kind": "unknown", "arrow": None, "confidence": round(conf * 0.5, 3),
                "details": dict(det, why="no distinct head end")}
    if conf < ARROW_MIN_CONF:
        return {"kind": "unknown", "arrow": None, "confidence": round(conf, 3), "details": dict(det, why="weak arrow shape")}
    return {"kind": "arrow", "arrow": word, "confidence": round(float(conf), 3), "details": det}


# ------------------------------------------------------------------ lanes

def build_lanes(lines, flow, tr, arrows, shape, scale):
    """Lanes between neighbouring lines. lines: build_line dicts; arrows: [(marking id, centre_pic, word, conf)]."""
    lanes = []
    if len(lines) < 2:
        return lanes
    a = _unit(flow)
    nl = _left_of(a)
    data = []
    for ln in lines:
        p = ln["_pic_pts"]
        s_, l_ = p @ a, p @ nl
        o = np.argsort(s_)
        data.append((ln["id"], s_[o], l_[o], p[o]))
    allS = np.concatenate([d[1] for d in data])
    lo, hi = np.percentile(allS, 1), np.percentile(allS, 99)
    ks = np.linspace(lo, hi, 48)
    pair_k = defaultdict(list)
    for k, sk in enumerate(ks):
        here = []
        for lid, s_, l_, p in data:
            if s_[0] <= sk <= s_[-1]:
                here.append((float(np.interp(sk, s_, l_)), lid))
        here.sort(reverse=True)                                  # most-left first
        for (la, ida), (lb, idb) in zip(here[:-1], here[1:]):
            wa = next(d["_wv"] for d in lines if d["id"] == ida)
            wb = next(d["_wv"] for d in lines if d["id"] == idb)
            if la - lb >= 6.0 * max(wa, wb, 1.0):
                pair_k[(ida, idb)].append(k)
    by_id = {d[0]: d for d in data}

    def point_at(lid, sk):
        _, s_, l_, p = by_id[lid]
        return np.array([np.interp(sk, s_, p[:, 0]), np.interp(sk, s_, p[:, 1])])
    n_lane = 0
    for (ida, idb), kk in sorted(pair_k.items(), key=lambda kv: -len(kv[1])):
        if len(kk) < 4:
            continue
        kk = np.array(kk)
        grid = ks[kk.min():kk.max() + 1]
        left = [point_at(ida, sk) for sk in grid]
        right = [point_at(idb, sk) for sk in grid]
        poly = np.array(left + right[::-1])
        n_lane += 1
        lanes.append({"id": f"LN{n_lane}", "left": ida, "right": idb, "_poly": poly, "_flow": a, "_by_id": by_id,
                      "_nl": nl})
    return lanes


def lane_context(point, lanes, flow):
    """(lane, width px, direction) of the lane that contains `point` (picture coords), or None. The width is the lateral
    distance between the lane's two lines at the point's position along the flow, the direction the mean tangent of the
    two lines there (signed along the flow)."""
    a = _unit(flow)
    best = None
    for ln in lanes:
        if cv2.pointPolygonTest(np.round(ln["_poly"]).astype(np.float32).reshape(-1, 1, 2), (float(point[0]), float(point[1])), False) < 0:
            continue
        sk = float(point @ a)
        dirs, lats = [], []
        for lid in (ln["left"], ln["right"]):
            _, s_, l_, p = ln["_by_id"][lid]
            lats.append(float(np.interp(sk, s_, l_)))
            d = s_[-1] - s_[0]
            e = max(1.0, 0.05 * d)
            t = np.array([np.interp(sk + e, s_, p[:, 0]) - np.interp(sk - e, s_, p[:, 0]),
                          np.interp(sk + e, s_, p[:, 1]) - np.interp(sk - e, s_, p[:, 1])])
            if np.hypot(*t) > 1e-6:
                t = _unit(t)
                dirs.append(t if float(t @ a) >= 0 else -t)
        if dirs:
            best = (ln, abs(lats[0] - lats[1]), _unit(sum(dirs)))
            break
    return best


def lane_directions(lanes, tr, scale, shape, default):
    """Mean travel direction of the tracks inside each lane (pic coordinates), else `default`."""
    h, w = shape
    mv = moving_tracks(tr)
    for ln in lanes:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(ln["_poly"]).astype(np.int32)], 255)
        vs = []
        for tid, a, b, bw in mv:
            pa, pb = a * scale, b * scale
            mid = ((pa + pb) / 2).astype(int)
            if 0 <= mid[0] < w and 0 <= mid[1] < h and m[mid[1], mid[0]] > 0:
                vs.append(_unit(pb - pa))
        ln["_tracks"] = len(vs)
        ln["_dir"] = _unit(sum(vs)) if len(vs) >= 2 else default
    return lanes


ARROW_ALLOWED = {"straight": ["straight"], "left": ["left"], "right": ["right"], "straight_left": ["straight", "left"],
                 "straight_right": ["straight", "right"], "left_right": ["left", "right"], "u_turn": ["u_turn"]}


def assign_allowed(lanes, markings):
    """Fill allowed/evidence/source of every lane from the arrows whose centre lies inside it."""
    for ln in lanes:
        ln["allowed"], ln["evidence"], ln["source"] = [], [], "default"
        poly = np.round(ln["_poly"]).astype(np.float32).reshape(-1, 1, 2)
        for m in markings:
            if m["kind"] != "arrow" or not m["arrow"] or m["confidence"] < ARROW_ALLOWED_CONF:
                continue
            if cv2.pointPolygonTest(poly, tuple(float(v) for v in m["_centre"]), False) >= 0:
                for word in ARROW_ALLOWED.get(m["arrow"], []):
                    if word not in ln["allowed"]:
                        ln["allowed"].append(word)
                ln["evidence"].append(m["id"])
                ln["source"] = "arrows"
    return lanes


# ------------------------------------------------------------------ overlay

SOLID_BGR, DASH_BGR, UNK_BGR = (40, 40, 235), (60, 200, 60), (150, 150, 150)


def draw_overlay(img, cov, lines, markings, lanes, road, scale, min_cov, title):
    out = img.copy()
    # unknown = coverage below min_cov: darkened + hatched
    unk = (cov < min_cov)
    dark = (out * 0.55).astype(np.uint8)
    out[unk] = dark[unk]
    hatch = np.zeros(cov.shape, bool)
    yy, xx = np.indices(cov.shape)
    hatch[((xx + yy) % 24) < 2] = True
    out[unk & hatch] = (110, 110, 110)
    edge = cv2.Canny(road, 50, 150)
    out[edge > 0] = (200, 160, 40)
    lay = out.copy()
    for ln in lanes:
        cv2.fillPoly(lay, [np.round(ln["_poly"]).astype(np.int32)], (200, 120, 40))
    out = cv2.addWeighted(lay, 0.22, out, 0.78, 0)
    th = max(2, int(round(img.shape[1] / 700)))
    fs = max(0.5, img.shape[1] / 2400 * 0.9)
    for ln in lines:
        p = ln["_pic_pts"]
        for sg in ln["segments"]:
            col = {"solid": SOLID_BGR, "dashed": DASH_BGR}.get(sg["type"], UNK_BGR)
            q = np.round(p[sg["i0"]:sg["i1"] + 1]).astype(np.int32).reshape(-1, 1, 2)
            if len(q) >= 2:
                cv2.polylines(out, [q], False, col, th + 1, cv2.LINE_AA)
        x, y = p[len(p) // 2]
        cv2.putText(out, ln["id"], (int(x) + 6, int(y)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(out, ln["id"], (int(x) + 6, int(y)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    for m in markings:
        x, y, bw, bh = m["_bbox_pic"]
        col = (255, 255, 0) if m["kind"] == "arrow" else (0, 215, 255)
        cv2.rectangle(out, (x, y), (x + bw, y + bh), col, th)
        lab = f'{m["id"]} {m["arrow"] or m["kind"]} {m["confidence"]:.2f}'
        cv2.putText(out, lab, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(out, lab, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, col, th, cv2.LINE_AA)
    for ln in lanes:
        c = ln["_poly"].mean(0)
        lab = f'{ln["id"]} {"/".join(ln["allowed"]) or "?"}'
        cv2.putText(out, lab, (int(c[0]) - 40, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(out, lab, (int(c[0]) - 40, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 200, 0), th, cv2.LINE_AA)
    cv2.putText(out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ one view

def analyse_view(img, cov, tr, scale, flow=None, min_cov=MIN_COV):
    """The whole per-view pipeline on a picture. Returns (view dict for JSON with private _ keys, debug dict)."""
    h, w = cov.shape
    side = max(h, w)
    flow_src = "given"
    if flow is None:
        flow, flow_src = global_flow(tr)
    road = road_region((h, w), scale, tr)
    P, info = paint_mask(img, cov, road, min_cov)
    P, bars = split_stop_lines(P, flow, int(STOP_MIN_FRAC * side))
    pieces, blobs, lab = components(P, flow)
    chroma = chroma_image(img)
    n_before = len(pieces)
    pieces = [p for p in pieces if piece_on_asphalt(p, chroma, cov, min_cov)]
    chains = chain_pieces(pieces, cov, min_cov, flow, side)
    lines, rejected = [], []
    for ch in chains:
        total = sum(p.length for p, _ in ch)
        if len(ch) < 2 and total < MIN_LINE_FRAC * side:
            continue
        ln = build_line(f"L{len(lines) + 1}", ch, lab, P, cov, img, min_cov, scale)
        # the shared paint test (linepaint.py, also used by rules.py): a ridge brighter than the asphalt on BOTH sides, white or
        # yellow, not zig-zag. A shadow edge or kerb is thrown away here and listed under "rejected_lines"; a line the test
        # cannot judge (too close to the picture edge) is kept.
        ok, why, ev = linepaint.is_paint(img, ln["_pic_pts"], ln["_wv"])
        if ok is False:
            rejected.append({"points": ln["points"], "why": why, "evidence": {k: ev.get(k) for k in (
                "ridge_p80", "ridge_frac", "roughness", "chroma", "samples")}})
            continue
        lines.append(ln)
    lanes = build_lanes(lines, flow, tr, [], (h, w), scale)
    markings = []
    n_bar, bar_lab = cv2.connectedComponents(bars, connectivity=8)
    for i in range(1, n_bar):
        ys, xs = np.nonzero(bar_lab == i)
        if len(xs) < 80:
            continue
        x, y, bw, bh = int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
        poly = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)).reshape(-1, 2)
        markings.append({"kind": "stop_line", "arrow": None, "confidence": 0.6, "details": {}, "_bbox_pic": (x, y, bw, bh),
                         "_poly_pic": poly, "_centre": np.array([x + bw / 2, y + bh / 2])})
    for b in blobs:
        pts = b["pts"]
        centre = pts.mean(0)
        ctx = lane_context(centre, lanes, flow)
        d = ctx[2] if ctx else local_direction(centre, lines, flow)
        x, y, bw, bh = b["bbox"]
        mask = (lab[y:y + bh, x:x + bw] == b["label"]).astype(np.uint8)
        canvas = np.zeros((h, w), np.uint8)
        canvas[y:y + bh, x:x + bw] = mask * 255
        long_side = float(max(bw, bh))
        lane_w = ctx[1] if ctx else None
        if not blob_on_asphalt(canvas, (x, y, bw, bh), chroma, cov, min_cov):
            r = {"kind": "unknown", "arrow": None, "confidence": 0.0, "details": {"why": "not on bare asphalt"}}
        elif lane_w is not None and not (ARROW_SIZE_RANGE[0] * lane_w <= long_side <= ARROW_SIZE_RANGE[1] * lane_w):
            r = {"kind": "unknown", "arrow": None, "confidence": 0.0,
                 "details": {"why": "size vs lane", "vs_lane_width": round(long_side / max(lane_w, 1), 2)}}
        elif lane_w is None and long_side < ARROW_MIN_SIDE_PX_FRAC * side:
            r = {"kind": "unknown", "arrow": None, "confidence": 0.0, "details": {"why": "too small"}}
        else:
            r = classify_arrow(pts, d)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 2.0, True).reshape(-1, 2) + np.array([x, y])
        hull_area = float(cv2.contourArea(cv2.convexHull(poly.astype(np.int32))))
        solidity = b["area"] / max(hull_area, 1.0)
        if r["kind"] == "arrow" and not (ARROW_MIN_SOLIDITY <= solidity <= ARROW_MAX_SOLIDITY):   # filled blob or ragged region
            r = {"kind": "unknown", "arrow": None, "confidence": round(r["confidence"] * 0.5, 3),
                 "details": dict(r["details"], why="solidity out of range", solidity=round(solidity, 2))}
        if r["kind"] == "arrow" and ctx is None:                         # outside every known lane: needs a very clear shape
            r["confidence"] = round(r["confidence"] * NO_LANE_PENALTY, 3)
            if r["confidence"] < ARROW_MIN_CONF or r["arrow"] != "straight":
                r = {"kind": "unknown", "arrow": None, "confidence": r["confidence"],
                     "details": dict(r["details"], why="outside every lane")}
        r["details"] = dict(r.get("details", {}), solidity=round(solidity, 2), lane=ctx[0]["id"] if ctx else None)
        r.update({"_bbox_pic": (x, y, bw, bh), "_poly_pic": poly, "_centre": centre, "_dir": d})
        markings.append(r)
    # blobs that failed every shape test with confidence ~0 (car fragments, foliage) are not worth a crop for a later VLM stage
    markings = [m for m in markings if m["kind"] != "unknown" or m["confidence"] >= UNKNOWN_KEEP_CONF]
    markings.sort(key=lambda m: (m["_bbox_pic"][1], m["_bbox_pic"][0]))
    for i, m in enumerate(markings, 1):
        m["id"] = f"M{i}"
    lanes = lane_directions(lanes, tr, scale, (h, w), flow)
    assign_allowed(lanes, markings)
    dbg = {"road": road, "paint": P, "bars": bars, "info": info, "flow": flow, "flow_src": flow_src, "n_pieces": len(pieces),
           "n_blobs": len(blobs)}
    return {"lines": lines, "markings": markings, "lanes": lanes, "rejected_lines": rejected}, dbg


def _jsonable(view, k, scale, img, out_dir):
    """Strip the private keys, scale to full-resolution px, write the crops."""
    lines = [{kk: vv for kk, vv in ln.items() if not kk.startswith("_")} for ln in view["lines"]]
    markings = []
    h, w = img.shape[:2]
    for m in view["markings"]:
        x, y, bw, bh = m["_bbox_pic"]
        mx, my = max(4, int(CROP_MARGIN * bw)), max(4, int(CROP_MARGIN * bh))
        x1, y1, x2, y2 = max(0, x - mx), max(0, y - my), min(w, x + bw + mx), min(h, y + bh + my)
        crop = f"roadmarks/view{k}_{m['id']}.jpg"
        cv2.imwrite(str(out_dir.parent / crop), img[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 92])
        markings.append({"id": m["id"], "kind": m["kind"], "arrow": m["arrow"],
                         "polygon": [[round(float(px) / scale, 1), round(float(py) / scale, 1)] for px, py in m["_poly_pic"]],
                         "bbox": [round(x / scale, 1), round(y / scale, 1), round((x + bw) / scale, 1), round((y + bh) / scale, 1)],
                         "crop": crop, "confidence": round(float(m["confidence"]), 3), "source": "shape",
                         "details": m.get("details", {})})
    lanes = [{"id": ln["id"], "left": ln["left"], "right": ln["right"],
              "polygon": [[round(float(px) / scale, 1), round(float(py) / scale, 1)] for px, py in ln["_poly"]],
              "allowed": ln["allowed"], "evidence": ln["evidence"], "source": ln["source"],
              "direction": [round(float(v), 3) for v in ln["_dir"]], "tracks": ln["_tracks"]} for ln in view["lanes"]]
    return {"lines": lines, "markings": markings, "lanes": lanes, "rejected_lines": list(view.get("rejected_lines", []))}


# ------------------------------------------------------------------ the stage

def run(cache_dir, opts):
    """Post stage: read background/ + tracks, write roadmarks/roadmarks.json, crops and overlays; return a summary."""
    cache_dir = Path(cache_dir)
    min_cov = int(opts.get("min_cov", MIN_COV))
    out_dir = cache_dir / "roadmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob("view*")):
        old.unlink()
    meta = load_meta(cache_dir)
    try:
        motion = load_motion(cache_dir)
    except (FileNotFoundError, KeyError, ValueError) as e:      # no background stage output (a clip with nothing to stack, a failed stage)
        (out_dir / "roadmarks.json").write_text(json.dumps({"version": 1, "views": []}, indent=1) + "\n")
        return {"views": [], "skipped": f"no background pictures to read road markings from ({type(e).__name__}: {e})"}
    tracks = view_tracks(cache_dir, motion, meta)
    doc = {"version": 1, "views": []}
    summary = {"views": []}
    for v in motion.doc["views"]:
        k = v["id"]
        img = cv2.imread(str(cache_dir / v["image"]))
        cov = cv2.imread(str(cache_dir / v["coverage"]), cv2.IMREAD_UNCHANGED)
        scale = float(v["scale"])
        tr = tracks.get(k, {"pts": np.zeros((0, 2)), "w": np.zeros(0), "tid": np.zeros(0, int), "f": np.zeros(0, int)})
        if img is None or cov is None:                          # picture missing or unreadable: this view has no markings, say so
            doc["views"].append({"id": k, "lines": [], "markings": [], "lanes": [], "rejected_lines": [],
                                 "error": "background picture or coverage could not be read"})
            summary["views"].append({"id": k, "n_lines": 0, "error": "background picture or coverage could not be read"})
            continue
        try:
            view, dbg = analyse_view(img, cov, tr, scale, min_cov=min_cov)
        except Exception as e:                                  # one odd view must not lose the others
            doc["views"].append({"id": k, "lines": [], "markings": [], "lanes": [], "rejected_lines": [],
                                 "error": f"{type(e).__name__}: {e}"})
            summary["views"].append({"id": k, "n_lines": 0, "error": f"{type(e).__name__}: {e}"})
            continue
        title = f"view {k}  frames {v['f0']}-{v['f1']}  samples {v.get('n_samples')}  flow {dbg['flow'].round(2).tolist()}"
        cv2.imwrite(str(out_dir / f"view{k}_overlay.jpg"),
                    draw_overlay(img, cov, view["lines"], view["markings"], view["lanes"], dbg["road"], scale, min_cov, title),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        j = _jsonable(view, k, scale, img, out_dir)
        j["id"] = k
        doc["views"].append(j)
        seg_len = defaultdict(float)
        for ln in j["lines"]:
            pts = np.array(ln["points"])
            for sg in ln["segments"]:
                q = pts[sg["i0"]:sg["i1"] + 1]
                seg_len[sg["type"]] += float(np.hypot(*np.diff(q, axis=0).T).sum()) if len(q) > 1 else 0.0
        summary["views"].append({
            "id": k, "n_lines": len(j["lines"]),
            "segments": {t: sum(1 for ln in j["lines"] for sg in ln["segments"] if sg["type"] == t) for t in ("solid", "dashed", "unknown")},
            "length_px": {t: round(x, 0) for t, x in seg_len.items()},
            "n_markings": len(j["markings"]), "arrows": [m["arrow"] for m in j["markings"] if m["kind"] == "arrow"],
            "n_lanes": len(j["lanes"]), "lane_allowed": [l["allowed"] for l in j["lanes"]], "paint_thresholds": dbg["info"],
            "flow": dbg["flow"].round(3).tolist(), "flow_source": dbg["flow_src"], "road_fraction": round(float((dbg["road"] > 0).mean()), 3),
            "coverage_ge_min": round(float((cov >= min_cov).mean()), 3), "n_samples": v.get("n_samples")})
    (out_dir / "roadmarks.json").write_text(json.dumps(doc, indent=1) + "\n")
    return summary
