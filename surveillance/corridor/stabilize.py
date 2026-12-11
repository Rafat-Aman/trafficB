"""Map every frame of a hand-held recording onto one reference view of that recording.

The corridor cameras were held by hand on footbridges: over a recording the picture drifts by up to 13% of the frame
(measured 2026-12-11, ORB between the start, middle and end of each video). The picture -> road calibration is made
once per recording, on its reference frame; this module gives, for any frame, the homography that carries that
frame's pixels onto the reference frame, so every vehicle position goes through the one calibration.

Why a full homography (8 parameters) and not the shift / zoom / rotation of surveillance/camera_motion.py: a hand that
turns a phone looking steeply down a road makes keystone changes (the far end of the road swings more than the near
end), which a similarity cannot follow. The hand moves a few centimetres while the road is 6+ metres away, so the
motion is a rotation about the lens, and for a pure rotation a homography is exact for every point, road or building.

How: ORB corners on a WORK_SIDE px copy (long side), spread over a grid so trees do not take all of them, vehicles
masked out, matched to the reference with Lowe's ratio test and fitted with MAGSAC++. A frame that does not match the
reference well enough is matched to the most recent keyframe that did and the two homographies are chained, so a
camera that wanders far from where it started is still followed. Every result says which way it was found.

All homographies here are in WORK pixels (the copy whose long side is WORK_SIDE). `scale_h` turns one into full
resolution display pixels, the unit of every box in the track cache.
"""

import cv2
import numpy as np

WORK_SIDE = 1280          # long side of the copy that is matched (also the browser video's size)
N_DETECT = 12000          # ORB corners found before the grid thins them out
GRID = (8, 8)             # cells across x down; each keeps its strongest corners
PER_CELL = 70             # -> at most 4,480 corners per picture
RATIO = 0.8               # Lowe's ratio test
RANSAC_PX = 2.0           # MAGSAC++ threshold, work pixels
MIN_INLIERS = 40          # fewer: the match is not trusted
STRONG_INLIERS = 250      # at least this many: the frame may become a keyframe
MAX_CORNER_MOVE = 0.45    # a corner moved further than this share of the long side: a wrong fit, not a hand
BOX_PAD = 0.12            # vehicle boxes are grown by this share before they are masked out


def work_size(width, height, side=WORK_SIDE):
    """(w, h, scale) of the work copy: long side `side` px (never enlarged)."""
    s = min(1.0, side / float(max(width, height)))
    return int(round(width * s)), int(round(height * s)), s


def to_work(frame, size):
    """The work copy (INTER_AREA: every source pixel counts, so the copy is the same on every decoder)."""
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def scale_h(H_work, scale):
    """A work-pixel homography (frame -> reference) as a full-resolution one: S^-1 H S, S = diag(scale, scale, 1)."""
    S = np.diag([scale, scale, 1.0])
    Si = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    return Si @ np.asarray(H_work, dtype=np.float64).reshape(3, 3) @ S


def box_mask(shape, boxes, pad=BOX_PAD):
    """255 where corners may be taken, 0 on (grown) vehicle boxes. `boxes` in the same pixels as `shape`."""
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        a, b = max(0, int(x1 - px)), max(0, int(y1 - py))
        c, d = min(w, int(x2 + px) + 1), min(h, int(y2 + py) + 1)
        if c > a and d > b:
            m[b:d, a:c] = 0
    return m


_ORB = None


def _orb():
    global _ORB
    if _ORB is None:
        _ORB = cv2.ORB_create(nfeatures=N_DETECT, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    return _ORB


def features(gray, mask=None):
    """(keypoints, descriptors) spread over a GRID: at most PER_CELL of the strongest corners in each cell."""
    orb = _orb()
    kps = orb.detect(gray, mask)
    if not kps:
        return [], None
    h, w = gray.shape[:2]
    gx, gy = GRID
    cells = {}
    for k in kps:
        c = (min(gx - 1, int(k.pt[0] * gx / w)), min(gy - 1, int(k.pt[1] * gy / h)))
        cells.setdefault(c, []).append(k)
    keep = []
    for lst in cells.values():
        lst.sort(key=lambda k: -k.response)
        keep.extend(lst[:PER_CELL])
    keep, des = orb.compute(gray, keep)
    return keep or [], des


class View:
    """Corners of one picture, ready to be matched against."""

    __slots__ = ("kps", "des", "pts", "shape")

    def __init__(self, gray, mask=None):
        self.kps, self.des = features(gray, mask)
        self.pts = np.float32([k.pt for k in self.kps]) if self.kps else np.zeros((0, 2), np.float32)
        self.shape = gray.shape[:2]


_BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def match(src, dst):
    """Homography carrying `src` pixels onto `dst` pixels: (H 3x3, inliers, rms px) or None."""
    if src.des is None or dst.des is None or len(src.kps) < 8 or len(dst.kps) < 8:
        return None
    pairs = _BF.knnMatch(src.des, dst.des, k=2)
    good = [m for m, *rest in (p for p in pairs if p) if not rest or m.distance < RATIO * rest[0].distance]
    if len(good) < MIN_INLIERS:
        return None
    a = src.pts[[m.queryIdx for m in good]]
    b = dst.pts[[m.trainIdx for m in good]]
    H, inl = cv2.findHomography(a, b, cv2.USAC_MAGSAC, RANSAC_PX, maxIters=4000, confidence=0.999)
    if H is None or inl is None:
        return None
    inl = inl.ravel().astype(bool)
    n = int(inl.sum())
    if n < MIN_INLIERS or not plausible(H, src.shape):
        return None
    proj = cv2.perspectiveTransform(a[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((proj - b[inl]) ** 2, axis=1))))
    return H, n, rms


def plausible(H, shape):
    """A hand-held drift, not a degenerate fit: corners stay in front of the camera and move less than
    MAX_CORNER_MOVE of the long side."""
    h, w = shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    hom = np.hstack([c.reshape(-1, 2), np.ones((4, 1), np.float32)]) @ np.asarray(H).T
    if np.any(hom[:, 2] <= 1e-6):
        return False
    moved = cv2.perspectiveTransform(c, H) - c
    return float(np.abs(moved).max()) < MAX_CORNER_MOVE * max(w, h)


class Stabilizer:
    """Follows one recording. `update(f, gray, boxes)` -> a record dict; feed frames in order.

    Record: {"f": frame, "H": 9 numbers (frame -> reference, WORK pixels) or None, "n": inliers, "rms": px,
             "via": "ref" (matched to the reference), "key<f>" (chained through keyframe f), or "none"}."""

    def __init__(self, ref_gray, ref_boxes=()):
        self.ref = View(ref_gray, box_mask(ref_gray.shape, ref_boxes))
        self.keys = []            # [(f, View, H_key_to_ref)], newest last, at most 3
        self.last_key_f = None
        self.stats = {"ref": 0, "key": 0, "none": 0}

    def update(self, f, gray, boxes=()):
        view = View(gray, box_mask(gray.shape, boxes))
        r = match(view, self.ref)
        via = "ref"
        if r is None:
            for kf, kview, kH in reversed(self.keys):
                rk = match(view, kview)
                if rk is not None:
                    r = (kH @ rk[0], rk[1], rk[2])
                    via = f"key{kf}"
                    break
        if r is None:
            self.stats["none"] += 1
            return {"f": int(f), "H": None, "n": 0, "rms": None, "via": "none"}
        H, n, rms = r
        H = H / H[2, 2]
        self.stats["ref" if via == "ref" else "key"] += 1
        if n >= STRONG_INLIERS and (self.last_key_f is None or f - self.last_key_f >= 30):
            self.keys.append((int(f), view, H))
            self.keys = self.keys[-3:]
            self.last_key_f = f
        return {"f": int(f), "H": [round(float(v), 8) for v in H.ravel()], "n": int(n), "rms": round(rms, 3),
                "via": via}


def corner_shift(H, shape):
    """Largest corner displacement (px) a homography causes: how far the view has drifted."""
    h, w = shape[:2]
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return float(np.abs(cv2.perspectiveTransform(c, np.asarray(H, np.float64).reshape(3, 3)) - c).max())


def interpolate(records, frames, max_gap=90):
    """Homographies (3x3, work px) for every frame in `frames`, from anchor records sorted by f: between two good
    anchors the four corner displacements are blended linearly (a homography is fixed by where 4 points go), outside
    them the nearest good anchor is held. A frame more than `max_gap` frames from every good anchor gets None: the
    hand may have moved since, and a vehicle measured through a stale view would land in the wrong place."""
    good = [(r["f"], np.asarray(r["H"], np.float64).reshape(3, 3)) for r in records if r.get("H")]
    out = {}
    if not good:
        return {f: None for f in frames}
    fs = np.array([g[0] for g in good])
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]).reshape(-1, 1, 2) * 1000.0
    proj = [cv2.perspectiveTransform(unit, H).reshape(4, 2) for _, H in good]
    for f in frames:
        i = int(np.searchsorted(fs, f))
        if i < len(fs) and fs[i] == f:
            out[f] = good[i][1]
            continue
        if i == 0 or i == len(fs):
            j = 0 if i == 0 else len(fs) - 1
            out[f] = good[j][1] if abs(f - fs[j]) <= max_gap else None
            continue
        a, b = i - 1, i
        if min(f - fs[a], fs[b] - f) > max_gap:
            out[f] = None
            continue
        w = (f - fs[a]) / float(fs[b] - fs[a])
        p = (1 - w) * proj[a] + w * proj[b]
        out[f] = cv2.getPerspectiveTransform(unit.reshape(4, 2), p.astype(np.float32))
    return out
