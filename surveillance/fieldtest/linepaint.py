"""ONE shared test: is this polyline really road paint? Used by roadmarks.py when it builds lines and by rules.py when it
decides which lines may be crossed, so both work with the same trusted set.

WHY. On 20261106_103754 all 8 solid-line crossings (V5) were false: the "lines" were the jagged edges of a flyover shadow and
of bus shadows on the asphalt, found by a top-hat paint detector that also fires on a thin lit strip between two shadows. A
shadow EDGE is a step (dark on one side, light on the other); paint is a RIDGE (lighter than the asphalt on BOTH sides).

THE TEST, on the vehicle-free background picture, sampling across the line every ~half a line width along it:
  1 ridge     at each sample the brightest value within +-CENTRE_REACH half-widths of the polyline is compared with the
              asphalt level on each side (median of the band SIDE_NEAR..SIDE_FAR half-widths away). ridge = the smaller of the
              two differences, so a step edge (one side as bright as the line) scores about 0 and paint scores 30-80. The
              line needs RIDGE_FRAC_MIN of its samples above RIDGE_MIN (a dashed line has paint on only 30-40% of its length)
              and its brighter fifth of samples above RIDGE_P80_MIN.
  2 colour    where the ridge is, the pixel is white (neutral, low chroma) or yellow (b* clearly above neutral and a* small: a
              yellow hue, not orange or red): not brick, grass, a red barrier, a blue sign.
  3 smooth    the polyline does not zig-zag: rms deviation from its own moving average (8 half-widths long) stays under
              ROUGH_MAX half-widths. Paint is straight or curves smoothly; a shadow edge follows every bump of the ground.
A line with too few samples inside the picture cannot be judged: ok is None (callers decide; they do not treat it as paint
that has been disproved).

Numbers seen on the real backgrounds of 20261106_103754 / _111532 / v1: real paint ridge median 35-80 (dashed lines: brighter
fifth 58-70), shadow edges -3 and 2, roughness real 0.03-0.27, jagged junk 0.43-0.8.
"""

import cv2
import numpy as np

CENTRE_REACH = 2.0       # half-widths either side of the polyline in which the paint is looked for (the polyline wobbles a little)
SIDE_NEAR, SIDE_FAR = 3.0, 6.0     # the asphalt bands beside the line, in half-widths from the polyline
MIN_HALF_W = 2.0         # px: a line is never treated as thinner than this
RIDGE_MIN = 20.0         # grey levels the line must stand above the DARKER-contrast side to count as a ridge sample
RIDGE_FRAC_MIN = 0.25    # share of samples that must be ridge samples (dashed lines have ~0.3-0.4 on the polyline)
RIDGE_P80_MIN = 30.0     # and the brighter fifth of the samples must reach this
CHROMA_MAX = 30.0        # white paint is neutral: LAB chroma (a*, b* distance from grey) at most this
YELLOW_B = 14.0          # yellow paint: b* at least this far above neutral ...
YELLOW_A_RATIO = 0.6     # ... and a* (red-green) at most this share of b*: orange, red and brown are not yellow paint
ROUGH_MAX = 0.5          # rms zig-zag, in half-widths
SMOOTH_HALF_WIDTHS = 8.0 # the moving average the zig-zag is measured against
MIN_SAMPLES = 6          # fewer valid samples than this: cannot judge
MAX_SAMPLES = 400


def _resample(pts, step):
    """Points every `step` px of arclength along the polyline."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) < 2:
        return pts[:, 0], pts[:, 1]
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    if cum[-1] <= 0:
        return pts[:1, 0], pts[:1, 1]
    n = int(min(MAX_SAMPLES, max(2, cum[-1] / step + 1)))
    s = np.linspace(0.0, cum[-1], n)
    return np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])


def _moving_average(a, w):
    """Centred moving average over w samples (odd, shrunk to fit), the ends repeating their edge value."""
    a = np.asarray(a, float)
    w = int(w) | 1
    w = min(w, len(a) if len(a) % 2 == 1 else len(a) - 1)
    if w < 3:
        return a
    return np.convolve(np.pad(a, w // 2, mode="edge"), np.ones(w) / w, "valid")


def _sample(img2d, xs, ys):
    return cv2.remap(img2d, np.asarray(xs, np.float32), np.asarray(ys, np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def paint_evidence(img, pts, width=None):
    """Measurements for one polyline on a BGR picture (picture px). `width` = the line's width in picture px (None: 2 x MIN_HALF_W).
    -> dict with ok (True / False / None = cannot judge), why (None when ok), and the numbers."""
    out = {"ok": None, "why": None, "samples": 0}
    try:
        img = np.asarray(img)
        pts = np.asarray(pts, float).reshape(-1, 2)
        if img.ndim != 3 or img.shape[0] < 8 or img.shape[1] < 8 or len(pts) < 2 or not np.isfinite(pts).all():
            out["why"] = "no picture or no line to look at"
            return out
        hw = max(MIN_HALF_W, 0.5 * float(width or 0.0))
        xs, ys = _resample(pts, max(hw, 2.0))
        if len(xs) < MIN_SAMPLES:
            out["why"] = "line too short to judge"
            return out
        h, w = img.shape[:2]
        k = max(3, int(round(SMOOTH_HALF_WIDTHS)))
        sx, sy = _moving_average(xs, k), _moving_average(ys, k)          # the direction ignores every bump of a jagged line
        tx, ty = np.gradient(sx), np.gradient(sy)
        norm = np.hypot(tx, ty)
        good = norm > 1e-6
        nx = np.where(good, -ty / np.maximum(norm, 1e-6), 0.0)
        ny = np.where(good, tx / np.maximum(norm, 1e-6), 0.0)
        lab = cv2.cvtColor(np.ascontiguousarray(img[..., :3], dtype=np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
        L = cv2.GaussianBlur(lab[..., 0], (0, 0), 1.0)
        chroma = cv2.GaussianBlur(np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0), (0, 0), 1.5)
        bstar = cv2.GaussianBlur(lab[..., 2] - 128.0, (0, 0), 1.5)
        astar = cv2.GaussianBlur(lab[..., 1] - 128.0, (0, 0), 1.5)
        step = max(0.5, hw / 3.0)
        offs = np.arange(-SIDE_FAR * hw, SIDE_FAR * hw + 1e-6, step)
        px = xs[:, None] + offs[None] * nx[:, None]
        py = ys[:, None] + offs[None] * ny[:, None]
        inside = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
        valid = inside.all(1) & good
        n_valid = int(valid.sum())
        out["samples"] = n_valid
        if n_valid < MIN_SAMPLES:
            out["why"] = "too little of the line lies inside the picture to judge"
            return out
        prof = _sample(L, px[valid], py[valid])
        centre = (np.abs(offs) <= CENTRE_REACH * hw)
        left = (offs <= -SIDE_NEAR * hw)
        right = (offs >= SIDE_NEAR * hw)
        c_val = prof[:, centre].max(1)
        arg = np.argmax(np.where(centre[None], prof, -1e9), axis=1)
        l_val, r_val = np.median(prof[:, left], axis=1), np.median(prof[:, right], axis=1)
        ridge = np.minimum(c_val - l_val, c_val - r_val)
        frac = float((ridge >= RIDGE_MIN).mean())
        p80 = float(np.percentile(ridge, 80))
        # colour at the brightest point of the better half of the samples
        best = np.argsort(ridge)[len(ridge) // 2:]
        pxv, pyv = px[valid][best, arg[best]], py[valid][best, arg[best]]
        ch = float(np.median(_sample(chroma, pxv[None], pyv[None])))
        bb = float(np.median(_sample(bstar, pxv[None], pyv[None])))
        aa = float(np.median(_sample(astar, pxv[None], pyv[None])))
        white = ch <= CHROMA_MAX
        yellow = bb >= YELLOW_B and aa <= YELLOW_A_RATIO * bb
        # zig-zag: lateral deviation from the line's own moving average
        P = np.stack([xs, ys], 1)
        c0 = P.mean(0)
        axis = np.linalg.svd(P - c0, full_matrices=False)[2]
        lat = (P - c0) @ axis[1]
        rough = float(np.sqrt(((lat - _moving_average(lat, k)) ** 2).mean()) / hw)
        out.update(ridge_median=round(float(np.median(ridge)), 1), ridge_p80=round(p80, 1), ridge_frac=round(frac, 2),
                   chroma=round(ch, 1), b_star=round(bb, 1), a_star=round(aa, 1), colour="yellow" if (yellow and not white) else ("white" if white else None),
                   roughness=round(rough, 2))
        if frac < RIDGE_FRAC_MIN or p80 < RIDGE_P80_MIN:
            out["ok"], out["why"] = False, ("not paint: not brighter than the asphalt on both sides "
                                            f"(ridge {p80:.0f} grey levels, {100 * frac:.0f}% of the line; a shadow edge or kerb)")
        elif not (white or yellow):
            out["ok"], out["why"] = False, f"not paint: wrong colour (chroma {ch:.0f})"
        elif rough > ROUGH_MAX:
            out["ok"], out["why"] = False, f"not paint: jagged ({rough:.2f} line widths of zig-zag)"
        else:
            out["ok"] = True
        return out
    except Exception as e:          # a line that cannot be measured is "cannot judge", never a crash
        out.update(ok=None, why=f"could not measure ({type(e).__name__})")
        return out


def is_paint(img, pts, width=None):
    """(ok, why, evidence): ok True = paint, False = not paint (why says what), None = cannot judge."""
    ev = paint_evidence(img, pts, width)
    return ev["ok"], ev["why"], ev
