"""Camera-like degradation of plate pictures for training the plate OCR, applied on the fly while training.

The order is the one a camera produces: shrink the plate to a real on-video size -> motion smear -> focus/lens
softness -> sensor noise -> JPEG -> enlarge back. Strengths come from Dataset02 (docs/sessions/2026-11-27_*.md):
the accepted motion smear was about 2 px (median) and 3-4 px (p90) at the plate's real size, in any direction, with
extra softness of about sigma 1.4 px. By default 40% of pictures stay sharp, and the smear is capped relative to the
plate's width, so a degraded plate should still be readable by a person. Check that with the preview sheet
(`tools/build_ocr_dataset.py preview`) before training.

Our own camera's plate pictures are never blurred again: they already carry real blur, and blurring them twice
made small plates unreadable while keeping their labels (preview, 2026-11-28). The blur is for sharp public plates.

`p_unreadable` (off by default) instead makes a picture unreadable on purpose and removes all its labels, teaching
the model to give no reading when a person couldn't read the plate either.

    from plate_degrade import Params, install
    install(Params())          # before model.train(): every training dataset built afterwards degrades pictures

Needs numpy and OpenCV; Ultralytics only for `install`. Copied as-is into the Kaggle training bundle.
"""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Params:
    p_sharp: float = 0.4                   # share of pictures left untouched
    width_px: tuple = (60.0, 180.0)        # real plate width to shrink to (log-uniform; never enlarges)
    blur_max_px: float = 5.0               # longest motion smear at the real plate size ...
    blur_max_share: float = 0.04           # ... and at most this share of the plate width (60 px plate -> 2.4 px)
    p_curved: float = 0.3                  # a shaky, curved smear instead of a straight one
    soft_sigma: tuple = (0.0, 1.4)         # Gaussian softness after the smear
    total_blur_share: float = 0.016        # smear + softness together (as one Gaussian's sigma) at most this share
    #                                        of the plate width: 60 px -> ~1 px, 150 px -> 2.4 px. Without it, small
    #                                        plates came out unreadable while keeping their labels (preview,
    #                                        2026-11-28)
    noise_sigma: tuple = (0.0, 6.0)        # sensor noise, grey levels
    jpeg_quality: tuple = (35, 95)         # lowest quality rises by 0.5 per px below 100 px wide (60 px -> 55)
    own_prefix: str = "own_"               # our own camera's plate pictures (file names starting with this) are real
    #                                        degradation already: they are never blurred again, only made unreadable
    p_unreadable: float = 0.0              # make the picture unreadable and drop all its labels
    unreadable_width_px: tuple = (36.0, 60.0)
    unreadable_blur_px: tuple = (6.0, 10.0)
    unreadable_soft_sigma: tuple = (1.2, 2.2)
    unreadable_noise_sigma: tuple = (4.0, 10.0)
    unreadable_jpeg_quality: tuple = (10, 30)

    def as_dict(self):
        return asdict(self)


def _odd(n):
    n = int(n)
    return n if n % 2 else n + 1


def line_kernel(length, angle_deg, ss=8):
    """A straight motion-smear kernel `length` px long (sub-pixel lengths allowed), summing to 1. None below 0.5 px."""
    if length < 0.5:
        return None
    size = _odd(math.ceil(length) + 3)
    big = np.zeros((size * ss, size * ss), np.float32)
    c = (size * ss - 1) / 2
    a = math.radians(angle_deg)
    dx, dy = math.cos(a) * length * ss / 2, math.sin(a) * length * ss / 2
    cv2.line(big, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, thickness=ss,
             lineType=cv2.LINE_AA)
    k = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def curved_kernel(length, rng, ss=8, steps=48):
    """A shaky smear: a random walk with inertia whose path is `length` px long, summing to 1."""
    if length < 0.5:
        return None
    v = rng.normal(size=2)
    pts = [np.zeros(2)]
    for _ in range(steps):
        v = 0.85 * v + 0.6 * rng.normal(size=2)
        v = v / max(float(np.linalg.norm(v)), 1e-6)
        pts.append(pts[-1] + v)
    pts = np.array(pts)
    pts *= length / max(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), 1e-6)
    pts -= (pts.max(0) + pts.min(0)) / 2
    size = _odd(2 * math.ceil(float(np.abs(pts).max())) + 3)
    big = np.zeros((size * ss, size * ss), np.float32)
    c = (size * ss - 1) / 2
    poly = np.round(pts * ss + c).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(big, [poly], False, 1.0, thickness=ss, lineType=cv2.LINE_AA)
    k = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def sample(rng, p, source_w, unreadable=False):
    """Random settings for one picture. source_w: the plate picture's own width in pixels (the limit of what it can
    show; it is never 'shrunk' above that)."""
    u = lambda lo_hi: float(rng.uniform(lo_hi[0], lo_hi[1]))
    if unreadable:
        width = u(p.unreadable_width_px)
        blur = u(p.unreadable_blur_px)
        soft, noise = u(p.unreadable_soft_sigma), u(p.unreadable_noise_sigma)
        q = int(rng.randint(p.unreadable_jpeg_quality[0], p.unreadable_jpeg_quality[1] + 1))
    else:
        hi = min(p.width_px[1], float(source_w))
        lo = min(p.width_px[0], hi)
        width = float(math.exp(rng.uniform(math.log(max(lo, 1.0)), math.log(max(hi, 1.0)))))
        blur = float(rng.uniform(0.0, min(p.blur_max_px, p.blur_max_share * width)))
        soft = u(p.soft_sigma)
        noise = float(rng.uniform(p.noise_sigma[0], p.noise_sigma[1] * min(1.0, width / 100.0)))
        total = math.sqrt(soft ** 2 + blur ** 2 / 12.0)       # a straight smear of length L has sigma L / sqrt(12)
        cap = p.total_blur_share * width
        if total > cap:
            blur, soft = blur * cap / total, soft * cap / total
        q_lo = min(int(p.jpeg_quality[1]), int(p.jpeg_quality[0] + 0.5 * max(0.0, 100.0 - width)))
        q = int(rng.randint(q_lo, int(p.jpeg_quality[1]) + 1))
    return {"width": width, "blur": blur, "angle": float(rng.uniform(0.0, 180.0)),
            "curved": bool(rng.random() < p.p_curved), "soft": soft, "noise": noise, "jpeg": q,
            "noise_grey": bool(rng.random() < 0.5), "cubic": bool(rng.random() < 0.5)}


def apply(img, s, plate_w, rng):
    """Degrade a BGR picture with settings `s` from `sample`; plate_w is the plate's width in this picture's pixels.
    Returns a picture of the same size, so box labels stay valid."""
    h, w = img.shape[:2]
    f = min(1.0, s["width"] / max(float(plate_w), 1.0))
    small = cv2.resize(img, (max(8, round(w * f)), max(8, round(h * f))), interpolation=cv2.INTER_AREA) \
        if f < 0.999 else img.copy()
    k = curved_kernel(s["blur"], rng) if s["curved"] else line_kernel(s["blur"], s["angle"])
    if k is not None:
        small = cv2.filter2D(small, -1, k, borderType=cv2.BORDER_REFLECT)
    if s["soft"] > 0.2:
        small = cv2.GaussianBlur(small, (0, 0), s["soft"])
    if s["noise"] > 0.5:
        shape = small.shape[:2] + (1,) if (s["noise_grey"] and small.ndim == 3) else small.shape
        small = np.clip(small.astype(np.float32) + rng.normal(0.0, s["noise"], shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, int(s["jpeg"])])
    if ok:
        small = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if small.ndim == 2 and img.ndim == 3:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    if small.shape[:2] != (h, w):
        small = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC if s["cubic"] else cv2.INTER_LINEAR)
    return small


class Degrade:
    """An Ultralytics training transform (runs on the letterboxed picture, just before the labels are formatted).
    Uses numpy's global random state, which Ultralytics seeds per data-loading worker."""

    def __init__(self, params=None):
        self.p = params or Params()

    def __call__(self, labels):
        rng = np.random
        unreadable = self.p.p_unreadable > 0 and rng.random() < self.p.p_unreadable
        own = bool(self.p.own_prefix) and Path(str(labels.get("im_file", ""))).name.startswith(self.p.own_prefix)
        if not unreadable and (own or rng.random() < self.p.p_sharp):
            return labels
        img = labels["img"]
        source_w = (labels.get("ori_shape") or img.shape[:2])[1]
        plate_w = (labels.get("resized_shape") or img.shape[:2])[1]
        labels["img"] = apply(img, sample(rng, self.p, source_w, unreadable), plate_w, rng)
        if unreadable:
            keep = np.zeros(len(labels["cls"]), dtype=bool)
            labels["cls"] = labels["cls"][keep]
            labels["instances"] = labels["instances"][keep]
        return labels


def install(params=None):
    """Make every Ultralytics detection dataset built for training from now on degrade its pictures (validation
    datasets are not touched). Call it in the process that trains, before model.train(). Idempotent."""
    from ultralytics.data import dataset as ds

    current = ds.YOLODataset.build_transforms
    if getattr(current, "_plate_degrade", None) is not None:
        current._plate_degrade.p = params or Params()
        return current._plate_degrade
    degrade = Degrade(params)

    def build_transforms(self, hyp=None):
        transforms = current(self, hyp)
        if self.augment:
            transforms.insert(-1, degrade)          # before Format, after the geometric and colour augmentations
        return transforms

    build_transforms._plate_degrade = degrade
    ds.YOLODataset.build_transforms = build_transforms
    return degrade


def preview(images, rng, params=None, columns=5, cell_w=280):
    """A sheet for checking by eye that degraded plates are still readable. One row per picture: the original, then
    `columns` random degradations, then the strongest allowed one (smallest width, longest smear), then, if
    p_unreadable > 0, an 'unreadable' example. Returns a BGR image."""
    p = params or Params()
    rows = []
    for img in images:
        h, w = img.shape[:2]
        cells = [("original", img)]
        for _ in range(columns):
            s = sample(rng, p, w)
            cells.append((f"{s['width']:.0f}px smear {s['blur']:.1f} soft {s['soft']:.1f}", apply(img, s, w, rng)))
        lo = min(p.width_px[0], float(w))
        blur, soft = min(p.blur_max_px, p.blur_max_share * lo), p.soft_sigma[1]
        total, cap = math.sqrt(soft ** 2 + blur ** 2 / 12.0), p.total_blur_share * lo
        if total > cap:
            blur, soft = blur * cap / total, soft * cap / total
        worst = {"width": lo, "blur": blur, "angle": 0.0, "curved": False, "soft": soft,
                 "noise": p.noise_sigma[1] * min(1.0, lo / 100.0),
                 "jpeg": min(int(p.jpeg_quality[1]), int(p.jpeg_quality[0] + 0.5 * max(0.0, 100.0 - lo))),
                 "noise_grey": True, "cubic": False}
        cells.append((f"strongest {lo:.0f}px smear {blur:.1f} soft {soft:.1f}", apply(img, worst, w, rng)))
        if p.p_unreadable > 0:
            s = sample(rng, p, w, unreadable=True)
            cells.append(("unreadable (no labels)", apply(img, s, w, rng)))
        row = []
        for text, im in cells:
            ch = round(im.shape[0] * cell_w / im.shape[1])
            cell = cv2.resize(im, (cell_w, ch), interpolation=cv2.INTER_NEAREST)
            bar = np.full((18, cell_w, 3), 255, np.uint8)
            cv2.putText(bar, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            row.append(np.vstack([bar, cell]))
        height = max(c.shape[0] for c in row)
        row = [np.vstack([c, np.full((height - c.shape[0], cell_w, 3), 255, np.uint8)]) for c in row]
        rows.append(np.hstack([np.hstack([c, np.full((height, 4, 3), 255, np.uint8)]) for c in row]))
    width = max(r.shape[1] for r in rows)
    rows = [np.hstack([r, np.full((r.shape[0], width - r.shape[1], 3), 255, np.uint8)]) for r in rows]
    return np.vstack([np.vstack([r, np.full((6, width, 3), 255, np.uint8)]) for r in rows])
