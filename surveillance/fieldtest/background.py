"""Vehicle-free road pictures, one per camera "view", plus the camera motion that ties every frame to its view.

WHY. Painted lane lines and arrows are hidden by vehicles in some frames and visible in others (video 2 is a queue:
an arrow may be bare for one second between two cars). So the paint is read ONCE from the whole video, from a picture
built over time in which the pixels under vehicles do not count. The camera is a phone on a footbridge: steady in
video 1, re-framed (zoom / pan) at least once in video 2, so a video is a list of VIEWS, each with its own picture.

CONSUMER. BackgroundHarvester (protocol in harvest.py) takes about SAMPLE_HZ frames per second of the processed
frames, shrinks them to `scale` (long side ~ WORK_SIDE px: a far-half lane line stays >= 5 px wide), registers each
to the current view's reference frame with background features only (vehicle boxes, dilated, are masked), and keeps the
registered sample plus a "valid" mask (inside the picture and not under a vehicle box). At the end of a view the
picture is the per-pixel MEDIAN over the valid samples and `coverage` is the number of valid samples (0 = never seen
bare, and the picture then shows the newest sample; later stages must treat coverage 0 as UNKNOWN).

  <cache>/background/views.json    {"version": 1, "views": [{"id", "f0", "f1", "ref_f", "image", "coverage", "scale",
                                    + "size": [w, h] of the image, "n_samples" (registered), "n_stored" (in the median),
                                    "t0", "t1", "coverage_growth" [[t, share >= 1 vote, share >= 3 votes]]}],
                                    "motion": "background/motion.jsonl", + "sample_hz", "thresholds"}
  <cache>/background/viewK.jpg     the picture, image px = full-resolution display px * scale
  <cache>/background/viewK_cov.png per-pixel number of unoccluded samples (uint8, saturates at 255)
  <cache>/background/motion.jsonl  {"f", "view", "M"} for EVERY processed frame. M (2x3, row-major a,b,tx,c,d,ty) takes
                                   full-resolution frame pixels to full-resolution reference pixels (the reference is
                                   the frame `ref_f`, so its M is the identity). Estimated at the samples; the frames
                                   in between get the LINEAR INTERPOLATION of the two neighbouring samples' M (no
                                   per-frame estimation: a decode-bound pass cannot afford it, and handheld/bridge
                                   jitter slower than 2 Hz is what the interpolation follows). view -1: not registered
                                   (camera moving between views, or no sample registered within MAX_GAP_SEC).

VIEW SPLITTING. A sample is matched to the reference (ORB + RANSAC, like surveillance/camera_motion.py) and, if that
fails, to the previous registered sample (chained). It belongs to the view only if the transform is a similarity with
zoom within ZOOM_MAX, centre shift within SHIFT_MAX_FRAC of the long side and rotation within ROT_MAX_DEG; small
handheld jitter lies inside those and is carried by M. A sample outside them (or not registrable) is "pending": when
two consecutive pending samples are mutually steady (the camera came to rest) a NEW view starts with the first of them
as its reference. Samples in between, while the camera moves, are view -1.

STATIONARY QUEUES. A car that sits on the paint for most of a view cannot be removed by a median, but it is a tracked
box: its pixels do not vote at all, so they end with LOW coverage (and with 0 if it never leaves) instead of being baked
in. What the detector never boxes (an untracked or half-visible vehicle that stays > 50 % of the view) IS baked into
the picture: there is no way to know from pixels alone; the paint mask will not call it paint unless it is white.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .cache import load_meta
from ..camera_motion import _compose, _invert, _rigid     # same affine helpers the live pipeline uses

SAMPLE_HZ = 2.0            # registered samples per second of video: paint does not move, more only adds noise rejection
WORK_SIDE = 2400           # the stored picture's long side in px (scale = 2400 / 7680 = 0.3125 for the phone footage)
REG_SIDE = 1280            # registration runs on this long side: ORB is cheap and still sub-pixel at that size
MAX_SAMPLES = 64           # samples kept per view (memory: 64 x 2400x1350x4 B = 0.8 GB); beyond that the least useful one is dropped
RARE_VOTES = 6             # a pixel with at most this many bare votes among the stored samples is "rare" (what eviction protects)
RARE_STEP = 4              # eviction looks at every 4th pixel each way (speed)
ORB_FEATURES = 3000        # keypoints per sample
MIN_INLIERS = 25           # RANSAC inliers needed to accept a registration
MIN_INLIER_RATIO = 0.25    # ... and their share of the ratio-tested matches
RANSAC_PX = 2.0            # reprojection threshold at REG_SIDE resolution
ZOOM_MAX = 1.05            # zoom change vs the reference that starts a new view (5 %)
SHIFT_MAX_FRAC = 0.04      # centre shift vs the reference (fraction of the long side) that starts a new view
ROT_MAX_DEG = 2.0          # rotation vs the reference that starts a new view
STEADY_FRAC = 0.006        # two samples whose corners differ by less than this fraction of the long side are "at rest"
SNAP_PX = 1.0              # an M within this many REG_SIDE px of the identity IS the identity (a steady camera has no jitter)
MAX_GAP_SEC = 2.0          # frames between two registered samples are interpolated only if the samples are this close
VEH_PAD_FRAC = 0.06        # vehicle boxes are widened by this fraction of their size ...
VEH_PAD_PX = 4             # ... and at least this many picture px (box is loose in time, shadows)
MIN_TRUSTED = 3            # a pixel seen bare this many times counts as "trusted" in the coverage-growth numbers
GROWTH_EVERY_SEC = 5.0     # coverage_growth resolution
STRIP_BYTES = 96e6         # working memory of the median, per strip of rows


# ------------------------------------------------------------------ small helpers

def vehicle_mask(shape, boxes, scale):
    """uint8 image, 0 under (dilated) vehicle boxes given in full-resolution px, 255 elsewhere."""
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
        pad = max(VEH_PAD_PX, VEH_PAD_FRAC * max(x2 - x1, y2 - y1))
        cv2.rectangle(m, (int(x1 - pad), int(y1 - pad)), (int(math.ceil(x2 + pad)), int(math.ceil(y2 + pad))), 0, -1)
    return m


def masked_median(images, valids, strip_bytes=STRIP_BYTES):
    """Per-pixel, per-channel median of `images` (list of HxWx3 uint8) over the pixels where `valids` (list of HxW
    bool/uint8) is set. Returns (picture uint8, coverage uint16). Pixels with no valid vote get the LAST image's value.
    Done in strips of rows so the working memory stays bounded however many samples there are."""
    n = len(images)
    h, w = images[0].shape[:2]
    out = np.empty((h, w, 3), np.uint8)
    cov = np.empty((h, w), np.uint16)
    rows = max(8, int(strip_bytes // (n * w * 2 * 1.5)))
    for r0 in range(0, h, rows):
        r1 = min(h, r0 + rows)
        v = np.stack([x[r0:r1] != 0 for x in valids], axis=-1)            # r, w, n
        c = v.sum(-1)
        lo = np.maximum(c - 1, 0) // 2
        hi = c // 2
        for ch in range(3):
            a = np.stack([x[r0:r1, :, ch] for x in images], axis=-1).astype(np.uint16)
            a[~v] = 256                                                     # invalid sorts to the end
            a.sort(axis=-1)
            vlo = np.take_along_axis(a, lo[..., None], -1)[..., 0].astype(np.uint16)
            vhi = np.take_along_axis(a, np.minimum(hi, n - 1)[..., None], -1)[..., 0].astype(np.uint16)
            med = ((vlo + vhi + 1) // 2).astype(np.uint8)
            out[r0:r1, :, ch] = np.where(c > 0, med, images[-1][r0:r1, :, ch])
        cov[r0:r1] = c
    return out, cov


def _corner_shift(M, w, h):
    """Largest displacement (px) of the picture's corners under the 2x3 M."""
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return float(np.abs(c @ M[:, :2].T + M[:, 2] - c).max())


def _scale_translation(M, k):
    """The same transform expressed for coordinates multiplied by k (only the translation changes)."""
    M = np.array(M, np.float64)
    M[:, 2] *= k
    return M


class _Features:
    """ORB keypoints/descriptors of one sample at REG_SIDE resolution, vehicles masked."""
    __slots__ = ("pts", "des")

    def __init__(self, pts, des):
        self.pts, self.des = pts, des


class Registrar:
    """Estimates the similarity transform between two samples from background features (ORB + RANSAC)."""

    def __init__(self):
        self.orb = cv2.ORB_create(ORB_FEATURES, fastThreshold=10)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def features(self, gray, mask):
        g = cv2.equalizeHist(gray)             # some robustness to exposure changes (phone auto-exposure)
        kp, des = self.orb.detectAndCompute(g, mask)
        if not kp or des is None:
            return _Features(np.zeros((0, 2), np.float32), None)
        return _Features(np.float32([k.pt for k in kp]), des)

    def match(self, src, dst):
        """(M, n_inliers): 2x3 float64 taking src pixels to dst pixels (both at REG_SIDE resolution), or (None, n)."""
        if src.des is None or dst.des is None or len(src.pts) < MIN_INLIERS or len(dst.pts) < MIN_INLIERS:
            return None, 0
        good = [m[0] for m in self.matcher.knnMatch(src.des, dst.des, k=2)
                if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        if len(good) < MIN_INLIERS:
            return None, 0
        a = src.pts[[m.queryIdx for m in good]]
        b = dst.pts[[m.trainIdx for m in good]]
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX,
                                             maxIters=3000, confidence=0.995)
        if M is None:
            return None, 0
        n = int(inl.sum())
        if n < MIN_INLIERS or n < MIN_INLIER_RATIO * len(good):
            return None, n
        return M.astype(np.float64), n


class _Sample:
    """One picture offered to the view logic: the shrunk frame, its vehicle mask, its features, its frame number."""
    __slots__ = ("f", "t", "small", "veh", "feat")

    def __init__(self, f, t, small, veh, feat):
        self.f, self.t, self.small, self.veh, self.feat = f, t, small, veh, feat


class ViewBuilder:
    """Accumulates registered samples of one view and turns them into the picture. Bounded memory: at most `max_samples`
    registered samples are kept. When one too many arrives the sample that adds the least is dropped: the one with the
    fewest valid pixels among the RARE ones (pixels few stored samples have seen bare). A plain "keep every other one"
    would throw away exactly the rare moments (an arrow bare for one second between two cars) that the median needs."""

    def __init__(self, view_id, ref, max_samples=MAX_SAMPLES):
        self.id, self.ref_f, self.max = view_id, ref.f, max_samples
        self.h, self.w = ref.small.shape[:2]
        self.images, self.valids, self.small_valids = [], [], []
        self.stored = np.zeros((self.h, self.w), np.uint8)     # votes per pixel among the STORED samples
        self.count = np.zeros((self.h, self.w), np.uint16)     # votes per pixel among ALL registered samples (growth curve)
        self.growth = []                                       # [t, fraction >= 1, fraction >= MIN_TRUSTED]
        self.n_registered = 0
        self.last_growth_t = -1e9

    def add(self, sample, M_sample):
        """M_sample: 2x3 taking sample.small pixels to reference picture pixels (same scale)."""
        warped = cv2.warpAffine(sample.small, M_sample, (self.w, self.h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT)
        inside = cv2.warpAffine(np.full(sample.veh.shape, 255, np.uint8), M_sample, (self.w, self.h),
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        free = cv2.warpAffine(sample.veh, M_sample, (self.w, self.h), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT)
        valid = (cv2.bitwise_and(inside, free) > 0).astype(np.uint8)
        # the interpolated warp smears the picture's border by half a pixel: do not let those pixels vote
        valid = cv2.erode(valid, np.ones((3, 3), np.uint8))
        self.n_registered += 1
        self.count += valid
        if sample.t - self.last_growth_t >= GROWTH_EVERY_SEC:
            self.last_growth_t = sample.t
            self.growth.append([round(sample.t, 2), round(float((self.count >= 1).mean()), 4),
                                round(float((self.count >= MIN_TRUSTED).mean()), 4)])
        self.images.append(warped)
        self.valids.append(valid)
        self.small_valids.append(valid[::RARE_STEP, ::RARE_STEP].astype(bool))
        self.stored += valid
        if len(self.images) > self.max:
            self._evict()

    def _evict(self):
        """Drop the stored sample that contributes least to the pixels few samples have seen bare."""
        rare = (self.stored[::RARE_STEP, ::RARE_STEP] <= RARE_VOTES)
        score = [int((v & rare).sum()) for v in self.small_valids]
        score[-1] += 1                              # on a tie keep the newest (it is the one nobody has seen yet)
        i = int(np.argmin(score))
        self.stored -= self.valids[i]
        for lst in (self.images, self.valids, self.small_valids):
            del lst[i]

    def finish(self):
        """(picture, coverage uint8) from the stored samples."""
        self.n_stored = len(self.images)
        pic, cov = masked_median(self.images, self.valids)
        self.images, self.valids, self.small_valids = [], [], []
        return pic, np.minimum(cov, 255).astype(np.uint8)


# ------------------------------------------------------------------ the consumer

class BackgroundHarvester:
    """Harvest consumer (protocol: harvest.py). Writes <cache>/background/{views.json, motion.jsonl, viewK.jpg, viewK_cov.png}."""
    name = "background"

    def __init__(self, sample_hz=SAMPLE_HZ, work_side=WORK_SIDE, max_samples=MAX_SAMPLES):
        self.sample_hz, self.work_side, self.max_samples = sample_hz, work_side, max_samples

    # -------------------------------------------------------- protocol
    def start(self, meta, out_dir):
        self.meta = dict(meta)
        self.out = Path(out_dir) / self.name
        self.out.mkdir(parents=True, exist_ok=True)
        for old in list(self.out.glob("view*")) + list(self.out.glob("motion.jsonl")):
            old.unlink()                                          # a re-run must not leave a stale view behind
        W, H = meta["width"], meta["height"]
        self.scale = min(1.0, self.work_side / max(W, H))
        self.size = (round(W * self.scale), round(H * self.scale))               # (w, h) of the stored picture
        self.reg_k = min(1.0, REG_SIDE / max(self.size))                          # picture -> registration resolution
        self.reg_size = (round(self.size[0] * self.reg_k), round(self.size[1] * self.reg_k))
        step = max(1, int(meta.get("step", 1)))
        self.every = max(1, round(meta["fps"] / step / self.sample_hz))           # every n-th processed frame is a sample
        self.frames = []                                                          # every processed frame number
        self.n_seen = 0
        self.reg = Registrar()
        self.views = []                    # finished views: dicts for views.json
        self.builder = None                # ViewBuilder of the current view
        self.ref = None                    # reference _Sample of the current view (features only after storing)
        self.last = None                   # last registered sample's (features, M to ref at REG scale)
        self.pending = None                # last sample that did not fit the view
        self.recs = []                     # one per sample: [f, t, view or -1, M_full(6) or None]
        self.view_ref_f = {}
        self._next_id = 0
        self.ref_feat = None

    def on_frame(self, frame, f, t, objs):
        self.frames.append(f)
        if self.n_seen % self.every == 0:
            self._sample(frame, f, t, [o.box for o in objs])
        self.n_seen += 1

    def finish(self):
        self._close_view()
        rows = self._motion_rows()
        self._write(rows)

    # -------------------------------------------------------- sampling
    def _make_sample(self, frame, f, t, boxes):
        small = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        veh = vehicle_mask(small.shape, boxes, self.scale)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        rgray = gray if self.reg_k == 1.0 else cv2.resize(gray, self.reg_size, interpolation=cv2.INTER_AREA)
        rveh = veh if self.reg_k == 1.0 else cv2.resize(veh, self.reg_size, interpolation=cv2.INTER_NEAREST)
        rveh = cv2.erode(rveh, np.ones((5, 5), np.uint8))             # features right at a vehicle's edge are not background
        return _Sample(f, t, small, veh, self.reg.features(rgray, rveh))

    def _sample(self, frame, f, t, boxes):
        s = self._make_sample(frame, f, t, boxes)
        if self.builder is None:
            self._start_view(s)
            return
        M, why = self._register(s)
        if M is not None:
            self._accept(s, M)
            self.pending = None
            return
        # does not fit the view: pending until the camera is at rest, then a new view starts
        p = self.pending
        if p is not None:
            Mp, n = self.reg.match(s.feat, p.feat)
            if Mp is not None and _corner_shift(Mp, *self.reg_size) < STEADY_FRAC * max(self.reg_size) \
                    and n >= 2 * MIN_INLIERS:
                self._close_view()
                self.recs = [r for r in self.recs if not (r[0] == p.f and r[2] < 0)]    # p is the new reference, not "moving"
                self._start_view(p)
                self._accept(s, self._snap(Mp))                  # s relative to p, p being the new reference
                self.pending = None
                return
        self.pending = s
        self.recs.append([f, t, -1, None])

    def _snap(self, M):
        return np.array([[1, 0, 0], [0, 1, 0]], np.float64) if _corner_shift(M, *self.reg_size) < SNAP_PX else M

    def _within(self, M):
        zoom, rot = _rigid(M)
        shift = float(np.linalg.norm(M[:, :2] @ np.float64(self.reg_size) / 2 + M[:, 2] - np.float64(self.reg_size) / 2))
        return (1 / ZOOM_MAX <= zoom <= ZOOM_MAX and shift <= SHIFT_MAX_FRAC * max(self.reg_size)
                and abs(rot) <= ROT_MAX_DEG)

    def _register(self, s):
        """(M at REG scale taking s to the reference, how) or (None, why). Direct to the reference first, then chained
        through the last registered sample (slow lighting change, slow zoom)."""
        M, n = self.reg.match(s.feat, self.ref_feat)
        if M is not None and self._within(M):
            return self._snap(M), "direct"
        if self.last is not None:
            lf, lM = self.last
            R, n2 = self.reg.match(s.feat, lf)
            if R is not None:
                C = _compose(lM, R)
                if self._within(C):
                    return self._snap(C), "chained"
        return None, "no"

    def _accept(self, s, M_reg):
        """M_reg: s -> reference at registration resolution."""
        k = 1.0 / self.reg_k
        M_pic = _scale_translation(M_reg, k)                 # picture px (same linear part, translation scaled)
        self.builder.add(s, M_pic.astype(np.float32))
        self.last = (s.feat, M_reg)
        M_full = _scale_translation(M_pic, 1.0 / self.scale)
        self.recs.append([s.f, s.t, self.builder.id, [float(v) for v in M_full.ravel()]])

    # -------------------------------------------------------- views
    def _start_view(self, s):
        vid = self._next_id
        self._next_id += 1
        self.builder = ViewBuilder(vid, s, self.max_samples)
        self.ref_feat = s.feat
        self.view_ref_f[vid] = s.f
        self.last = (s.feat, np.array([[1, 0, 0], [0, 1, 0]], np.float64))
        self.builder.add(s, np.array([[1, 0, 0], [0, 1, 0]], np.float32))
        self.recs.append([s.f, s.t, vid, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        self.pending = None

    def _close_view(self):
        b = self.builder
        if b is None:
            return
        pic, cov = b.finish()
        k = b.id
        cv2.imwrite(str(self.out / f"view{k}.jpg"), pic, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(self.out / f"view{k}_cov.png"), cov)
        self.views.append({"id": k, "ref_f": self.view_ref_f[k], "image": f"background/view{k}.jpg",
                           "coverage": f"background/view{k}_cov.png", "scale": self.scale,
                           "size": list(self.size), "n_samples": b.n_registered, "n_stored": b.n_stored,
                           "coverage_growth": b.growth})
        self.builder = None

    # -------------------------------------------------------- motion
    def _motion_rows(self):
        """One row per processed frame: the sample's own M, the interpolation between two registered samples of the
        same view that are at most MAX_GAP_SEC apart, a hold of the last M for one sample interval at the end."""
        reg = [r for r in self.recs if r[2] >= 0]
        by_f = {r[0]: r for r in self.recs}
        fps_eff = self.meta["fps"] / max(1, int(self.meta.get("step", 1)))
        hold = (self.every + 0.5) / fps_eff
        rf = np.array([r[0] for r in reg]) if reg else np.zeros(0, int)
        rows = []
        for f in self.frames:
            if f in by_f:
                r = by_f[f]
                rows.append({"f": f, "view": r[2], "M": r[3] if r[2] >= 0 else [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]})
                continue
            i = int(np.searchsorted(rf, f))                   # reg[i-1] is before f, reg[i] after
            P = reg[i - 1] if i > 0 else None
            N = reg[i] if i < len(reg) else None
            t = f / self.meta["fps"]
            if P is not None and N is not None and P[2] == N[2] and N[1] - P[1] <= MAX_GAP_SEC + 1e-6:
                a = (f - P[0]) / max(N[0] - P[0], 1)
                M = [(1 - a) * p + a * q for p, q in zip(P[3], N[3])]
                rows.append({"f": f, "view": P[2], "M": M})
            elif P is not None and N is None and t - P[1] <= hold:
                rows.append({"f": f, "view": P[2], "M": P[3]})
            else:
                rows.append({"f": f, "view": -1, "M": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]})
        return rows

    def _write(self, rows):
        with open(self.out / "motion.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps({"f": r["f"], "view": r["view"], "M": [round(v, 5) for v in r["M"]]},
                                    separators=(",", ":")) + "\n")
        for v in self.views:
            fr = [r["f"] for r in rows if r["view"] == v["id"]]
            v["f0"], v["f1"] = (min(fr), max(fr)) if fr else (v["ref_f"], v["ref_f"])
            v["t0"], v["t1"] = round(v["f0"] / self.meta["fps"], 3), round(v["f1"] / self.meta["fps"], 3)
            v["n_frames"] = len(fr)
        doc = {"version": 1, "views": self.views, "motion": "background/motion.jsonl", "sample_hz": self.sample_hz,
               "n_unregistered_frames": sum(1 for r in rows if r["view"] < 0),
               "thresholds": {"zoom_max": ZOOM_MAX, "shift_max_frac": SHIFT_MAX_FRAC, "rot_max_deg": ROT_MAX_DEG,
                              "steady_frac": STEADY_FRAC, "max_gap_sec": MAX_GAP_SEC, "max_samples": self.max_samples}}
        (self.out / "views.json").write_text(json.dumps(doc, indent=1) + "\n")


# ------------------------------------------------------------------ reading it back

class Motion:
    """What load_motion() returns: frame -> (view, matrix). Frames the cache does not list (step > 1) use the nearest
    listed frame, which is right to within the sampling step."""

    def __init__(self, frames, views, Ms, views_doc):
        self.frames, self.views, self.M, self.doc = frames, views, Ms, views_doc

    def _row(self, f):
        i = int(np.searchsorted(self.frames, f))
        if i >= len(self.frames) or (i > 0 and abs(self.frames[i - 1] - f) <= abs(self.frames[i] - f)):
            i = max(i - 1, 0)
        return i

    def view_of(self, f):
        """View id of frame f (-1 while the camera moves)."""
        return int(self.views[self._row(f)]) if len(self.frames) else -1

    def matrix(self, f):
        """2x3 float64 frame -> reference matrix of frame f (identity when unregistered)."""
        return self.M[self._row(f)].reshape(2, 3) if len(self.frames) else np.float64([[1, 0, 0], [0, 1, 0]])

    def to_ref(self, f, xy):
        """(view_id, (x, y)): the full-resolution point `xy` of frame f in that view's reference coordinates, or
        (-1, None) when the frame is not registered."""
        v = self.view_of(f)
        if v < 0:
            return -1, None
        M = self.matrix(f)
        x, y = float(xy[0]), float(xy[1])
        return v, (M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2])

    def to_ref_pts(self, f, pts):
        """Same for an (N, 2) array: (view_id, (N, 2) array) or (-1, None)."""
        v = self.view_of(f)
        if v < 0:
            return -1, None
        M = self.matrix(f)
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        return v, p @ M[:, :2].T + M[:, 2]

    def to_frame(self, f, view_xy):
        """Inverse of to_ref for one point: reference coordinates -> the frame's own pixels."""
        v = self.view_of(f)
        if v < 0:
            return -1, None
        Mi = cv2.invertAffineTransform(self.matrix(f))
        x, y = float(view_xy[0]), float(view_xy[1])
        return v, (Mi[0, 0] * x + Mi[0, 1] * y + Mi[0, 2], Mi[1, 0] * x + Mi[1, 1] * y + Mi[1, 2])

    def view_info(self, view_id):
        for v in self.doc.get("views", []):
            if v["id"] == view_id:
                return v
        return None


def load_motion(cache_dir):
    """Motion object for <cache_dir>/background (motion.jsonl + views.json). Raises FileNotFoundError if the
    background plug-in has not run."""
    d = Path(cache_dir) / "background"
    doc = json.loads((d / "views.json").read_text())
    frames, views, Ms = [], [], []
    with open(d / "motion.jsonl") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                frames.append(r["f"])
                views.append(r["view"])
                Ms.append(r["M"])
    return Motion(np.array(frames, np.int64), np.array(views, np.int64),
                  np.array(Ms, np.float64).reshape(-1, 6), doc)


# ------------------------------------------------------------------ the stage

def run(cache_dir, opts):
    """Post stage. The work is done by BackgroundHarvester during the harvest pass; this stage re-creates it by
    REPLAYING the cache when background/views.json is missing (needs the video: opts["video"] or meta.json's path),
    then validates what is there and writes background/overview.jpg (picture | coverage) for a human."""
    cache_dir = Path(cache_dir)
    d = cache_dir / "background"
    replayed = False
    if opts.get("force") or not (d / "views.json").is_file() or not (d / "motion.jsonl").is_file():
        from .harvest import replay
        replay(cache_dir, only=["background"], video=opts.get("video"))
        replayed = True
    doc = json.loads((d / "views.json").read_text())
    motion = load_motion(cache_dir)
    meta = load_meta(cache_dir)
    sheets = []
    views = []
    for v in doc["views"]:
        img = cv2.imread(str(cache_dir / v["image"]))
        cov = cv2.imread(str(cache_dir / v["coverage"]), cv2.IMREAD_UNCHANGED)
        n = float(max(1, v.get("n_samples", 1)))
        stats = {"id": v["id"], "f0": v["f0"], "f1": v["f1"], "t0": v.get("t0"), "t1": v.get("t1"),
                 "n_samples": v.get("n_samples"), "frames": int((motion.views == v["id"]).sum()),
                 "coverage_zero": round(float((cov == 0).mean()), 4),
                 "coverage_ge3": round(float((cov >= MIN_TRUSTED).mean()), 4),
                 "coverage_mean": round(float(cov.mean()), 2)}
        views.append(stats)
        heat = cv2.applyColorMap(np.uint8(np.clip(cov.astype(np.float32) / min(n, MAX_SAMPLES) * 255, 0, 255)),
                                 cv2.COLORMAP_VIRIDIS)
        sheet = np.hstack([img, heat])
        k = 1600 / sheet.shape[1]
        sheets.append(cv2.resize(sheet, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    if sheets:
        wmax = max(s.shape[1] for s in sheets)
        sheets = [cv2.copyMakeBorder(s, 0, 6, 0, wmax - s.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))
                  for s in sheets]
        cv2.imwrite(str(d / "overview.jpg"), np.vstack(sheets), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"views": views, "n_views": len(views), "frames": int(len(motion.frames)),
            "unregistered_frames": int((motion.views < 0).sum()), "replayed": replayed, "video": Path(meta["video"]).name,
            "overview": "background/overview.jpg" if sheets else None}
