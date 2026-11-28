"""The clearest possible plate image of every vehicle, from the whole life of its track.

Production (surveillance/anpr.py) keeps the 5 largest vehicle crops of a track and reads each plate alone. On the
field-test footage a plate at mid distance is ~70 px wide and smoothed by the phone's noise reduction. This module uses
every frame of the track to make ONE better picture of the plate; reading the text is secondary (the team is training
a new Bangla OCR and will plug it in: see `load_ocr`).

HARVEST (consumer ``PlateHarvester``, one decode pass, tracks come from the harness' BoT-SORT + ReID)
    While a motorised vehicle is tracked, a worker thread runs the plate detector on full-resolution vehicle crops
    (more often while the vehicle is large and close) and keeps for each track the best K plate samples, ranked by
    plate width x sharpness. Samples are stored losslessly (PNG) under <cache>/plates/samples/<tid>/ with their
    metadata (frame, time, boxes in full-res pixels, sharpness, the track's pixel velocity for deblurring).

STAGE (``run(cache_dir, opts)``) writes, per track,
    plates/best/<tid>_raw.png    the best single recorded frame, untouched pixels (always kept: what was really seen)
    plates/best/<tid>_fused.png  the samples registered to each other and stacked on a finer grid
    plates/best/<tid>_final.png  stacked + deblurred (track velocity) + rectified to a fronto-parallel rectangle
    plates/sheets/<tid>.jpg      raw | fused | final side by side, for a human check
    plates/plates.json           frames stacked, source plate width, sharpness before/after, frame numbers, the plate's
                                 quadrilateral in the source frame, and the OLD model's indicative reading
    How the stack is made (every step is there to avoid inventing detail):
      1. registration: ECC homography against the best sample (a plate is planar), then a second pass against the
         stacked image itself, at sub-pixel precision;
      2. outlier rejection: samples that disagree with the stack (misregistered, occluded, another vehicle) are dropped;
      3. a robust weighted mean (trimmed against the per-pixel median), never a learned model;
      4. deblur: the smear length/direction come from the tracked velocity, the exposure fraction and the phone's own
         smoothing are searched in small ranges and a candidate is kept only if it is sharper WITHOUT halos or noise
         amplification (no-reference rule, see choose_deblur), otherwise the stack is left as it is;
      5. rectification from the plate's four corners, only when they are found and plausible.
    A learned enhancer (opts enhance=learned) is optional, pretrained only, and saved as <tid>_learned.png so that it
    can never be mistaken for real pixels.

    The reader is an object with read(image_bgr) -> (text or None, confidence). The default adapts the project's OLD
    character model; its output is labelled as such and is only indicative. `id_switch_suspected` uses the single-frame
    readings of the same reader: two consistent groups of numbers in one track mean the tracker glued two vehicles.
"""
import json
import math
import queue
import shutil
import threading
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from surveillance import anpr

try:
    from violations.base import MOTORISED
except ImportError:        # pragma: no cover - the harness always runs from the repo root
    MOTORISED = {"Bus", "Car", "MPV", "Pickup", "Truck", "CNG", "Easybike", "Leguna", "Motorbike", "Bhotbhoti",
                 "PowerTiller"}

ROOT = Path(__file__).resolve().parents[2]
NAME = "plates"

# ----------------------------------------------------------------------------------------------- harvest settings
K_KEEP = 24              # plate samples kept per track: enough for registration + 3 disjoint thirds, small on disk
K_LARGEST = 5            # the production baseline reads the 5 largest vehicles; those samples are never evicted
MIN_VEHICLE_PX = 120     # a narrower vehicle box cannot hold a plate of 28 px
MIN_PLATE_STORE_PX = 28  # narrower plate boxes are noise to the detector and useless to every later step
PLATE_DET_CONF = 0.35    # same as PlateReader.read
PLATE_DET_IMGSZ = 640    # the detector was trained at 640; production's 416 loses the 70 px plates of large crops
VEHICLE_PAD = 0.04       # crop margin around the vehicle box (production uses the same)
PLATE_PAD_X, PLATE_PAD_Y = 0.08, 0.10    # plate crop margin: identical to PlateReader.read, the char model expects it
PUT_TIMEOUT = 10.0       # seconds on_frame waits for room in the queue before giving that look up
N_WORKERS = 2            # the detector call is serialised by its lock, the crop resize / PNG / bookkeeping overlap
QUEUE_MAX = 12           # crops waiting for the worker (a 1500 px crop is ~7 MB): bounded memory, never blocks decode
# Seconds between detector runs on one track, by vehicle width (px): more often while the plate is big.
INTERVALS = ((250, 0.50), (500, 0.30), (1e9, 0.20))
NO_HIT_BACKOFF = 6       # attempts with no plate at all before the track is tried 3x less often (side views)
STALE_AFTER = 12         # consecutive attempts that improved nothing: the vehicle stands still, try 4x less often
VEL_WINDOW = 0.5         # seconds of track history for the pixel velocity
DISK_BUDGET = 1.4e9      # bytes of PNG samples for a whole run (brief: < ~1.5 GB for 20 min); K shrinks past it
K_OVER_BUDGET = 8
PNG_LEVEL = 3            # fast lossless compression

# ------------------------------------------------------------------------------------------------- quality score
SHARP_WIDTH = 128        # sharpness is measured at this plate width so that it means "blur relative to plate size"
SHARP_SIGMA = 0.8        # pre-smoothing that keeps phone noise from counting as detail
W_CAP = 260              # beyond this width more pixels no longer help the character model (it works at 320)

# --------------------------------------------------------------------------------------------- registration/fusion
N_FUSE = 20              # best samples offered to the registration
MIN_WIDTH_RATIO = 0.5    # samples narrower than half the reference add less than they cost
ECC_MIN = 0.55           # zero-normalised correlation after registration; below it the sample does not register
MAX_CORNER_SHIFT = 0.15  # pass 1: homography may move the plate's corners at most this fraction of its width
FINE_SIGMA = 0.7         # pass 2 smoothing (in sample pixels): less than pass 1, the target is already clean
REFINE_MAX_SHIFT = 2.0   # pass 2 may move a corner at most this many sample pixels: pass 1 was already close
OUTLIER_BAD_FRAC = 0.05  # a sample with more of the plate far off the stack than the others by this much is rejected ...
NCC_MIN = 0.6            # ... or one whose correlation with the stack is below this ...
NCC_DROP = 0.05          # ... or more than this (and 4 robust sigmas of the others' spread) below the median
TRIM_SIGMAS = 3.0        # a pixel further than this many robust sigmas from the median is left out of the mean ...
TRIM_FLOOR = 40.0        # ... but never closer than this many grey levels: edges of slightly misregistered frames differ
                         # by 10-30 levels and are signal; an occlusion (wiper, reflection) differs by far more
IBP_ITERS = 4            # iterative back-projection rounds (simulation: gains level off after ~4, noise grows after)
IBP_SIGMA = 0.4          # camera blur assumed by the back-projection, in sample pixels
FUSE_WEIGHT_POWER = 2.0  # weight = (score / best score) ** this: higher favours the sharpest frames over noise averaging
UNSHARP_AMOUNT = 0.6     # for deblur() callers that ask for it; the stage uses none (halos)
WIENER_NSR = 0.015       # noise-to-signal power of a fused plate (noise already averaged down)
RL_ITERS = 12
EXPOSURE_FRACTIONS = (0.0, 0.1, 0.2, 0.35, 0.5)   # of the frame interval; the phone's exposure is unknown
ISO_SIGMAS = (0.0, 0.3, 0.5, 0.7, 0.9, 1.2)       # phone smoothing to undo, in sample pixels (0 = motion only)
MIN_BLUR_PX = 0.8        # a smear shorter than this (in fused pixels) is not worth deconvolving
RING_MAX = 0.004         # share of pixels with a halo (brighter than the board) a deblur may add
NOISE_GAIN_MAX = 2.4     # noise after / before a deblur (simulation: above ~2.5 the deblur loses PSNR on average)
DEBLUR_GAIN_MIN = 0.08   # a deblur must make the plate this much sharper than the stack, else it is not worth the risk
SHARP_RATIO_MAX = 1.5    # ... and at most this much sharper: beyond it the "detail" is amplified noise and halos
                         # (simulation: ratios 1.1-1.5 gain PSNR in 80-95% of cases, above 2 in 3%)
RECTIFY_MIN_SHIFT = 0.025  # corners within this share of the width of a straight rectangle: leave the pixels alone
EDGE_MIN = 2.0           # grey levels per pixel the median edge along a plate side must reach to count as a border
QUAD_SEARCH = 0.12       # how far (share of the box's shorter side) a plate side may lie from the detector box
QUAD_INLIER_PX = 2.0     # an edge point this close to its fitted side line is an inlier
QUAD_MIN_INLIERS = 0.6   # share of inliers a side needs, else no quad
ID_MIN_PX = 60           # single reads from narrower plates are too noisy to say two vehicles are glued together
ID_MIN_CONF = 0.6
ID_MIN_GROUP = 2         # reads that must agree exactly for a group to count
ID_MIN_HAMMING = 3       # two groups differ in at least this many digits (one or two are ordinary misreads)


# ================================================================================================ image quality
def sharpness(img, box=None):
    """Gradient energy over variance of the plate at SHARP_WIDTH: high when edges are crisp, independent of
    illumination and of how many pixels the plate has. Sobel after a light blur so sensor noise does not count.
    box = (x1, y1, x2, y2): measure inside it only (shrunk by 5%), so that a crop with more or less bumper around the plate
    does not change the number: the variance in the denominator is the plate's own."""
    if box is not None:
        x1, y1, x2, y2 = box
        dx, dy = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
        img = img[max(0, int(y1 + dy)):int(y2 - dy), max(0, int(x1 + dx)):int(x2 - dx)]
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = g.astype(np.float32)
    h, w = g.shape
    if w < 4 or h < 4:
        return 0.0
    f = SHARP_WIDTH / w
    g = cv2.resize(g, (SHARP_WIDTH, max(4, round(h * f))), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    g = cv2.GaussianBlur(g, (0, 0), SHARP_SIGMA)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float((gx * gx + gy * gy).mean() / (g.var() + 1.0))


def quality(img, plate_px):
    """(sharpness, score): the score ranks samples of one track, wider and sharper is better."""
    s = sharpness(img)
    return s, s * min(float(plate_px), W_CAP)


# ================================================================================================ the models
class PlateModels:
    """Plate detector + character reader, sharing production's PlateReader (and its lock). Loaded once per process."""

    def __init__(self, models_dir=None):
        plate, chars = anpr.find_models(models_dir or ROOT / "models")
        if plate is None or chars is None:
            raise FileNotFoundError(f"plate models not found in {models_dir or ROOT / 'models'} "
                                    "(need plate_detector.onnx and bd_plate_chars.pt)")
        self.reader = anpr.PlateReader(plate, chars)
        self.provider = None     # execution provider of the detector, known after the first detect()

    def warm_up(self):
        """One dummy detection and one dummy read so that CUDA initialisation is not paid by the first vehicle."""
        img = np.full((320, 320, 3), 127, np.uint8)
        self.detect(img)
        self.read_plate(img, 100)

    def _check_provider(self):
        """The detector is an ONNX file: if onnxruntime has no working CUDA provider it silently runs on the CPU at
        ~0.2 s per crop (100x slower), which turns a 20-minute video into hours. Say so once."""
        try:
            self.provider = self.reader.plates.predictor.model.session.get_providers()[0]
        except Exception:      # a different backend / ultralytics layout: nothing to report
            self.provider = "unknown"
        try:
            import torch
            if torch.cuda.is_available() and self.provider == "CPUExecutionProvider":
                print("plates: WARNING the plate detector runs on the CPU (onnxruntime has no usable CUDA provider); "
                      "expect ~0.2 s per vehicle crop")
        except ImportError:
            pass

    def detect(self, vehicle_crop):
        """Best plate in a vehicle crop: (x1, y1, x2, y2, conf) in crop pixels, or None.

        The crop is letterboxed to a fixed PLATE_DET_IMGSZ square HERE. Left to ultralytics, an ONNX model with dynamic
        axes gets a different input shape for every crop aspect ratio, and onnxruntime's CUDA provider re-plans on every
        shape change (~0.5 s per crop instead of 5 ms)."""
        r = self.reader
        S = PLATE_DET_IMGSZ
        h, w = vehicle_crop.shape[:2]
        k = S / max(h, w)
        nh, nw = max(1, round(h * k)), max(1, round(w * k))
        canvas = np.full((S, S, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(vehicle_crop, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        with r.lock:
            res = r.plates.predict(canvas, imgsz=S, conf=PLATE_DET_CONF, verbose=False)[0]
            if self.provider is None:
                self._check_provider()
        if not len(res.boxes):
            return None
        i = int(res.boxes.conf.argmax())
        x1, y1, x2, y2 = (float(v) / k for v in res.boxes.xyxy[i].tolist())
        return min(x1, w), min(y1, h), min(x2, w), min(y2, h), float(res.boxes.conf[i])

    def read_plate(self, plate_img, plate_px):
        """Character model on one plate crop: the second half of PlateReader.read, identical settings."""
        r = self.reader
        with r.lock:
            c = r.chars.predict(plate_img, imgsz=r.char_imgsz, conf=0.25, verbose=False)[0]
        names = r.chars.names
        dets = [(names[int(k)], float(cf), *map(float, b)) for k, cf, b in
                zip(c.boxes.cls.tolist(), c.boxes.conf.tolist(), c.boxes.xyxy.tolist())]
        return anpr.parse_plate(dets, plate_img.shape[1], plate_img.shape[0], int(round(plate_px)))


# ================================================================================================ harvest
@dataclass
class Sample:
    """One stored plate sample (img is None until loaded from disk)."""
    f: int
    t: float
    box: tuple              # detector box INSIDE img, crop pixels
    px: float               # detector box width in full-res pixels (== PlateRead.plate_px)
    sharp: float
    score: float
    veh_h: float            # vehicle box height, full-res pixels (the production ranking criterion)
    vel: tuple = (0.0, 0.0)             # track velocity at that moment, full-res px per second
    vel_ok: bool = False
    plate_box: tuple = ()               # full-res display pixels
    veh_box: tuple = ()
    crop_xy: tuple = ()                 # full-res position of img's top-left corner
    det_conf: float = 0.0
    file: str = ""
    img: object = None

    def meta(self):
        return {"f": self.f, "t": round(self.t, 4), "box_in_crop": [round(v, 1) for v in self.box],
                "plate_px": round(self.px, 1), "sharp": round(self.sharp, 4), "score": round(self.score, 3),
                "veh_h": round(self.veh_h, 1), "vel": [round(v, 1) for v in self.vel], "vel_ok": self.vel_ok,
                "plate_box": [round(v, 1) for v in self.plate_box], "veh_box": [round(v, 1) for v in self.veh_box],
                "crop_xy": list(self.crop_xy), "det_conf": round(self.det_conf, 3), "file": self.file}

    @classmethod
    def from_meta(cls, m, img=None):
        return cls(m["f"], m["t"], tuple(m["box_in_crop"]), m["plate_px"], m["sharp"], m["score"], m["veh_h"],
                   tuple(m["vel"]), m["vel_ok"], tuple(m["plate_box"]), tuple(m["veh_box"]), tuple(m["crop_xy"]),
                   m.get("det_conf", 0.0), m["file"], img)


def velocity(hist, now):
    """Least-squares pixel velocity (px/s) of the vehicle box centre over the last VEL_WINDOW seconds.
    hist: [(t, cx, cy)]. Returns (vx, vy, ok); ok is False with fewer than 3 points."""
    pts = [p for p in hist if now - p[0] <= VEL_WINDOW]
    if len(pts) < 3:
        return 0.0, 0.0, False
    t = np.array([p[0] for p in pts]) - pts[0][0]
    if t[-1] <= 0:
        return 0.0, 0.0, False
    A = np.stack([t, np.ones_like(t)], 1)
    vx = float(np.linalg.lstsq(A, np.array([p[1] for p in pts]), rcond=None)[0][0])
    vy = float(np.linalg.lstsq(A, np.array([p[2] for p in pts]), rcond=None)[0][0])
    return vx, vy, True


def interval_for(width):
    for limit, sec in INTERVALS:
        if width < limit:
            return sec
    return INTERVALS[-1][1]


class _Track:
    """Per-track harvest state. `hist`, `last_try`, `attempts` belong to on_frame; `entries`, `hits`, `stale` to the
    worker (the other thread only reads them, a stale value is harmless)."""

    def __init__(self):
        self.hist = []
        self.last_try = -1e9
        self.attempts = 0
        self.hits = 0
        self.stale = 0
        self.entries = []        # [Sample] without img, best K by score (+ the K_LARGEST biggest vehicles)
        self.cls = Counter()
        self.seq = 0


class PlateHarvester:
    """Consumer: best-K full-resolution plate samples for every motorised track. See the module docstring."""

    name = NAME

    def __init__(self, models=None, models_dir=None, k_keep=K_KEEP, disk_budget=DISK_BUDGET):
        self.models, self.models_dir = models, models_dir
        self.k_keep, self.disk_budget = k_keep, disk_budget
        self.tracks = {}
        self.jobs = queue.Queue(QUEUE_MAX)
        self.threads = []
        self.state = threading.Lock()     # guards the per-track sample lists and the byte counter
        self.out = None
        self.bytes = 0
        self.stats = Counter()
        self.error = None
        self.t_busy = 0.0

    # --- consumer protocol
    def start(self, meta, out_dir):
        self.out = Path(out_dir) / NAME
        shutil.rmtree(self.out / "samples", ignore_errors=True)        # a re-run replaces its own samples only
        (self.out / "samples").mkdir(parents=True, exist_ok=True)
        if self.models is None:
            self.models = PlateModels(self.models_dir)
        warm = getattr(self.models, "warm_up", None)
        if warm is not None:
            warm()       # the first GPU call takes ~10 s: pay it before the pass, not inside it
        self.threads = [threading.Thread(target=self._work, daemon=True, name=f"plate-harvest-{i}") for i in range(N_WORKERS)]
        for t in self.threads:
            t.start()

    def on_frame(self, frame, f, t, objs):
        """Cheap: bookkeeping, and for the vehicles due a look a COPY of their crop goes to the worker. The frame
        itself is never kept."""
        if self.error is not None:
            raise self.error
        H, W = frame.shape[:2]
        for o in objs:
            if o.cls not in MOTORISED:
                continue
            x1, y1, x2, y2 = o.box
            st = self.tracks.get(o.tid)
            if st is None:
                st = self.tracks[o.tid] = _Track()
            st.cls[o.cls] += 1
            st.hist.append((t, (x1 + x2) / 2, (y1 + y2) / 2))
            if len(st.hist) > 64:
                del st.hist[:len(st.hist) - 64]
            w = x2 - x1
            if w < MIN_VEHICLE_PX:
                continue
            gap = interval_for(w)
            if st.hits == 0 and st.attempts >= NO_HIT_BACKOFF:
                gap *= 3
            if st.stale >= STALE_AFTER:
                gap *= 4
            if t - st.last_try < gap:
                continue
            pad = VEHICLE_PAD * w
            cx1, cy1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
            cx2, cy2 = min(W, int(x2 + pad)), min(H, int(y2 + pad))
            if cx2 - cx1 < 8 or cy2 - cy1 < 8:
                continue
            vx, vy, ok = velocity(st.hist, t)
            job = (o.tid, f, t, (cx1, cy1), frame[cy1:cy2, cx1:cx2].copy(), (x1, y1, x2, y2),
                   (vx, vy), ok)
            try:
                # Backpressure instead of dropping: results must not depend on how fast the video decodes (replay runs at
                # 30 fps, the full harvest at a few). Only a worker that is dead or stuck for PUT_TIMEOUT s loses a job.
                self.jobs.put(job, timeout=PUT_TIMEOUT)
            except queue.Full:
                self.stats["dropped_jobs"] += 1
                continue
            st.last_try = t
            st.attempts += 1
            self.stats["jobs"] += 1

    def finish(self):
        """Wait for the worker, write one index per track and a run summary."""
        if self.threads:
            self.jobs.join()
        n_with = 0
        for tid, st in self.tracks.items():
            if not st.entries:
                continue
            n_with += 1
            d = self.out / "samples" / str(tid)
            (d / "index.json").write_text(json.dumps(
                {"tid": tid, "cls": st.cls.most_common(1)[0][0], "attempts": st.attempts, "hits": st.hits,
                 "samples": [s.meta() for s in sorted(st.entries, key=lambda s: s.f)]}, indent=1) + "\n")
        summary = {"tracks_motorised": len(self.tracks), "tracks_with_samples": n_with,
                   "bytes": self.bytes, "worker_seconds": round(self.t_busy, 1), **self.stats}
        (self.out / "harvest.json").write_text(json.dumps(summary, indent=2) + "\n")
        if self.error is not None:
            raise self.error

    # --- worker thread
    def _work(self):
        while True:
            job = self.jobs.get()
            t0 = time.time()
            try:
                if self.error is None:
                    self._process(*job)
            except Exception as e:      # the run must go on; on_frame/finish re-raise so the consumer is reported
                self.error = e
            finally:
                with self.state:
                    self.t_busy += time.time() - t0
                self.jobs.task_done()

    def _process(self, tid, f, t, origin, crop, veh_box, vel, vel_ok):
        st = self.tracks[tid]
        det = self.models.detect(crop)
        if det is None:
            return
        x1, y1, x2, y2, conf = det
        pw, ph = x2 - x1, y2 - y1
        if pw < MIN_PLATE_STORE_PX or ph < 8:
            return
        H, W = crop.shape[:2]
        px, py = int(PLATE_PAD_X * pw), int(PLATE_PAD_Y * ph)
        ax1, ay1, ax2, ay2 = max(0, int(x1) - px), max(0, int(y1) - py), min(W, int(x2) + px), min(H, int(y2) + py)
        plate = np.ascontiguousarray(crop[ay1:ay2, ax1:ax2])
        sharp, score = quality(plate, pw)
        with self.state:
            self._store(st, tid, f, t, origin, veh_box, vel, vel_ok, plate, (x1 - ax1, y1 - ay1, x2 - ax1, y2 - ay1),
                        pw, sharp, score, conf, (x1, y1, x2, y2), (ax1, ay1))

    def _store(self, st, tid, f, t, origin, veh_box, vel, vel_ok, plate, box, pw, sharp, score, conf, det_box, pad_xy):
        """Admit one detected plate into its track's best-K list (called with self.state held)."""
        st.hits += 1
        x1, y1, x2, y2 = det_box
        ax1, ay1 = pad_xy
        veh_h = veh_box[3] - veh_box[1]
        s = Sample(f, t, box, pw, sharp, score, veh_h, vel, vel_ok,
                   (origin[0] + x1, origin[1] + y1, origin[0] + x2, origin[1] + y2), veh_box,
                   (origin[0] + ax1, origin[1] + ay1), conf)
        if not self._admit(st, s):
            st.stale += 1
            return
        st.stale = 0
        d = self.out / "samples" / str(tid)
        d.mkdir(parents=True, exist_ok=True)
        s.file = f"{st.seq:04d}.png"
        st.seq += 1
        ok, buf = cv2.imencode(".png", plate, [cv2.IMWRITE_PNG_COMPRESSION, PNG_LEVEL])
        (d / s.file).write_bytes(buf.tobytes())
        s.nbytes = len(buf)
        self.bytes += len(buf)
        st.entries.append(s)
        self.stats["samples_stored"] += 1
        self._evict(st, d)

    def _k(self):
        return self.k_keep if self.bytes < self.disk_budget else K_OVER_BUDGET

    def _protected(self, st):
        """Ids of the K_LARGEST samples with the biggest vehicle box: production's pick, kept for the baseline."""
        big = sorted(st.entries, key=lambda s: -s.veh_h)[:K_LARGEST]
        return {id(s) for s in big}

    def _admit(self, st, s):
        """Is the new sample worth a PNG? Always while the track has room; otherwise only if it beats the weakest
        non-protected sample or is one of the K_LARGEST biggest vehicles."""
        if len(st.entries) < self._k():
            return True
        prot = self._protected(st)
        weakest = min((e for e in st.entries if id(e) not in prot), key=lambda e: e.score, default=None)
        bigger = len(st.entries) >= K_LARGEST and s.veh_h > sorted(e.veh_h for e in st.entries)[-K_LARGEST]
        return bigger or weakest is None or s.score > weakest.score

    def _evict(self, st, d):
        while len(st.entries) > self._k():
            prot = self._protected(st)
            cand = [e for e in st.entries if id(e) not in prot]
            if not cand:
                break
            gone = min(cand, key=lambda e: e.score)
            st.entries.remove(gone)
            self.bytes -= getattr(gone, "nbytes", 0)
            try:
                (d / gone.file).unlink()
            except OSError:
                pass
            self.stats["evicted"] += 1


def load_track_samples(cache_dir, tid):
    """[Sample] with images, from <cache>/plates/samples/<tid>/ (frame order). Empty if the track has none."""
    d = Path(cache_dir) / NAME / "samples" / str(tid)
    idx = d / "index.json"
    if not idx.exists():
        return [], None
    data = json.loads(idx.read_text())
    out = []
    for m in data["samples"]:
        img = cv2.imread(str(d / m["file"]), cv2.IMREAD_COLOR)
        if img is not None:
            out.append(Sample.from_meta(m, img))
    return out, data.get("cls")


# ================================================================================================ motion blur
def motion_psf(length, angle_deg, size=None):
    """Normalised linear motion-blur kernel (anti-aliased line through the centre). length in pixels, angle in
    degrees from +x towards +y (image coordinates). length < ~0.5 gives a delta."""
    a = math.radians(angle_deg)
    return psf_from_vector(length * math.cos(a), length * math.sin(a), size)


def psf_from_vector(dx, dy, size=None):
    """Kernel of a smear that moved (dx, dy) pixels during the exposure."""
    L = math.hypot(dx, dy)
    size = size or max(3, 2 * int(math.ceil(L / 2)) + 3)
    size += 1 - size % 2
    k = np.zeros((size, size), np.float32)
    if L < 0.5:
        k[size // 2, size // 2] = 1.0
        return k
    ss = 8
    big = np.zeros((size * ss, size * ss), np.float32)
    c = (size * ss) / 2.0
    p1 = (int(round(c - dx / 2 * ss)), int(round(c - dy / 2 * ss)))
    p2 = (int(round(c + dx / 2 * ss)), int(round(c + dy / 2 * ss)))
    cv2.line(big, p1, p2, 1.0, thickness=max(1, ss // 2), lineType=cv2.LINE_AA)
    k = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return (k / k.sum()).astype(np.float32)


def gaussian_psf(sigma):
    """Isotropic Gaussian kernel (the optics + the phone's smoothing are modelled as one)."""
    r = max(1, int(math.ceil(3 * sigma)))
    ax = np.arange(-r, r + 1, dtype=np.float32)
    g = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sigma ** 2))
    return (g / g.sum()).astype(np.float32)


def combine_psf(a, b):
    """Kernel of blurring by `a` and then by `b` (full convolution, normalised)."""
    pad = (b.shape[0] // 2, b.shape[1] // 2)
    big = cv2.copyMakeBorder(a, pad[0], pad[0], pad[1], pad[1], cv2.BORDER_CONSTANT, value=0)
    k = cv2.filter2D(big, -1, b[::-1, ::-1].copy(), borderType=cv2.BORDER_CONSTANT)
    k = np.maximum(k, 0)
    return (k / k.sum()).astype(np.float32)


def _pad_for(img, psf):
    b = max(psf.shape) + 2
    return cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_REFLECT), b


def wiener_deconvolve(img, psf, nsr=WIENER_NSR):
    """Wiener deconvolution of a float32 image in [0, 1] (gray or BGR) by `psf`, reflect-padded against wrap-around."""
    padded, b = _pad_for(img.astype(np.float32), psf)
    h, w = padded.shape[:2]
    kp = np.zeros((h, w), np.float32)
    kp[:psf.shape[0], :psf.shape[1]] = psf
    kp = np.roll(kp, (-(psf.shape[0] // 2), -(psf.shape[1] // 2)), (0, 1))
    Hf = np.fft.rfft2(kp)
    G = np.conj(Hf) / (np.abs(Hf) ** 2 + nsr)
    chans = [padded] if padded.ndim == 2 else [padded[..., i] for i in range(padded.shape[2])]
    out = [np.fft.irfft2(np.fft.rfft2(c) * G, s=(h, w)) for c in chans]
    res = out[0] if len(out) == 1 else np.stack(out, -1)
    return np.clip(res[b:-b, b:-b], 0, 1).astype(np.float32)


def richardson_lucy(img, psf, iters=RL_ITERS):
    """Richardson-Lucy deconvolution (float32 in [0, 1]); positivity is built in, noise grows with `iters`."""
    padded, b = _pad_for(img.astype(np.float32), psf)
    est = padded.copy()
    flip = psf[::-1, ::-1].copy()
    for _ in range(iters):
        conv = cv2.filter2D(est, -1, psf, borderType=cv2.BORDER_REFLECT)
        est = est * cv2.filter2D(padded / np.maximum(conv, 1e-4), -1, flip, borderType=cv2.BORDER_REFLECT)
        est = np.clip(est, 0, 1.5)
    return np.clip(est[b:-b, b:-b], 0, 1).astype(np.float32)


def unsharp(img, sigma, amount=UNSHARP_AMOUNT):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return np.clip(img + amount * (img - blur), 0, 1).astype(np.float32)


def deblur(img_u8, psf, method="wiener", sigma=1.0, amount=UNSHARP_AMOUNT, nsr=WIENER_NSR):
    """Deconvolve a uint8 BGR image by psf, then an optional mild unsharp mask. Returns uint8."""
    f = img_u8.astype(np.float32) / 255.0
    f = richardson_lucy(f, psf) if method == "rl" else wiener_deconvolve(f, psf, nsr)
    if amount > 0:
        f = unsharp(f, sigma, amount)
    return np.clip(f * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _gray(img, sigma=0.0):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = g.astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), sigma) if sigma > 0 else g


def noise_level(img):
    """Robust noise sigma (grey levels) from the high-pass residual of the flattest half of the picture."""
    g = _gray(img)
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.5)
    gx, gy = cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F, 0, 1)
    grad = np.abs(gx) + np.abs(gy)
    flat = grad <= np.median(grad)
    return float(1.4826 * np.median(np.abs(hp[flat] - np.median(hp[flat])))) if flat.any() else 0.0


def ringing(before, after):
    """Share of pixels brighter than the board's own level (+ noise margin) after deblurring that were not before: halos
    around strokes are what over-sharpening makes. 0 = none. `before`/`after` are uint8 images of the same size."""
    gb, ga = _gray(before), _gray(after)
    lo, hi = np.percentile(gb, 5), np.percentile(gb, 95)
    span = max(float(hi - lo), 1.0)
    plateau = float(np.median(gb[gb >= np.percentile(gb, 60)]))
    thr = plateau + max(0.06 * span, 3 * noise_level(before))
    return float((ga > thr).mean() - (gb > thr).mean())


def choose_deblur(fused, regs, fps, method="wiener", u=1.0, box=None):
    """Pick the motion exposure fraction and the isotropic smoothing to undo by a no-reference rule: of all candidates
    that stay clean (no halos, noise not blown up), the sharpest, and only if clearly sharper than doing nothing.
    The exposure of the phone is unknown, the direction/length of the smear come from the tracked velocity, so the
    only searched quantities are two small ranges. Returns (image or None, info)."""
    base_sharp, base_noise = sharpness(fused, box), max(noise_level(fused), 0.5)
    info = {"applied": False, "base_sharpness": round(base_sharp, 4), "tried": []}
    kernels = [(0.0, None, 0.0, 0.0)]
    for e in EXPOSURE_FRACTIONS[1:]:
        k, L, ang = blur_kernel(regs, fps, e)
        if k is not None:
            kernels.append((e, k, L, ang))
    best = None
    for e, k, L, ang in kernels:
        for kappa in ISO_SIGMAS:
            if k is None and kappa == 0.0:
                continue
            psf = gaussian_psf(kappa * u) if k is None else (k if kappa == 0.0 else combine_psf(k, gaussian_psf(kappa * u)))
            img = deblur(fused, psf, method, sigma=1.0 * u, amount=0.0)
            s, r, n = sharpness(img, box), ringing(fused, img), noise_level(img) / base_noise
            ok = r <= RING_MAX and n <= NOISE_GAIN_MAX and s <= base_sharp * SHARP_RATIO_MAX
            info["tried"].append({"exposure": e, "iso_sigma": round(kappa * u, 2), "length_px": round(L, 2), "sharp": round(s, 4),
                                  "ring": round(r, 4), "noise_gain": round(n, 2), "ok": ok})
            if ok and s >= base_sharp * (1 + DEBLUR_GAIN_MIN) and (best is None or s > best[0]):
                best = (s, e, kappa, L, ang, img)
    if best is None:
        return None, info
    s, e, kappa, L, ang, img = best
    info.update(applied=True, exposure=e, iso_sigma=round(kappa * u, 2), length_px=round(L, 2), angle_deg=round(ang, 1),
                sharpness=round(s, 4))
    return img, info


# ================================================================================================ registration
@dataclass
class Registered:
    s: Sample
    T: np.ndarray            # 3x3: reference-grid pixel -> sample pixel (use with WARP_INVERSE_MAP)
    ecc: float
    warped: np.ndarray       # float32 BGR on the grid
    valid: np.ndarray        # float32 0/1 on the grid


def _box_map(src_box, dst_box):
    """3x3 taking dst_box coordinates to src_box coordinates (axis-aligned scale + shift)."""
    sx = (src_box[2] - src_box[0]) / max(dst_box[2] - dst_box[0], 1e-6)
    sy = (src_box[3] - src_box[1]) / max(dst_box[3] - dst_box[1], 1e-6)
    return np.array([[sx, 0, src_box[0] - dst_box[0] * sx], [0, sy, src_box[1] - dst_box[1] * sy], [0, 0, 1]], np.float64)


def _ecc(tmpl, inp, warp, motion, mask=None, iters=80, eps=1e-5):
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, eps)
    try:
        cc, w = cv2.findTransformECC(tmpl, inp, warp.astype(np.float32), motion, crit, mask, 5)
    except cv2.error:
        return None, 0.0
    return w, float(cc)


def grid_for(ref, upscale=None):
    """Fusion grid: (width, height, scale u) for a reference sample. 2x for narrow plates, less for wide ones."""
    u = upscale or (2.0 if ref.px < 150 else 1.5 if ref.px < 230 else 1.0)
    return int(round(ref.img.shape[1] * u)), int(round(ref.img.shape[0] * u)), u


def _plate_mask(box, u, shape, mx=0.1, my=0.15):
    """Where ECC looks: the reference's plate box (a little enlarged) on the grid. The plate is planar, the bumper
    around it is not."""
    Hg, Wg = shape
    mask = np.zeros((Hg, Wg), np.uint8)
    bx = [v * u for v in box]
    dx, dy = mx * (bx[2] - bx[0]), my * (bx[3] - bx[1])
    cv2.rectangle(mask, (max(0, int(bx[0] - dx)), max(0, int(bx[1] - dy))),
                  (min(Wg - 1, int(bx[2] + dx)), min(Hg - 1, int(bx[3] + dy))), 255, -1)
    return mask


def _finish(s, T, cc, shape):
    Hg, Wg = shape
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    warped = cv2.warpPerspective(s.img, T, (Wg, Hg), flags=flags, borderMode=cv2.BORDER_CONSTANT)
    valid = cv2.warpPerspective(np.ones(s.img.shape[:2], np.uint8), T, (Wg, Hg), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    valid = cv2.erode(valid, np.ones((3, 3), np.uint8)).astype(np.float32)
    if valid.mean() < 0.6:
        return None
    return Registered(s, T, cc, warped.astype(np.float32), valid)


def register(ref, ref_up, s, u):
    """Pass 1: register sample `s` to the reference. ref_up: the reference enlarged to the grid (uint8 BGR). Returns
    Registered or None when the sample does not register (low correlation, absurd warp, no overlap).

    The detector boxes give a first guess (T0). ECC then refines it: translation on a half-size grid (large capture
    range), affine, then a homography on the plate box area only."""
    Hg, Wg = ref_up.shape[:2]
    T0 = _box_map(s.box, ref.box) @ np.diag([1.0 / u, 1.0 / u, 1.0])      # grid -> s pixels (via ref crop pixels)
    s0 = cv2.warpPerspective(s.img, T0, (Wg, Hg), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    sig = 1.2 * u
    tg, sg = _gray(ref_up, sig), _gray(s0, sig)
    mask = _plate_mask(ref.box, u, (Hg, Wg))
    half = lambda a: cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    tw, c0 = _ecc(half(tg), half(sg), np.eye(2, 3), cv2.MOTION_TRANSLATION, half(mask))
    A = np.eye(2, 3, dtype=np.float32)
    if tw is not None:
        A[:, 2] = tw[:, 2] * 2
    A2, c1 = _ecc(tg, sg, A, cv2.MOTION_AFFINE, mask)
    if A2 is None:
        A2, c1 = A, 0.0
    H0 = np.vstack([A2, [0, 0, 1]]).astype(np.float32)
    Hh, c2 = _ecc(tg, sg, H0, cv2.MOTION_HOMOGRAPHY, mask)
    if Hh is not None and c2 >= c1 - 0.02:
        Hm, cc = Hh.astype(np.float64), c2
    else:
        Hm, cc = H0.astype(np.float64), c1
    if cc < ECC_MIN:
        return None
    bx = [v * u for v in ref.box]
    pts = np.array([[bx[0], bx[1], 1], [bx[2], bx[1], 1], [bx[2], bx[3], 1], [bx[0], bx[3], 1]], np.float64).T
    moved = Hm @ pts
    moved = moved[:2] / moved[2]
    if np.abs(moved - pts[:2]).max() > MAX_CORNER_SHIFT * (bx[2] - bx[0]):
        return None
    return _finish(s, T0 @ Hm, cc, (Hg, Wg))


def refine(target_up, ref_box, s, T, u):
    """Pass 2: re-register a sample (already at T) to the FUSED image instead of one noisy reference, with less
    smoothing, so the sub-pixel estimate is made against a cleaner target. Returns Registered or None."""
    Hg, Wg = target_up.shape[:2]
    s0 = cv2.warpPerspective(s.img, T, (Wg, Hg), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    sig = FINE_SIGMA * u
    tg, sg = _gray(target_up, sig), _gray(s0, sig)
    mask = _plate_mask(ref_box, u, (Hg, Wg))
    Hh, cc = _ecc(tg, sg, np.eye(3, dtype=np.float32), cv2.MOTION_HOMOGRAPHY, mask, iters=60, eps=1e-6)
    if Hh is None:
        return None
    bx = [v * u for v in ref_box]
    pts = np.array([[bx[0], bx[1], 1], [bx[2], bx[1], 1], [bx[2], bx[3], 1], [bx[0], bx[3], 1]], np.float64).T
    moved = Hh.astype(np.float64) @ pts
    moved = moved[:2] / moved[2]
    if np.abs(moved - pts[:2]).max() > REFINE_MAX_SHIFT * u:      # pass 1 was already close: a big move means a failure
        return None
    return _finish(s, T @ Hh.astype(np.float64), cc, (Hg, Wg))


def register_all(samples, n_fuse=N_FUSE, upscale=None):
    """Pass 1 for the best samples: register them to the best one. Returns (regs, ref_up, rejected) with the
    reference first; rejected: [(Sample, reason)]."""
    ranked = sorted(samples, key=lambda s: -s.score)
    ref = ranked[0]
    Wg, Hg, u = grid_for(ref, upscale)
    ref_up = cv2.resize(ref.img, (Wg, Hg), interpolation=cv2.INTER_CUBIC)
    # grid pixel g shows reference pixel (g + 0.5) / u - 0.5 (cv2.resize's pixel-centre convention)
    T_ref = np.array([[1 / u, 0, 0.5 / u - 0.5], [0, 1 / u, 0.5 / u - 0.5], [0, 0, 1]])
    regs = [Registered(ref, T_ref, 1.0, ref_up.astype(np.float32), np.ones((Hg, Wg), np.float32))]
    rejected = []
    for s in ranked[1:n_fuse]:
        if s.px < MIN_WIDTH_RATIO * ref.px:
            rejected.append((s, "narrow"))
            continue
        r = register(ref, ref_up, s, u)
        if r is None:
            rejected.append((s, "no registration"))
        else:
            regs.append(r)
    return regs, ref_up, rejected


# ================================================================================================ fusion
def fuse(regs, trim=TRIM_SIGMAS, method="trim"):
    """Weighted combination of registered samples (uint8 BGR on the grid). Weights: quality score x correlation.
    method "trim": a pixel further than `trim` robust sigmas (never closer than TRIM_FLOOR grey levels) from the
    per-pixel median - an occlusion, a reflection, a blown-out frame - is left out of the mean; "mean": plain weighted
    mean; "median": per-pixel median. One sample is returned as it is."""
    if len(regs) == 1:
        return np.clip(regs[0].warped + 0.5, 0, 255).astype(np.uint8)
    stack = np.stack([r.warped for r in regs])                       # N,H,W,3
    valid = np.stack([r.valid for r in regs])                        # N,H,W
    top = max(r.s.score for r in regs) or 1.0
    w = np.array([max(r.s.score / top, 0.05) ** FUSE_WEIGHT_POWER * max(r.ecc - 0.3, 0.05) ** 2 for r in regs], np.float32)
    stack_m = np.where(valid[..., None] > 0, stack, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # a grid pixel no sample covers is all-NaN
        med = np.nanmedian(stack_m, axis=0)
    med = np.where(np.isnan(med), stack[0], med)
    if method == "median":
        return np.clip(med + 0.5, 0, 255).astype(np.uint8)
    keep = valid > 0
    if method == "trim":
        dev = np.abs(stack - med)
        sigma = max(1.4826 * float(np.median(dev[valid > 0])), 2.0) if (valid > 0).any() else 2.0
        keep = (dev.max(-1) <= max(trim * sigma, TRIM_FLOOR)) & (valid > 0)      # N,H,W
    ww = w[:, None, None] * keep
    tot = ww.sum(0)
    mean = (ww[..., None] * stack).sum(0) / np.maximum(tot, 1e-6)[..., None]
    out = np.where((tot > 0)[..., None], mean, med)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def ibp_refine(regs, x0, iters=IBP_ITERS, sigma=IBP_SIGMA):
    """Iterative back-projection (a classical multi-frame super-resolution step, no learned model): the stacked image is
    blurred by the assumed camera blur and sampled the way each registered frame was; whatever the frame shows that the
    estimate does not is pushed back onto the fine grid. Detail that several frames agree on (sub-pixel shifts) is kept,
    noise that they do not agree on is not. Each correction is clipped to +-TRIM_FLOOR levels so a frame with an
    occlusion cannot paint it into the result. Returns uint8."""
    Hg, Wg = x0.shape[:2]
    x = x0.astype(np.float32)
    u = Wg / regs[0].s.img.shape[1]
    top = max(r.s.score for r in regs) or 1.0
    for _ in range(iters):
        acc = np.zeros_like(x)
        wsum = np.zeros((Hg, Wg), np.float32)
        xb = cv2.GaussianBlur(x, (0, 0), sigma * u)
        for r in regs:
            h, w = r.s.img.shape[:2]
            sim = cv2.warpPerspective(xb, r.T, (w, h), flags=cv2.INTER_LINEAR)           # grid -> what this frame would show
            res = np.clip(r.s.img.astype(np.float32) - sim, -TRIM_FLOOR, TRIM_FLOOR)
            bp = cv2.warpPerspective(res, r.T, (Wg, Hg), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            bp = cv2.GaussianBlur(bp, (0, 0), sigma * u)
            wi = max(r.s.score / top, 0.05) * r.valid
            acc += wi[..., None] * bp
            wsum += wi
        x = x + acc / np.maximum(wsum, 1e-6)[..., None]
    return np.clip(x + 0.5, 0, 255).astype(np.uint8)


def reject_outliers(regs, fused, u):
    """Drop samples that disagree with the stack: a misregistered frame (ghost edges), an occluded one (wiper, a
    pedestrian, another vehicle across the plate), a different plate glued by the tracker. Judged inside the plate box
    against the fused image: correlation far below the others' or too many pixels that are far off. Returns
    (kept, [(Sample, reason)]); at least two samples are always kept."""
    if len(regs) <= 2:
        return regs, []
    ref_box = regs[0].s.box
    mask = _plate_mask(ref_box, u, fused.shape[:2], 0.0, 0.0) > 0
    gf = _gray(fused, 0.8 * u)
    stats = []
    for r in regs:
        m = mask & (r.valid > 0)
        if m.sum() < 50:
            stats.append((0.0, 1.0))
            continue
        gi = _gray(np.clip(r.warped, 0, 255).astype(np.uint8), 0.8 * u)
        a, b = gi[m] - gi[m].mean(), gf[m] - gf[m].mean()
        ncc = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
        bad = float((np.abs(gi[m] - gf[m]) > TRIM_FLOOR).mean())
        stats.append((ncc, bad))
    nccs, bads = np.array([s[0] for s in stats]), np.array([s[1] for s in stats])
    med_ncc, med_bad = float(np.median(nccs)), float(np.median(bads))
    sd_ncc = 1.4826 * float(np.median(np.abs(nccs - med_ncc)))
    sd_bad = 1.4826 * float(np.median(np.abs(bads - med_bad)))
    kept, rejected = [], []
    for r, (ncc, bad) in zip(regs, stats):
        if bad > med_bad + max(OUTLIER_BAD_FRAC, 4 * sd_bad):
            rejected.append((r.s, f"off by >{TRIM_FLOOR:.0f} levels on {bad:.0%} of the plate (others {med_bad:.0%})"))
        elif ncc < max(NCC_MIN, med_ncc - max(NCC_DROP, 4 * sd_ncc)):
            rejected.append((r.s, f"disagrees with the stack (correlation {ncc:.2f} vs median {med_ncc:.2f})"))
        else:
            kept.append(r)
    if len(kept) < 2:
        order = sorted(range(len(regs)), key=lambda i: -stats[i][0])[:2]
        kept = [regs[i] for i in sorted(order)]
        rejected = [(r.s, why) for r, (s_, why) in zip(regs, [(None, "")] * len(regs)) if r not in kept] if False else \
            [(r.s, "weakest") for r in regs if r not in kept]
    return kept, rejected


@dataclass
class Stack:
    regs: list               # Registered, best first
    ref_up: np.ndarray       # the reference enlarged to the grid (uint8)
    fused: np.ndarray        # uint8 BGR on the grid
    rejected: list           # [(Sample, reason)]
    u: float


def build_stack(samples, n_fuse=N_FUSE, upscale=None, passes=2, method="trim"):
    """Register, fuse, re-register to the fused image, drop outliers, fuse again. Returns Stack (regs may be a single
    sample, then fused is that sample enlarged)."""
    regs, ref_up, rejected = register_all(samples, n_fuse, upscale)
    u = grid_for(regs[0].s, upscale)[2]
    fused = fuse(regs, method=method)
    if len(regs) >= 3 and passes >= 2:
        ref_box = regs[0].s.box
        again = []
        for r in regs:
            rr = refine(fused, ref_box, r.s, r.T, u)
            again.append(rr if rr is not None else r)
        regs = again
        fused = fuse(regs, method=method)
    if len(regs) >= 3:
        kept, drop = reject_outliers(regs, fused, u)
        if drop:
            rejected = rejected + drop
            regs = kept
            fused = fuse(regs, method=method)
    return Stack(regs, ref_up, fused, rejected, u)


def _apply(T, x, y):
    q = T @ np.array([x, y, 1.0])
    return q[:2] / q[2]


def blur_kernel(regs, fps, exposure):
    """Weighted sum of the linear PSFs of the fused samples, in grid pixels. Each sample's smear is its track
    velocity x exposure x (1/fps), mapped from sample pixels to grid pixels through that sample's registration.
    Returns (kernel, mean_length_px, mean_angle_deg)."""
    top = max(r.s.score for r in regs) or 1.0
    ks, ws, Ls = [], [], []
    for r in regs:
        if not r.s.vel_ok:
            continue
        cx, cy = r.warped.shape[1] / 2, r.warped.shape[0] / 2
        J = np.stack([_apply(r.T, cx + 1, cy) - _apply(r.T, cx, cy),
                      _apply(r.T, cx, cy + 1) - _apply(r.T, cx, cy)], 1)           # grid vector -> sample vector
        try:
            v = np.linalg.solve(J, np.array(r.s.vel) / fps * exposure)
        except np.linalg.LinAlgError:
            continue
        ks.append((v[0], v[1]))
        ws.append(max(r.s.score / top, 0.05))
        Ls.append(math.hypot(v[0], v[1]))
    if not ks or max(Ls) < MIN_BLUR_PX:
        return None, 0.0, 0.0
    size = int(min(41, max(Ls) + 4)) | 1
    k = sum(w * psf_from_vector(dx, dy, size) for (dx, dy), w in zip(ks, ws))
    k /= k.sum()
    wsum = sum(ws)
    L = sum(w * l for w, l in zip(ws, Ls)) / wsum
    ang = math.degrees(math.atan2(sum(w * dy for (dx, dy), w in zip(ks, ws)), sum(w * dx for (dx, dy), w in zip(ks, ws))))
    return k.astype(np.float32), L, ang


# ================================================================================================ rectification
def _order_quad(pts):
    """Corners as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    s, d = pts.sum(1), pts[:, 0] - pts[:, 1]
    return np.array([pts[np.argmin(s)], pts[np.argmax(d)], pts[np.argmax(s)], pts[np.argmin(d)]], np.float32)


def quad_ok(q, box_area):
    """Is this four-point shape a plausible plate board? Convex, near-rectangular angles, sensible size and aspect."""
    q = np.asarray(q, np.float32)
    area = cv2.contourArea(q)
    if area < 0.6 * box_area or area > 1.6 * box_area:
        return False
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    for i in range(4):
        a, b, c = q[i - 1] - q[i], q[(i + 1) % 4] - q[i], None
        cosang = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if not -0.5 < cosang < 0.5:                      # interior angle within ~60..120 degrees
            return False
    top, bot = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])
    lef, rig = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])
    if not (0.65 < top / bot < 1.55 and 0.65 < lef / rig < 1.55):
        return False
    return 1.2 < (top + bot) / (lef + rig) < 6.0


def _side_line(gmap_x, gmap_y, a, b, n, r, stations=25):
    """Fit one side of the plate: along the segment a->b, at each station look +-r px along the outward normal n for the
    strongest edge across n, then robustly fit a line through those edge points. Returns (point, direction, inlier share)
    or None."""
    L = float(np.linalg.norm(b - a))
    d = (b - a) / L
    ts = np.linspace(0.1, 0.9, stations, dtype=np.float32)
    offs = np.arange(-r, r + 0.01, 0.5, dtype=np.float32)
    P = a[None, None, :] + ts[:, None, None] * (b - a)[None, None, :] + offs[None, :, None] * n[None, None, :]
    gn = gmap_x * n[0] + gmap_y * n[1]
    G = cv2.remap(gn, P[..., 0].astype(np.float32), P[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    A = np.abs(G)
    strong = A >= 0.5 * A.max(1, keepdims=True)
    j = (strong * np.arange(A.shape[1])[None, :]).argmax(1)       # the OUTERMOST strong edge: the plate's own border, not the text inside
    strength = A.max(1)
    if np.median(strength) < EDGE_MIN:
        return None
    pts = P[np.arange(len(ts)), j].astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    dirv, p0 = np.array([vx, vy], np.float32), np.array([x0, y0], np.float32)
    dist = np.abs((pts - p0) @ np.array([-vy, vx], np.float32))
    inl = float((dist < QUAD_INLIER_PX).mean())
    return (p0, dirv, inl) if inl >= QUAD_MIN_INLIERS else None


def find_plate_quad(img, box):
    """The plate's four corners on `img` (the stacked grid image), or None when they cannot be found with confidence.
    Starting from the detector box, each side is snapped to the strongest edge near it (the plate frame against the
    bumper or against the board), a line is fitted per side, and neighbouring lines are intersected. A side whose edge
    points do not form a line (a blurred or occluded border) makes the whole result None: a wrong quad would distort the
    plate, no quad leaves it as recorded."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    g = cv2.GaussianBlur(_gray(img), (0, 0), max(1.0, 0.012 * bw))
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0, cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)           # TL TR BR BL
    r = QUAD_SEARCH * min(bw, bh)
    lines = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        outward = np.array([d[1], -d[0]], np.float32)                                   # clockwise polygon: right-hand side is outside
        ln = _side_line(gx, gy, a, b, outward, r)
        if ln is None:
            return None
        lines.append(ln)
    out = []
    for i in range(4):
        (p1, d1, _), (p2, d2, _) = lines[i - 1], lines[i]
        A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]], np.float32)
        if abs(float(np.linalg.det(A))) < 0.2:                                          # nearly parallel neighbours
            return None
        t = np.linalg.solve(A, p2 - p1)
        out.append(p1 + t[0] * d1)
    q = np.array(out, np.float32)
    if np.abs(q - corners).max() > 2 * r or not quad_ok(q, bw * bh):
        return None
    return q


def rectify(img, quad, margin=(PLATE_PAD_X, PLATE_PAD_Y), min_shift=RECTIFY_MIN_SHIFT):
    """Warp the plate to a fronto-parallel rectangle. Output width = mean of the top and bottom edges, height = mean of
    the left and right edges (local scale along each axis is kept; uniform foreshortening of the height cannot be
    known without the plate's true shape), with the margin the character model was trained on, reduced where the source
    picture does not extend that far (no smeared border). Returns (image, inner box = the plate inside its margin) or (None, None) when the quad is already so
    close to a straight rectangle that warping would only blur it."""
    q = np.asarray(quad, np.float32)
    w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    ideal = np.float32([[q[:, 0].min(), q[:, 1].min()], [q[:, 0].max(), q[:, 1].min()],
                        [q[:, 0].max(), q[:, 1].max()], [q[:, 0].min(), q[:, 1].max()]])
    if np.abs(q - ideal).max() < min_shift * w:
        return None, None
    Hs, Ws = img.shape[:2]
    for k in (1.0, 0.75, 0.5, 0.25, 0.0):
        mx, my = k * margin[0] * w, k * margin[1] * h
        dst = np.float32([[mx, my], [mx + w, my], [mx + w, my + h], [mx, my + h]])
        H = cv2.getPerspectiveTransform(q, dst)
        size = (int(round(w + 2 * mx)), int(round(h + 2 * my)))
        back = cv2.perspectiveTransform(np.float32([[[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]]]), np.linalg.inv(H))[0]
        if back.min() >= -1 and back[:, 0].max() <= Ws + 1 and back[:, 1].max() <= Hs + 1:
            break
    return cv2.warpPerspective(img, H, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), (mx, my, mx + w, my + h)


# ================================================================================================ the reader (pluggable)
BANGLA_DIGITS = {ord(c): str(i) for i, c in enumerate(anpr.DIGITS)}


def digits_of(text):
    """The ASCII digits of a plate text, Bangla digits converted: '১২-৩৪৫৬' and '12-3456' both give '123456'."""
    return "".join(c for c in (text or "").translate(BANGLA_DIGITS) if c.isdigit())


class OldModelOCR:
    """Default reader: a thin adapter around the project's existing Bangla character model (PlateReader's second stage).
    read(image_bgr) -> (text or None, confidence). It is the OLD model: trained for 60-400 px plates, calibrated on a
    different camera; its output is indicative only. Text is returned only when six digits were read; confidence =
    the weakest digit."""

    label = "OLD model: models/bd_plate_chars.pt (indicative only)"

    def __init__(self, models=None):
        self.models = models if models is not None else PlateModels()

    def read(self, image_bgr):
        pr = self.models.read_plate(image_bgr, image_bgr.shape[1])
        conf = round(min(pr.digit_conf), 3) if pr.digit_conf else 0.0
        return (pr.text("en"), conf) if pr.number_ok else (None, conf)


def load_ocr(spec=None, models=None):
    """An OCR object from opts["ocr"] = "module:Class" (created with no arguments; needs .read(image_bgr) ->
    (text or None, confidence)); None gives the default OldModelOCR."""
    if not spec:
        return OldModelOCR(models)
    import importlib
    mod, cls = spec.split(":")
    obj = getattr(importlib.import_module(mod), cls)()
    if not callable(getattr(obj, "read", None)):
        raise TypeError(f"{spec} has no read(image_bgr) method")
    return obj


def ocr_json(ocr, img):
    text, conf = ocr.read(img)
    return {"text": text, "confidence": round(float(conf), 3)}


def is_read(r):
    """An OCR result counts as 'read' for the raw-vs-final tally: a text and a confidence of at least MIN_DIGIT_CONF."""
    return bool(r and r["text"]) and r["confidence"] >= anpr.MIN_DIGIT_CONF


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def detect_id_switch(reads, min_px=ID_MIN_PX, min_conf=ID_MIN_CONF, min_group=ID_MIN_GROUP, min_hamming=ID_MIN_HAMMING):
    """Did the tracker glue two vehicles together? reads: [(frame, text, confidence, plate_px)], single-frame readings of
    one track. Suspected when two numbers (the digits of the text, at least six of them) each come back at least
    `min_group` times from plates >= min_px wide with confidence >= min_conf, and differ in at least `min_hamming`
    digits - ordinary misreads differ in one or two. `temporally_separated`: the frames of one group all come before
    the other's, which is what a swap looks like (interleaved groups point at the reader, not the tracker)."""
    groups = defaultdict(list)
    for f, text, conf, px in reads:
        d = digits_of(text)
        if len(d) >= 6 and px >= min_px and conf >= min_conf:
            groups[d].append(f)
    big = sorted(((n, fs) for n, fs in groups.items() if len(fs) >= min_group), key=lambda g: -len(g[1]))
    out = {"suspected": False, "temporally_separated": False,
           "groups": [{"number": n, "reads": len(fs), "frames": [min(fs), max(fs)]} for n, fs in big[:3]]}
    for i in range(len(big)):
        for j in range(i + 1, len(big)):
            if hamming(big[i][0], big[j][0]) >= min_hamming:
                a, b = big[i][1], big[j][1]
                out.update(suspected=True, temporally_separated=max(a) < min(b) or max(b) < min(a),
                           groups=[{"number": big[k][0], "reads": len(big[k][1]),
                                    "frames": [min(big[k][1]), max(big[k][1])]} for k in (i, j)])
                return out
    return out


# ================================================================================================ per-track analysis
def grid_to_source(stack, pts):
    """Grid points -> full-resolution display pixels of the reference frame."""
    ref = stack.regs[0]
    ox, oy = ref.s.crop_xy or (0, 0)       # samples made by hand (tests) have no crop origin
    out = []
    for x, y in np.asarray(pts, np.float64).reshape(-1, 2):
        sx, sy = _apply(ref.T, x, y)
        out.append([round(float(sx + ox), 1), round(float(sy + oy), 1)])
    return out


def analyse_track(samples, ocr, fps, opts=None, enhancer=None):
    """Everything the stage computes for one track. `ocr.read(image_bgr) -> (text|None, confidence)` (a fake in the tests).
    Returns (result dict, images dict: raw, fused, final [, learned])."""
    opts = opts or {}
    samples = sorted(samples, key=lambda s: s.f)
    best = max(samples, key=lambda s: s.score)
    images = {"raw": best.img}
    res = {"n_samples": len(samples), "frames": [samples[0].f, samples[-1].f], "best_plate_px": round(best.px, 1),
           "raw_frame": best.f}
    stack = build_stack(samples, method=opts.get("fusion", "trim"))
    n = len(stack.regs)
    used = sorted(r.s.f for r in stack.regs)
    px = float(np.median([r.s.px for r in stack.regs]))
    fused = stack.fused
    images["fused"] = fused
    final, dinfo = None, {"applied": False}
    box_grid = [v * stack.u for v in stack.regs[0].s.box]
    base = ibp_refine(stack.regs, fused) if (opts.get("sr") == "ibp" and n >= 3) else fused     # optional, off by default
    if n >= 2:
        final, dinfo = choose_deblur(base, stack.regs, fps, opts.get("deblur", "wiener"), stack.u, box_grid)
    final = base if final is None else final
    final_box = box_grid
    quad = find_plate_quad(final, box_grid)
    rect = {"applied": False, "found": quad is not None}
    quad_src = None
    if quad is not None:
        quad_src = grid_to_source(stack, quad)
        rimg, inner = rectify(final, quad)
        if rimg is not None:
            final, final_box, rect["applied"] = rimg, inner, True
            rect["size"] = [rimg.shape[1], rimg.shape[0]]
    images["final"] = final
    # The stack votes by majority: if the best recorded frame was dropped as an outlier, most frames show something else
    # (two vehicles glued into one track, or a neighbour's plate in the crop) and raw and final are different plates.
    res["mixed_vehicles_suspected"] = best.f not in used
    res["stack"] = {"frames_stacked": n, "frames_used": used, "reference_frame": stack.regs[0].s.f, "scale": stack.u,
                    "best_frame_in_stack": best.f in used,
                    "grid": [fused.shape[1], fused.shape[0]],
                    "ecc_mean": round(float(np.mean([r.ecc for r in stack.regs[1:]])), 3) if n > 1 else None,
                    "rejected": [{"frame": s.f, "why": why} for s, why in stack.rejected]}
    res["source_plate_px"] = round(px, 1)
    res["sharpness"] = {"raw": round(sharpness(best.img, best.box), 4), "fused": round(sharpness(fused, box_grid), 4),
                        "final": round(sharpness(final, final_box), 4)}
    res["noise"] = {"raw": round(noise_level(best.img), 2), "fused": round(noise_level(fused), 2),
                    "final": round(noise_level(final), 2)}
    res["deblur"] = {k: v for k, v in dinfo.items() if k != "tried"}
    res["deblur_tried"] = dinfo.get("tried", [])
    res["rectify"] = rect
    res["quad"] = quad_src
    res["quad_frame"] = stack.regs[0].s.f
    if enhancer is not None:
        res["learned"] = enhancer(images, stack)
        if res["learned"].get("image") is not None:
            images["learned"] = res["learned"].pop("image")
    # the reader: indicative only. Single frames feed the id-switch detector; raw / fused / final give the tally.
    singles = [(s.f, *ocr.read(s.img), s.px) for s in samples]
    idsw = detect_id_switch([(f, t, c, p) for f, t, c, p in singles])
    reads = {"raw": ocr_json(ocr, best.img), "fused": ocr_json(ocr, fused), "final": ocr_json(ocr, final)}
    reads["label"] = getattr(ocr, "label", type(ocr).__name__)
    reads["singles_read"] = sum(1 for f, t, c, p in singles if t and c >= anpr.MIN_DIGIT_CONF)
    res["ocr_old"] = reads      # name kept for the readers written before the team's own OCR arrived
    res["ocr"] = reads
    fin = reads["final"]
    if isinstance(ocr, OldModelOCR):
        res["final"] = {"text": fin["text"], "confidence": fin["confidence"],
                        "status": "indicative" if is_read(fin) else "unreadable",
                        "source": "reader on the final image (" + reads["label"] + ")"}
    else:
        # Stacking sometimes hurts (ghosting, a second vehicle in the stack), so the final IMAGE is not always the
        # best one to read: take the most confident of the three reads. Confident reads that disagree on the
        # digits are a conflict to show a human, never a silent pick.
        cands = [(k, reads[k]) for k in ("final", "fused", "raw") if is_read(reads[k])]
        if not cands:
            res["final"] = {"text": None, "confidence": fin["confidence"], "status": "unreadable",
                            "source": "no confident read on raw, fused or final (" + reads["label"] + ")"}
        else:
            k, pick = max(cands, key=lambda kv: kv[1]["confidence"])
            numbers = sorted({"".join(c for c in r["text"] if c.isdigit()) for _, r in cands})
            res["final"] = {"text": pick["text"], "confidence": pick["confidence"],
                            "status": "read" if len(numbers) == 1 else "conflict",
                            "read_from": k, "numbers_seen": numbers,
                            "source": f"most confident of raw/fused/final: the {k} image (" + reads["label"] + ")"}
    res["id_switch_suspected"] = idsw["suspected"]
    res["id_switch"] = idsw
    return res, images


# ================================================================================================ contact sheet
def _label(img, text, y, scale=0.62, color=(255, 255, 255), x=12):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def contact_sheet(tid, cls, res, images, panel_w=520):
    """One picture per track for a human check: best raw crop | fused | final (| learned), all enlarged to the same width,
    and the numbers underneath."""
    def panel(img, title):
        if img is None:
            img = np.full((int(panel_w * 0.5), panel_w, 3), 40, np.uint8)
            _label(img, "n/a", img.shape[0] // 2, 0.8)
        else:
            h = max(8, round(img.shape[0] * panel_w / img.shape[1]))
            img = cv2.resize(img, (panel_w, h), interpolation=cv2.INTER_CUBIC)
        out = cv2.copyMakeBorder(img, 34, 4, 4, 4, cv2.BORDER_CONSTANT, value=(30, 30, 30))
        _label(out, title, 24, 0.6)
        return out
    sh, st = res["sharpness"], res["stack"]
    ps = [panel(images.get("raw"), f"raw best frame ({res['best_plate_px']:.0f}px)"),
          panel(images.get("fused"), f"fused ({st['frames_stacked']} frames)"),
          panel(images.get("final"), "final")]
    if "learned" in images:
        ps.append(panel(images["learned"], "LEARNED (not real pixels)"))
    h = max(p.shape[0] for p in ps)
    row = np.hstack([cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30)) for p in ps])
    W = row.shape[1]
    txt = np.full((120, W, 3), 30, np.uint8)
    d, rc = res["deblur"], res["rectify"]
    _label(txt, f"track {tid} {cls}   samples {res['n_samples']}  stacked {st['frames_stacked']}  rejected {len(st['rejected'])}  "
                f"source plate {res['source_plate_px']:.0f}px  frames {res['frames'][0]}-{res['frames'][1]}", 24)
    _label(txt, f"sharpness raw {sh['raw']:.3f}  fused {sh['fused']:.3f}  final {sh['final']:.3f}   noise raw {res['noise']['raw']:.1f} "
                f"-> final {res['noise']['final']:.1f}", 52)
    bits = []
    bits.append(f"deblur {d['length_px']}px@{d['angle_deg']}deg iso {d['iso_sigma']}" if d.get("applied") and d.get("length_px")
                else (f"deblur iso {d['iso_sigma']}" if d.get("applied") else "no deblur"))
    bits.append("rectified" if rc["applied"] else ("plate corners found, already straight" if rc["found"] else "no plate corners"))
    if res["id_switch_suspected"]:
        bits.append("ID-SWITCH suspected")
    if res.get("mixed_vehicles_suspected"):
        bits.append("BEST FRAME NOT IN STACK: raw and final may be different vehicles")
    _label(txt, "   ".join(bits), 80, 0.6, (80, 200, 255))
    o = res["ocr_old"]
    _label(txt, f"{o['label']}: raw {o['raw']['text'] or '-'} ({o['raw']['confidence']})   final {o['final']['text'] or '-'} ({o['final']['confidence']})",
           108, 0.5, (200, 200, 200))
    return np.vstack([row, txt])


# ================================================================================================ stage
def _opt_bool(v, default):
    return default if v is None else str(v).lower() in ("1", "true", "yes", "on")


def run(cache_dir, opts):
    """Post stage: for every track with harvested samples, stack them into the clearest plate image and write
    plates/plates.json, plates/best/<tid>_{raw,fused,final}.png (lossless; raw = the best recorded frame, untouched) and
    plates/sheets/<tid>.jpg (raw | fused | final side by side).

    opts: ocr=module:Class (default: the OLD character model), models=<dir>, deblur=wiener|rl, fusion=trim|mean|median,
    sr=ibp (add iterative back-projection before the deblur; +0.1-0.2 dB in simulation, not default),
    enhance=classical|learned (learned: extra <tid>_learned.png, never the default), tids=1,2,3, sheets=0|1."""
    from .cache import load_meta, tracks_by_id, track_class
    cache_dir = Path(cache_dir)
    out = cache_dir / NAME
    meta = load_meta(cache_dir)
    fps = meta.get("fps") or 30.0
    tracks = tracks_by_id(cache_dir)
    motorised = {tid: track_class(s) for tid, s in tracks.items() if track_class(s) in MOTORISED}
    only = {int(x) for x in opts.get("tids", "").split(",") if x.strip()} or None
    models = None
    if not opts.get("ocr"):
        models = PlateModels(opts.get("models"))
    ocr = load_ocr(opts.get("ocr"), models)
    enhancer = _load_learned(opts.get("weights")) if opts.get("enhance") == "learned" else None
    sheets = _opt_bool(opts.get("sheets"), True)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    (out / "best").mkdir(parents=True, exist_ok=True)
    results = {}
    t0 = time.time()
    for tid in sorted(motorised):
        if only is not None and tid not in only:
            continue
        samples, cls = load_track_samples(cache_dir, tid)
        if not samples:
            continue
        res, images = analyse_track(samples, ocr, fps, opts, enhancer)
        res["cls"] = cls or motorised[tid]
        res["track_frames"] = [tracks[tid][0][0], tracks[tid][-1][0]]
        if res["id_switch_suspected"]:
            res["id_switch"]["max_box_jump_rel"], res["id_switch"]["jump_frame"] = box_jump(tracks[tid])
        res["images"] = {}
        for k in ("raw", "fused", "final", "learned"):
            if k in images:
                cv2.imwrite(str(out / "best" / f"{tid}_{k}.png"), images[k])
                res["images"][k] = f"{NAME}/best/{tid}_{k}.png"
        res["final"]["image"] = res["images"]["final"]
        if sheets:
            cv2.imwrite(str(out / "sheets" / f"{tid}.jpg"), contact_sheet(tid, res["cls"], res, images), [cv2.IMWRITE_JPEG_QUALITY, 90])
            res["sheet"] = f"{NAME}/sheets/{tid}.jpg"
        results[str(tid)] = res
    (out / "plates.json").write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    summary = summarize(results, len(motorised))
    summary["seconds"] = round(time.time() - t0, 1)
    hv = out / "harvest.json"
    if hv.exists():
        summary["harvest"] = json.loads(hv.read_text())
    summary["disk_bytes"] = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    return summary


def box_jump(samples):
    """Largest frame-to-frame jump of a track's box centre, in box widths, and the frame where it happens. A tracker that
    swaps two vehicles teleports the box; two vehicles that merely share a box, or a detector that reads the neighbour's
    plate, do not. samples: tracks_by_id() value, [(f, t, Obj)]."""
    best, at = 0.0, None
    for (f0, _, a), (f1, _, b) in zip(samples, samples[1:]):
        w = max(b.box[2] - b.box[0], 1.0)
        d = math.hypot((b.box[0] + b.box[2]) / 2 - (a.box[0] + a.box[2]) / 2, (b.box[1] + b.box[3]) / 2 - (a.box[1] + a.box[3]) / 2) / w
        if d > best:
            best, at = d, f1
    return round(best, 2), at


def summarize(results, n_motorised):
    """Counts for the report. The reader tally is the OLD model's, indicative only."""
    def gain(r):
        return r["sharpness"]["final"] / max(r["sharpness"]["raw"], 1e-6)
    stacked = [r for r in results.values() if r["stack"]["frames_stacked"] >= 2]
    gains = [gain(r) for r in stacked]
    raw_read = {t for t, r in results.items() if is_read(r["ocr_old"]["raw"])}
    fin_read = {t for t, r in results.items() if is_read(r["ocr_old"]["final"])}
    return {"tracks_motorised": n_motorised, "tracks_with_samples": len(results), "tracks_stacked": len(stacked),
            "frames_stacked_median": float(np.median([r["stack"]["frames_stacked"] for r in stacked])) if stacked else 0,
            "sharpness_gain_median": round(float(np.median(gains)), 3) if gains else None,
            "deblur_applied": sorted(t for t, r in results.items() if r["deblur"].get("applied")),
            "rectified": sorted(t for t, r in results.items() if r["rectify"]["applied"]),
            "quad_found": sum(1 for r in results.values() if r["rectify"]["found"]),
            "old_model_reads": {"raw": len(raw_read), "final": len(fin_read), "either": len(raw_read | fin_read),
                                "only_raw": sorted(raw_read - fin_read), "only_final": sorted(fin_read - raw_read)},
            "id_switch_suspected": sorted(t for t, r in results.items() if r["id_switch_suspected"]),
            "mixed_vehicles_suspected": sorted(t for t, r in results.items() if r.get("mixed_vehicles_suspected"))}


LEARNED_WEIGHTS_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"


def edge_change(before, after_small):
    """How much a learned enhancer changed the SHAPES, not just the sharpness: edges of `after_small` (the enhanced
    image shrunk back to the size of `before`) that have no edge of `before` within 2 px ('invented'), and edges of
    `before` with none in the enhanced image ('lost'). Both are shares of the respective edge pixels."""
    def edges(img):
        g = cv2.GaussianBlur(_gray(img).astype(np.uint8), (0, 0), 1.0)
        hi = max(20.0, float(np.percentile(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2, 90)) ** 0.5 / 4)
        return cv2.Canny(g, hi / 2, hi) > 0
    eb, ea = edges(before), edges(after_small)
    near = lambda e: cv2.dilate(e.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    invented = float((ea & ~near(eb)).sum() / max(ea.sum(), 1))
    lost = float((eb & ~near(ea)).sum() / max(eb.sum(), 1))
    return invented, lost


class LearnedEnhancer:
    """OPTIONAL pretrained 4x super-resolution (Real-ESRGAN x4plus, a generic photo model; no training, no plate
    data). It makes plausible detail, which is NOT recorded detail: its result is saved as <tid>_learned.png only and
    never replaces the stacked image. Needs torch and the weights file (downloaded once from LEARNED_WEIGHTS_URL, or
    given with opts weights=<path> / env PLATES_LEARNED_WEIGHTS). Raises at construction if either is missing, so the
    default path never depends on it."""

    label = "Real-ESRGAN x4plus (pretrained, generic: invents plausible detail)"

    def __init__(self, weights=None):
        import os
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        self.torch = torch

        class RDB(nn.Module):
            def __init__(self, nf=64, gc=32):
                super().__init__()
                self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
                self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
                self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
                self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
                self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
                self.act = nn.LeakyReLU(0.2, inplace=True)

            def forward(self, x):
                x1 = self.act(self.conv1(x))
                x2 = self.act(self.conv2(torch.cat((x, x1), 1)))
                x3 = self.act(self.conv3(torch.cat((x, x1, x2), 1)))
                x4 = self.act(self.conv4(torch.cat((x, x1, x2, x3), 1)))
                return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x

        class RRDB(nn.Module):
            def __init__(self, nf, gc):
                super().__init__()
                self.rdb1, self.rdb2, self.rdb3 = RDB(nf, gc), RDB(nf, gc), RDB(nf, gc)

            def forward(self, x):
                return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x

        class Net(nn.Module):
            def __init__(self, nf=64, nb=23, gc=32):
                super().__init__()
                self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
                self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
                self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
                self.conv_up1, self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1), nn.Conv2d(nf, nf, 3, 1, 1)
                self.conv_hr, self.conv_last = nn.Conv2d(nf, nf, 3, 1, 1), nn.Conv2d(nf, 3, 3, 1, 1)
                self.act = nn.LeakyReLU(0.2, inplace=True)

            def forward(self, x):
                f = self.conv_first(x)
                f = f + self.conv_body(self.body(f))
                f = self.act(self.conv_up1(F.interpolate(f, scale_factor=2, mode="nearest")))
                f = self.act(self.conv_up2(F.interpolate(f, scale_factor=2, mode="nearest")))
                return self.conv_last(self.act(self.conv_hr(f)))

        path = weights or os.environ.get("PLATES_LEARNED_WEIGHTS")
        if not path:
            path = str(Path(torch.hub.get_dir()) / "checkpoints" / "RealESRGAN_x4plus.pth")
            if not Path(path).exists():
                torch.hub.download_url_to_file(LEARNED_WEIGHTS_URL, path)
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.net = Net()
        self.net.load_state_dict(sd.get("params_ema", sd.get("params", sd)), strict=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net.eval().to(self.device)

    def __call__(self, images, stack):
        """-> {"model", "image" (4x the stacked image, uint8), "invented_edges", "lost_edges"}."""
        torch = self.torch
        fused = images["fused"]
        x = torch.from_numpy(cv2.cvtColor(fused, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(self.device)
        with torch.no_grad():
            y = self.net(x).clamp(0, 1)[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        out = cv2.cvtColor(y, cv2.COLOR_RGB2BGR)
        small = cv2.resize(out, (fused.shape[1], fused.shape[0]), interpolation=cv2.INTER_AREA)
        inv, lost = edge_change(fused, small)
        return {"model": self.label, "image": out, "scale_vs_stack": 4, "invented_edges": round(inv, 3),
                "lost_edges": round(lost, 3)}


def _load_learned(weights=None):
    """The optional learned enhancer (see LearnedEnhancer); raises if torch or the weights are unavailable."""
    return LearnedEnhancer(weights)
