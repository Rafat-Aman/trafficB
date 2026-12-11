"""Harvest plug-in for the corridor cameras: stabilisation, vehicle crops and a browser copy, in the detection pass.

Used by `tools/corridor.py harvest` next to the field test's PlateHarvester, so each video is decoded ONCE on the GPU
pod (surveillance/fieldtest/harvest.py: consumer protocol, full-resolution frames in display orientation).

Writes <cache>/corridor/:
    stab.jsonl         one line per anchor frame (every STAB_EVERY processed frames): the homography that carries the
                       frame onto the recording's reference view, in WORK pixels (surveillance/corridor/stabilize.py)
    ref.png            the reference view that was used (grey, work size): the calibration is made on it
    background.jpg     the median of BG_SAMPLES frames warped onto the reference view: the road without traffic
    crops/<tid>/<f>.jpg  up to CROP_K crops per vehicle track, the clearest and most complete views, spread in time
    crops/index.jsonl  one line per kept crop: tid, f, box (full-res px), score, sharpness, file
    proxy.mp4          H.264 copy at work size, EVERY processed frame in order (frame n of the copy = file frame
                       f0 + n * step), a keyframe every half second so a browser can seek it precisely
    corridor.json      what ran: sizes, counts, timings, errors

Heavy work runs in worker threads (OpenCV and the encoder release the GIL), so the harvesting thread only resizes the
frame once (shared by the stabiliser and the copy) and cuts the few crops worth keeping.
"""

import json
import os
import queue
import shutil
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from . import stabilize as S

NAME = "corridor"
STAB_EVERY = 3            # processed frames between stabilisation anchors (10 per second at 30 fps)
CROP_K = 6                # crops kept per track
CROP_SIDE = 320           # long side of a stored crop (the ReID network looks at 320 x 320)
CROP_EVERY = 2            # a track's box is considered every 2nd processed frame
CROP_MIN_SIDE = 40        # full-res px: a smaller box carries too little for re-identification
CROP_GAP_S = 0.25         # kept crops of one track are at least this far apart in time (else the better one stays)
TRACK_GONE_S = 2.0        # a track unseen this long is finished: its crops are written and freed
NO_CROP = {"Pedestrian"}
BG_SAMPLES = 40           # frames in the background median
PROXY_CRF = 30
PROXY_GOP_S = 0.5


def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _overlap(i, boxes):
    """Largest share of box i covered by another box of the same frame."""
    x1, y1, x2, y2 = boxes[i]
    area = max(1.0, (x2 - x1) * (y2 - y1))
    best = 0.0
    for j, (a, b, c, d) in enumerate(boxes):
        if j == i:
            continue
        w, h = min(x2, c) - max(x1, a), min(y2, d) - max(y1, b)
        if w > 0 and h > 0:
            best = max(best, w * h / area)
    return best


class CorridorHarvester:
    name = NAME

    def __init__(self, ref_dir=None, proxy=True, crops=True, stab=True):
        ref_dir = ref_dir or os.environ.get("CORRIDOR_REF_DIR")
        self.ref_dir = Path(ref_dir) if ref_dir else None
        self.want = {"proxy": proxy, "crops": crops, "stab": stab}
        self.errors = []

    # ------------------------------------------------------------------------------------------------- lifecycle
    def start(self, meta, out_dir):
        self.t0 = time.time()
        self.meta = meta
        self.out = Path(out_dir) / NAME
        self.out.mkdir(parents=True, exist_ok=True)
        self.W, self.H = int(meta["width"]), int(meta["height"])
        self.sw, self.sh, self.scale = S.work_size(self.W, self.H)
        self.step = int(meta.get("step", 1))
        self.fps = float(meta["fps"]) / self.step
        self.stem = Path(meta["video"]).stem
        self.n = 0
        self.f0 = None
        self.counts = Counter()

        self.ref = None
        if self.ref_dir is not None:
            p = self.ref_dir / f"{self.stem}.png"
            if p.exists():
                ref = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if ref is not None and ref.shape == (self.sh, self.sw):
                    self.ref = ref
                else:
                    self._err("start", f"reference {p} has shape {None if ref is None else ref.shape}, "
                                       f"expected {(self.sh, self.sw)}: the first frame is used instead")
            else:
                print(f"[corridor] no reference {p}: the first processed frame becomes the reference")

        n_proc = max(1, (int(meta.get("n_frames", 0)) - int(meta.get("f0", 0))) // self.step)
        self.bg_every = max(1, n_proc // BG_SAMPLES)
        self.bg = []

        self.threads = []
        if self.want["stab"]:
            self.stab_q = queue.Queue(maxsize=16)
            self._thread(self._stab_loop, "stab")
        if self.want["proxy"]:
            self._start_proxy()
        if self.want["crops"]:
            (self.out / "crops").mkdir(exist_ok=True)
            self.tracks = {}
            self.last_sweep = -1e9
            self.crop_q = queue.Queue(maxsize=512)
            self.crop_index = open(self.out / "crops" / "index.jsonl", "w")
            self._thread(self._crop_loop, "crops")

    def on_frame(self, frame, f, t, objs):
        if self.f0 is None:
            self.f0 = int(f)
        small = S.to_work(frame, (self.sw, self.sh))
        if self.want["proxy"] and self.proc is not None:
            self.proxy_q.put(small)                       # blocks if the encoder lags: the copy must not skip frames
        if self.want["stab"] and self.n % STAB_EVERY == 0:
            boxes = [tuple(v * self.scale for v in o.box) for o in objs]
            try:
                self.stab_q.put((int(f), small, boxes), timeout=2.0)
            except queue.Full:
                self.counts["stab_dropped"] += 1
        if self.want["crops"]:
            self._crops(frame, int(f), float(t), objs)
        self.n += 1

    def finish(self):
        if self.want["crops"]:
            for tid in list(self.tracks):
                self._flush(tid)
            self.crop_q.put(None)
        if self.want["stab"]:
            self.stab_q.put(None)
        if self.want["proxy"] and self.proc is not None:
            self.proxy_q.put(None)
        for th in self.threads:
            th.join()
        if self.want["proxy"] and self.proc is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            rc = self.proc.wait(timeout=1800)
            if rc != 0:
                self._err("proxy", f"ffmpeg exited {rc}: {self.proc_log.read_text()[-600:] if self.proc_log.exists() else ''}")
            (self.out / "proxy.json").write_text(json.dumps({
                "file": "proxy.mp4", "fps": self.fps, "f0": self.f0, "step": self.step, "frames": self.n,
                "size": [self.sw + self.sw % 2, self.sh + self.sh % 2], "scale": self.scale}, indent=1) + "\n")
        if self.want["crops"]:
            self.crop_index.close()
        if self.want["stab"] and self.bg:
            self._write_background()
        summary = {"video": self.meta["video"], "work_size": [self.sw, self.sh], "scale": self.scale,
                   "step": self.step, "processed": self.n, "f0": self.f0, "seconds": round(time.time() - self.t0, 1),
                   "counts": dict(self.counts), "errors": self.errors,
                   "stab_every": STAB_EVERY, "crop_k": CROP_K, "crop_side": CROP_SIDE}
        (self.out / "corridor.json").write_text(json.dumps(summary, indent=1) + "\n")
        if self.errors:
            raise RuntimeError(f"corridor consumer: {len(self.errors)} error(s), first: {self.errors[0]}")

    # -------------------------------------------------------------------------------------------------- helpers
    def _err(self, where, msg):
        self.errors.append(f"{where}: {msg}")
        print(f"[corridor] ERROR {where}: {msg}")

    def _thread(self, fn, name):
        def run():
            try:
                fn()
            except Exception as e:      # recorded; finish() raises so the harness lists it
                import traceback
                self._err(name, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
        th = threading.Thread(target=run, name=f"corridor-{name}", daemon=True)
        th.start()
        self.threads.append(th)

    # ---------------------------------------------------------------------------------------------- stabiliser
    def _stab_loop(self):
        st = None
        with open(self.out / "stab.jsonl", "w") as fh:
            while True:
                item = self.stab_q.get()
                if item is None:
                    break
                f, small, boxes = item
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if st is None:
                    if self.ref is None:
                        self.ref = gray
                        st = S.Stabilizer(gray, boxes)
                    else:
                        st = S.Stabilizer(self.ref)
                    cv2.imwrite(str(self.out / "ref.png"), self.ref)
                rec = st.update(f, gray, boxes)
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self.counts["stab_" + ("none" if rec["via"] == "none" else "ref" if rec["via"] == "ref" else "key")] += 1
                k = self.counts["stab_anchors"]
                self.counts["stab_anchors"] += 1
                if rec["H"] is not None and k % max(1, self.bg_every // STAB_EVERY) == 0 and len(self.bg) < 2 * BG_SAMPLES:
                    H = np.asarray(rec["H"], np.float64).reshape(3, 3)
                    self.bg.append(cv2.warpPerspective(small, H, (self.sw, self.sh), flags=cv2.INTER_LINEAR,
                                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0))

    def _write_background(self):
        stack = np.stack(self.bg[-2 * BG_SAMPLES:])                 # n x h x w x 3, uint8
        out = np.empty(stack.shape[1:], np.uint8)
        for y in range(0, out.shape[0], 64):                       # in strips: a float copy of all of it is ~1 GB
            out[y:y + 64] = np.median(stack[:, y:y + 64], axis=0).astype(np.uint8)
        cv2.imwrite(str(self.out / "background.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 93])

    # ---------------------------------------------------------------------------------------------- browser copy
    def _start_proxy(self):
        self.proc = None
        exe = _ffmpeg()
        if exe is None:
            self._err("proxy", "no ffmpeg: the browser copy is skipped")
            return
        gop = max(1, int(round(self.fps * PROXY_GOP_S)))
        self.proc_log = self.out / "proxy_ffmpeg.log"
        cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{self.sw}x{self.sh}", "-r", f"{self.fps:.6f}", "-i", "-", "-an",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
               "-crf", str(PROXY_CRF), "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "4", str(self.out / "proxy.mp4")]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=open(self.proc_log, "w"))
        self.proxy_q = queue.Queue(maxsize=32)
        self._thread(self._proxy_loop, "proxy")

    def _proxy_loop(self):
        broken = False
        while True:
            item = self.proxy_q.get()
            if item is None:
                break
            if broken:
                continue
            try:
                self.proc.stdin.write(memoryview(np.ascontiguousarray(item)))
                self.counts["proxy_frames"] += 1
            except (BrokenPipeError, OSError) as e:
                broken = True
                self._err("proxy", f"encoder pipe closed after {self.counts['proxy_frames']} frames: {e}")

    # --------------------------------------------------------------------------------------------------- crops
    def _crops(self, frame, f, t, objs):
        boxes = [o.box for o in objs]
        H, W = frame.shape[:2]
        for i, o in enumerate(objs):
            tr = self.tracks.get(o.tid)
            if tr is None:
                tr = self.tracks[o.tid] = {"cls": Counter(), "first": f, "last_t": t, "seen": -10, "kept": []}
            tr["last_t"] = t
            tr["cls"][o.cls] += 1
            if o.cls in NO_CROP or self.n - tr["seen"] < CROP_EVERY:
                continue
            x1, y1, x2, y2 = o.box
            w, h = x2 - x1, y2 - y1
            if w < CROP_MIN_SIDE or h < CROP_MIN_SIDE:
                continue
            tr["seen"] = self.n
            edge = x1 <= 2 or y1 <= 2 or x2 >= W - 3 or y2 >= H - 3
            size = min(w * h, (1.5 * CROP_SIDE) ** 2) ** 0.5
            score = size * (0.25 if edge else 1.0) * (1.0 - min(0.9, _overlap(i, boxes))) * (0.5 + 0.5 * o.conf)
            kept = tr["kept"]
            near = [k for k in kept if abs(k[4] - t) < CROP_GAP_S]
            if near and score <= max(k[0] for k in near):
                continue
            if not near and len(kept) >= CROP_K and score <= min(k[0] for k in kept):
                continue
            a, b = max(0, int(x1)), max(0, int(y1))
            c, d = min(W, int(np.ceil(x2))), min(H, int(np.ceil(y2)))
            if c - a < 8 or d - b < 8:
                continue
            crop = frame[b:d, a:c]
            s = min(1.0, CROP_SIDE / float(max(c - a, d - b)))
            crop = cv2.resize(crop, (max(1, int(round((c - a) * s))), max(1, int(round((d - b) * s)))),
                              interpolation=cv2.INTER_AREA) if s < 1.0 else crop.copy()
            for k in near:
                kept.remove(k)
            kept.append((score, f, (round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)), crop, t))
            if len(kept) > CROP_K:
                kept.remove(min(kept, key=lambda k: k[0]))
        if t - self.last_sweep >= 1.0:
            self.last_sweep = t
            for tid in [tid for tid, tr in self.tracks.items() if t - tr["last_t"] > TRACK_GONE_S]:
                self._flush(tid)

    def _flush(self, tid):
        tr = self.tracks.pop(tid, None)
        if tr and tr["kept"]:
            self.crop_q.put((tid, tr["kept"]))

    def _crop_loop(self):
        while True:
            item = self.crop_q.get()
            if item is None:
                break
            tid, kept = item
            d = self.out / "crops" / str(tid)
            d.mkdir(exist_ok=True)
            for score, f, box, crop, _t in sorted(kept, key=lambda k: -k[0]):
                g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                g = cv2.resize(g, (128, max(1, int(round(128 * g.shape[0] / g.shape[1])))), interpolation=cv2.INTER_AREA)
                sharp = float(cv2.Laplacian(g, cv2.CV_32F).var())
                name = f"{f}.jpg"
                cv2.imwrite(str(d / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                self.crop_index.write(json.dumps({"tid": int(tid), "f": int(f), "box": box, "score": round(score, 2),
                                                  "sharp": round(sharp, 1), "file": f"{tid}/{name}"},
                                                 separators=(",", ":")) + "\n")
                self.counts["crops"] += 1
            self.counts["crop_tracks"] += 1
