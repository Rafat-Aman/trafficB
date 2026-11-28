"""Render stage: the annotated video, plus an evidence still and a short clip for every flagged violation.

WHY. Nobody can judge a lane rule from a number. The annotated video shows what the machine saw (lane lines, arrows, every
track, indicator badges, each violation with its path); the stills and clips let a person decide whether ONE event is real.

ONE DECODE PASS does everything: the 8K frame is shrunk once for the annotated video and, while an event's window is open,
cropped from the FULL-resolution frame for its clip (and its still at the event frame). No extra seeks, no third pass.
`opts["only"] = "events"` skips the annotated video and decodes only the windows around events (one seek per group of
nearby events; windows closer than MERGE_GAP_SEC share a seek).

Every input is optional (background motion, roadmarks, roadrules lanes, rules events, plates, indicators): a missing one is
listed in the summary and its layer is simply not drawn. A layer that raises while drawing is switched off after
LAYER_ERRORS tries and reported; the pass goes on.

Geometry. Lane lines, markings and lanes live in VIEW REFERENCE pixels. background's motion matrix M takes a frame's pixels
to reference pixels, so reference -> frame is the INVERSE of M; with the frame -> canvas scale it is one 2x3 matrix per frame
(`ref_to_canvas`). A frame whose view is -1 (camera moving) shows no markings and a "camera moving" tag.

opts (strings): video=<path> (else meta.json's), long_side=1920, start=, stop= (file frames, stop exclusive), step=k (render
every k-th processed frame of the annotated video), only=events, annotated=0, events=0, max_events=N, encoder=
libx264|h264_nvenc, clip_side=1280, pre=3, post=3 (clip seconds), roadmarks=<path> (hand-made fixture).
Outputs: render/annotated.mp4, render/events/<code>_<tid>_f<f>.jpg|.mp4, render/index.json (what was made, for the report).
"""

import bisect
import json
import math
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from . import resources
from .cache import iter_frames, load_meta

LONG_SIDE = 1920          # annotated video long side: legible text and thin paint at a size every laptop plays
CLIP_PRE_S, CLIP_POST_S = 3.0, 3.0      # evidence clip: seconds before / after the event (brief)
HILITE_PRE_S, HILITE_POST_S = 1.5, 4.0  # annotated video: how long the offender stays highlighted around its event
PATH_S = 4.0              # seconds of the offender's path drawn either side of the event
RECENT_EVENTS = 5         # lines in the running list of the latest events
CLIP_SIDE = 1280          # clip long side: lamps ~9 % of a car's width stay >= 30 px
CLIP_ZOOM_OUT = 3.0       # clip crop width = this x the vehicle's box width: vehicle, its neighbours and the lines around it
CLIP_MIN_CROP = 800       # px of full resolution: a distant bike is not blown up to mush
CLIP_ASPECT = 4 / 3       # crop width / height
STILL_CONTEXT = 1.6       # the still shows this much more than the clip (full lane context)
STILL_SIDE = 1600
SMOOTH_S = 1.0            # clip centre follows the vehicle through a moving average of this length (no jitter)
MERGE_GAP_SEC = 4.0       # event windows closer than this share one decode segment
MIN_LABEL_W = 22          # px: boxes narrower than this get no text label
MIN_THUMB_W = 90          # px: plate thumbnails only beside boxes at least this wide
LAYER_ERRORS = 5          # a drawing layer that raised this many times is switched off
NVENC_CQ, X264_CRF = 25, 23
CODE_BGR = {"V5": (200, 0, 255), "V12": (0, 128, 255), "V13": (255, 100, 0),
            "V4": (180, 190, 20), "V6": (200, 60, 110)}       # V4 wrong-way: teal; V6 no helmet: violet (apart from the line colours)
SOLID_BGR, DASH_BGR, UNK_BGR = (40, 40, 235), (60, 200, 60), (170, 170, 170)
ARROW_BGR, OTHER_MARK_BGR, BADGE_BGR, HIGHLIGHT_LINE_BGR = (255, 255, 0), (0, 200, 255), (0, 255, 255), (0, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ============================================================ geometry (pure, tested)

def invert_affine(M):
    """Inverse of a 2x3 affine (frame -> reference becomes reference -> frame)."""
    return cv2.invertAffineTransform(np.asarray(M, np.float64).reshape(2, 3))


def compose(A, B):
    """2x3 affine applying B first, then A."""
    A, B = np.asarray(A, np.float64).reshape(2, 3), np.asarray(B, np.float64).reshape(2, 3)
    return np.hstack([A[:, :2] @ B[:, :2], (A[:, :2] @ B[:, 2] + A[:, 2])[:, None]])


def ref_to_canvas(M_frame_to_ref, A_frame_to_canvas):
    """Reference pixels -> canvas pixels for one frame."""
    return compose(A_frame_to_canvas, invert_affine(M_frame_to_ref))


def apply_affine(M, pts):
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    return p @ M[:, :2].T + M[:, 2]


def scale_matrix(k, tx=0.0, ty=0.0):
    return np.array([[k, 0.0, tx], [0.0, k, ty]], np.float64)


def event_window(ev_f, fps, pre, post):
    """First and last file frame of an event's clip window (inclusive)."""
    return int(ev_f - round(pre * fps)), int(ev_f + round(post * fps))


def window_frames(ev_f, fps, pre, post, f0, f1, step):
    """The processed frames (f0, f0 + step, ... up to f1) inside the event's window: what the pass will offer."""
    lo, hi = event_window(ev_f, fps, pre, post)
    first = f0 + max(0, -(-(lo - f0) // step)) * step
    return list(range(first, min(hi, f1) + 1, step))


def merge_segments(windows, f0, f1, step, gap_frames):
    """Decode segments [a, b) on the processed grid covering all windows; windows closer than gap_frames are joined."""
    segs = []
    for lo, hi in sorted(windows):
        a = f0 + max(0, -(-(lo - f0) // step)) * step
        b = min(hi, f1) + 1
        if b <= a:
            continue
        if segs and a - segs[-1][1] <= gap_frames:
            segs[-1][1] = max(segs[-1][1], b)
        else:
            segs.append([a, b])
    return [(a, b) for a, b in segs]


def clip_crop(centre, crop_w, crop_h, W, H):
    """Integer crop rectangle (x0, y0, w, h) of size crop_w x crop_h around `centre`, slid inside the frame."""
    w, h = min(int(crop_w), W), min(int(crop_h), H)
    x0 = int(round(min(max(centre[0] - w / 2, 0), W - w)))
    y0 = int(round(min(max(centre[1] - h / 2, 0), H - h)))
    return x0, y0, w, h


def snapped_size(w, h, side):
    """Even output size with long side <= `side` (x264 needs even dimensions), scale factor."""
    k = side / max(w, h)
    return max(2, int(w * k) // 2 * 2), max(2, int(h * k) // 2 * 2), k


# ============================================================ encoders

def have_ffmpeg():
    return bool(shutil.which("ffmpeg"))


def probe_encoder(name):
    """True when `ffmpeg -c:v name` really encodes a few frames here (listing an encoder proves nothing: a box without a
    GPU lists h264_nvenc too)."""
    if not have_ffmpeg():
        return False
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x144:r=5:d=0.6", "-c:v", name,
                            "-pix_fmt", "yuv420p", "-f", "null", "-"], capture_output=True, timeout=60)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def pick_encoder(forced=None):
    """'h264_nvenc' when it works, else 'libx264', else 'cv2' (OpenCV's mp4v: plays in players, not in every browser)."""
    if forced:
        return forced
    for name in ("h264_nvenc", "libx264"):
        if probe_encoder(name):
            return name
    return "cv2"


class Encoder:
    """Raw BGR frames -> H.264 yuv420p mp4 with faststart, through an ffmpeg pipe (written to <name>.part, renamed when
    ffmpeg exits cleanly). threaded: a writer thread overlaps encoding with the next frame's drawing."""

    def __init__(self, path, size, fps, codec, threaded=False, threads=2):
        self.path = Path(path)
        self.tmp = self.path.with_name(self.path.name + ".part")
        self.size, self.n, self.error, self.codec = size, 0, None, codec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fr = Fraction(fps).limit_denominator(1001)
        self.cv = None
        self.proc = None
        if codec == "cv2":
            self.cv = cv2.VideoWriter(str(self.tmp.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
            return
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
               "-r", f"{fr.numerator}/{fr.denominator}", "-i", "-", "-an",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709",
               "-color_trc", "bt709"]
        if codec == "h264_nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", str(NVENC_CQ), "-b:v", "0"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(X264_CRF), "-threads", str(threads)]
        cmd += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(self.tmp)]
        self.err = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.err)
        self.q = queue.Queue(maxsize=6) if threaded else None
        self.th = None
        if threaded:
            self.th = threading.Thread(target=self._drain, daemon=True)
            self.th.start()

    def _put(self, frame):
        if self.error:
            return
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).data)
        except (BrokenPipeError, OSError, ValueError) as e:
            self.error = f"ffmpeg pipe closed: {type(e).__name__}"

    def _drain(self):
        while True:
            fr = self.q.get()
            if fr is None:
                return
            self._put(fr)

    def write(self, frame):
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            raise ValueError(f"frame {frame.shape[1]}x{frame.shape[0]} for a {self.size[0]}x{self.size[1]} encoder")
        self.n += 1
        if self.cv is not None:
            self.cv.write(frame)
        elif self.q is not None:
            self.q.put(frame)
        else:
            self._put(frame)

    def close(self):
        """Finish the file; returns True when it is complete."""
        if self.cv is not None:
            self.cv.release()
            src = self.tmp.with_suffix(".mp4")
            if self.n and src.is_file():
                src.replace(self.path)
                return True
            return False
        if self.q is not None:
            self.q.put(None)
            self.th.join()
        try:
            self.proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        rc = self.proc.wait()
        self.err.seek(0)
        msg = self.err.read().decode(errors="replace").strip()
        self.err.close()
        if rc != 0 or self.error or not self.n:
            self.error = self.error or (f"ffmpeg exit {rc}: {msg[-300:]}" if rc else "no frames written")
            self.tmp.unlink(missing_ok=True)
            return False
        self.tmp.replace(self.path)
        return True


# ============================================================ what is drawn: inputs, loaded defensively

def _json(path, notes, what):
    p = Path(path)
    if not p.is_file():
        notes.append(f"{what}: {p.name} does not exist")
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError) as e:
        notes.append(f"{what}: {p.name} cannot be read ({type(e).__name__})")
        return None


def _poly_anchor(poly, W, H, cell=16):
    """A label point for a lane polygon (reference px): in the part that is inside the picture, near its far (top) end."""
    poly = np.asarray(poly, np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return (float(poly[0, 0]), float(poly[0, 1])) if len(poly) else (0.0, 0.0)
    m = np.zeros((H // cell + 2, W // cell + 2), np.uint8)
    cv2.fillPoly(m, [np.round(poly / cell).astype(np.int32)], 1)
    ys, xs = np.nonzero(m[:H // cell, :W // cell])
    if len(ys) == 0:
        return float(poly[:, 0].mean()), float(poly[:, 1].mean())
    y = np.percentile(ys, 18)
    band = xs[np.abs(ys - y) <= max(1.0, 0.05 * (ys.max() - ys.min() + 1))]
    return float(band.mean() if len(band) else xs.mean()) * cell, float(y) * cell


class ViewMarks:
    def __init__(self, vid):
        self.id, self.lines, self.markings, self.lanes = vid, [], [], []


def load_marks(cache_dir, opts, W, H, notes):
    """{view id: ViewMarks}. Lines and markings from roadmarks.json (or opts["roadmarks"]); lane purposes from
    roadrules/lanes.json when it exists (the refined `allowed`), else from roadmarks.json's own lanes."""
    cache_dir = Path(cache_dir)
    rm = _json(opts.get("roadmarks") or cache_dir / "roadmarks" / "roadmarks.json", notes, "road markings")
    rl = _json(cache_dir / "roadrules" / "lanes.json", notes, "lane purposes (roadrules)")
    # Draw only what the rules use (2026-11-17: the full video 2 was unreadable under kerb zig-zags, vehicle ghosts
    # and dozens of 'unknown' blobs). Lines the rules stage dropped are not drawn; 'unknown' markings are not drawn;
    # in a view where lanes cite their arrows, only those arrows are drawn. The roadmarks overlays keep everything.
    sr = _json(cache_dir / "stage_rules.json", [], "rules summary") if not opts.get("roadmarks") else None
    dropped = {int(k): set(v) for k, v in ((sr or {}).get("lines_dropped") or {}).items()}
    cited = {}
    for v in (rl or {}).get("views", []):
        for ln in v.get("lanes", []):
            ev = ln.get("evidence")
            ids = ev if isinstance(ev, list) else ((ev or {}).get("arrow", {}) or {}).get("markings", []) if isinstance(ev, dict) else []
            cited.setdefault(int(v["id"]), set()).update(i for i in ids if isinstance(i, str))
    views = {}
    for v in (rm or {}).get("views", []):
        vid = int(v["id"])
        vm = views.setdefault(vid, ViewMarks(vid))
        for ln in v.get("lines", []):
            pts = np.asarray(ln.get("points") or [], np.float64).reshape(-1, 2)
            if len(pts) < 2 or ln.get("id") in dropped.get(vid, ()):
                continue
            segs = [(s.get("type", "unknown"), int(s.get("i0", 0)), int(s.get("i1", len(pts) - 1))) for s in ln.get("segments") or []]
            vm.lines.append({"id": ln.get("id", "?"), "pts": pts, "segs": segs or [("unknown", 0, len(pts) - 1)]})
        for m in v.get("markings", []):
            is_cited = m.get("id") in cited.get(vid, ())
            if m.get("kind", "unknown") == "unknown" and not is_cited:
                continue
            # with roadrules output, only the arrows that set a lane's rule are drawn (no stop lines either: no rule
            # uses them, and the stop-bar search also fires on vehicle stripes over ghost background)
            if rl and not is_cited:
                continue
            poly = np.asarray(m.get("polygon") or [], np.float64).reshape(-1, 2)
            if len(poly) >= 3:
                # a cited 'unknown' was re-read by roadrules (arrow-shaped, along the lane direction): show it as an arrow
                kind, arrow = (m.get("kind", "unknown"), m.get("arrow")) if m.get("kind") != "unknown" else ("arrow", "straight")
                vm.markings.append({"id": m.get("id", "?"), "kind": kind, "arrow": arrow,
                                    "poly": poly, "conf": m.get("confidence") or 0.5})
        for ln in v.get("lanes", []):
            vm.lanes.append(dict(ln))
    if rl:
        # roadrules REBUILDS the lanes (completed tiling, its own LN numbering): where it has lanes for a view they
        # replace roadmarks' lanes wholesale. Merging by id mixed two numberings (2026-11-17: video 2's "LN2" label
        # landed on the verge, on roadmarks' kerb sliver, while roadrules' LN2 is the lane left of the dashed line).
        for v in rl.get("views", []):
            vm = views.setdefault(int(v["id"]), ViewMarks(int(v["id"])))
            if v.get("lanes"):
                vm.lanes = [dict(ln) for ln in v["lanes"]]
    for vm in views.values():
        for ln in vm.lanes:
            poly = np.asarray(ln.get("polygon") or [], np.float64).reshape(-1, 2)
            ln["poly"] = poly
            ln["anchor"] = _poly_anchor(poly, W, H) if len(poly) else None
    return views


class Plates:
    """Plate thumbnails (best image per track) and the old model's text, from plates/plates.json."""

    def __init__(self, cache_dir, notes):
        self.dir = Path(cache_dir)
        self.doc = _json(self.dir / "plates" / "plates.json", notes, "plates") or {}
        self.cache = {}

    def text(self, tid):
        fin = (self.doc.get(str(tid)) or {}).get("final") or {}
        return fin.get("text") if fin.get("status") != "unreadable" else None

    def image(self, tid, height):
        h = int(round(height / 4) * 4)
        key = (tid, h)
        if key not in self.cache:
            img = None
            imgs = (self.doc.get(str(tid)) or {}).get("images") or {}
            rel = imgs.get("final") or imgs.get("fused") or imgs.get("raw") or f"plates/best/{tid}_final.png"
            p = self.dir / rel
            if p.is_file():
                src = cv2.imread(str(p))
                if src is not None and src.size:
                    w = max(8, int(src.shape[1] * h / src.shape[0]))
                    img = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA if src.shape[0] > h else cv2.INTER_CUBIC)
            self.cache[key] = img
        return self.cache[key]


def load_indicators(cache_dir, notes):
    """{tid: {"spans": [(t0, t1, side)], "facing": "front"|"rear"|None}} from indicators/summary.json."""
    doc = _json(Path(cache_dir) / "indicators" / "summary.json", notes, "indicators")
    out = {}
    for tid, s in ((doc or {}).get("tracks") or {}).items():
        spans = [(float(sp["t0"]), float(sp["t1"]), sp.get("side")) for sp in s.get("spans") or [] if "t0" in sp and "t1" in sp]
        if spans:
            out[int(tid)] = {"spans": spans, "facing": s.get("facing")}
    return out


def badge_side(side, facing):
    """Image side ('left'/'right'/'both') a blinking lamp is on. rules' sides are the VEHICLE's own: seen from the front,
    the vehicle's left is the picture's right."""
    if side == "hazard":
        return "both"
    if side in ("image_left", "image_right"):
        return side[6:]
    if side in ("left", "right"):
        return ("right" if side == "left" else "left") if facing == "front" else side
    return None


class Cam:
    """frame -> (view id, 2x3 frame->reference matrix) from background's Motion; identity in one assumed view without it."""

    def __init__(self, motion, default_view=0):
        self.motion, self.default_view = motion, default_view
        self.eye = np.array([[1.0, 0, 0], [0, 1.0, 0]])

    def get(self, f):
        if self.motion is None:
            return self.default_view, self.eye
        v = int(self.motion.view_of(f))
        return (v, np.asarray(self.motion.matrix(f), np.float64).reshape(2, 3)) if v >= 0 else (-1, self.eye)


def load_cam(cache_dir, marks, notes):
    try:
        from .background import load_motion
        return Cam(load_motion(cache_dir))
    except (ImportError, OSError, ValueError, KeyError) as e:
        notes.append(f"camera motion: not available ({type(e).__name__}); " + (
            "markings are drawn as if the camera never moved" if len(marks) == 1 else "markings are not drawn"))
        return Cam(None, next(iter(marks)) if len(marks) == 1 else -1)


# ============================================================ events

class EventPlan:
    """One flagged event and what is needed to render it."""

    def __init__(self, ev, fps, pre, post):
        d = ev.get("details") or {}
        self.ev, self.code = ev, str(ev.get("code", "?"))
        self.tid, self.f = int(ev.get("tid", -1)), int(ev.get("f", 0))
        self.t = float(ev["t"]) if ev.get("t") is not None else self.f / fps
        self.view = ev.get("view", 0)
        self.conf = float(ev.get("confidence") or 0.0)
        self.title = ev.get("title") or self.code
        self.cls = ev.get("cls", "?")
        self.tids = {self.tid} | {int(x) for x in (d.get("tids") or [])} | {int(x) for x in (d.get("merged_tids") or [])}
        self.lines = [x for x in [d.get("line")] + [a.get("line") for a in d.get("also_crossed") or []] if x]
        self.lane = d.get("origin_lane")
        self.colour = CODE_BGR.get(self.code, (255, 0, 255))
        self.key = f"{self.code}_{self.tid}_f{self.f}"
        self.clip_lo, self.clip_hi = event_window(self.f, fps, pre, post)
        self.samples = []            # (t, f, cx, cy, w, h, box) of the offender's tracks around the event
        self.path = []               # [(f, ref_x, ref_y)] in view reference pixels
        self.enc = None
        self.still_done = False
        self.error = None
        self.out_still = self.out_clip = None

    def prepare(self, cam, W, H):
        """Crop size and smoothed centre track from the samples; path in reference pixels."""
        S = sorted(self.samples)
        self.samples = S
        if not S:
            self.error = "no track samples around the event (cannot place a crop)"
            return
        wi = np.array([s[4] for s in S])
        hi = np.array([s[5] for s in S])
        cw = max(CLIP_MIN_CROP, CLIP_ZOOM_OUT * float(np.percentile(wi, 90)), CLIP_ASPECT * 1.8 * float(np.percentile(hi, 90)))
        ch = cw / CLIP_ASPECT
        k = min(1.0, W / cw, H / ch)
        self.crop = (cw * k, ch * k)
        t = np.array([s[0] for s in S])
        for j, name in ((2, "cx"), (3, "cy")):
            v = np.array([s[j] for s in S])
            if len(v) > 2:
                n = max(1, int(round(SMOOTH_S * len(S) / max(t[-1] - t[0], 1e-6))))
                pad = np.pad(v, n, mode="edge")
                v = np.convolve(pad, np.ones(2 * n + 1) / (2 * n + 1), mode="valid")[:len(v)]
            setattr(self, name, v)
        self.t_arr = t
        for s in S:
            if abs(s[0] - self.t) <= PATH_S:
                v, M = cam.get(s[1])
                if v == self.view or (cam.motion is None):
                    p = M @ np.array([s[2], s[6][3], 1.0])
                    self.path.append((s[1], float(p[0]), float(p[1])))

    def centre_at(self, t):
        return float(np.interp(t, self.t_arr, self.cx)), float(np.interp(t, self.t_arr, self.cy))


def scan_tracks(cache_dir, tid_to_plans, t_lo, t_hi):
    """One streaming pass over tracks.jsonl: majority class per track and the samples of the offender tracks. Returns
    ({tid: class}, number of frames listed)."""
    votes, weight, n = defaultdict(Counter), defaultdict(Counter), 0
    for f, t, objs in iter_frames(cache_dir):
        n += 1
        for o in objs:
            votes[o.tid][o.cls] += 1
            weight[o.tid][o.cls] += o.conf
            plans = tid_to_plans.get(o.tid)
            if plans:
                x1, y1, x2, y2 = o.box
                for p in plans:
                    if t_lo[p.key] <= t <= t_hi[p.key]:
                        p.samples.append((t, f, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, o.box))
    return {tid: min(v, key=lambda c: (-v[c], -weight[tid][c], c)) for tid, v in votes.items()}, n


# ============================================================ drawing

def put_text(img, text, org, scale, colour, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, colour, thick, cv2.LINE_AA)


def chip(img, text, x, y_bottom, scale, bg, fg=(255, 255, 255), thick=1):
    """Filled label with its bottom-left at (x, y_bottom), kept inside the canvas (a label that would leave the top is
    moved down to it). Returns its rectangle (x1, y1, x2, y2)."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    h, w = img.shape[:2]
    ht = th + base + 4
    x = int(min(max(x, 0), max(w - tw - 6, 0)))
    y_bottom = int(min(max(y_bottom, ht), h - 1))
    top = y_bottom - ht
    cv2.rectangle(img, (x, top), (x + tw + 6, y_bottom), bg, -1)
    cv2.putText(img, text, (x + 3, y_bottom - base - 1), FONT, scale, fg, thick, cv2.LINE_AA)
    return x, top, x + tw + 6, y_bottom


def dotted(img, pts, colour, thick, dash=14, gap=9):
    """Polyline drawn as dashes: dashed paint must look dashed whatever its colour."""
    if len(pts) < 2:
        return
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    total = cum[-1]
    if total < 1:
        return
    s = 0.0
    while s < total:
        e = min(s + dash, total)
        a = (np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1]))
        b = (np.interp(e, cum, pts[:, 0]), np.interp(e, cum, pts[:, 1]))
        cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), colour, thick, cv2.LINE_AA)
        s += dash + gap


def clip_pts(P):
    return np.clip(P, -30000, 30000)


class Painter:
    """All the drawing. `ui` scales text and line widths with the canvas (1.0 at a 1920 px long side)."""

    def __init__(self, ui, plates, indicators, labels, log=print):
        self.ui = ui
        self.fs = 0.6 * ui
        self.th = max(1, round(1.5 * ui))
        self.header_h = round(38 * ui)
        self.plates, self.ind, self.labels = plates, indicators, labels
        self.errors = Counter()
        self.first_error = {}

    def guard(self, layer, fn, *a, **k):
        if self.errors[layer] >= LAYER_ERRORS:
            return
        try:
            fn(*a, **k)
        except Exception as e:
            self.errors[layer] += 1
            self.first_error.setdefault(layer, f"{type(e).__name__}: {e}")

    @staticmethod
    def tid_colour(tid):
        h = int(tid) * 37 % 180
        return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])

    # ---- lane paint
    def marks(self, img, vm, R2C, hl_lines=(), hl_lane=None, legend=True):
        ui, th = self.ui, max(2, round(2.5 * self.ui))
        h, w = img.shape[:2]
        for ln in vm.lanes:
            if ln.get("anchor") is None:
                continue
            x, y = apply_affine(R2C, ln["anchor"])[0]
            if hl_lane is not None and ln.get("id") == hl_lane and len(ln["poly"]):
                cv2.polylines(img, [np.round(clip_pts(apply_affine(R2C, ln["poly"]))).astype(np.int32).reshape(-1, 1, 2)],
                              True, HIGHLIGHT_LINE_BGR, th + 1, cv2.LINE_AA)
            if 0 <= x < w and self.header_h < y < h:
                put_text(img, f"{ln.get('id', '?')} {'/'.join(ln.get('allowed') or []) or '?'}", (int(x) - 30, int(y)),
                         0.6 * ui, (255, 200, 0))
        for ln in vm.lines:
            P = clip_pts(apply_affine(R2C, ln["pts"]))
            if ln["id"] in hl_lines:
                cv2.polylines(img, [P.astype(np.int32).reshape(-1, 1, 2)], False, HIGHLIGHT_LINE_BGR, th + 5, cv2.LINE_AA)
            for typ, i0, i1 in ln["segs"]:
                q = P[i0:i1 + 1]
                col = {"solid": SOLID_BGR, "dashed": DASH_BGR}.get(typ, UNK_BGR)
                if len(q) < 2:
                    continue
                if typ == "dashed":
                    dotted(img, q, col, th, dash=14 * ui, gap=9 * ui)
                else:
                    cv2.polylines(img, [q.astype(np.int32).reshape(-1, 1, 2)], False, col, th if typ == "solid" else max(1, th - 1), cv2.LINE_AA)
            mid = P[len(P) // 2]
            if 0 <= mid[0] < w and self.header_h < mid[1] < h:
                put_text(img, ln["id"], (int(mid[0]) + 6, int(mid[1])), 0.6 * ui, (255, 255, 255))
        for m in vm.markings:
            if m["kind"] == "unknown" and not (m.get("conf") or 0) > 0:
                continue                                   # confidence 0 "unknown" blobs are noise: not worth ink
            P = clip_pts(apply_affine(R2C, m["poly"]))
            col = ARROW_BGR if m["kind"] == "arrow" else OTHER_MARK_BGR
            cv2.polylines(img, [P.astype(np.int32).reshape(-1, 1, 2)], True, col, max(1, th - 1), cv2.LINE_AA)
            top = P[P[:, 1].argmin()]
            if 0 <= top[0] < w and self.header_h < top[1] < h:
                put_text(img, f"{m['id']} {m['arrow'] or m['kind']}", (int(top[0]), int(top[1]) - 4), 0.55 * ui, col)
        if legend:
            y = h - round(12 * ui)
            x = round(10 * ui)
            for name, col in (("solid", SOLID_BGR), ("dashed", DASH_BGR), ("unknown", UNK_BGR), ("arrow", ARROW_BGR)):
                cv2.line(img, (x, y - 4), (x + round(26 * ui), y - 4), col, th)
                put_text(img, name, (x + round(32 * ui), y), 0.45 * ui, (255, 255, 255))
                x += round(100 * ui)

    # ---- vehicles
    def tracks(self, img, objs, A, t, offenders, detail=True):
        k, tx, ty = A[0, 0], A[0, 2], A[1, 2]
        h, w = img.shape[:2]
        ui = self.ui
        for o in sorted(objs, key=lambda o: o.box[3]):
            x1, y1, x2, y2 = o.box
            X1, Y1, X2, Y2 = int(x1 * k + tx), int(y1 * k + ty), int(x2 * k + tx), int(y2 * k + ty)
            if X2 < 0 or Y2 < 0 or X1 >= w or Y1 >= h:
                continue
            bw = X2 - X1
            ep = offenders.get(o.tid)
            col = ep.colour if ep else self.tid_colour(o.tid)
            cv2.rectangle(img, (X1, Y1), (X2, Y2), col, max(2, round(4 * ui)) if ep else self.th)
            if ep:
                cls = self.labels.get(o.tid, o.cls)
                r = chip(img, f"{cls} #{o.tid}  conf {ep.conf:.2f}", X1, Y1 - 1, self.fs, col, thick=max(1, round(ui)))
                chip(img, f"{ep.code} {ep.title}", X1, r[1] - 1, self.fs * 1.1, col, thick=max(1, round(ui)))
            elif bw >= MIN_LABEL_W:
                chip(img, f"{o.tid} {self.labels.get(o.tid, o.cls)}" if detail else f"{o.tid}", X1, Y1 - 1, self.fs * 0.85, col, fg=(0, 0, 0))
            if bw >= MIN_THUMB_W and self.plates is not None and (detail or ep):
                self.plate_tag(img, o.tid, X1, Y2, bw)
            self.badge(img, o, X1, Y1, X2, Y2, t)

    def plate_tag(self, img, tid, X1, Y2, bw):
        """The best plate image under the box; the old model's text only where there is no image. Both are indicative."""
        h, w = img.shape[:2]
        th_h = int(min(max(0.12 * bw, 18), 40 * self.ui))
        thumb = self.plates.image(tid, th_h)
        txt = self.plates.text(tid)
        if thumb is None:
            if txt and bw >= 60:
                put_text(img, f"OCR: {txt}", (X1, min(Y2 + round(14 * self.ui), h - 2)), 0.4 * self.ui, (200, 255, 200))
            return
        th_h = thumb.shape[0]
        y = Y2 + 2 if Y2 + th_h + 4 < h else Y2 - th_h - 2
        x = max(0, min(X1, w - thumb.shape[1] - 2))
        if y >= 0 and y + th_h <= h and x + thumb.shape[1] <= w:
            img[y:y + th_h, x:x + thumb.shape[1]] = thumb
            cv2.rectangle(img, (x, y), (x + thumb.shape[1], y + th_h), (255, 255, 255), 1)
            if txt and bw >= 160:
                put_text(img, f"OCR: {txt}", (x + thumb.shape[1] + 4, y + th_h - 3), 0.4 * self.ui, (200, 255, 200))

    def badge(self, img, o, X1, Y1, X2, Y2, t):
        info = self.ind.get(o.tid)
        if not info or X2 - X1 < MIN_LABEL_W:
            return
        for t0, t1, side in info["spans"]:
            if t0 <= t <= t1:
                s = badge_side(side, info.get("facing"))
                if s is None:
                    return
                r = max(6, round(0.035 * (Y2 - Y1)), round(7 * self.ui))
                yc = int(Y1 + 0.72 * (Y2 - Y1))
                for sd in (("left", "right") if s == "both" else (s,)):
                    xe = X1 - 2 if sd == "left" else X2 + 2
                    d = -1 if sd == "left" else 1
                    tri = np.array([[xe + d * 2 * r, yc], [xe, yc - r], [xe, yc + r]], np.int32)
                    cv2.fillPoly(img, [tri], BADGE_BGR)
                    cv2.polylines(img, [tri], True, (0, 0, 0), 1, cv2.LINE_AA)
                put_text(img, "hazard" if s == "both" else ("L" if s == "left" else "R"), (X1, Y2 + 2 * r + 4), 0.45 * self.ui, BADGE_BGR)
                return

    # ---- event path
    def path(self, img, plan, R2C, cur_f):
        pts = [(f, x, y) for f, x, y in plan.path]
        if len(pts) < 2:
            return
        P = clip_pts(apply_affine(R2C, [(x, y) for _, x, y in pts]))
        cv2.polylines(img, [P.astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 0), max(2, round(5 * self.ui)), cv2.LINE_AA)
        cv2.polylines(img, [P.astype(np.int32).reshape(-1, 1, 2)], False, plan.colour, max(1, round(3 * self.ui)), cv2.LINE_AA)
        j = int(np.argmin([abs(f - plan.f) for f, _, _ in pts]))
        cv2.circle(img, (int(P[j, 0]), int(P[j, 1])), round(9 * self.ui), (255, 255, 255), 2, cv2.LINE_AA)
        put_text(img, "event", (int(P[j, 0]) + round(12 * self.ui), int(P[j, 1])), 0.5 * self.ui, (255, 255, 255))
        done = [i for i, (f, _, _) in enumerate(pts) if f <= cur_f]
        if done:
            cv2.circle(img, (int(P[done[-1], 0]), int(P[done[-1], 1])), round(5 * self.ui), plan.colour, -1, cv2.LINE_AA)

    # ---- header and list
    def header(self, img, f, t, view, counts, tag=None):
        h = self.header_h
        img[:h] = (img[:h] * 0.28).astype(np.uint8)
        y = int(h * 0.68)
        txt = f"{int(t // 60):02d}:{t % 60:04.1f}   frame {f}   view {view if view >= 0 else '-'}"
        put_text(img, txt, (round(10 * self.ui), y), 0.75 * self.ui, (255, 255, 255))
        x = cv2.getTextSize(txt, FONT, 0.75 * self.ui, 1)[0][0] + round(40 * self.ui)
        for code in CODE_BGR:
            s = f"{code}: {counts.get(code, 0)}"
            put_text(img, s, (x, y), 0.75 * self.ui, CODE_BGR[code], 2)
            x += cv2.getTextSize(s, FONT, 0.75 * self.ui, 2)[0][0] + round(26 * self.ui)
        if tag:
            put_text(img, tag, (x + round(10 * self.ui), y), 0.7 * self.ui, (0, 220, 255), 2)

    def recent(self, img, lines):
        if not lines:
            return
        ui = self.ui
        h, w = img.shape[:2]
        sc = 0.5 * ui
        tw = max(cv2.getTextSize(s, FONT, sc, 1)[0][0] for s, _ in lines) + 12
        lh = round(20 * ui)
        x0, y0 = w - tw - 8, self.header_h + 6
        roi = img[y0:y0 + lh * len(lines) + 6, x0:x0 + tw]
        roi[:] = (roi * 0.35).astype(np.uint8)
        for i, (s, col) in enumerate(lines):
            put_text(img, s, (x0 + 6, y0 + lh * (i + 1) - 2), sc, col)


# ============================================================ the stage

def _skipped(reason, **extra):
    return {"status": "skipped", "reason": reason, **extra}


def _parse_opts(opts):
    o = dict(opts or {})
    out = {"long_side": int(o.get("long_side", LONG_SIDE)), "clip_side": int(o.get("clip_side", CLIP_SIDE)),
           "start": int(o["start"]) if o.get("start") not in (None, "") else None,
           "stop": int(o["stop"]) if o.get("stop") not in (None, "") else None,
           "step": max(1, int(o.get("step", 1))), "only": str(o.get("only", "")).lower(),
           "annotated": str(o.get("annotated", "1")).lower() not in ("0", "false", "no"),
           "events": str(o.get("events", "1")).lower() not in ("0", "false", "no"),
           "max_events": int(o["max_events"]) if o.get("max_events") else None,
           "pre": float(o.get("pre", CLIP_PRE_S)), "post": float(o.get("post", CLIP_POST_S)),
           "encoder": o.get("encoder"), "video": o.get("video")}
    if out["only"] == "events":
        out["annotated"] = False
    return out


def run(cache_dir, opts=None, log=print):
    """Post stage. Returns a summary dict (counts, sizes, timings, what was missing); never raises for a missing optional
    input. A cache without meta.json or a video that cannot be found gives status "skipped" with the reason."""
    t_begin = time.time()
    cache_dir = Path(cache_dir)
    o = _parse_opts(opts)
    notes = []
    try:
        meta = load_meta(cache_dir)
    except (OSError, ValueError) as e:
        return _skipped(f"meta.json is not available ({type(e).__name__}): the harvest pass has not run on this folder")
    video = o["video"] or meta.get("video")
    if not video or not Path(video).is_file():
        return _skipped(f"video not found: {video} (pass opts video=<path>)")
    if not (cache_dir / "tracks.jsonl").is_file():
        return _skipped("tracks.jsonl is not available")
    from .video import VideoReader
    cv2.setNumThreads(min(resources.cpu_allowance(), 8))
    W, H, fps, step = int(meta["width"]), int(meta["height"]), float(meta["fps"]), max(1, int(meta.get("step", 1)))
    g0, g1 = int(meta.get("f0", 0)), int(meta.get("f1", int(meta.get("n_frames", 1)) - 1))
    start = max(g0, o["start"]) if o["start"] is not None else g0
    stop = min(g1 + 1, o["stop"]) if o["stop"] is not None else g1 + 1
    out_dir = cache_dir / "render"
    ev_dir = out_dir / "events"
    ev_dir.mkdir(parents=True, exist_ok=True)

    # ---- inputs
    marks = load_marks(cache_dir, dict(opts or {}), W, H, notes)
    cam = load_cam(cache_dir, marks, notes)
    plates = Plates(cache_dir, notes)
    indicators = load_indicators(cache_dir, notes)
    ev_doc = _json(cache_dir / "rules" / "events.json", notes, "violation events") if o["events"] else None
    plans = []
    for ev in (ev_doc or {}).get("events", []):
        try:
            plans.append(EventPlan(ev, fps, o["pre"], o["post"]))
        except (TypeError, ValueError, KeyError):
            notes.append(f"an event could not be read: {str(ev)[:80]}")
    plans = [p for p in plans if start <= p.f < stop]
    plans.sort(key=lambda p: (p.t, p.tid))
    if o["max_events"]:
        plans = plans[:o["max_events"]]
    tid_to_plans = defaultdict(list)
    for p in plans:
        for tid in p.tids:
            tid_to_plans[tid].append(p)
    t_lo = {p.key: p.t - max(o["pre"], HILITE_PRE_S, PATH_S) - 1.0 for p in plans}
    t_hi = {p.key: p.t + max(o["post"], HILITE_POST_S, PATH_S) + 1.0 for p in plans}
    t0 = time.time()
    labels, n_rows = scan_tracks(cache_dir, tid_to_plans, t_lo, t_hi)
    times = {"scan_tracks": round(time.time() - t0, 2)}
    for p in plans:
        p.prepare(cam, W, H)
        if p.error:
            notes.append(f"{p.key}: {p.error}")
    ev_times = {c: sorted(p.t for p in plans if p.code == c) for c in CODE_BGR}

    # ---- plan the passes
    mstep = step * o["step"]
    first_main = g0 + max(0, -(-(start - g0) // mstep)) * mstep
    use_plans = [p for p in plans if not p.error]
    if o["annotated"]:
        segments = [(first_main, stop)]
    else:
        segments = merge_segments([(p.clip_lo, p.clip_hi) for p in use_plans], g0, min(stop - 1, g1), step, round(MERGE_GAP_SEC * fps))
    if not segments or (not o["annotated"] and not use_plans):
        return {"status": "ok", "annotated": None, "events": {"total": len(plans), "with_clip": 0, "with_still": 0},
                "missing": notes, "note": "nothing to render (no annotated video requested and no events)",
                "seconds": {"total": round(time.time() - t_begin, 1)}}
    codec = pick_encoder(o["encoder"]) if have_ffmpeg() else "cv2"
    if not have_ffmpeg() and not o["encoder"]:
        notes.append("ffmpeg is not installed: videos are written with OpenCV's mp4v and may not play in a browser")
    ow, oh, k_main = snapped_size(W, H, o["long_side"])
    main_painter = Painter(max(0.75, o["long_side"] / 1920), plates, indicators, labels, log)
    clip_painter = Painter(max(0.85, o["clip_side"] / 1920 * 1.4), plates, indicators, labels, log)
    A_main = scale_matrix(ow / W)
    main_enc = None
    if o["annotated"]:
        main_enc = Encoder(out_dir / "annotated.mp4", (ow, oh), fps / mstep, codec, threaded=True,
                           threads=min(resources.cpu_allowance(), 8))
    seg_set = segments
    rows = (r for r in iter_frames(cache_dir) if any(a <= r[0] < b for a, b in seg_set))
    reader = VideoReader(video)
    budget = Counter()
    n_main = n_clip = 0
    pending = sorted(plans, key=lambda p: p.clip_lo)
    pending = [p for p in pending if not p.error]
    active = []
    counts_so_far = {}
    pass_error = None
    row = next(rows, None)
    t_pass = time.time()
    clock = time.perf_counter
    try:
        for a, b in segments:
            gen = reader.frames(a, b, mstep if o["annotated"] else step, reuse=True)
            while True:
                c0 = clock()
                got = next(gen, None)
                budget["decode_wait"] += clock() - c0
                if got is None:
                    break
                f, t, frame = got
                while row is not None and row[0] < f:
                    row = next(rows, None)
                objs = row[2] if row is not None and row[0] == f else []
                view, M = cam.get(f)
                vm = marks.get(view) if view >= 0 else None
                if main_enc is not None:
                    c1 = clock()
                    img = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
                    budget["resize"] += clock() - c1
                    c2 = clock()
                    R2C = ref_to_canvas(M, A_main) if vm is not None else None
                    hl = [p for p in plans if p.t - HILITE_PRE_S <= t <= p.t + HILITE_POST_S and not p.error]
                    off = {tid: p for p in hl for tid in p.tids}
                    if vm is not None:
                        main_painter.guard("marks", main_painter.marks, img, vm, R2C)
                    main_painter.guard("tracks", main_painter.tracks, img, objs, A_main, t, off)
                    if vm is not None:
                        for p in hl:
                            if p.view == view:
                                main_painter.guard("path", main_painter.path, img, p, R2C, f)
                    counts = {c: bisect.bisect_right(ev_times[c], t) for c in ev_times}
                    main_painter.guard("header", main_painter.header, img, f, t, view, counts,
                                       None if view >= 0 else "camera moving" if cam.motion is not None else "no camera-motion data")
                    recent = [(f"{p.t:6.1f}s {p.code} {p.cls} #{p.tid}", p.colour) for p in plans if p.t <= t][-RECENT_EVENTS:]
                    main_painter.guard("recent", main_painter.recent, img, recent)
                    budget["draw"] += clock() - c2
                    c3 = clock()
                    main_enc.write(img)
                    budget["write"] += clock() - c3
                    n_main += 1
                # ---- event clips and stills from the full-resolution frame
                c4 = clock()
                while pending and pending[0].clip_lo <= f:
                    active.append(pending.pop(0))
                for p in list(active):
                    if f > p.clip_hi:
                        _close_clip(p, log)
                        active.remove(p)
                        continue
                    try:
                        _event_frame(p, frame, f, t, objs, view, M, vm, clip_painter, o, W, H, codec, ev_dir, fps / (step if not o["annotated"] else mstep))
                        n_clip += 1
                    except Exception as e:
                        p.error = f"{type(e).__name__}: {e}"
                        _close_clip(p, log)
                        active.remove(p)
                budget["events"] += clock() - c4
            gen.close()
    except BaseException as e:               # keep what exists; report; do not lose finished clips
        pass_error = f"{type(e).__name__}: {e}"
        log(f"render pass stopped: {pass_error}")
    finally:
        for p in active:
            _close_clip(p, log)
        enc_ok = main_enc.close() if main_enc is not None else None
        reader.close()
    wall = time.time() - t_pass
    times.update({k_: round(v, 1) for k_, v in budget.items()})
    times["pass"] = round(wall, 1)
    # ---- index and summary
    idx = []
    for p in plans:
        idx.append({"code": p.code, "tid": p.tid, "f": p.f, "t": p.t, "still": p.out_still, "clip": p.out_clip,
                    "error": p.error})
    ann_path = out_dir / "annotated.mp4"
    index = {"version": 1, "annotated": "render/annotated.mp4" if enc_ok and ann_path.is_file() else None, "events": idx}
    (out_dir / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    size = lambda p: p.stat().st_size if p.is_file() else 0
    clips = [p for p in plans if p.out_clip]
    stills = [p for p in plans if p.out_still]
    dur_min = (n_main / (fps / mstep)) / 60 if n_main else 0
    summary = {"status": "ok" if not pass_error else "partial", "pass_error": pass_error, "encoder": codec,
               "browser_playable": codec != "cv2",
               "annotated": ({"path": index["annotated"], "frames": n_main, "fps_out": round(fps / mstep, 3), "size": [ow, oh],
                              "bytes": size(ann_path), "mb_per_video_minute": round(size(ann_path) / 1e6 / dur_min, 1) if dur_min else None,
                              "encoder_error": main_enc.error} if main_enc is not None else None),
               "events": {"total": len(plans), "with_still": len(stills), "with_clip": len(clips),
                          "clip_bytes": sum(size(ev_dir / f"{p.key}.mp4") for p in clips),
                          "still_bytes": sum(size(ev_dir / f"{p.key}.jpg") for p in stills),
                          "failed": {p.key: p.error for p in plans if p.error}},
               "render_fps": round(n_main / wall, 2) if wall and n_main else None,
               "decoded_fps": round(reader.decode_fps, 2) if reader.decode_fps else None, "decoder": reader.decoder,
               "frames_in_cache": n_rows, "layer_errors": {**main_painter.first_error, **clip_painter.first_error},
               "missing": notes, "seconds": {**times, "total": round(time.time() - t_begin, 1)}}
    return summary


def _close_clip(p, log):
    if p.enc is not None:
        ok = p.enc.close()
        if ok:
            p.out_clip = f"render/events/{p.key}.mp4"
        elif not p.error:
            p.error = f"clip: {p.enc.error}"
        p.enc = None


def _crop_canvas(frame, rect, out_w, out_h):
    x0, y0, w, h = rect
    sub = frame[y0:y0 + h, x0:x0 + w]
    k = out_w / w
    return cv2.resize(sub, (out_w, out_h), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA), k


def _event_frame(p, frame, f, t, objs, view, M, vm, painter, o, W, H, codec, ev_dir, clip_fps):
    """One frame of an event's clip; at the event frame also its still."""
    cx, cy = p.centre_at(t)
    cw, ch = p.crop
    x0, y0, w, h = clip_crop((cx, cy), cw, ch, W, H)
    ow, oh, _ = snapped_size(w, h, o["clip_side"])
    img, k = _crop_canvas(frame, (x0, y0, w, h), ow, oh)
    _draw_event(p, img, scale_matrix(ow / w, -x0 * ow / w, -y0 * oh / h), painter, objs, t, f, view, M, vm)
    if p.enc is None:
        p.enc = Encoder(ev_dir / f"{p.key}.mp4", (ow, oh), clip_fps, "libx264" if codec == "h264_nvenc" else codec, threads=2)
        p.size = (ow, oh)
    if (ow, oh) != p.enc.size:
        img = cv2.resize(img, p.enc.size, interpolation=cv2.INTER_AREA)
    p.enc.write(img)
    if not p.still_done and f >= p.f:
        sw, sh = min(W, p.crop[0] * STILL_CONTEXT), min(H, p.crop[1] * STILL_CONTEXT)
        sx0, sy0, sw, sh = clip_crop((cx, cy), sw, sh, W, H)
        so_w, so_h, _ = snapped_size(sw, sh, STILL_SIDE)
        simg, _ = _crop_canvas(frame, (sx0, sy0, sw, sh), so_w, so_h)
        _draw_event(p, simg, scale_matrix(so_w / sw, -sx0 * so_w / sw, -sy0 * so_h / sh), painter, objs, t, f, view, M, vm, still=True)
        cv2.imwrite(str(ev_dir / f"{p.key}.jpg"), simg, [cv2.IMWRITE_JPEG_QUALITY, 90])
        p.out_still = f"render/events/{p.key}.jpg"
        p.still_done = True


def _draw_event(p, img, A, painter, objs, t, f, view, M, vm, still=False):
    """Paint, vehicles, the offender's path and a caption onto an event picture (clip frame or still)."""
    h, w = img.shape[:2]
    if vm is not None and view == p.view:
        R2C = ref_to_canvas(M, A)
        painter.guard("marks", painter.marks, img, vm, R2C, tuple(p.lines), p.lane, False)
        painter.guard("path", painter.path, img, p, R2C, f)
    painter.guard("tracks", painter.tracks, img, objs, A, t, {tid: p for tid in p.tids}, False)
    dt = t - p.t
    cap = f"{p.code} {p.title} | {p.cls} #{p.tid} | t={t:.2f}s frame {f} | " + ("EVENT" if still else f"{dt:+.1f} s from event")
    if view < 0:
        cap += " | camera moving"
    elif vm is None:
        cap += " | no road markings for this view"
    bar = round(26 * painter.ui)
    img[h - bar:] = (img[h - bar:] * 0.3).astype(np.uint8)
    put_text(img, cap, (round(8 * painter.ui), h - round(8 * painter.ui)), 0.55 * painter.ui, (255, 255, 255))
    if abs(dt) < 0.17 or still:
        chip(img, "EVENT", w - round(90 * painter.ui), round(30 * painter.ui), 0.7 * painter.ui, p.colour)
