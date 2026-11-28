"""Read phone footage in DISPLAY orientation, decoding in a background thread so it overlaps with inference.

The two 8K recordings are coded 7680x4320 and carry a rotation tag (90 for the portrait one, 180 for the other).
OpenCV 5 rotates by itself unless told not to, and older builds do not, so a reader that "just uses cv2" is right on one
machine and upside down on the next. This reader never leaves it to the decoder: it turns OpenCV's auto-orientation OFF,
takes the rotation from the file's own tag (CAP_PROP_ORIENTATION_META, ffprobe if that reads 0) and rotates every frame
itself (ffmpeg's -noautorotate plus an explicit transpose/flip filter, or cv2.rotate), so the result is the same
everywhere. tests/test_fieldtest_core.py checks it against ffmpeg's own auto-rotation.

DECODERS. Three ways to get the same frames:
  cuda    ffmpeg with NVDEC (-hwaccel cuda): the GPU decodes, the colour format is converted on the GPU where the build can
          (scale_cuda), the CPU only turns the planes into BGR. ~25-40 fps at 8K on the pod.
  ffmpeg  software ffmpeg, all threads the CPU allowance gives it.
  cv2     cv2.VideoCapture; no ffmpeg needed. The slowest of the three on a many-core box, the only one without ffmpeg.
THE PROBE DECODES A SHORT BURST (PROBE_FRAMES frames, the first one only primes the decoder) and times the rest. "It decoded a
frame" is not enough: on some hosts ffmpeg accepts -hwaccel cuda, the NVDEC hardware is unusable, and ffmpeg silently decodes
in software at 6-8 fps on 8K while the log says "cuda". In auto mode every ffmpeg path that decodes is timed and the FASTEST
wins (a tie within TIE_FRACTION goes to the earlier one in the order cuda, ffmpeg); cv2 is the fallback when no ffmpeg path
works. The mode and the measured frames per second of every path are in `reader.decoder_info` (harvest copies them to meta.json:
decoder, decoder_mode, decoder_probe_fps).
FIELDTEST_DECODER=cuda|ffmpeg|cv2 forces one (a forced decoder that fails its probe is an error, not a fallback).
`reader.decoder` says which one is in use; `reader.decoder_log` says why the others were not.
ffmpeg writes frames already turned upright, in BGR, into a pipe and the reader reads straight into recycled buffers: no
rotation pass, no per-frame allocation, no copy between the pipe and the caller.

Frame numbers: `f` is the 0-based index of the frame in the file as a player shows it. A stream-copied clip starts a
second or so BEFORE its first keyframe-aligned cut (negative timestamps); those frames are never shown or decoded, so
they do not get an index. t = f / fps, with fps the file's AVERAGE frame rate (29.99 for the full recordings, not 30):
the phone dropped a few frames (13 in video 1, 9 in video 2), so a nominal 30 would drift 0.4 s from the real
timestamps by the end, the average rate does not. All three decoders number frames identically: the file's frames in
display order, none duplicated or dropped to "fix" timestamps (ffmpeg runs with -vsync 0 / -fps_mode passthrough).
Pixel values differ by a few levels between decoders (NVDEC vs software vs cv2's own colour conversion).

What is exact. Sequential decoding from the start (frames(0, ...)) is exact by construction. Random access is where
OpenCV is wrong: it seeks by timestamp x average fps, and after a dropped frame the frame it lands on is up to ~5 frames
away from frame number k (measured on the full videos). So when ffmpeg and ffprobe are on PATH, read_at(f) and
frames(start > 0) use an ffmpeg decode that starts at the exact timestamp of frame f (read once from the file's packet
index, no decoding: 13 s for the 5 GB video) and are frame-exact; `seek_exact` says which mode a reader is in. Without
them they fall back to cv2's seek, exact on files with no dropped frames and otherwise off by up to a few frames.
"""

import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import resources

try:
    import fcntl
except ImportError:                      # Windows
    fcntl = None

DECODERS = ("cuda", "ffmpeg", "cv2")
_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
_FFMPEG_TURN = {0: [], 90: ["transpose=clock"], 180: ["hflip", "vflip"], 270: ["transpose=cclock"]}
_END = object()
_PREROLL_EPS = 0.005    # packets displayed before t = 0 (seconds): decoded by nothing, indexed by nothing
PROBE_FRAMES = 12       # the probe's burst: the first frame primes the decoder (start-up, NVDEC init), the other 11 are timed
PROBE_TIMEOUT = 120     # seconds for one probe: a decoder that hangs is a failed decoder
TIE_FRACTION = 0.10     # a slower path within this share of the fastest still loses the tie to an earlier one in the order


def _probe_rotation(path):
    """Clockwise degrees to turn the stored picture upright, read with ffprobe (0 if ffprobe is missing)."""
    import json
    if not shutil.which("ffprobe"):
        return 0
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)],
                       capture_output=True, text=True)
    try:
        s = json.loads(r.stdout)["streams"][0]
    except (ValueError, KeyError, IndexError):
        return 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:                       # the display matrix: counter-clockwise degrees, so negate
            return int(round(-float(sd["rotation"]))) % 360
    return int(round(float(s.get("tags", {}).get("rotate", 0)))) % 360


def _preroll_frames(path, fps):
    """Frames at the very start whose timestamp is negative (stream-copied clips): the decoder drops them."""
    if not shutil.which("ffprobe"):
        return 0
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                        "-read_intervals", "%+#150", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    pts = []
    for tok in r.stdout.split():
        try:
            pts.append(float(tok))
        except ValueError:
            pass
    return sum(1 for p in pts if p < -_PREROLL_EPS)


def _read_exact(stream, view):
    """Fill `view` from a pipe; False if the pipe ended first."""
    got = 0
    while got < len(view):
        n = stream.readinto(view[got:])
        if not n:
            return False
        got += n
    return True


def _grow_pipe(fd):
    """Ask for a big pipe (the default 64 KB makes ffmpeg and us trade 100 MB frames a page at a time)."""
    if fcntl is None or not hasattr(fcntl, "F_SETPIPE_SZ"):
        return
    for size in (16 << 20, 4 << 20, 1 << 20):
        try:
            fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, size)
            return
        except OSError:
            continue


class _Slots:
    """Frame buffers for the decode thread. With n > 0 they are allocated once and recycled (acquire/release): an 8K
    frame is 100 MB and a fresh one every frame costs a page fault per 4 KB. With n == 0 every frame is a new array."""

    def __init__(self, shape, n, stop):
        self.shape, self.stop = shape, stop
        self.bufs = [np.empty(shape, np.uint8) for _ in range(n)]
        self.free = queue.Queue()
        for i in range(n):
            self.free.put(i)
        self.poison = bool(os.environ.get("FIELDTEST_POISON_FRAMES"))   # debugging aid: scribble over recycled frames

    def acquire(self):
        """(token, array), or None when the reader is shutting down."""
        if not self.bufs:
            return None if self.stop.is_set() else (None, np.empty(self.shape, np.uint8))
        while not self.stop.is_set():
            try:
                i = self.free.get(timeout=0.2)
                return i, self.bufs[i]
            except queue.Empty:
                pass
        return None

    def release(self, token):
        if token is not None:
            if self.poison:
                self.bufs[token].fill(0xFF)
            self.free.put(token)


class VideoReader:
    """VideoReader(path): attributes width, height (display size), fps, n_frames, rotation (clockwise degrees the
    stored picture is turned to be upright: 0, 90, 180 or 270), seek_exact, decoder ("cuda" | "ffmpeg" | "cv2": chosen on
    first use, see the module docstring), decoder_log.

    n_frames is the container's packet count minus the dropped pre-roll frames; with no ffprobe it can be a few frames
    too high on a stream-copied clip. frames() ends at the real end of the file either way."""

    def __init__(self, path, queue_size=3, decoder=None):
        self.path = str(path)
        if not Path(self.path).is_file():
            raise FileNotFoundError(self.path)
        self.queue_size = max(2, min(int(queue_size), 4))     # an 8K BGR frame is ~100 MB
        self._request = (decoder or os.environ.get("FIELDTEST_DECODER") or "auto").lower()
        if self._request not in ("auto",) + DECODERS:
            raise ValueError(f"unknown decoder {self._request!r}; use one of auto, {', '.join(DECODERS)}")
        cap = self._open()
        try:
            if not cap.isOpened():
                raise IOError(f"cannot open video {self.path}")
            self.rotation = int(round(cap.get(cv2.CAP_PROP_ORIENTATION_META))) % 360 or _probe_rotation(self.path)
            if self.rotation not in (0, 90, 180, 270):
                raise ValueError(f"unsupported rotation {self.rotation} in {self.path}")
            # If this OpenCV refuses to switch auto-orientation off, its frames come out upright already.
            self._cv_rotates = bool(cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)) and self.rotation != 0
            cw, ch = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            raw_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        self._coded = (ch, cw)        # (height, width) of the arrays cv2 returns
        if self._cv_rotates:          # cv2's properties already describe the upright picture
            self._turn = 0
            self.width, self.height = cw, ch
        else:
            self._turn = self.rotation
            self.width, self.height = (ch, cw) if self.rotation in (90, 270) else (cw, ch)
        self.n_frames = max(0, raw_count - _preroll_frames(self.path, self.fps))
        self.seek_exact = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
        self.decoded = 0              # frames decoded by the last frames() call (skipped ones included)
        self.decode_seconds = 0.0     # time that call spent obtaining frames, not waiting for the consumer
        self.decoder_log = []
        self.decoder_info = {}        # set when the decoder is chosen: mode, measured fps, every probed path's fps
        self._decoder = None
        self._variant = None
        self._pts = None
        self._start_time = 0.0
        self._threads = []
        self._stop = threading.Event()

    def _open(self):
        cap = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        return cap

    @property
    def decode_fps(self):
        return self.decoded / self.decode_seconds if self.decode_seconds else 0.0

    # ---- choosing the decoder ----

    @property
    def decoder(self):
        if self._decoder is None:
            self._choose_decoder()
        return self._decoder

    def _choose_decoder(self):
        """Probe a burst on every candidate path and keep the fastest one that decodes (see the module docstring)."""
        forced = self._request != "auto"
        order = (self._request,) if forced else DECODERS
        probed = {}                 # "cuda/gpu" -> measured fps (None = decoded but too short to time)
        results = []                # (name, variant, fps) of the paths that decode
        for name in order:
            if name == "cv2":
                if forced or not results:         # cv2 is the fallback: only measured when no ffmpeg path works
                    ok, why, fps = self._probe_cv2()
                    if ok:
                        probed["cv2"] = fps
                        results.append(("cv2", None, fps))
                    else:
                        self.decoder_log.append(f"cv2: {why}")
                continue
            if not shutil.which("ffmpeg"):
                self.decoder_log.append(f"{name}: ffmpeg is not on PATH")
                continue
            for variant in ("gpu", "plain") if name == "cuda" else ("sw",):
                ok, why, fps = self._probe(name, variant)
                if ok:
                    probed[f"{name}/{variant}"] = fps
                    results.append((name, variant, fps))
                    break
                self.decoder_log.append(f"{name}/{variant}: {why}")
        if not results:
            raise RuntimeError(f"FIELDTEST_DECODER={self._request} cannot decode {self.path}: "
                               + "; ".join(self.decoder_log))
        best = max((r[2] or 0.0) for r in results)
        pick = next(r for r in results if (r[2] or 0.0) >= (1.0 - TIE_FRACTION) * best)   # earliest in the order among the fastest
        for r in results:
            if r is not pick:
                self.decoder_log.append(f"{r[0]}{'/' + r[1] if r[1] else ''}: decodes at "
                                        + (f"{r[2]:.1f} fps" if r[2] else "an unmeasured speed") + ", slower than "
                                        f"{pick[0]}{'/' + pick[1] if pick[1] else ''}")
        self._decoder, self._variant = pick[0], pick[1]
        self.decoder_info = {"mode": pick[0] + ("/" + pick[1] if pick[1] else ""), "fps": None if pick[2] is None else round(pick[2], 1),
                             "probe_fps": {k: (None if v is None else round(v, 1)) for k, v in probed.items()},
                             "burst_frames": PROBE_FRAMES, "forced": forced}
        if self._decoder == "cv2":
            self.seek_exact = False

    def _probe(self, name, variant):
        """(ok, why, fps): decode a BURST of PROBE_FRAMES real frames with this ffmpeg path, check every frame has the right size and
        time frames 2..n (frames per second the CPU/GPU pair really delivers; None when the file has too few frames to time)."""
        cmd = self._ffmpeg_cmd(name, variant, None, PROBE_FRAMES, 1)
        want = self.height * self.width * 3
        errfile = tempfile.TemporaryFile()                 # a file, not a pipe: nothing can fill it and stall ffmpeg
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errfile, bufsize=0)
        except OSError as e:
            errfile.close()
            return False, f"{type(e).__name__}: {e}", None
        timer = threading.Timer(PROBE_TIMEOUT, proc.kill)
        timer.start()
        buf = bytearray(want)
        view = memoryview(buf)
        n, t_first, t_last = 0, None, None
        try:
            while n < PROBE_FRAMES and _read_exact(proc.stdout, view):
                n += 1
                if n == 1:
                    t_first = time.perf_counter()
                t_last = time.perf_counter()
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()
            errfile.seek(0)
            err = errfile.read().decode(errors="replace").strip().splitlines()
            errfile.close()
        if n < 1:
            return False, f"exit {proc.returncode}, no complete frame of {want} bytes: {err[-1] if err else 'no message'}", None
        fps = (n - 1) / (t_last - t_first) if n >= 3 and t_last > t_first else None
        return True, "", fps

    def _probe_cv2(self):
        """(ok, why, fps) for cv2.VideoCapture: grab a burst the same way."""
        cap = self._open()
        try:
            if not cap.isOpened():
                return False, "cannot open the file", None
            n, t_first, t_last = 0, None, None
            while n < PROBE_FRAMES and cap.grab():
                n += 1
                if n == 1:
                    t_first = time.perf_counter()
                t_last = time.perf_counter()
            if n < 1:
                return False, "no frame decoded", None
            return True, "", ((n - 1) / (t_last - t_first) if n >= 3 and t_last > t_first else None)
        finally:
            cap.release()

    def _ffmpeg_cmd(self, name, variant, ss, nframes, step):
        """The ffmpeg command line: decode, (GPU) convert to yuv420p, turn upright, convert to BGR, write raw frames.
        Turning happens on yuv420p (1.5 bytes/pixel) before the BGR conversion (3): that order is 1.5x cheaper."""
        threads = str(resources.ffmpeg_threads(name == "cuda"))
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-noautorotate"]
        if name == "cuda":
            cmd += ["-hwaccel", "cuda"] + (["-hwaccel_output_format", "cuda"] if variant == "gpu" else [])
        cmd += ["-threads", threads, "-filter_threads", threads]
        if ss is not None:
            cmd += ["-ss", f"{max(ss, 0.0):.5f}"]     # input seeking is accurate: first frame out is the first at/after ss
        cmd += ["-i", self.path, "-map", "0:v:0"]
        cmd += ["-vsync", "0"] if 0 < _ffmpeg_major() < 6 else ["-fps_mode", "passthrough"]
        vf = [f"select=not(mod(n\\,{step}))"] if step > 1 else []
        if name == "cuda":
            vf += ["scale_cuda=format=yuv420p", "hwdownload", "format=yuv420p"] if variant == "gpu" else ["format=yuv420p"]
        vf += _FFMPEG_TURN[self.rotation] + ["format=bgr24"]
        cmd += ["-vf", ",".join(vf)]
        if nframes:
            cmd += ["-frames:v", str(nframes)]
        return cmd + ["-pix_fmt", "bgr24", "-f", "rawvideo", "-"]

    # ---- exact random access: timestamps from the packet index ----

    def _timestamps(self):
        """Display time (s) of every shown frame, in frame order. Cached. Empty if ffprobe cannot read the file."""
        if self._pts is None:
            r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "packet=pts_time", "-of", "csv=p=0", self.path], capture_output=True, text=True)
            vals = []
            for tok in r.stdout.split():
                try:
                    vals.append(float(tok))
                except ValueError:
                    pass
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=start_time", "-of", "csv=p=0",
                                self.path], capture_output=True, text=True)
            try:
                self._start_time = float(r.stdout.split()[0])
            except (ValueError, IndexError):
                self._start_time = 0.0
            self._pts = [p for p in sorted(vals) if p >= -_PREROLL_EPS]
            if self._pts:
                self.n_frames = len(self._pts)
        return self._pts

    # ---- the three frame sources: each yields (f, token, array) with the array upright, uint8 BGR ----

    def _iter_ffmpeg(self, start, stop, step, stats, slots):
        """ffmpeg decode. From frame 0 it simply decodes from the beginning (the decoder drops the pre-roll frames and
        keeps every real one); from start > 0 it begins at the exact timestamp of frame `start` (module docstring)."""
        ss = None
        if start > 0:
            pts = self._timestamps()
            if start >= len(pts):
                return
            stop = len(pts) if stop is None else min(stop, len(pts))
            ss = pts[start] - self._start_time - 0.5 / self.fps
        nframes = -(-(stop - start) // step) if stop is not None else None
        cmd = self._ffmpeg_cmd(self._decoder, self._variant, ss, nframes, step)
        errfile = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errfile, bufsize=0)
        _grow_pipe(proc.stdout.fileno())
        try:
            f = start
            while stop is None or f < stop:
                got = slots.acquire()
                if got is None:
                    break
                token, buf = got
                t0 = time.perf_counter()
                if not _read_exact(proc.stdout, memoryview(buf).cast("B")):
                    slots.release(token)
                    break
                stats.append((time.perf_counter() - t0, step))
                yield f, token, buf
                f += step
        finally:
            killed = proc.poll() is None
            if killed:
                proc.kill()
            proc.wait()
            proc.stdout.close()
            errfile.seek(0)
            err = errfile.read().decode(errors="replace").strip()
            errfile.close()
        if not killed and proc.returncode not in (0, None) and err:
            raise RuntimeError(f"ffmpeg failed on {self.path}: {err[-500:]}")

    def _iter_cv2(self, start, stop, step, stats, slots):
        """OpenCV decode. Only wanted frames are converted to BGR (into the caller's buffer); skipped ones are decoded
        and dropped. A 90/180/270 file is decoded into one scratch frame and rotated into the caller's buffer."""
        cap = self._open()
        raw = np.empty(self._coded + (3,), np.uint8) if self._turn else None
        try:
            f = 0
            if start:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start)   # exact only on files with no dropped frames (docstring)
                f = start
            while stop is None or f < stop:
                if self._stop.is_set():
                    return
                t0 = time.perf_counter()
                if not cap.grab():
                    return
                if f < start or (f - start) % step:
                    stats.append((time.perf_counter() - t0, 1))
                    f += 1
                    continue
                got = slots.acquire()
                if got is None:
                    return
                token, buf = got
                target = raw if self._turn else buf
                ok, img = cap.retrieve(target)
                if not ok:
                    slots.release(token)
                    return
                if img is not target:                       # an OpenCV that did not fill our buffer in place
                    target[...] = img
                if self._turn and cv2.rotate(raw, _ROTATE[self._turn], dst=buf) is not buf:
                    raise RuntimeError("cv2.rotate did not write into the frame buffer")
                stats.append((time.perf_counter() - t0, 1))
                yield f, token, buf
                f += 1
        finally:
            cap.release()

    def _source(self, start, stop, step, stats, slots):
        if self.decoder != "cv2" and (start == 0 or (self.seek_exact and self._timestamps())):
            return self._iter_ffmpeg(start, stop, step, stats, slots)
        return self._iter_cv2(start, stop, step, stats, slots)

    # ---- public API ----

    def frames(self, start=0, stop=None, step=1, reuse=False):
        """Generator of (f, t, frame_bgr) for f = start, start+step, ... below `stop` (exclusive, None = to the end).
        Frames are upright, full resolution, uint8 BGR. A background thread decodes up to `queue_size` frames ahead;
        stopping the generator (break / close()) stops the thread.

        reuse=False (default): every frame is a fresh writeable array you may keep.
        reuse=True: frames are views of `queue_size + 2` recycled, read-only buffers (no allocation per frame, no copy
        out of the decoder). A frame is valid until you ask for the next one; copy what you want to keep.
        FIELDTEST_POISON_FRAMES=1 overwrites recycled frames with 255, to catch code that kept one."""
        if start < 0 or step < 1:
            raise ValueError("start must be >= 0 and step >= 1")
        self._check_open()
        _ = self.decoder                      # probe now, in the caller's thread, so errors surface here
        q = queue.Queue(maxsize=self.queue_size)
        stop_evt = threading.Event()
        slots = _Slots((self.height, self.width, 3), self.queue_size + 2 if reuse else 0, stop_evt)
        self.decoded, self.decode_seconds = 0, 0.0

        def put(item):
            while not stop_evt.is_set() and not self._stop.is_set():
                try:
                    q.put(item, timeout=0.2)
                    return True
                except queue.Full:
                    pass
            return False

        def work():
            stats = []
            src = None
            try:
                src = self._source(start, stop, step, stats, slots)
                for f, token, buf in src:
                    self.decoded += sum(n for _, n in stats)
                    self.decode_seconds += sum(s for s, _ in stats)
                    stats.clear()
                    if not put((f, f / self.fps, token, buf)):
                        return
                put(_END)
            except BaseException as e:     # re-raised in the consumer's thread
                put(e)
            finally:
                if src is not None:
                    src.close()

        th = threading.Thread(target=work, daemon=True, name="video-decode")
        self._threads.append(th)
        th.start()
        held = None
        try:
            while True:
                slots.release(held)           # the previous frame is the caller's no more
                held = None
                item = q.get()
                if item is _END:
                    return
                if isinstance(item, BaseException):
                    raise item
                f, t, held, buf = item
                frame = buf.view() if reuse else buf
                frame.flags.writeable = not reuse
                yield f, t, frame
        finally:
            stop_evt.set()
            while True:                    # free queued frames, wake a blocked put()
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=30)
            if th in self._threads:
                self._threads.remove(th)

    def read_at(self, f):
        """The upright full-resolution BGR frame number `f` as a new array. Frame-exact when `seek_exact` (needs ffmpeg
        + ffprobe on PATH and a decoder other than cv2, see the module docstring), otherwise OpenCV's seek: exact only on
        files with no dropped frames. Costs a decode from the keyframe before f (up to a second of 8K: ~3-5 s on CPU), so
        use frames() for runs of frames. Raises IndexError past the end."""
        self._check_open()
        if f < 0 or (self.n_frames and f >= self.n_frames):
            raise IndexError(f"frame {f} outside 0..{self.n_frames - 1}")
        _ = self.decoder
        slots = _Slots((self.height, self.width, 3), 0, self._stop)
        gen = self._source(f, f + 1, 1, [], slots)
        try:
            for _, _, buf in gen:
                return buf
        finally:
            gen.close()
        raise IndexError(f"frame {f} is past the end of {self.path}")

    def _check_open(self):
        if self._stop.is_set():
            raise ValueError("this VideoReader is closed")

    def close(self):
        self._stop.set()
        for th in list(self._threads):
            th.join(timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


_FFMPEG_MAJOR = []


def _ffmpeg_major():
    """Major version of the ffmpeg on PATH (the 'don't touch timestamps' flag was renamed in 5.1)."""
    if not _FFMPEG_MAJOR:
        v = 0                      # 0 = unknown (git builds): assume a recent one
        try:
            out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split()
            v = int(out[2].lstrip("nN").split(".")[0].split("-")[0])
        except (IndexError, ValueError, OSError):
            pass
        _FFMPEG_MAJOR.append(v)
    return _FFMPEG_MAJOR[0]
