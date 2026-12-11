"""One decode pass over a video: detect + track vehicles, write the track cache, hand every frame to the consumers.

The 8K video is decoded once. Per processed frame the picture is shrunk so its long side is `imgsz`, the detector and
tracker run on the small copy, the boxes are scaled back to full-resolution display pixels, the frame's line goes into
tracks.jsonl (surveillance/fieldtest/cache.py) and then the FULL-RESOLUTION frame is given to each consumer, so a
plug-in that needs pixels (plates, lane paint, indicator lamps) does not decode the video a second time.

CONSUMER PROTOCOL. A consumer is a plain object with this shape (classes are created with no arguments):

    class Consumer:
        name = "example"                              # also the folder it owns: <cache>/<name>/
        def start(self, meta, out_dir): ...           # meta as in meta.json (n_processed not yet known),
                                                      # out_dir: pathlib.Path of the cache
        def on_frame(self, frame, f, t, objs): ...    # frame: full-res BGR display orientation, READ-ONLY (never draw
                                                      # on it; it is marked non-writeable, drawing raises);
                                                      # objs: [Obj] for this frame, the same as the cache line
        def finish(self): ...                         # write your files under out_dir/<name>/

Calls come from the harvesting thread, one consumer after the other, frames in order. A slow on_frame slows the whole
pass (use your own worker thread if it is heavy); frame is only valid during the call (copy what you keep).
With step > 1 only every step-th frame is offered: on_frame sees the same frames as the cache lines.

OPTIONAL CONSUMERS are loaded when their module exists (and skipped with one log line when it does not):
    surveillance.fieldtest.plates:PlateHarvester
    surveillance.fieldtest.background:BackgroundHarvester
    surveillance.fieldtest.indicators:IndicatorHarvester
An error raised while importing/creating one of them is NOT swallowed: a broken plug-in should stop the run before it
spends an hour on video. An error raised inside start()/on_frame()/finish() disables that consumer only: the traceback is
logged once, the pass continues, and the error is listed in the returned summary and in harvest_errors.json.

REPLAY (replay(), `tools/field_test.py replay`) feeds the same consumers from an existing cache: the video is decoded
again, but the frames and objs offered are exactly the cached ones (same track ids, no detector, no tracker), and
tracks.jsonl / meta.json are never touched. Use it to re-run one consumer after editing it. Its errors go to
replay_errors.json so the harvest record stays as it was.
"""

import importlib
import importlib.util
import itertools
import json
import math
import os
import time
import traceback
from pathlib import Path

import cv2

from . import resources
from .cache import Obj, TrackWriter, VERSION, iter_frames, load_meta, write_meta
from .video import VideoReader

DEFAULT_CONSUMERS = (
    "surveillance.fieldtest.plates:PlateHarvester",
    "surveillance.fieldtest.background:BackgroundHarvester",
    "surveillance.fieldtest.indicators:IndicatorHarvester",
    "surveillance.fieldtest.helmet:HelmetHarvester",
)
LOG_EVERY = 10.0      # seconds between progress lines


def module_exists(modname):
    """True if `modname` can be found without importing it (its parent packages are imported). A module that exists
    but fails to import is NOT 'missing': the caller imports it and the error surfaces."""
    try:
        return importlib.util.find_spec(modname) is not None
    except ModuleNotFoundError as e:
        if e.name and (modname == e.name or modname.startswith(e.name + ".")):
            return False      # the module, or a package above it, is not there
        raise


def discover_consumers(specs=DEFAULT_CONSUMERS, only=None, log=print):
    """Instances of the consumers named by "module:Class" specs whose module exists. `only`: None = all of them, else an
    iterable of module short names ("plates", "background", ...) to keep: an EMPTY one means none (a tracks-only
    pass), an unknown name is an error, not a silent no-op."""
    shorts = {spec.split(":")[0].rsplit(".", 1)[-1] for spec in specs}
    only = None if only is None else set(only)
    if only and only - shorts:
        raise ValueError(f"unknown consumer(s) {sorted(only - shorts)}; known: {sorted(shorts)}")
    found = []
    for spec in specs:
        modname, clsname = spec.split(":")
        short = modname.rsplit(".", 1)[-1]
        if only is not None and short not in only:
            continue
        if not module_exists(modname):
            log(f"consumer {short}: {modname} does not exist yet, skipped")
            continue
        found.append(getattr(importlib.import_module(modname), clsname)())
    return found


def make_detector(model, imgsz, tracker, reid, device, fps, log=print):
    """The project's Detector (surveillance/detector.py), plus track_conf(): Detector.track() drops the confidence
    and the cache stores it, so this one extra method repeats Detector.track's model.track() call and keeps conf.
    `fps` is the rate the TRACKER sees (video fps / step): track_buffer is counted in processed frames."""
    from surveillance.detector import Detector
    from ultralytics.cfg import DEFAULT_CFG_DICT

    class FieldDetector(Detector):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            # Detector passes half=True on CUDA; Ultralytics 8.4 turns that into quantize=16 and warns on EVERY call.
            if self.kw.pop("half", None) and "quantize" in DEFAULT_CFG_DICT:
                self.kw["quantize"] = 16
            elif ("half" not in self.kw and "quantize" not in self.kw and self.device not in ("cpu", "mps", "ane")
                  and os.environ.get("DETECTOR_FP32") != "1"):    # GTX 16-series: see surveillance/detector.py
                self.kw["half"] = True          # an older Ultralytics: the original flag

        id_offset = max_id = resets = fail_streak = 0
        MAX_FAIL_STREAK = 5     # this many failing frames in a row is not a tracker hiccup: stop the pass

        def _track(self, image):
            return self.model.track(image, persist=True, tracker=self.tracker_cfg, classes=self.class_ids, conf=0.1,
                                    imgsz=self.imgsz, agnostic_nms=True, verbose=False, **self.kw)[0]

        def _reset_tracker(self, exc):
            """Start the tracker afresh after it raised. Its id counter restarts at 1, so ids handed out from here on
            are shifted above the highest id used so far: an id never names two vehicles."""
            self.resets += 1
            self.fail_streak += 1
            log(f"[harvest] tracker raised {type(exc).__name__}: {exc}; reset #{self.resets}, ids continue above "
                f"{self.max_id}")
            if self.fail_streak > self.MAX_FAIL_STREAK:
                raise exc
            for tr in getattr(getattr(self.model, "predictor", None), "trackers", None) or []:
                tr.reset()
            self.id_offset = self.max_id

        def track_conf(self, image):
            """[((x1, y1, x2, y2), track_id, class_name, conf)] in the coordinates of `image`.

            A tracker that raises is reset and the frame is tried once more. On video 1 BoT-SORT's Kalman update hit
            a singular matrix after 25,107 frames and ended a paid 40-minute pass; a reset costs a few split tracks
            at that moment instead of the rest of the video."""
            try:
                r = self._track(image)
            except Exception as e:      # numpy.linalg.LinAlgError, and whatever else a tracker throws
                self._reset_tracker(e)
                try:
                    r = self._track(image)
                except Exception as e2:
                    self._reset_tracker(e2)
                    return []
            self.fail_streak = 0
            b = r.boxes
            if b.id is None:
                return []
            ids = [t + self.id_offset for t in b.id.int().tolist()]
            self.max_id = max(self.max_id, max(ids, default=0))
            return [(tuple(xyxy), tid, self.names[c], conf) for xyxy, tid, c, conf in
                    zip(b.xyxy.tolist(), ids, b.cls.int().tolist(), b.conf.tolist())]

    return FieldDetector(model, imgsz=imgsz, backend="pytorch", device=device, tracker=tracker, fps=fps, reid=reid,
                         log=log)


class _Consumers:
    """The consumer protocol with its fault isolation, shared by harvest() and replay(): a consumer that raises is
    logged once (with the traceback), dropped from the rest of the run, and listed in .errors."""

    def __init__(self, consumers, log):
        self.all, self.active, self.errors, self.log = list(consumers), [], [], log
        self.ran = []

    def fail(self, consumer, where, f, exc):
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self.errors.append({"consumer": getattr(consumer, "name", str(consumer)), "where": where, "f": f,
                            "error": f"{type(exc).__name__}: {exc}", "traceback": tb})
        self.log(f"consumer {self.errors[-1]['consumer']} raised in {where}"
                 + (f" at frame {f}" if f is not None else "") + f"; disabled for the rest of the run:\n{tb}")

    def fail_pass(self, f, exc):
        """A failure of the pass itself (detector crash, Ctrl-C, missing frames): not any consumer's fault."""
        self.errors.append({"consumer": None, "where": "pass", "f": f, "error": f"{type(exc).__name__}: {exc}",
                            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))})

    def start(self, meta, out_dir):
        for c in self.all:
            try:
                c.start(dict(meta), out_dir)
                self.active.append(c)
            except Exception as e:
                self.fail(c, "start", None, e)
        self.ran = [c.name for c in self.active]

    def offer(self, frame, f, t, objs):
        frame.flags.writeable = False
        for c in list(self.active):
            try:
                c.on_frame(frame, f, t, objs)
            except Exception as e:
                self.fail(c, "on_frame", f, e)
                self.active.remove(c)

    def finish(self):
        for c in self.active:
            try:
                c.finish()
            except Exception as e:
                self.fail(c, "finish", None, e)

    @property
    def disabled(self):
        return [e["consumer"] for e in self.errors if e["consumer"] is not None]


def _fmt_eta(sec):
    sec = int(max(sec, 0))
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def harvest(video, out_dir, model="bd_vehicles_best.pt", imgsz=960, tracker="botsort", reid=True, step=1, start=0,
            stop=None, device=None, consumers=None, log=print):
    """Run the pass and return a summary dict: {"cache", "meta", "seconds", "overall_fps", "decode_fps", "consumers":
    [names run], "disabled": [names], "errors": [...]}. `consumers`: list of consumer objects, or None to discover
    the optional ones (see the module docstring). `stop` is exclusive; start/stop/step are in file frame numbers."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step = max(1, int(step))
    if reid and tracker != "botsort":
        log(f"tracker {tracker} has no appearance features: running without ReID")
        reid = False
    if consumers is None:
        consumers = discover_consumers(log=log)
    reader = VideoReader(video)
    n_end = reader.n_frames if stop is None else min(stop, reader.n_frames)
    n_total = max(0, math.ceil((n_end - start) / step))
    log(f"video {Path(video).name}: {reader.width}x{reader.height} display (rotation {reader.rotation}), "
        f"{reader.fps:.3f} fps, {reader.n_frames} frames; processing {n_total} (frames {start}..{n_end - 1}, step {step})")
    log(f"decoder: {reader.decoder}" + (f" (others unavailable: {'; '.join(reader.decoder_log)})"
                                        if reader.decoder_log else ""))
    detector = make_detector(model, imgsz, tracker, reid, device, reader.fps / step, log)
    resources.apply_thread_caps(getattr(detector, "device", "cpu") not in ("cpu", "mps", "ane"), log)
    names = [detector.names[i] for i in sorted(detector.names)]
    meta = {"video": str(Path(video).resolve()), "width": reader.width, "height": reader.height, "fps": reader.fps,
            "n_frames": reader.n_frames, "rotation": reader.rotation, "step": step, "det_imgsz": imgsz,
            "tracker": tracker, "reid": bool(reid), "model": str(model), "names": names, "n_processed": 0,
            "f0": start, "f1": start - 1, "version": VERSION, "decoder": reader.decoder}
    info = getattr(reader, "decoder_info", None) or {}      # how the decoder was chosen: mode and the burst's measured fps
    if info:
        meta.update(decoder_mode=info.get("mode"), decoder_probe_fps=info.get("probe_fps"))
    write_meta(out_dir, meta)      # partial: a crashed run still says what it was doing

    cons = _Consumers(consumers, log)
    cons.start(meta, out_dir)

    writer = TrackWriter(out_dir)
    H, W = reader.height, reader.width
    # Shrink so the long side is imgsz. INTER_AREA averages every source pixel into the small picture, so a vehicle 40 px
    # wide at 8K still leaves a 40/4.8 = 8 px smudge of the right colour; INTER_LINEAR/NEAREST would just skip 3 of every 4
    # source pixels and lose it. It costs 6-9 ms at 8K with 8+ OpenCV threads (88 ms with one): the thread cap matters.
    scale = min(1.0, imgsz / max(H, W))
    size = (round(W * scale), round(H * scale))
    budget = {"decode_wait": 0.0, "resize": 0.0, "detect_track": 0.0, "consumers": 0.0, "cache_write": 0.0}
    clock = time.perf_counter
    n_done, f_first, f_last = 0, None, None
    t_begin = last_log = time.time()
    frames = reader.frames(start, stop, step, reuse=True)
    try:
        while True:
            c0 = clock()
            got = next(frames, None)
            if got is None:
                break
            f, t, frame = got
            c1 = clock()
            small = frame if scale == 1.0 else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            sx, sy = W / small.shape[1], H / small.shape[0]
            c2 = clock()
            objs = []
            for (x1, y1, x2, y2), tid, cname, conf in detector.track_conf(small):
                box = (round(min(max(x1 * sx, 0.0), W), 1), round(min(max(y1 * sy, 0.0), H), 1),
                       round(min(max(x2 * sx, 0.0), W), 1), round(min(max(y2 * sy, 0.0), H), 1))
                objs.append(Obj(int(tid), cname, round(float(conf), 3), box))
            c3 = clock()
            writer.write(f, t, objs)
            c4 = clock()
            cons.offer(frame, f, t, objs)
            c5 = clock()
            for key, dt in zip(budget, (c1 - c0, c2 - c1, c3 - c2, c5 - c4, c4 - c3)):
                budget[key] += dt
            n_done += 1
            f_first = f if f_first is None else f_first
            f_last = f
            now = time.time()
            if now - last_log >= LOG_EVERY:
                last_log = now
                rate = n_done / (now - t_begin)
                log(f"[harvest] {n_done}/{n_total} frames ({100 * n_done / max(n_total, 1):.0f}%) at f={f} | "
                    f"decode {reader.decode_fps:.1f} fps | overall {rate:.2f} fps | "
                    f"ETA {_fmt_eta((n_total - n_done) / rate)}")
    except BaseException as e:     # a detector crash or Ctrl-C: keep what exists, say what happened, re-raise below
        fatal = e
        cons.fail_pass(f_last, e)
        log(f"harvest stopped at frame {f_last}: {type(e).__name__}: {e}")
    else:
        fatal = None
    finally:
        frames.close()
        writer.close()
        reader.close()
        detector.close()

    seconds = time.time() - t_begin
    meta.update(n_processed=n_done, f0=start if f_first is None else f_first, f1=start - 1 if f_last is None else f_last)
    if getattr(reader, "decode_fps", 0):
        meta["decode_fps"] = round(float(reader.decode_fps), 2)      # what the decoder really delivered over the whole run
    write_meta(out_dir, meta)
    cons.finish()
    (out_dir / "harvest_errors.json").write_text(json.dumps({"errors": cons.errors}, indent=2) + "\n")
    summary = {"cache": str(out_dir), "meta": meta, "seconds": round(seconds, 1),
               "overall_fps": round(n_done / seconds, 3) if seconds else 0.0,
               "decode_fps": round(reader.decode_fps, 2), "consumers": cons.ran, "disabled": cons.disabled,
               "errors": cons.errors, "budget": {k: round(v, 2) for k, v in budget.items()}}
    log(f"harvest done: {n_done} frames in {_fmt_eta(seconds)} ({summary['overall_fps']} fps), "
        f"consumers {cons.ran or 'none'}, disabled {cons.disabled or 'none'}")
    log("time budget (s): " + ", ".join(f"{k.replace('_', '-')} {v:.1f}" for k, v in budget.items())
        + f" | wall {seconds:.1f}, {n_done} frames, decoder {reader.decoder}")
    if fatal is not None:
        raise fatal
    return summary


def replay(out_dir, consumers=None, only=None, start=None, stop=None, log=print, video=None):
    """Feed the consumers from an existing cache, without detecting or tracking anything.

    The video named in meta.json (or `video`, when the cache has moved to another machine) is decoded again and each
    consumer is offered exactly the frames listed in tracks.jsonl, with the cached objs: same frames, same track ids as
    the harvest, so re-running one consumer after a code change cannot change what it sees. tracks.jsonl and meta.json
    are not touched; errors are written to replay_errors.json (harvest_errors.json keeps the harvest's record).

    consumers: objects, or None to discover the optional ones. only: module short names to discover (None = all, an
    empty list = none), which also filters explicit `consumers` by their .name. start/stop: window in file frame numbers (stop exclusive); only cached
    frames inside it are offered. Returns the same kind of summary as harvest()."""
    out_dir = Path(out_dir)
    meta = load_meta(out_dir)
    path = Path(video or meta["video"])
    if not path.is_file():
        raise FileNotFoundError(f"video {path} not found (the cache was made from {meta['video']}); "
                                f"pass video=... / --video to say where it is now")
    if consumers is None:
        consumers = discover_consumers(only=only, log=log)
    elif only is not None:
        consumers = [c for c in consumers if c.name in set(only)]
    reader = VideoReader(path)
    if (reader.width, reader.height) != (meta["width"], meta["height"]) or abs(reader.fps / meta["fps"] - 1) > 0.01:
        reader.close()
        raise ValueError(f"{path.name} is {reader.width}x{reader.height} at {reader.fps:.3f} fps but the cache was made "
                         f"from {meta['width']}x{meta['height']} at {meta['fps']:.3f} fps: wrong video?")
    if reader.n_frames != meta["n_frames"]:
        log(f"warning: {path.name} has {reader.n_frames} frames, the cache says {meta['n_frames']}")

    def window():
        return (r for r in iter_frames(out_dir) if (start is None or r[0] >= start) and (stop is None or r[0] < stop))

    n_total = sum(1 for _ in window())
    log(f"replay {path.name}: {n_total} cached frames (step {meta['step']}) to offer")
    cons = _Consumers(consumers, log)
    cons.start(meta, out_dir)
    n_done, f_last, frames = 0, None, None
    t_begin = last_log = time.time()
    try:
        rows = window()
        first = next(rows, None)
        if first is not None and cons.active:      # no consumer left to feed: do not decode 8K for nobody
            frames = reader.frames(first[0], stop, meta["step"], reuse=True)
            for cf, ct, objs in itertools.chain([first], rows):
                got = next(frames, None)
                if got is None:
                    raise RuntimeError(f"the video ended before cached frame {cf}")
                if got[0] != cf:
                    raise RuntimeError(f"cache has frame {cf} where the video gave {got[0]}: wrong video?")
                cons.offer(got[2], cf, ct, objs)
                n_done, f_last = n_done + 1, cf
                now = time.time()
                if now - last_log >= LOG_EVERY:
                    last_log = now
                    rate = n_done / (now - t_begin)
                    log(f"[replay] {n_done}/{n_total} frames ({100 * n_done / max(n_total, 1):.0f}%) at f={cf} | "
                        f"decode {reader.decode_fps:.1f} fps | overall {rate:.2f} fps | "
                        f"ETA {_fmt_eta((n_total - n_done) / rate)}")
    except BaseException as e:
        fatal = e
        cons.fail_pass(f_last, e)
        log(f"replay stopped after frame {f_last}: {type(e).__name__}: {e}")
    else:
        fatal = None
    finally:
        if frames is not None:
            frames.close()
        reader.close()

    seconds = time.time() - t_begin
    cons.finish()
    (out_dir / "replay_errors.json").write_text(json.dumps({"errors": cons.errors}, indent=2) + "\n")
    summary = {"cache": str(out_dir), "video": str(path), "frames": n_done, "seconds": round(seconds, 1),
               "overall_fps": round(n_done / seconds, 3) if seconds else 0.0,
               "decode_fps": round(reader.decode_fps, 2), "consumers": cons.ran, "disabled": cons.disabled,
               "errors": cons.errors}
    log(f"replay done: {n_done} frames in {_fmt_eta(seconds)} ({summary['overall_fps']} fps), "
        f"consumers {cons.ran or 'none'}, disabled {cons.disabled or 'none'}")
    if fatal is not None:
        raise fatal
    return summary
