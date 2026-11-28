"""Field-test harness core (surveillance/fieldtest): the track-cache format, consumer discovery and fault isolation,
stage ordering, and that video comes out upright (checked against ffmpeg, which auto-rotates).

    python -m unittest tests.test_fieldtest_core -v

No model is loaded: the detector is replaced by a fake. The 8K checks need Dataset02/dev/*.mp4 and ffmpeg and skip
cleanly without them. Small synthetic videos (made here with OpenCV + ffmpeg) cover rotation 90/180/270 and dropped frames.
"""

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import cache, harvest, resources, stages  # noqa: E402
from surveillance.fieldtest import video as video_mod  # noqa: E402
from surveillance.fieldtest.cache import Obj  # noqa: E402
from surveillance.fieldtest.video import DECODERS, VideoReader  # noqa: E402

DEV = ROOT / "Dataset02" / "dev"
HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def small(frame, w=96):
    """Downscaled grayscale for comparing two decodes of the same picture."""
    h = round(frame.shape[0] * w / frame.shape[1])
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)


def ffmpeg_frame(path, width, height, n=None):
    """Frame 0 (or frame n) as ffmpeg decodes it, auto-rotated by the file's tag, as a (height, width, 3) BGR array."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path)]
    if n:
        cmd += ["-vf", f"select=eq(n\\,{n})", "-vsync", "0"]
    cmd += ["-frames:v", "1", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3)


def decoders_that_work(path):
    """The decoders that pass their open-time probe on this machine (cv2 always; cuda only on a box with NVDEC)."""
    out = []
    for name in DECODERS:
        try:
            with VideoReader(path, decoder=name) as r:
                r.decoder
            out.append(name)
        except RuntimeError:
            pass
    return out


def assert_same_pictures(case, ref, got, tol=1.5):
    """ref/got: {f: small grey picture}. Same frame numbers, each picture closest to the SAME frame of ref (never to a
    neighbour: that would be a duplicated, dropped or shifted frame) and within `tol` grey levels of it."""
    case.assertEqual(sorted(got), sorted(ref))
    for f in got:
        d = {g: float(np.abs(got[f] - ref[g]).mean()) for g in ref if abs(g - f) <= 2}
        case.assertEqual(min(d, key=d.get), f, f"frame {f} looks like frame {min(d, key=d.get)}: {d}")
        case.assertLess(d[f], tol, f"frame {f}: {d[f]:.2f} grey levels from the reference")


# ---------------------------------------------------------------- cache

class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_sample(self):
        with cache.TrackWriter(self.dir) as w:
            w.write(0, 0.0, [Obj(1, "Car", 0.91234, (10.04, 20.06, 110.0, 80.0)), Obj(2, "Bus", 0.5, (0, 0, 5, 5))])
            w.write(2, 0.0667, [])
            w.write(4, 0.1333, [Obj(1, "Car", 0.9, (12.0, 20.0, 112.0, 80.0)), Obj(2, "Truck", 0.6, (1, 1, 6, 6))])
            w.write(6, 0.2, [Obj(2, "Truck", 0.7, (2, 2, 7, 7))])

    def test_line_format_is_exactly_the_contract(self):
        self.write_sample()
        lines = (self.dir / "tracks.jsonl").read_text().splitlines()
        self.assertEqual(len(lines), 4)
        first = json.loads(lines[0])
        self.assertEqual(list(first), ["f", "t", "objs"])
        self.assertEqual(first["f"], 0)
        self.assertEqual(first["objs"][0], [1, "Car", 0.912, 10.0, 20.1, 110.0, 80.0])   # tid, class, conf, x1 y1 x2 y2
        self.assertEqual(json.loads(lines[1]), {"f": 2, "t": 0.0667, "objs": []})        # empty frame still has a line

    def test_round_trip(self):
        self.write_sample()
        frames = list(cache.iter_frames(self.dir))
        self.assertEqual([f for f, _, _ in frames], [0, 2, 4, 6])
        f, t, objs = frames[0]
        self.assertEqual(objs[0], Obj(1, "Car", 0.912, (10.0, 20.1, 110.0, 80.0)))
        self.assertIsInstance(objs[0].box, tuple)
        self.assertEqual(frames[1][2], [])
        by_id = cache.tracks_by_id(self.dir)
        self.assertEqual(sorted(by_id), [1, 2])
        self.assertEqual([f for f, _, _ in by_id[2]], [0, 4, 6])
        self.assertEqual(by_id[2][1][2].cls, "Truck")
        self.assertAlmostEqual(by_id[2][2][1], 0.2)

    def test_track_class_is_the_majority_with_stable_ties(self):
        self.write_sample()
        by_id = cache.tracks_by_id(self.dir)
        self.assertEqual(cache.track_class(by_id[1]), "Car")
        self.assertEqual(cache.track_class(by_id[2]), "Truck")           # Bus once, Truck twice
        tie = [(0, 0.0, Obj(9, "Car", 0.5, (0, 0, 1, 1))), (1, 0.1, Obj(9, "MPV", 0.9, (0, 0, 1, 1)))]
        self.assertEqual(cache.track_class(tie), "MPV")                  # tie -> higher summed confidence
        self.assertEqual(cache.track_class([s[2] for s in tie]), "MPV")  # a plain list of Obj works too
        self.assertIsNone(cache.track_class([]))

    def test_meta_round_trip_and_atomic(self):
        meta = {"video": "x.mp4", "width": 7680, "height": 4320, "fps": 30.0, "n_frames": 10, "rotation": 180,
                "step": 2, "det_imgsz": 960, "tracker": "botsort", "reid": True, "model": "m.pt", "names": ["Car"],
                "n_processed": 5, "f0": 0, "f1": 8, "version": 1}
        cache.write_meta(self.dir, meta)
        self.assertEqual(cache.load_meta(self.dir), meta)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["meta.json"])   # no temp file left behind

    def test_truncated_last_line_is_tolerated_but_a_corrupt_middle_is_not(self):
        self.write_sample()
        path = self.dir / "tracks.jsonl"
        good = path.read_text()
        path.write_text(good + '{"f": 8, "t": 0.26, "ob')
        self.assertEqual(len(list(cache.iter_frames(self.dir))), 4)
        path.write_text('{"f": 0, "t": 0.0, "ob\n' + good)
        with self.assertRaises(ValueError):
            list(cache.iter_frames(self.dir))


# ---------------------------------------------------------------- synthetic videos

def write_base(path, n):
    """n frames, 160x96: a white square moving right, a red tab top-left (shows orientation), the frame number."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 96))
    if not w.isOpened():
        return False
    for i in range(n):
        img = np.empty((96, 160, 3), np.uint8)
        img[:] = (30 + i * 3 % 200, 80, 200 - i * 2 % 150)
        cv2.rectangle(img, (4 + 3 * i % 120, 30), (24 + 3 * i % 120, 50), (255, 255, 255), -1)
        cv2.rectangle(img, (0, 0), (30, 12), (0, 0, 255), -1)
        cv2.putText(img, str(i), (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        w.write(img)
    w.release()
    return True


def make_synthetic(dirpath):
    """base.mp4 (40 frames), rot90/180/270.mp4 (stream copy + rotation tag), gap.mp4 (8 of 120 frames dropped early on,
    keyframes every 8: timestamps fall behind the frame count the way they do in the phone recordings), cut.mp4
    (a stream-copied cut with pre-roll frames at negative timestamps).
    None if ffmpeg or the mp4v writer is missing."""
    if not HAVE_FFMPEG:
        return None
    base, long_ = dirpath / "base.mp4", dirpath / "long.mp4"
    if not (write_base(base, 40) and write_base(long_, 120)):
        return None
    out = {"base": base}
    for rot in (90, 180, 270):
        p = dirpath / f"rot{rot}.mp4"
        # ffmpeg 6 dropped the `rotate` metadata trick (it writes no display matrix); -display_rotation (6.0+) does
        if video_mod._ffmpeg_major() >= 6 or video_mod._ffmpeg_major() == 0:
            cmd = ["ffmpeg", "-v", "error", "-y", "-display_rotation:v:0", str(rot), "-i", str(base), "-c", "copy", str(p)]
        else:
            cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(base), "-c", "copy", "-metadata:s:v:0", f"rotate={rot}", str(p)]
        subprocess.run(cmd, check=True)
        out[rot] = p
    gap = dirpath / "gap.mp4"
    drops = "+".join(f"eq(n\\,{n})" for n in range(5, 45, 5))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(long_), "-vf", f"select='not({drops})'", "-vsync", "vfr",
                    "-c:v", "mpeg4", "-g", "8", "-q:v", "2", str(gap)], check=True)
    out["gap"] = gap
    gop = dirpath / "gop10.mp4"
    cut = dirpath / "cut.mp4"          # copy of frames 10.. of a clip with keyframes every 10: 5 pre-roll frames, like the dev clips
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(base), "-c:v", "mpeg4", "-g", "10", "-q:v", "2", str(gop)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0.5", "-i", str(gop), "-c", "copy", str(cut)], check=True)
    out["cut"] = cut
    return out


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg and ffprobe")
class SyntheticVideoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vids = make_synthetic(Path(cls.tmp.name))
        if cls.vids is None:
            raise unittest.SkipTest("OpenCV cannot write mp4v here")
        cls.decoders = decoders_that_work(cls.vids["base"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_rotation_comes_out_like_ffmpegs_autorotate(self):
        with VideoReader(self.vids["base"]) as r:
            self.assertEqual(r.rotation, 0)
            base = next(r.frames())[2]
        seen = set()
        for dec in self.decoders:
            for key, (w, h) in {90: (96, 160), 180: (160, 96), 270: (96, 160)}.items():
                with self.subTest(decoder=dec, rotation=key), VideoReader(self.vids[key], decoder=dec) as r:
                    seen.add(r.rotation)
                    self.assertEqual((r.width, r.height), (w, h))
                    f, t, frame = next(r.frames())
                    self.assertEqual((f, frame.shape), (0, (h, w, 3)))
                    truth = ffmpeg_frame(self.vids[key], w, h)
                    self.assertLess(float(np.abs(frame.astype(int) - truth).max()), 8)   # NVDEC rounds a little differently
                    if key == 180:     # not vacuous: a clip with a half-turn tag really looks different from the original
                        self.assertGreater(float(np.abs(small(frame) - small(base)).mean()), 5)
        self.assertEqual(sorted(seen), [90, 180, 270])

    def sequence(self, key, decoder, reuse=False):
        with VideoReader(self.vids[key], decoder=decoder) as r:
            return {f: small(fr, 128) for f, _, fr in r.frames(0, None, 1, reuse=reuse)}, r.n_frames

    def test_every_decoder_numbers_frames_like_opencv_does(self):
        """Same frame numbers, same pictures, nothing duplicated or dropped: with timestamp holes (gap.mp4) and with
        pre-roll frames at negative timestamps (cut.mp4), in every orientation. OpenCV's sequential read is the reference."""
        counts = {"base": 40, 90: 40, 180: 40, 270: 40, "gap": 112, "cut": 25}
        for key, n in counts.items():
            ref, n_frames = self.sequence(key, "cv2")
            self.assertEqual((len(ref), n_frames), (n, n), key)
            for dec in self.decoders:
                with self.subTest(clip=key, decoder=dec):
                    got, _ = self.sequence(key, dec, reuse=True)
                    assert_same_pictures(self, ref, got)

    def test_reused_frames_are_read_only_views_of_a_small_ring(self):
        with VideoReader(self.vids["base"], queue_size=2) as r:
            plain = {f: fr.copy() for f, _, fr in r.frames()}
            bases = set()
            for f, t, fr in r.frames(reuse=True):
                self.assertFalse(fr.flags.writeable)
                with self.assertRaises(ValueError):
                    fr[0, 0, 0] = 1
                self.assertEqual(float(np.abs(fr.astype(int) - plain[f]).max()), 0, f)    # same pixels as a fresh array
                bases.add(id(fr.base))
            self.assertLessEqual(len(bases), 4)            # 40 frames went through queue_size + 2 = 4 buffers
            f, t, fr = next(r.frames())                    # the default stays safe: a fresh, writeable array you may keep
            self.assertTrue(fr.flags.writeable and fr.base is None)
        with mock.patch.dict(os.environ, {"FIELDTEST_POISON_FRAMES": "1"}), VideoReader(self.vids["base"]) as r:
            gen = r.frames(reuse=True)
            first = next(gen)[2]
            self.assertLess(int(first.min()), 255)
            next(gen)
            self.assertEqual(int(first.min()), 255)        # a frame kept past its call is overwritten: misuse shows up
            gen.close()

    def test_decoder_is_probed_once_chosen_in_order_and_overridable(self):
        calls, orig = [], VideoReader._probe

        def spy(self, name, variant):
            calls.append((name, variant))
            return orig(self, name, variant)

        with mock.patch.object(VideoReader, "_probe", spy), VideoReader(self.vids["base"]) as r:
            list(r.frames(0, 3))
            list(r.frames(0, 3))
            r.read_at(2)
            # (changed: the probe used to stop at the first path that decoded one frame; it now times a burst on every ffmpeg
            # path and keeps the fastest, so after cuda's gpu/plain attempt the software path is probed as well) probed once
            self.assertEqual(len(calls), len(set(calls)))
            self.assertIn(("ffmpeg", "sw"), calls)
            self.assertEqual(r.decoder_info["mode"].split("/")[0], r.decoder)
        # the shape of the (now three-part) probe result is a contract: ok, why, fps
        with mock.patch.object(VideoReader, "_probe", return_value=(False, "no usable GPU", None)):
            with VideoReader(self.vids["base"]) as r:
                self.assertEqual(r.decoder, "cv2")
                self.assertEqual([m.split(":")[0] for m in r.decoder_log], ["cuda/gpu", "cuda/plain", "ffmpeg/sw"])
                self.assertFalse(r.seek_exact)
                self.assertEqual(r.decoder_info["mode"], "cv2")
                self.assertEqual(len(list(r.frames(0, 5))), 5)
            with VideoReader(self.vids["base"], decoder="ffmpeg") as r, self.assertRaises(RuntimeError):
                r.decoder                                                            # forced, so no silent fallback
        with mock.patch.dict(os.environ, {"FIELDTEST_DECODER": "cv2"}):
            with VideoReader(self.vids["base"]) as r:
                self.assertEqual((r.decoder, r.seek_exact), ("cv2", False))
            with VideoReader(self.vids["base"], decoder="ffmpeg") as r:              # an argument beats the environment
                self.assertEqual(r.decoder, "ffmpeg")
        with mock.patch.dict(os.environ, {"FIELDTEST_DECODER": "gpu9000"}), self.assertRaises(ValueError):
            VideoReader(self.vids["base"])

    def test_probe_times_a_burst_and_the_fastest_working_path_wins(self):
        """Hosts exist where ffmpeg accepts -hwaccel cuda, NVDEC does not work and ffmpeg silently decodes in software at 6-8 fps:
        'cuda' decoded a frame, so the old probe believed it. The probe now times a burst; the fastest path that decodes wins,
        and the mode and the measured fps are recorded."""
        def fake(table):
            def probe(self, name, variant):
                key = f"{name}/{variant}"
                return (True, "", table[key]) if key in table else (False, "no usable GPU", None)
            return probe
        base = self.vids["base"]
        with mock.patch.object(VideoReader, "_probe", fake({"cuda/gpu": 7.0, "ffmpeg/sw": 41.0})), VideoReader(base) as r:
            self.assertEqual((r.decoder, r._variant), ("ffmpeg", "sw"))               # "cuda" worked but was slower: not used
            self.assertEqual(r.decoder_info["mode"], "ffmpeg/sw")
            self.assertEqual(r.decoder_info["fps"], 41.0)
            self.assertEqual(r.decoder_info["probe_fps"], {"cuda/gpu": 7.0, "ffmpeg/sw": 41.0})
            self.assertTrue(any("slower than ffmpeg/sw" in m for m in r.decoder_log))
        with mock.patch.object(VideoReader, "_probe", fake({"cuda/gpu": 30.0, "ffmpeg/sw": 7.0})), VideoReader(base) as r:
            self.assertEqual((r.decoder, r._variant, r.decoder_info["fps"]), ("cuda", "gpu", 30.0))
        with mock.patch.object(VideoReader, "_probe", fake({"cuda/gpu": 7.0, "ffmpeg/sw": 7.4})), VideoReader(base) as r:
            self.assertEqual(r.decoder, "cuda")                                       # within 10%: the earlier path in the order
        with mock.patch.object(VideoReader, "_probe", fake({"ffmpeg/sw": None})), VideoReader(base) as r:
            self.assertEqual((r.decoder, r.decoder_info["fps"]), ("ffmpeg", None))    # too short to time: still usable
        with mock.patch.object(VideoReader, "_probe", fake({"cuda/gpu": 30.0})), VideoReader(base, decoder="ffmpeg") as r, \
                self.assertRaises(RuntimeError):
            r.decoder                                                                 # forced and failed: an error

    def test_the_real_probe_measures_a_burst_on_the_synthetic_clip(self):
        with VideoReader(self.vids["base"], decoder="cv2") as r:
            r.decoder
            self.assertEqual(r.decoder_info["mode"], "cv2")
        if "ffmpeg" in self.decoders:
            with VideoReader(self.vids["base"], decoder="ffmpeg") as r:
                r.decoder
                self.assertEqual(r.decoder_info["mode"], "ffmpeg/sw")
                fps = r.decoder_info["fps"]
                self.assertTrue(fps is None or fps > 0)
                self.assertEqual(r.decoder_info["burst_frames"], 12)

    def test_ffmpeg_command_lines(self):
        turn = {0: "", 90: "transpose=clock,", 180: "hflip,vflip,", 270: "transpose=cclock,"}
        for key in ("base", 90, 180, 270):
            with VideoReader(self.vids[key]) as r:
                vf = lambda cmd: cmd[cmd.index("-vf") + 1]                            # noqa: E731
                cmd = r._ffmpeg_cmd("cuda", "gpu", None, 5, 1)
                self.assertEqual(vf(cmd), "scale_cuda=format=yuv420p,hwdownload,format=yuv420p," + turn[r.rotation] + "format=bgr24")
                self.assertEqual((cmd[cmd.index("-hwaccel") + 1], cmd[cmd.index("-hwaccel_output_format") + 1]), ("cuda", "cuda"))
                self.assertEqual(cmd[cmd.index("-frames:v") + 1], "5")
                self.assertLess(cmd.index("-noautorotate"), cmd.index("-i"))        # we turn the picture, ffmpeg must not
                self.assertEqual(cmd[-5:], ["-pix_fmt", "bgr24", "-f", "rawvideo", "-"])
                cmd = r._ffmpeg_cmd("cuda", "plain", 1.5, None, 3)
                self.assertEqual(vf(cmd), "select=not(mod(n\\,3)),format=yuv420p," + turn[r.rotation] + "format=bgr24")
                self.assertNotIn("-hwaccel_output_format", cmd)
                self.assertNotIn("-frames:v", cmd)
                self.assertLess(cmd.index("-ss"), cmd.index("-i"))
                self.assertEqual(cmd[cmd.index("-ss") + 1], "1.50000")
                cmd = r._ffmpeg_cmd("ffmpeg", "sw", None, 0, 1)
                self.assertEqual(vf(cmd), turn[r.rotation] + "format=bgr24")
                self.assertNotIn("-hwaccel", cmd)
        with VideoReader(self.vids["base"]) as r:
            for major, flag in ((4, ["-vsync", "0"]), (5, ["-vsync", "0"]), (6, ["-fps_mode", "passthrough"]),
                                (0, ["-fps_mode", "passthrough"])):
                with mock.patch.object(video_mod, "_FFMPEG_MAJOR", [major]):
                    cmd = r._ffmpeg_cmd("ffmpeg", "sw", None, 0, 1)
                    i = cmd.index(flag[0])
                    self.assertEqual(cmd[i:i + 2], flag, major)                      # never let ffmpeg duplicate/drop frames
            with mock.patch.dict(os.environ, {"FIELDTEST_CPUS": "3"}):
                cmd = r._ffmpeg_cmd("ffmpeg", "sw", None, 0, 1)
                self.assertEqual((cmd[cmd.index("-threads") + 1], cmd[cmd.index("-filter_threads") + 1]), ("3", "3"))
            with mock.patch.dict(os.environ, {"FIELDTEST_CPUS": "40"}):
                self.assertEqual(r._ffmpeg_cmd("ffmpeg", "sw", None, 0, 1)[r._ffmpeg_cmd("ffmpeg", "sw", None, 0, 1).index("-threads") + 1], "16")
                cmd = r._ffmpeg_cmd("cuda", "gpu", None, 0, 1)
                self.assertEqual(cmd[cmd.index("-threads") + 1], "6")

    def test_random_access_is_frame_exact_in_every_orientation(self):
        for key in (90, 180, 270):
            with self.subTest(rotation=key), VideoReader(self.vids[key]) as r:
                seq = {f: fr.copy() for f, _, fr in r.frames(0, 30)}
                for k in (1, 9, 17, 29):
                    self.assertLess(float(np.abs(r.read_at(k).astype(int) - seq[k]).max()), 4, k)
                got = [(f, float(np.abs(fr.astype(int) - seq[f]).max()) < 4) for f, _, fr in r.frames(12, 24, 5)]
                self.assertEqual(got, [(12, True), (17, True), (22, True)])

    def test_dropped_frames_do_not_shift_frame_numbers(self):
        """gap.mp4 lost 8 frames early on, so its timestamps run ahead of the frame count by up to ~4 frames:
        OpenCV's seek (timestamp x average fps) returns the wrong frame there, read_at must not."""
        with VideoReader(self.vids["gap"]) as r:
            seq = {f: fr.copy() for f, _, fr in r.frames()}
            self.assertEqual(sorted(seq), list(range(112)))
            self.assertEqual(r.n_frames, 112)
            self.assertTrue(r.seek_exact)
            for k in (4, 5, 6, 39, 44, 45, 46, 60, 100, 111):
                self.assertLess(float(np.abs(r.read_at(k).astype(int) - seq[k]).max()), 4, k)
            with self.assertRaises(IndexError):
                r.read_at(112)
            self.assertEqual([f for f, _, _ in r.frames(100, None, 5)], [100, 105, 110])
            got = [(f, float(np.abs(fr.astype(int) - seq[f]).max()) < 4) for f, _, fr in r.frames(44, 52, 3)]
            self.assertEqual(got, [(44, True), (47, True), (50, True)])

    def test_times_are_frame_over_fps_and_step_skips(self):
        with VideoReader(self.vids["base"]) as r:
            rows = [(f, t) for f, t, _ in r.frames(2, 20, 6)]
            self.assertEqual([f for f, _ in rows], [2, 8, 14])
            for f, t in rows:
                self.assertAlmostEqual(t, f / r.fps)

    def test_stopping_early_stops_the_decode_thread(self):
        with VideoReader(self.vids["base"], queue_size=2) as r:
            gen = r.frames()
            next(gen)
            gen.close()
            self.assertFalse([t for t in threading.enumerate() if t.name == "video-decode" and t.is_alive()])
        with self.assertRaises(ValueError):
            list(r.frames())            # closed readers refuse instead of silently yielding nothing


# ---------------------------------------------------------------- 8K clips: the rotation proof

DEV_CLIPS = {"v1_a": (4320, 7680), "v2_a": (7680, 4320), "v2_b": (7680, 4320)}    # display (width, height)


@unittest.skipUnless(HAVE_FFMPEG and all((DEV / f"{c}.mp4").exists() for c in DEV_CLIPS),
                     "needs ffmpeg and Dataset02/dev/{v1_a,v2_a,v2_b}.mp4")
class DevClipRotationTests(unittest.TestCase):
    def test_frame_zero_is_upright_and_matches_ffmpeg(self):
        for clip, (w, h) in DEV_CLIPS.items():
            with self.subTest(clip=clip):
                path = DEV / f"{clip}.mp4"
                with VideoReader(path) as r:
                    self.assertEqual((r.width, r.height), (w, h))
                    self.assertEqual(r.rotation, 90 if clip == "v1_a" else 180)
                    f, t, frame = next(r.frames())
                self.assertEqual(frame.shape, (h, w, 3))
                truth = ffmpeg_frame(path, w, h)
                ours, ref = small(frame), small(truth)
                good = float(np.abs(ours - ref).mean())
                wrong = float(np.abs(ours - small(cv2.rotate(truth, cv2.ROTATE_180))).mean())
                self.assertLess(good, 2.0, f"{clip}: differs from ffmpeg by {good:.2f} grey levels")
                self.assertLess(good * 5, wrong, f"{clip}: a half-turn would differ by {wrong:.1f}, ours {good:.2f}")

    def test_random_access_matches_sequential_decode(self):
        with VideoReader(DEV / "v2_a.mp4") as r:
            seq = {f: small(fr) for f, _, fr in r.frames(0, 14)}
            self.assertEqual(float(np.abs(small(r.read_at(12)) - seq[12]).max()), 0)
            self.assertEqual([f for f, _, _ in r.frames(10, 13)], [10, 11, 12])


@unittest.skipUnless(HAVE_FFMPEG and all((DEV / f"{c}.mp4").exists() for c in DEV_CLIPS),
                     "needs ffmpeg and Dataset02/dev/{v1_a,v2_a,v2_b}.mp4")
class DevClipDecoderTests(unittest.TestCase):
    """The faster decoders must hand out the same frames as OpenCV's sequential read, which defines frame numbers.
    Tolerance: pictures within 1.5 grey levels (mean, 192 px wide) and, at full resolution, a mean difference under 1.5
    with 99.9% of pixels within 12 levels (NVDEC and software HEVC decoders round slightly differently); and each frame
    is closest to ITS frame of the reference, never to a neighbour."""
    FULL = {"v1": ROOT / "Dataset02" / "20261116_141252.mp4", "v2": ROOT / "Dataset02" / "20261116_143408.mp4"}

    def grab(self, path, decoder, n):
        with VideoReader(path, decoder=decoder) as r:
            r.decoder
            first = None
            pics = {}
            for f, t, fr in r.frames(0, n, 1, reuse=True):
                pics[f] = small(fr, 192)
                if f == 0:
                    first = fr.copy()
            return pics, first

    def compare(self, path, n):
        ref, ref0 = self.grab(path, "cv2", n)
        self.assertEqual(sorted(ref), list(range(n)))
        for dec in ("cuda", "ffmpeg"):
            try:
                got, got0 = self.grab(path, dec, n)
            except RuntimeError:
                continue                        # this decoder is not available on this machine
            with self.subTest(clip=Path(path).name, decoder=dec):
                assert_same_pictures(self, ref, got)
                diff = np.abs(got0.astype(np.int16) - ref0)
                self.assertLess(float(diff.mean()), 1.5)
                self.assertLessEqual(float(np.percentile(diff[::7, ::7], 99.9)), 12)

    def test_dev_clips_all_decoders_agree(self):
        for clip in DEV_CLIPS:
            self.compare(DEV / f"{clip}.mp4", 6)

    @unittest.skipUnless(all(p.exists() for p in FULL.values()), "needs the full videos in Dataset02/")
    def test_start_of_the_full_videos_crosses_a_timestamp_gap(self):
        """The phone dropped frames: video 1 after ~frame 11, video 2 between frames 0 and 1. A decoder that 'fixed'
        timestamps by duplicating a frame would shift every later frame by one and fail the neighbour check."""
        for name, n in (("v1", 14), ("v2", 5)):
            out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                                  "-read_intervals", "%+#30", "-of", "csv=p=0", str(self.FULL[name])],
                                 capture_output=True, text=True).stdout.split()
            pts = sorted(float(x) for x in out)[:n + 1]
            self.assertGreater(max(b - a for a, b in zip(pts, pts[1:])), 0.05, f"{name}: no timestamp gap in the first {n} frames")
            self.compare(self.FULL[name], n)


# ---------------------------------------------------------------- consumers and harvest

class FakeDetector:
    """Stands in for the YOLO + tracker: one car that moves right, nothing on every third processed frame."""
    names = {0: "Car", 1: "Bus"}
    closed = False
    calls = 0

    def track_conf(self, image):
        self.calls += 1
        self.shape = image.shape
        if self.calls % 3 == 0:
            return []
        x = 5 * self.calls
        return [((x, 10, x + 20, 30), 7, "Car", 0.9), ((2, 2, 8, 8), 8, "Bus", 0.4)]

    def close(self):
        FakeDetector.closed = True


class Recorder:
    name = "recorder"

    def __init__(self):
        self.started, self.frames, self.finished, self.writable = None, [], False, []

    def start(self, meta, out_dir):
        self.started = (meta, out_dir)

    def on_frame(self, frame, f, t, objs):
        self.frames.append((f, t, frame.shape, [o.tid for o in objs]))
        self.writable.append(frame.flags.writeable)

    def finish(self):
        self.finished = True
        out = self.started[1] / self.name
        out.mkdir(exist_ok=True)
        (out / "n.json").write_text(json.dumps(len(self.frames)))


class Exploder(Recorder):
    name = "exploder"

    def on_frame(self, frame, f, t, objs):
        super().on_frame(frame, f, t, objs)
        if len(self.frames) == 3:
            raise RuntimeError("boom on third frame")


class Drawer(Recorder):
    name = "drawer"

    def on_frame(self, frame, f, t, objs):
        cv2.rectangle(frame, (0, 0), (5, 5), (0, 0, 255), 1)     # forbidden: frames are read-only


class BadStart(Recorder):
    name = "badstart"

    def start(self, meta, out_dir):
        raise ValueError("cannot start")


class BadFinish(Recorder):
    name = "badfinish"

    def finish(self):
        raise OSError("disk full")


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg and ffprobe")
class HarvestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.vids = make_synthetic(Path(cls.tmp.name))
        if cls.vids is None:
            raise unittest.SkipTest("OpenCV cannot write mp4v here")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_harvest(self, consumers, video="base", **kw):
        out = Path(tempfile.mkdtemp(dir=self.tmp.name))
        seen = {}

        def fake_make(model, imgsz, tracker, reid, device, fps, log=print):
            seen.update(imgsz=imgsz, tracker=tracker, reid=reid, fps=fps, det=FakeDetector())
            return seen["det"]

        logs = []
        FakeDetector.closed = False
        orig = harvest.make_detector
        harvest.make_detector = fake_make
        try:
            summary = harvest.harvest(self.vids[video], out, consumers=consumers, log=logs.append, **kw)
        finally:
            harvest.make_detector = orig
        return out, summary, logs, seen

    def test_cache_scaling_and_consumer_frames(self):
        rec = Recorder()
        out, summary, logs, seen = self.run_harvest([rec], imgsz=80, step=2, start=2, stop=30)
        self.assertEqual(seen["fps"], summary["meta"]["fps"] / 2)               # the tracker sees fps / step
        self.assertEqual((seen["tracker"], seen["reid"]), ("botsort", True))     # BoT-SORT + ReID by default
        meta = cache.load_meta(out)
        self.assertEqual((meta["n_processed"], meta["f0"], meta["f1"], meta["step"], meta["det_imgsz"]), (14, 2, 28, 2, 80))
        self.assertEqual((meta["width"], meta["height"], meta["rotation"], meta["version"]), (160, 96, 0, 1))
        self.assertEqual(meta["names"], ["Car", "Bus"])
        self.assertEqual(Path(meta["video"]), self.vids["base"].resolve())
        frames = list(cache.iter_frames(out))
        self.assertEqual([f for f, _, _ in frames], list(range(2, 30, 2)))
        self.assertAlmostEqual(frames[3][1], 8 / meta["fps"], places=3)
        # frame 160x96 shrunk to 80x48 for the detector, boxes scaled back x2 to full-resolution pixels
        self.assertEqual(seen["det"].shape, (48, 80, 3))
        first = frames[0][2][0]
        self.assertEqual((first.tid, first.cls, first.conf, first.box), (7, "Car", 0.9, (10.0, 20.0, 50.0, 60.0)))
        self.assertEqual(frames[2][2], [])                                       # the fake saw nothing on call 3
        # the consumer got the FULL-resolution frame, read-only, and the same objs as the cache line
        self.assertEqual({fr[2] for fr in rec.frames}, {(96, 160, 3)})
        self.assertEqual(rec.writable, [False] * 14)
        self.assertEqual([fr[0] for fr in rec.frames], list(range(2, 30, 2)))
        self.assertEqual(rec.started[0]["n_processed"], 0)                       # not known yet at start()
        self.assertEqual(rec.started[1], out)
        self.assertTrue(rec.finished)
        self.assertEqual(json.loads((out / "recorder" / "n.json").read_text()), 14)
        self.assertEqual(json.loads((out / "harvest_errors.json").read_text()), {"errors": []})
        self.assertTrue(FakeDetector.closed)

    def test_tracks_only_pass_reports_decoder_and_time_budget(self):
        out, summary, logs, _ = self.run_harvest([], step=2)
        self.assertEqual(summary["consumers"], [])
        self.assertIn(cache.load_meta(out)["decoder"], DECODERS)
        self.assertEqual(cache.load_meta(out)["n_processed"], 20)
        self.assertEqual(list(summary["budget"]), ["decode_wait", "resize", "detect_track", "consumers", "cache_write"])
        line = [m for m in logs if m.startswith("time budget (s):")]
        self.assertEqual(len(line), 1)
        for word in ("decode-wait", "resize", "detect-track", "consumers", "cache-write", "wall", "20 frames", "decoder"):
            self.assertIn(word, line[0])
        self.assertTrue(any(m.startswith("decoder: ") for m in logs))
        self.assertTrue(any(m.startswith("threads: ") for m in logs))

    def test_a_failing_consumer_is_disabled_and_the_pass_goes_on(self):
        good, bad, drawer = Recorder(), Exploder(), Drawer()
        out, summary, logs, _ = self.run_harvest([bad, good, drawer, BadStart(), BadFinish()])
        self.assertEqual(len(list(cache.iter_frames(out))), 40)                  # nobody stopped the pass
        self.assertEqual(len(good.frames), 40)
        self.assertEqual(len(bad.frames), 3)                                     # disabled after the third frame
        self.assertTrue(good.finished and not bad.finished)
        self.assertEqual(sorted(summary["disabled"]), ["badfinish", "badstart", "drawer", "exploder"])
        by = {e["consumer"]: e for e in summary["errors"]}
        self.assertEqual((by["exploder"]["where"], by["exploder"]["f"]), ("on_frame", 2))
        self.assertIn("boom on third frame", by["exploder"]["error"])
        self.assertIn("Traceback", by["exploder"]["traceback"])
        self.assertEqual(by["badstart"]["where"], "start")
        self.assertEqual(by["badfinish"]["where"], "finish")
        self.assertEqual((by["drawer"]["where"], by["drawer"]["f"]), ("on_frame", 0))   # drawing on a frame raises
        self.assertEqual(summary["consumers"], ["exploder", "recorder", "drawer", "badfinish"])
        saved = json.loads((out / "harvest_errors.json").read_text())["errors"]
        self.assertEqual(sorted(e["consumer"] for e in saved), sorted(by))
        self.assertEqual(sum("boom on third frame" in line for line in logs), 1)         # the traceback is logged once

    def test_replay_matches_the_harvest_frame_for_frame(self):
        class Pixels(Recorder):
            name = "pixels"

            def __init__(self):
                super().__init__()
                self.img, self.objs = {}, {}

            def on_frame(self, frame, f, t, objs):
                self.img[f], self.objs[f] = frame.copy(), objs

        first = Pixels()
        out, summary, _, _ = self.run_harvest([first], step=2)
        before = {n: (out / n).read_bytes() for n in ("tracks.jsonl", "meta.json", "harvest_errors.json")}
        moved = Path(self.tmp.name) / "moved.mp4"                     # the cache travels: the video is elsewhere now
        shutil.copy(self.vids["base"], moved)
        meta = cache.load_meta(out)
        meta["video"] = "/no/such/machine/base.mp4"
        cache.write_meta(out, meta)
        before["meta.json"] = (out / "meta.json").read_bytes()
        with self.assertRaises(FileNotFoundError) as cm:
            harvest.replay(out, consumers=[Pixels()], log=lambda *_: None)
        self.assertIn("--video", str(cm.exception))
        # no detector may be built: replay must not need a model
        orig = harvest.make_detector
        harvest.make_detector = lambda *a, **k: self.fail("replay built a detector")
        try:
            again = Pixels()
            res = harvest.replay(out, consumers=[again], video=moved, log=lambda *_: None)
            window = Pixels()
            harvest.replay(out, consumers=[window], start=20, stop=31, video=moved, log=lambda *_: None)
        finally:
            harvest.make_detector = orig
        self.assertEqual(res["frames"], 20)
        self.assertEqual(sorted(again.img), sorted(first.img))
        self.assertEqual(again.objs, first.objs)                       # the very same objs: track ids cannot move
        for f in first.img:
            self.assertLess(float(np.abs(again.img[f].astype(int) - first.img[f]).max()), 4, f)
        self.assertEqual(sorted(window.img), [20, 22, 24, 26, 28, 30])
        for f in window.img:
            self.assertLess(float(np.abs(window.img[f].astype(int) - first.img[f]).max()), 4, f)
        for n in ("tracks.jsonl", "meta.json", "harvest_errors.json"):
            self.assertEqual((out / n).read_bytes(), before[n], n)
        self.assertEqual(json.loads((out / "replay_errors.json").read_text()), {"errors": []})

    def test_a_crashing_detector_leaves_a_readable_partial_cache(self):
        class Dies(FakeDetector):
            def track_conf(self, image):
                if self.calls >= 5:
                    raise RuntimeError("CUDA out of memory")
                return super().track_conf(image)

        out = Path(tempfile.mkdtemp(dir=self.tmp.name))
        orig = harvest.make_detector
        harvest.make_detector = lambda *a, **k: Dies()
        try:
            with self.assertRaises(RuntimeError):
                harvest.harvest(self.vids["base"], out, consumers=[], log=lambda *_: None)
        finally:
            harvest.make_detector = orig
        self.assertEqual(cache.load_meta(out)["n_processed"], 5)
        self.assertEqual(len(list(cache.iter_frames(out))), 5)
        err = json.loads((out / "harvest_errors.json").read_text())["errors"]
        self.assertEqual((err[0]["where"], err[0]["consumer"]), ("pass", None))
        self.assertIn("CUDA out of memory", err[0]["error"])


# ---------------------------------------------------------------- replay (no video decoding, no model)

class FakeReader:
    """Stands in for VideoReader: frame f is a 64x48 picture filled with f % 251, so a consumer can tell which frame it got."""
    size = (64, 48)
    n = 100
    label_shift = 0
    calls, opened = [], []

    def __init__(self, path, queue_size=3):
        FakeReader.opened.append(str(path))
        self.width, self.height = self.size
        self.fps, self.n_frames, self.rotation, self.decode_fps = 30.0, self.n, 0, 0.0
        self.decoder, self.decoder_log = "cv2", []

    def frames(self, start=0, stop=None, step=1, reuse=False):
        FakeReader.calls.append((start, stop, step))
        f = start
        while f < (self.n if stop is None else min(stop, self.n)):
            yield f + self.label_shift, f / self.fps, np.full((self.height, self.width, 3), f % 251, np.uint8)
            f += step

    def close(self):
        pass


class ReplayTests(unittest.TestCase):
    FRAMES = list(range(4, 20, 2))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "cache"
        self.video = Path(self.tmp.name) / "v.mp4"
        self.video.write_bytes(b"not a real video: FakeReader never opens it")
        meta = {"video": str(self.video), "width": 64, "height": 48, "fps": 30.0, "n_frames": 100, "rotation": 0,
                "step": 2, "det_imgsz": 960, "tracker": "botsort", "reid": True, "model": "m.pt", "names": ["Car"],
                "n_processed": len(self.FRAMES), "f0": 4, "f1": 18, "version": 1}
        cache.write_meta(self.dir, meta)
        with cache.TrackWriter(self.dir) as w:
            for i, f in enumerate(self.FRAMES):
                w.write(f, f / 30.0, [] if i == 3 else [Obj(7, "Car", 0.9, (1.0 + i, 2.0, 20.0, 30.0)),
                                                        Obj(100 + i, "Bus", 0.5, (3.0, 3.0, 9.0, 9.0))])
        (self.dir / "harvest_errors.json").write_text('{"errors": [{"consumer": "kept", "where": "on_frame"}]}\n')
        FakeReader.calls, FakeReader.opened = [], []
        FakeReader.size, FakeReader.n, FakeReader.label_shift = (64, 48), 100, 0
        patch = mock.patch.object(harvest, "VideoReader", FakeReader)
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(harvest, "make_detector", lambda *a, **k: self.fail("replay built a detector"))
        patch.start()
        self.addCleanup(patch.stop)

    def snapshot(self):
        return {n: (self.dir / n).read_bytes() for n in ("tracks.jsonl", "meta.json", "harvest_errors.json")}

    def replay(self, consumers, **kw):
        return harvest.replay(self.dir, consumers=consumers, log=lambda *_: None, **kw)

    def test_offers_exactly_the_cached_frames_and_objs(self):
        rec, before = Recorder(), self.snapshot()
        res = self.replay([rec])
        cached = list(cache.iter_frames(self.dir))
        self.assertEqual([fr[0] for fr in rec.frames], self.FRAMES)
        self.assertEqual([fr[3] for fr in rec.frames], [[o.tid for o in objs] for _, _, objs in cached])   # ids as cached
        self.assertEqual(rec.frames[3][3], [])                                  # an empty cached frame is offered too
        self.assertEqual(rec.writable, [False] * len(self.FRAMES))
        self.assertEqual(FakeReader.calls, [(4, None, 2)])                       # starts at the first cached frame, cache's step
        self.assertEqual(rec.started[0]["step"], 2)
        self.assertEqual(rec.started[1], self.dir)
        self.assertTrue(rec.finished)
        self.assertEqual(json.loads((self.dir / "recorder" / "n.json").read_text()), len(self.FRAMES))
        self.assertEqual(self.snapshot(), before)                                # tracks, meta, harvest record untouched
        self.assertEqual(json.loads((self.dir / "replay_errors.json").read_text()), {"errors": []})
        self.assertEqual((res["frames"], res["consumers"], res["disabled"]), (len(self.FRAMES), ["recorder"], []))

    def test_the_consumer_gets_the_picture_of_the_frame_it_is_told(self):
        seen = []

        class Pix(Recorder):
            name = "pix"

            def on_frame(self, frame, f, t, objs):
                seen.append((f, int(frame[0, 0, 0]), t))

        self.replay([Pix()])
        self.assertEqual([(f, v) for f, v, _ in seen], [(f, f % 251) for f in self.FRAMES])
        self.assertAlmostEqual(seen[2][2], 8 / 30.0, places=3)

    def test_window_offers_only_cached_frames_inside_it(self):
        rec = Recorder()
        self.replay([rec], start=8, stop=15)
        self.assertEqual([fr[0] for fr in rec.frames], [8, 10, 12, 14])
        self.assertEqual(FakeReader.calls, [(8, 15, 2)])
        rec = Recorder()
        self.replay([rec], start=11)                                             # between cached frames: next one on the grid
        self.assertEqual([fr[0] for fr in rec.frames], [12, 14, 16, 18])
        rec = Recorder()
        self.assertEqual(self.replay([rec], start=50)["frames"], 0)              # nothing cached there: no decoding, no crash
        self.assertTrue(rec.finished)
        self.assertEqual(len(FakeReader.calls), 2)

    def test_a_failing_consumer_is_disabled_and_recorded_apart_from_the_harvest(self):
        good, bad = Recorder(), Exploder()
        before = self.snapshot()
        res = self.replay([bad, good, BadStart()])
        self.assertEqual(len(good.frames), len(self.FRAMES))
        self.assertEqual(len(bad.frames), 3)
        self.assertEqual(sorted(res["disabled"]), ["badstart", "exploder"])
        saved = json.loads((self.dir / "replay_errors.json").read_text())["errors"]
        self.assertEqual(sorted(e["consumer"] for e in saved), ["badstart", "exploder"])
        self.assertEqual((self.dir / "harvest_errors.json").read_bytes(), before["harvest_errors.json"])
        self.assertEqual(self.snapshot(), before)

    def test_only_filters_explicit_consumers_by_name(self):
        a, b = Recorder(), Exploder()
        res = self.replay([a, b], only=["recorder"])
        self.assertEqual(res["consumers"], ["recorder"])
        self.assertEqual(len(b.frames), 0)

    def test_only_none_feeds_nobody_and_does_not_decode(self):
        rec = Recorder()
        res = self.replay([rec], only=[])
        self.assertEqual((res["consumers"], res["frames"], FakeReader.calls), ([], 0, []))
        self.assertFalse(rec.finished)

    def test_video_override_and_missing_video(self):
        meta = cache.load_meta(self.dir)
        meta["video"] = "/no/such/machine/v.mp4"
        cache.write_meta(self.dir, meta)
        with self.assertRaises(FileNotFoundError) as cm:
            self.replay([Recorder()])
        self.assertIn("video=", str(cm.exception))
        self.assertEqual(FakeReader.opened, [])
        res = self.replay([Recorder()], video=self.video)
        self.assertEqual(res["video"], str(self.video))
        self.assertEqual(FakeReader.opened, [str(self.video)])

    def test_a_video_that_does_not_belong_to_the_cache_is_refused(self):
        FakeReader.size = (128, 96)
        with self.assertRaises(ValueError):
            self.replay([Recorder()])
        FakeReader.size = (64, 48)
        FakeReader.label_shift = 1                                               # decoder numbers frames differently
        rec = Recorder()
        with self.assertRaises(RuntimeError):
            self.replay([rec])
        self.assertTrue(rec.finished)                                            # consumers still get to write what they have
        errs = json.loads((self.dir / "replay_errors.json").read_text())["errors"]
        self.assertEqual((errs[0]["where"], errs[0]["consumer"]), ("pass", None))
        FakeReader.label_shift, FakeReader.n = 0, 10                             # video shorter than the cache
        with self.assertRaises(RuntimeError):
            self.replay([Recorder()])


# ---------------------------------------------------------------- discovery and stages

class PackageFixture(unittest.TestCase):
    """A throw-away importable package on sys.path, removed (with its modules) afterwards."""

    def make_package(self, name, files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pkg = Path(tmp.name) / name
        pkg.mkdir()
        (pkg / "__init__.py").write_text("")
        for fname, body in files.items():
            (pkg / fname).write_text(textwrap.dedent(body))
        sys.path.insert(0, tmp.name)
        self.addCleanup(sys.path.remove, tmp.name)
        self.addCleanup(lambda: [sys.modules.pop(m) for m in list(sys.modules) if m == name or m.startswith(name + ".")])
        importlib.invalidate_caches()
        return name


class DiscoveryTests(PackageFixture):
    def test_existing_modules_load_missing_ones_are_skipped_with_a_log_line(self):
        pkg = self.make_package("ft_fake_consumers", {"alpha.py": """
            class Alpha:
                name = "alpha"
            """, "beta.py": """
            class Beta:
                name = "beta"
            """})
        logs = []
        specs = [f"{pkg}.alpha:Alpha", f"{pkg}.missing:Nope", "ft_no_such_package.mod:X", f"{pkg}.beta:Beta"]
        found = harvest.discover_consumers(specs, log=logs.append)
        self.assertEqual([c.name for c in found], ["alpha", "beta"])
        self.assertEqual(len(logs), 2)
        self.assertIn("missing", logs[0])
        self.assertIn("ft_no_such_package", logs[1])

    def test_an_error_inside_an_existing_module_is_not_swallowed(self):
        pkg = self.make_package("ft_fake_broken", {"plates.py": """
            import a_module_that_does_not_exist_anywhere
            class P: pass
            """, "bg.py": """
            class Background:
                def __init__(self):
                    raise RuntimeError("constructor failed")
            """, "nocls.py": "x = 1\n"})
        with self.assertRaises(ModuleNotFoundError):
            harvest.discover_consumers([f"{pkg}.plates:P"], log=lambda *_: None)
        with self.assertRaises(RuntimeError):
            harvest.discover_consumers([f"{pkg}.bg:Background"], log=lambda *_: None)
        with self.assertRaises(AttributeError):
            harvest.discover_consumers([f"{pkg}.nocls:Missing"], log=lambda *_: None)

    def test_only_filters_by_module_name_and_rejects_typos(self):
        pkg = self.make_package("ft_fake_only", {"a.py": "class A:\n    name = 'a'\n", "b.py": "class B:\n    name = 'b'\n"})
        specs = [f"{pkg}.a:A", f"{pkg}.b:B"]
        self.assertEqual([c.name for c in harvest.discover_consumers(specs, only=["b"])], ["b"])
        with self.assertRaises(ValueError):
            harvest.discover_consumers(specs, only=["c"])

    def test_an_empty_only_means_no_consumers_not_all_of_them(self):
        pkg = self.make_package("ft_fake_none", {"a.py": "class A:\n    name = 'a'\n"})
        specs = [f"{pkg}.a:A"]
        self.assertEqual(harvest.discover_consumers(specs, only=[]), [])
        self.assertEqual(len(harvest.discover_consumers(specs, only=None)), 1)
        self.assertEqual(len(harvest.discover_consumers(specs)), 1)

    def test_the_three_documented_consumers_are_the_defaults(self):
        self.assertEqual(harvest.DEFAULT_CONSUMERS, (
            "surveillance.fieldtest.plates:PlateHarvester", "surveillance.fieldtest.background:BackgroundHarvester",
            "surveillance.fieldtest.indicators:IndicatorHarvester",
            "surveillance.fieldtest.helmet:HelmetHarvester"))


class StageTests(PackageFixture):
    def test_fixed_order(self):
        self.assertEqual(stages.STAGES, ("background", "roadmarks", "roadrules", "plates", "indicators", "helmet",
                                         "rules", "render", "report"))
        self.assertLess(stages.STAGES.index("roadrules"), stages.STAGES.index("rules"))   # rules reads its output
        self.assertLess(stages.STAGES.index("helmet"), stages.STAGES.index("rules"))      # rules merges helmet/events.json

    def make_stage_package(self):
        return self.make_package("ft_fake_stages", {"__init__.py": "calls = []\n", "background.py": """
            import ft_fake_stages
            def run(cache_dir, opts):
                ft_fake_stages.calls.append(("background", dict(opts), str(type(cache_dir).__name__)))
                return {"ok": True, "n": 3}
            """, "plates.py": """
            import ft_fake_stages
            def run(cache_dir, opts):
                ft_fake_stages.calls.append(("plates",))
                raise RuntimeError("plate reader exploded")
            """, "rules.py": """
            import ft_fake_stages
            def run(cache_dir, opts):
                ft_fake_stages.calls.append(("rules",))
                return {"violations": 0}
            """, "render.py": "x = 1   # a module with no run(): a consumer-only plug-in\n"})

    def test_missing_stage_module_is_skipped_and_logged(self):
        pkg = self.make_stage_package()
        with tempfile.TemporaryDirectory() as d:
            logs = []
            self.assertIsNone(stages.run_stage("roadmarks", d, {}, logs.append, package=pkg))
            self.assertEqual(len(logs), 1)
            self.assertIn("roadmarks", logs[0])
            self.assertFalse((Path(d) / "stage_roadmarks.json").exists())
            self.assertIsNone(stages.run_stage("render", d, {}, logs.append, package=pkg))     # exists, no run()
            self.assertIn("no run", logs[-1])

    def test_stage_summary_is_saved_and_opts_arrive_as_given(self):
        pkg = self.make_stage_package()
        with tempfile.TemporaryDirectory() as d:
            out = stages.run_stage("background", d, {"lane_width": "3.5"}, lambda *_: None, package=pkg)
            self.assertEqual(out, {"ok": True, "n": 3})
            self.assertEqual(json.loads((Path(d) / "stage_background.json").read_text()), out)
            self.assertEqual(sys.modules[pkg].calls[0], ("background", {"lane_width": "3.5"}, type(Path(d)).__name__))

    def test_run_all_runs_in_order_and_survives_a_failing_stage(self):
        pkg = self.make_stage_package()
        with tempfile.TemporaryDirectory() as d:
            logs = []
            results = stages.run_all(d, {}, logs.append, package=pkg)
            self.assertEqual(list(results), list(stages.STAGES))
            self.assertEqual([c[0] for c in sys.modules[pkg].calls], ["background", "plates", "rules"])
            self.assertEqual(results["background"], {"ok": True, "n": 3})
            self.assertIn("plate reader exploded", results["plates"]["error"])
            self.assertEqual(results["rules"], {"violations": 0})                 # ran after plates failed
            self.assertIsNone(results["roadmarks"])
            saved = json.loads((Path(d) / "stage_plates.json").read_text())
            self.assertIn("Traceback", saved["traceback"])
            self.assertTrue((Path(d) / "stage_rules.json").exists())

    def test_run_stage_propagates_an_error_from_an_existing_stage(self):
        pkg = self.make_stage_package()
        with tempfile.TemporaryDirectory() as d, self.assertRaises(RuntimeError):
            stages.run_stage("plates", d, {}, lambda *_: None, package=pkg)


class CliTests(unittest.TestCase):
    def load_cli(self):
        spec = importlib.util.spec_from_file_location("field_test_cli", ROOT / "tools" / "field_test.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_opt_values_are_strings(self):
        cli = self.load_cli()
        self.assertEqual(cli.parse_opts(["a=1", "b=x=y", "c="]), {"a": "1", "b": "x=y", "c": ""})
        with self.assertRaises(SystemExit):
            cli.parse_opts(["novalue"])

    def test_stage_command_runs_a_stage_and_skips_a_missing_one(self):
        cli = self.load_cli()
        files = {"__init__.py": "calls = []\n", "background.py": """
            import ft_fake_cli_stages
            def run(cache_dir, opts):
                ft_fake_cli_stages.calls.append(dict(opts))
                return {"ok": 1}
            """}
        with tempfile.TemporaryDirectory() as pkgdir, tempfile.TemporaryDirectory() as d:
            pkg = Path(pkgdir) / "ft_fake_cli_stages"
            pkg.mkdir()
            for name, body in files.items():
                (pkg / name).write_text(textwrap.dedent(body))
            sys.path.insert(0, pkgdir)
            importlib.invalidate_caches()
            try:
                with mock.patch.object(stages, "PACKAGE", "ft_fake_cli_stages"), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(["stage", "background", "--out", d, "--opt", "lane_width=3.5"]), 0)
                    self.assertEqual(cli.main(["stage", "roadmarks", "--out", d]), 0)     # no module: skipped, not an error
                self.assertEqual(sys.modules["ft_fake_cli_stages"].calls, [{"lane_width": "3.5"}])
                self.assertEqual(json.loads((Path(d) / "stage_background.json").read_text()), {"ok": 1})
                self.assertFalse((Path(d) / "stage_roadmarks.json").exists())
            finally:
                sys.path.remove(pkgdir)
                for m in [m for m in sys.modules if m.startswith("ft_fake_cli_stages")]:
                    del sys.modules[m]

    def test_only_consumers_none_is_an_explicit_empty_set(self):
        cli = self.load_cli()
        self.assertIsNone(cli.parse_only(None))
        self.assertEqual(cli.parse_only("none"), [])
        self.assertEqual(cli.parse_only(" None "), [])
        self.assertEqual(cli.parse_only("plates, background"), ["plates", "background"])
        self.assertEqual(harvest.discover_consumers(only=cli.parse_only("none"), log=lambda *_: None), [])
        with self.assertRaises(ValueError):                                      # a typo is still an error
            harvest.discover_consumers(only=cli.parse_only("platess"), log=lambda *_: None)


class ResourceTests(unittest.TestCase):
    def test_cpu_allowance_follows_the_cgroup_quota_not_the_visible_cores(self):
        env = {k: v for k, v in os.environ.items() if k != "FIELDTEST_CPUS"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(os, "sched_getaffinity", create=True,
                                                                             return_value=set(range(128))):
            with mock.patch.object(resources, "_cgroup_cores", return_value=13.6):
                self.assertEqual(resources.cpu_allowance(), 14)                  # the pod: 128 visible, ~13.6 allowed
            with mock.patch.object(resources, "_cgroup_cores", return_value=0.4):
                self.assertEqual(resources.cpu_allowance(), 1)
            with mock.patch.object(resources, "_cgroup_cores", return_value=None):
                self.assertEqual(resources.cpu_allowance(), 128)
            with mock.patch.object(os, "sched_getaffinity", create=True, return_value={0, 1, 2, 3}), \
                    mock.patch.object(resources, "_cgroup_cores", return_value=13.6):
                self.assertEqual(resources.cpu_allowance(), 4)                   # taskset smaller than the quota
            with mock.patch.dict(os.environ, {"FIELDTEST_CPUS": "5"}):
                self.assertEqual(resources.cpu_allowance(), 5)

    def test_cgroup_files_v2_and_v1(self):
        def fake_path(files):
            def make(p):
                def read_text():
                    if p not in files:
                        raise FileNotFoundError(p)
                    return files[p]
                return types.SimpleNamespace(read_text=read_text)
            return make

        with mock.patch.object(resources, "Path", fake_path({"/sys/fs/cgroup/cpu.max": "1360000 100000\n"})):
            self.assertAlmostEqual(resources._cgroup_cores(), 13.6)
        with mock.patch.object(resources, "Path", fake_path({"/sys/fs/cgroup/cpu.max": "max 100000\n"})):
            self.assertIsNone(resources._cgroup_cores())
        v1 = {"/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "200000\n", "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n"}
        with mock.patch.object(resources, "Path", fake_path(v1)):
            self.assertEqual(resources._cgroup_cores(), 2.0)
        v1["/sys/fs/cgroup/cpu/cpu.cfs_quota_us"] = "-1\n"
        with mock.patch.object(resources, "Path", fake_path(v1)):
            self.assertIsNone(resources._cgroup_cores())
        with mock.patch.object(resources, "Path", fake_path({})):
            self.assertIsNone(resources._cgroup_cores())

    def test_thread_caps(self):
        fake_torch = types.SimpleNamespace(threads=None, set_num_threads=lambda n: setattr(fake_torch, "threads", n))
        import cv2
        before = cv2.getNumThreads()
        try:
            with mock.patch.dict(sys.modules, {"torch": fake_torch}), mock.patch.object(resources, "cpu_allowance", return_value=14):
                self.assertEqual(resources.apply_thread_caps(True, lambda *_: None), {"cpus": 14, "torch": 4, "cv2": 8})
                self.assertEqual(fake_torch.threads, 4)                          # model on the GPU: torch only prepares
                self.assertEqual(resources.apply_thread_caps(False, lambda *_: None)["torch"], 14)
                self.assertEqual(fake_torch.threads, 14)                         # model on the CPU: everything it may use
            with mock.patch.object(resources, "cpu_allowance", return_value=2):
                self.assertEqual(resources.apply_thread_caps(True, lambda *_: None)["cv2"], 2)
        finally:
            cv2.setNumThreads(before)

    def test_thread_env_never_overrides_the_user(self):
        names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        env = {k: v for k, v in os.environ.items() if k not in names}
        env["OMP_NUM_THREADS"] = "99"
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(resources, "cpu_allowance", return_value=14):
            resources.set_thread_env()
            self.assertEqual((os.environ["OMP_NUM_THREADS"], os.environ["MKL_NUM_THREADS"]), ("99", "14"))


class DegenerateCacheTests(unittest.TestCase):
    """Whatever is uploaded, every post stage finishes (no exception) and the rules say why they did not judge: zero tracks, a
    single short track, a tiny frame, a portrait frame, no background pictures. The video itself is missing here, so the
    stages that need frames (render, plates' sharpening) skip, which is also part of "never crash"."""
    STAGES = ("roadmarks", "roadrules", "indicators", "helmet", "plates", "rules", "render", "report")

    def make(self, w, h, tracks, views=True):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        cache.write_meta(d, {"video": "/nonexistent/none.mp4", "width": w, "height": h, "fps": 30.0, "n_frames": 900, "rotation": 0,
                             "step": 1, "det_imgsz": 960, "tracker": "botsort", "reid": True, "model": "m", "names": [],
                             "n_processed": 40 if tracks else 0, "f0": 0, "f1": 39 if tracks else 0, "version": 1})
        frames = {}
        for tid, smp in tracks.items():
            for f, box in smp:
                frames.setdefault(f, []).append(Obj(tid, "Car", 0.9, box))
        with cache.TrackWriter(d) as wr:
            for f in sorted(frames):
                wr.write(f, f / 30.0, frames[f])
        if views:
            (d / "background").mkdir()
            cv2.imwrite(str(d / "background" / "view0.jpg"), np.full((h, w, 3), 100, np.uint8))
            cv2.imwrite(str(d / "background" / "view0_cov.png"), np.full((h, w), 255, np.uint8))
            (d / "background" / "views.json").write_text(json.dumps({"version": 1, "views": [
                {"id": 0, "ref_f": 0, "image": "background/view0.jpg", "coverage": "background/view0_cov.png", "scale": 1.0,
                 "size": [w, h], "n_samples": 3, "n_stored": 3, "f0": 0, "f1": 39, "t0": 0.0, "t1": 1.3, "n_frames": 40}],
                "motion": "background/motion.jsonl", "n_unregistered_frames": 0}))
            (d / "background" / "motion.jsonl").write_text("".join(
                json.dumps({"f": f, "view": 0, "M": [1, 0, 0, 0, 1, 0]}) + "\n" for f in range(40)))
        return d

    @staticmethod
    def cars(w, h, k=10):
        return {i + 1: [(f, (w * (0.1 + 0.07 * i), h * (0.3 + 0.01 * f), w * (0.15 + 0.07 * i), h * (0.36 + 0.01 * f)))
                        for f in range(40)] for i in range(k)}

    def check(self, d):
        for st in self.STAGES:
            with self.subTest(stage=st):
                summary = stages.run_stage(st, d, {}, log=lambda *_: None)          # must not raise
                if st == "rules":
                    status = summary["rule_status"]
                    for code in ("V4", "V5", "V12", "V13"):
                        for rec in status[code].values():
                            self.assertIn(rec["status"], ("ran", "abstained"))
                            self.assertTrue(rec["status"] == "ran" or rec["reason"])
                    json.dumps(summary, default=str)
        self.assertTrue((d / "report" / "index.html").is_file())
        html = (d / "report" / "index.html").read_text()
        self.assertIn("Which rules could judge this video", html)

    def test_zero_tracks(self):
        self.check(self.make(640, 480, {}))

    def test_zero_tracks_portrait(self):
        self.check(self.make(432, 768, {}))

    def test_tiny_frame(self):
        self.check(self.make(64, 48, self.cars(64, 48)))

    def test_portrait_frame(self):
        self.check(self.make(480, 854, self.cars(480, 854)))

    def test_one_short_track(self):
        self.check(self.make(640, 480, {1: self.cars(640, 480, 1)[1][:5]}))

    def test_no_background_pictures_at_all(self):
        d = self.make(640, 480, self.cars(640, 480), views=False)
        self.check(d)
        st = json.loads((d / "stage_rules.json").read_text())["rule_status"] if (d / "stage_rules.json").is_file() else None
        self.assertIsNotNone(st)
        self.assertIn("not analysed", st["V5"]["0"]["reason"])


if __name__ == "__main__":
    unittest.main()
