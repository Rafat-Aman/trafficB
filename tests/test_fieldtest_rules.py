"""Indicator-lamp detector and lane-line rules of the field test (surveillance/fieldtest/indicators.py, rules.py).

    python -m unittest tests.test_fieldtest_rules -v

Synthetic data only: lamp-evidence grids with known blink patterns, and tracks that drive over hand-made lines. No video,
no GPU, a few seconds. The pieces that depend on other agents' work (background.py, roadmarks.py, turns.py) are replaced
by fixture files / stand-in modules; the V12 decision tests replace the indicator detector by a canned answer so that
what is under test is the crossing logic, and the blink tests test the detector alone.
"""

import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import indicators as ind  # noqa: E402
from surveillance.fieldtest import rules  # noqa: E402
from surveillance.fieldtest.cache import Obj, TrackWriter, write_meta  # noqa: E402

TURNS = "surveillance.fieldtest.turns"


# ============================================================ blink detector

def synth_track(secs=6.0, fps=15.0, left=None, right=None, red_left=None, red_right=None, width=800, jitter=0,
                brake=False, body=False, glints=0.0, occ=0, seed=0, t_start=10.0, edge=0):
    """A TrackData whose evidence grids carry amber lamps on the left (cols 0-10) and right (cols 21-31) of the box.
    left/right: f(t) -> bool, lamp lit or not. jitter: max cell shift of the lamp per frame (box jitter). body: a steady
    amber patch (a yellow paint job). brake: steady red lamps on both sides. glints: probability per frame of a one-frame
    amber spark in a random cell."""
    rng = np.random.default_rng(seed)
    n = int(secs * fps)
    t = t_start + np.arange(n) / fps
    A = rng.integers(0, 8, (n, ind.GRID_H, ind.GRID_W)).astype(np.uint8)
    R = rng.integers(0, 8, (n, ind.GRID_H, ind.GRID_W)).astype(np.uint8)
    for i in range(n):
        dy, dx = (rng.integers(-jitter, jitter + 1, 2) if jitter else (0, 0))
        if body:
            A[i, 4:9, 1:6] = 150 + rng.integers(0, 10)
        if brake:
            R[i, 11:13, 2:5] = 190
            R[i, 11:13, 27:30] = 190
        for fn, col, grid in ((left, 3, A), (right, 28, A), (red_left, 3, R), (red_right, 28, R)):
            if fn is not None and fn(t[i]):
                grid[i, 11 + dy:13 + dy, col + dx:col + dx + 2] = 215
        if rng.random() < glints:
            A[i, rng.integers(0, ind.GRID_H), rng.integers(0, ind.GRID_W)] = 255
    box = np.tile(np.float32([500, 300, 500 + width, 300 + width * 0.6]), (n, 1))
    if jitter:
        box += rng.normal(0, 0.01 * width, box.shape).astype(np.float32)
    return ind.TrackData(1, np.arange(n, dtype=np.int32) * 2, t.astype(np.float32), box,
                         np.full((n, 3), occ, np.uint8), np.full(n, edge, np.uint8), A, R, np.ones(n, np.uint8))


def blink(freq=1.5, duty=0.5, phase=0.0):
    return lambda t: ((t * freq + phase) % 1.0) < duty


def judge(td, facing=-1, fps=15.0, t0=None, t1=None):
    t0 = td.t[0] if t0 is None else t0
    t1 = td.t[-1] if t1 is None else t1
    return ind.judge(td, float(t0), float(t1), facing, 1.0 / fps)


class BlinkDetectorTests(unittest.TestCase):
    def test_left_blink_seen_from_behind_is_the_vehicles_left(self):
        r = judge(synth_track(left=blink()), facing=-1)
        self.assertIs(r["left"], True)
        self.assertIs(r["right"], False)
        self.assertFalse(r["hazard"])
        self.assertGreater(r["confidence"], 0.5)

    def test_same_picture_seen_from_the_front_is_the_vehicles_right(self):
        r = judge(synth_track(left=blink()), facing=+1)
        self.assertIs(r["right"], True)
        self.assertIs(r["left"], False)

    def test_right_blink_at_1_hz_and_2_hz(self):
        for freq in (1.0, 2.0):
            r = judge(synth_track(right=blink(freq)), facing=-1)
            self.assertIs(r["right"], True, freq)
            self.assertIs(r["left"], False, freq)

    def test_15_fps_cache_with_box_jitter(self):
        for seed in range(4):
            r = judge(synth_track(fps=15.0, left=blink(1.4), jitter=1, seed=seed), fps=15.0)
            self.assertIs(r["left"], True, seed)
            self.assertFalse(r["hazard"], seed)

    def test_30_fps_cache(self):
        r = judge(synth_track(fps=30.0, right=blink(1.5)), fps=30.0)
        self.assertIs(r["right"], True)

    def test_steady_body_colour_is_not_a_blink(self):
        """A yellow car: amber evidence is high and constant, which the per-cell off level removes."""
        r = judge(synth_track(body=True))
        self.assertIsNot(r["left"], True)
        self.assertIsNot(r["right"], True)
        r = judge(synth_track(body=True, left=blink()))      # a blink on top of the body colour is still found
        self.assertIs(r["left"], True)

    def test_painted_body_that_never_goes_dark_is_not_a_lamp_and_is_not_proof_of_no_blinking(self):
        """A tan SUV: the lamp spot is amber all the time and wobbles between 150 and 255 with box jitter and shade. The
        wobble is not a blink; and since a real lamp could not be seen against that paint, the answer is None, not False."""
        td = synth_track(secs=6.0)
        rng = np.random.default_rng(5)
        for i in range(len(td.t)):
            td.A[i, 8:12, 8:11] = 150 if (i // 7) % 2 == 0 else 255
            td.A[i, 8:12, 8:11] = np.clip(td.A[i, 8:12, 8:11].astype(int) + rng.integers(-10, 10, (4, 3)), 0, 255)
        r = judge(td)
        self.assertIsNot(r["left"], True)
        self.assertIsNone(r["left"])

    def test_hazard_lamps_both_sides_in_step(self):
        r = judge(synth_track(left=blink(), right=blink()))
        self.assertTrue(r["hazard"])
        self.assertIs(r["left"], True)
        self.assertIs(r["right"], True)

    def test_both_sides_in_anti_phase_is_ambiguous_not_hazard(self):
        r = judge(synth_track(left=blink(phase=0.0), right=blink(phase=0.5)))
        self.assertFalse(r["hazard"])
        self.assertIsNone(r["left"])
        self.assertIsNone(r["right"])

    def test_steady_brake_lamps_are_not_blinking(self):
        r = judge(synth_track(brake=True))
        self.assertIs(r["left"], False)
        self.assertIs(r["right"], False)
        self.assertFalse(r["hazard"])

    def test_brake_lamps_pressed_once_are_not_blinking(self):
        r = judge(synth_track(red_left=lambda t: 11.5 < t < 14.5, red_right=lambda t: 11.5 < t < 14.5))
        self.assertIsNot(r["left"], True)
        self.assertIsNot(r["right"], True)
        self.assertFalse(r["hazard"])

    def test_random_glints_never_make_a_blink(self):
        for seed in range(8):
            r = judge(synth_track(glints=0.25, seed=seed))
            self.assertIsNot(r["left"], True, seed)
            self.assertIsNot(r["right"], True, seed)

    def test_wrong_rhythm_is_not_an_indicator(self):
        for freq in (0.2, 5.0):     # a slow throb and a fast flicker are not 60-120 blinks a minute
            r = judge(synth_track(secs=8.0, left=blink(freq)))
            self.assertIsNot(r["left"], True, freq)

    def test_a_single_long_pulse_is_not_a_blink(self):
        r = judge(synth_track(left=lambda t: 12.0 < t < 14.0))
        self.assertIsNot(r["left"], True)

    def test_red_turn_lamp_on_one_side_is_found_both_sides_is_ambiguous(self):
        r = judge(synth_track(red_left=blink()))
        self.assertIs(r["left"], True)
        r = judge(synth_track(red_left=blink(), red_right=blink()))
        self.assertIsNone(r["left"])
        self.assertFalse(r["hazard"])

    def test_could_not_tell_cases_are_none_not_false(self):
        tiny = judge(synth_track(width=50))
        self.assertEqual((tiny["left"], tiny["right"]), (None, None))
        self.assertIn("small", tiny["reason"])
        hidden = judge(synth_track(left=blink(), occ=200))
        self.assertEqual((hidden["left"], hidden["right"]), (None, None))
        self.assertIn("occluded", hidden["reason"])
        coarse = judge(synth_track(fps=3.0, left=blink()), fps=3.0)
        self.assertEqual((coarse["left"], coarse["right"]), (None, None))
        short = judge(synth_track(secs=0.4, left=blink()))
        self.assertEqual((short["left"], short["right"]), (None, None))
        brief = judge(synth_track(secs=1.2))                       # clean view, but too short to say "no blinking"
        self.assertIsNone(brief["left"])

    def test_a_blink_is_found_when_only_the_other_side_is_hidden(self):
        """A car half behind another one: the occluder's box covers the right third, the left lamp is in plain view."""
        td = synth_track(left=blink())
        td.occ[:, 2] = 200
        r = judge(td)
        self.assertIs(r["left"], True)
        self.assertIsNone(r["right"])                       # hidden: neither blinking nor "not blinking"

    def test_no_blinking_is_not_claimed_from_scattered_good_samples(self):
        """Occlusion flickering around the threshold leaves holes; a blink falling in a hole must not become 'False'."""
        td = synth_track(left=blink())
        td.occ[:, 0] = np.where(np.arange(len(td.t)) % 5 < 3, 200, 0)       # 3 of every 5 samples hidden on the left
        r = judge(td)
        self.assertIsNot(r["left"], False)
        td2 = synth_track()                                              # no blinking at all, same holes
        td2.occ[:, 0] = td.occ[:, 0]
        self.assertIsNone(judge(td2)["left"])
        self.assertIs(judge(synth_track())["left"], False)               # the same clean view without holes: False

    def test_a_box_that_cannot_be_a_front_or_rear_view_is_not_judged(self):
        td = synth_track()
        td.box[:, 3] = td.box[:, 1] + 120            # 800 x 120: a strip of a side view, no lamps in it
        r = judge(td)
        self.assertEqual((r["left"], r["right"]), (None, None))
        self.assertIn("shape", r["reason"])

    def test_vehicle_cut_off_at_the_bottom_may_have_lamps_outside_the_picture(self):
        r = judge(synth_track(edge=8))                       # box bottom on the frame edge in every sample
        self.assertEqual((r["left"], r["right"]), (None, None))
        self.assertIn("cut off", r["side_notes"]["left"])
        r = judge(synth_track(edge=8, left=blink()))         # a blink that IS seen is still reported
        self.assertIs(r["left"], True)

    def test_side_cut_by_the_frame_edge_is_not_judged(self):
        r = judge(synth_track(left=blink(), edge=1))               # box touches the left frame edge on every sample
        self.assertIs(r["right"], False)                           # the right side is still fully visible
        self.assertIsNone(r["left"])                               # a lamp off screen cannot be called "not blinking"

    def test_unknown_facing_gives_no_side(self):
        r = judge(synth_track(left=blink()), facing=0)
        self.assertEqual((r["left"], r["right"]), (None, None))
        self.assertTrue(r["any"])

    def test_vehicle_side_mapping(self):
        self.assertEqual(ind.vehicle_side("left", -1), "left")
        self.assertEqual(ind.vehicle_side("left", +1), "right")
        self.assertEqual(ind.vehicle_side("right", +1), "left")
        self.assertIsNone(ind.vehicle_side("left", 0))

    def test_facing_from_motion(self):
        t = np.arange(30) / 15.0
        down = np.column_stack([np.full(30, 100.0), 100 + 40 * t, np.full(30, 200.0), 300 + 40 * t])
        up = down[::-1].copy()
        still = np.tile([100.0, 100, 200, 300], (30, 1))
        self.assertEqual(ind.track_facing(t, down)[0], +1)         # towards the camera: we see its front
        self.assertEqual(ind.track_facing(t, up)[0], -1)
        self.assertEqual(ind.track_facing(t, still)[0], 0)
        self.assertEqual(ind.video_facing([-0.8, -0.5, -1.0, 0.3, 0.0]), -1)
        self.assertEqual(ind.video_facing([-0.8, 0.9]), 0)


class HarvesterTests(unittest.TestCase):
    """The real consumer on synthetic frames: colour scoring, occlusion, storage, and signal_state end to end."""

    def car_frame(self, lamp_on, rear=True, x1=300, y1=200, size=(1000, 700)):
        img = np.full((size[1], size[0], 3), 90, np.uint8)
        cv2.rectangle(img, (x1, y1), (x1 + 300, y1 + 200), (170, 170, 170), -1)
        if lamp_on:
            cv2.rectangle(img, (x1 + 10, y1 + 120), (x1 + 45, y1 + 142), (0, 170, 255), -1)        # amber, image-left
        cv2.rectangle(img, (x1 + 255, y1 + 120), (x1 + 290, y1 + 142), (30, 30, 200), -1)          # steady red brake lamp
        return img

    def test_colour_scores(self):
        amber = np.full((90, 150, 3), (0, 170, 255), np.uint8)
        red = np.full((90, 150, 3), (30, 30, 200), np.uint8)
        grey = np.full((90, 150, 3), 128, np.uint8)
        for img, want_a, want_r in ((amber, True, False), (red, False, True), (grey, False, False)):
            a, r = ind.crop_scores(img)
            self.assertEqual(a.shape, (ind.GRID_H, ind.GRID_W))
            self.assertEqual(a.max() > 150, want_a)
            self.assertEqual(r.max() > 150, want_r)

    def test_occlusion_counts_only_nearer_boxes(self):
        box = (100, 100, 200, 200)
        self.assertAlmostEqual(ind.occlusion(box, [(100, 150, 200, 260)]), 0.5)     # nearer (lower), hides half
        self.assertEqual(ind.occlusion(box, [(100, 50, 200, 150)]), 0.0)            # farther: cannot hide it

    def test_occlusion_is_measured_per_third(self):
        box = (0, 0, 300, 100)
        occ = ind.occlusion_cols(box, [(200, 0, 400, 200)])         # a nearer car in front of the right third only
        self.assertEqual([round(v, 2) for v in occ], [0.0, 0.0, 1.0])
        occ = ind.occlusion_cols(box, [(0, 0, 150, 200)])           # in front of the left half
        self.assertEqual([round(v, 2) for v in occ], [1.0, 0.5, 0.0])

    def make_cache(self, tmp, cls="Car", n=90, lamp=blink(1.5)):
        cache = Path(tmp)
        write_meta(cache, {"video": "none.mp4", "width": 1000, "height": 700, "fps": 30.0, "n_frames": 2 * n,
                           "rotation": 0, "step": 2, "det_imgsz": 960, "tracker": "botsort", "reid": True,
                           "model": "m", "names": [], "n_processed": n, "f0": 0, "f1": 2 * n - 2, "version": 1})
        h = ind.IndicatorHarvester()
        h.start({"fps": 30.0, "step": 2, "width": 1000, "height": 700}, cache)
        with TrackWriter(cache) as w:
            for k in range(n):
                f, t = 2 * k, 2 * k / 30.0
                y1 = 300 - k                       # drives away from the camera: up the image
                frame = self.car_frame(lamp(t), y1=y1)
                frame.flags.writeable = False
                objs = [Obj(1, cls, 0.9, (300.0, float(y1), 600.0, float(y1 + 200)))]
                w.write(f, t, objs)
                h.on_frame(frame, f, t, objs)
        h.finish()
        return cache

    def test_end_to_end_left_blink_from_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self.make_cache(tmp)
            idx = json.loads((cache / "indicators" / "index.json").read_text())
            self.assertEqual(idx["grid"], [ind.GRID_W, ind.GRID_H])
            self.assertEqual(idx["n_samples"], 90)
            ind._DATA.clear()
            s = ind.signal_state(cache, 1, 0.5, 2.8)
            self.assertIs(s["left"], True, s)
            self.assertIs(s["right"], False, s)
            self.assertEqual(s["facing"], -1)
            ind._DATA.clear()
            quiet = ind.signal_state(cache, 1, 0.5, 2.8)
            self.assertEqual(quiet["facing_basis"], "track")

    def test_class_without_indicators_is_never_judged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self.make_cache(tmp, cls="Rickshaw")
            ind._DATA.clear()
            s = ind.signal_state(cache, 1, 0.5, 2.8)
            self.assertEqual((s["left"], s["right"], s["hazard"]), (None, None, False))
            self.assertFalse(s["judged"])
            self.assertEqual(len(list((cache / "indicators").glob("part_*.npz"))), 0)   # not even harvested

    def test_stage_writes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = self.make_cache(tmp)
            ind._DATA.clear()
            out = ind.run(cache, {"strips": "1", "video": "/nonexistent.mp4"})
            summary = json.loads((cache / "indicators" / "summary.json").read_text())
            t = summary["tracks"]["1"]
            self.assertIs(t["blinking"], True)
            self.assertEqual(t["side"], "left")
            self.assertEqual(out["counts"].get("blinking"), 1)
            self.assertTrue((cache / "indicators" / "strips" / "1.jpg").exists())      # from the evidence grids


# ============================================================ lane rules

W, H = 2000, 2000
FPS = 15.0


def line(lid, pts, segments):
    return {"id": lid, "points": pts, "color": "white", "width_px": 10.0, "segments": segments}


def seg(i0, i1, typ, conf=0.9):
    return {"i0": i0, "i1": i1, "type": typ, "paint_fraction": 1.0, "confidence": conf}


def box_at(cx, y, w=100):
    return (cx - w / 2, y - w, cx + w / 2, float(y))


def drive(cx_of_t, y_of_t, secs, w=100, cls="Car", f0=0):
    """[(f, t, Obj)] samples at 15 fps for one vehicle."""
    n = int(secs * FPS)
    return [(f0 + 2 * k, k / FPS, cls, box_at(cx_of_t(k / FPS), y_of_t(k / FPS), w)) for k in range(n)]


class RulesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        patcher = mock.patch.dict(sys.modules, {TURNS: None})       # no V13 in these tests unless one asks for it
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        self.signal = {"left": False, "right": False, "hazard": False, "confidence": 0.8, "n": 50, "reason": "x",
                       "facing": -1, "facing_basis": "track"}
        self.asked = []

    def fake_signal(self, cache_dir, tid, t0, t1, facing=None):
        self.asked.append((tid, t0, t1))
        return dict(self.signal)

    def build(self, tracks, lines, motion=None):
        """tracks: {tid: samples from drive()}. Writes the cache + fixtures; returns opts for rules.run."""
        shutil.rmtree(self.dir / "rules", ignore_errors=True)
        write_meta(self.dir, {"video": "none.mp4", "width": W, "height": H, "fps": 30.0, "n_frames": 4000, "rotation": 0,
                              "step": 2, "det_imgsz": 960, "tracker": "botsort", "reid": True, "model": "m", "names": [],
                              "n_processed": 0, "f0": 0, "f1": 0, "version": 1})
        frames = {}
        for tid, samples in tracks.items():
            for f, t, cls, box in samples:
                frames.setdefault((f, t), []).append(Obj(tid, cls, 0.9, box))
        with TrackWriter(self.dir) as w:
            for (f, t), objs in sorted(frames.items()):
                w.write(f, t, objs)
        fx = self.dir / "fx"
        fx.mkdir(exist_ok=True)
        (fx / "roadmarks.json").write_text(json.dumps({"version": 1, "views": [{"id": 0, "lines": lines}]}))
        with open(fx / "motion.jsonl", "w") as fh:
            for f, t in sorted(frames):
                view, M = (motion(f, t) if motion else (0, [1, 0, 0, 0, 1, 0]))
                fh.write(json.dumps({"f": f, "view": view, "M": M}) + "\n")
        return {"roadmarks": str(fx / "roadmarks.json"), "motion": str(fx / "motion.jsonl")}

    def run_rules(self, tracks, lines, motion=None, extra=None):
        opts = {**self.build(tracks, lines, motion), **(extra or {})}
        with mock.patch.object(rules, "signal_state", self.fake_signal), \
                mock.patch.object(rules, "facing_of", lambda cache, tid, facing=None: (self.facing_for(tid), "track")):
            summary = rules.run(self.dir, opts, log=lambda *_: None)
        events = json.loads((self.dir / "rules" / "events.json").read_text())["events"]
        crossings = json.loads((self.dir / "rules" / "crossings.json").read_text())["crossings"]
        return summary, events, crossings

    facing_for = staticmethod(lambda tid: -1)

    # a vertical line x=500 drawn upwards, 4 s of an approach from the left at constant y
    LINE_SOLID = line("S", [[500, 1900], [500, 100]], [seg(0, 1, "solid")])
    LINE_DASH = line("D", [[500, 1900], [500, 100]], [seg(0, 1, "dashed")])

    def lateral(self, x0=400, x1=600, secs=6.0, y=1000, cls="Car", w=100):
        return drive(lambda t: x0 + (x1 - x0) * t / secs, lambda t: y, secs, w=w, cls=cls)

    # ---- the two rules --------------------------------------------------------------------------------------

    def test_solid_line_crossing_is_v5(self):
        summary, events, crossings = self.run_rules({1: self.lateral()}, [self.LINE_SOLID])
        self.assertEqual([e["code"] for e in events], ["V5"])
        e = events[0]
        self.assertEqual((e["title"], e["tid"], e["cls"], e["view"]), ("Crossed solid lane line", 1, "Car", 0))
        self.assertAlmostEqual(e["t"], 3.0, delta=0.25)
        self.assertEqual(e["details"]["line"], "S")
        self.assertTrue(e["path"] and len(e["path"]) <= rules.PATH_MAX_POINTS)
        self.assertEqual(len(e["bbox"]), 4)
        self.assertGreater(e["confidence"], 0.3)
        self.assertEqual(crossings[0]["decision"], "V5")
        self.assertEqual(crossings[0]["event"], 0)
        self.assertEqual(self.asked, [])        # a solid line needs no indicator question

    def test_dashed_crossing_with_indicator_is_legal_but_listed(self):
        self.signal.update(left=False, right=True)      # the car moves image-right = its own right (seen from behind)
        summary, events, crossings = self.run_rules({1: self.lateral()}, [self.LINE_DASH])
        self.assertEqual(events, [])
        self.assertEqual(crossings[0]["decision"], "legal_indicator_seen")
        self.assertEqual(crossings[0]["vehicle_side"], "right")
        (tid, t0, t1), = self.asked
        self.assertEqual(tid, 1)
        self.assertAlmostEqual(t1 - t0, rules.SIGNAL_BEFORE + rules.SIGNAL_AFTER)
        self.assertAlmostEqual(t0, crossings[0]["t"] - rules.SIGNAL_BEFORE, delta=0.01)

    def test_dashed_crossing_without_indicator_is_v12_with_evidence(self):
        summary, events, crossings = self.run_rules({1: self.lateral()}, [self.LINE_DASH])
        self.assertEqual([e["code"] for e in events], ["V12"])
        e = events[0]
        self.assertEqual(e["title"], "Changed lane without indicator")
        self.assertEqual(e["details"]["line"], "D")
        self.assertEqual(e["details"]["side"], "right")
        self.assertEqual(e["details"]["segment_type"], "dashed")
        self.assertEqual(e["details"]["signal"]["n"], 50)
        self.assertLess(e["confidence"], 0.8)            # geometry x indicator evidence, never above the evidence
        self.assertEqual(crossings[0]["decision"], "V12")

    def test_dashed_crossing_when_indicator_cannot_be_judged_is_undetermined_not_v12(self):
        self.signal.update(left=None, right=None, confidence=0.0, reason="vehicle too small")
        summary, events, crossings = self.run_rules({1: self.lateral()}, [self.LINE_DASH])
        self.assertEqual(events, [])
        self.assertEqual(crossings[0]["decision"], "undetermined_indicator_not_judgeable")
        self.assertEqual(summary["decisions"], {"undetermined_indicator_not_judgeable": 1})

    def test_hazard_lamps_count_as_signalling(self):
        self.signal.update(left=True, right=True, hazard=True)
        _, events, crossings = self.run_rules({1: self.lateral()}, [self.LINE_DASH])
        self.assertEqual(events, [])
        self.assertEqual(crossings[0]["decision"], "legal_hazard_lamps")

    def test_unknown_line_type_gives_no_event(self):
        _, events, crossings = self.run_rules({1: self.lateral()}, [line("U", [[500, 1900], [500, 100]], [seg(0, 1, "unknown")])])
        self.assertEqual(events, [])
        self.assertEqual(crossings[0]["decision"], "unknown_line_type")
        _, events, crossings = self.run_rules({1: self.lateral()}, [line("N", [[500, 1900], [500, 100]], [])])
        self.assertEqual((events, crossings[0]["decision"]), ([], "unknown_line_type"))

    def test_side_mapping_depends_on_which_way_the_vehicle_faces(self):
        """Moving towards image-left: the vehicle's left when seen from behind, its right when seen from the front."""
        self.signal.update(left=True, right=False)
        left_move = self.lateral(x0=600, x1=400)
        RulesTests.facing_for = staticmethod(lambda tid: -1)
        _, events, crossings = self.run_rules({1: left_move}, [self.LINE_DASH])
        self.assertEqual((events, crossings[0]["vehicle_side"]), ([], "left"))
        RulesTests.facing_for = staticmethod(lambda tid: +1)
        try:
            _, events, crossings = self.run_rules({1: left_move}, [self.LINE_DASH])
        finally:
            RulesTests.facing_for = staticmethod(lambda tid: -1)
        self.assertEqual(crossings[0]["vehicle_side"], "right")
        self.assertEqual([e["code"] for e in events], ["V12"])           # signalled the wrong side
        self.assertIn("other side", events[0]["details"]["note"])

    def test_blinking_only_on_the_other_side_halves_the_confidence(self):
        self.signal.update(left=False, right=False)
        _, ev_none, _ = self.run_rules({1: self.lateral()}, [self.LINE_DASH])
        self.signal.update(left=True, right=False)
        _, ev_wrong, _ = self.run_rules({1: self.lateral()}, [self.LINE_DASH])
        self.assertAlmostEqual(ev_wrong[0]["confidence"], ev_none[0]["confidence"] * rules.WRONG_SIDE_FACTOR, places=2)

    def test_classes_without_indicators_never_get_v12(self):
        for cls in ("Rickshaw", "Bicycle", "Van", "Wheelbarrow", "Easybike"):
            _, events, crossings = self.run_rules({1: self.lateral(cls=cls)}, [self.LINE_DASH])
            self.assertEqual(events, [], cls)
            self.assertEqual(crossings[0]["decision"], "legal_class_without_indicators", cls)
        self.assertEqual(self.asked, [])
        _, events, _ = self.run_rules({1: self.lateral(cls="Rickshaw")}, [self.LINE_SOLID])    # but a solid line is a solid line
        self.assertEqual([e["code"] for e in events], ["V5"])

    def test_pedestrians_are_not_judged(self):
        _, events, crossings = self.run_rules({1: self.lateral(cls="Pedestrian")}, [self.LINE_SOLID])
        self.assertEqual((events, crossings), ([], []))

    # ---- geometry: what is NOT a crossing -----------------------------------------------------------------------

    def test_straddling_without_going_clearly_across_is_nothing(self):
        for peak in (505, 515, 525):                       # margin is 0.3 x 100 px = 30
            path = drive(lambda t: 400 + (peak - 400) * (1 - abs(t - 3.0) / 3.0), lambda t: 1000, 6.0)
            _, events, crossings = self.run_rules({1: path}, [self.LINE_SOLID])
            self.assertEqual((events, crossings), ([], []), peak)

    def test_hovering_and_jitter_around_the_line_is_not_a_crossing(self):
        rng = np.random.default_rng(1)
        noise = rng.normal(0, 8, 400)
        path = drive(lambda t: 480 + noise[int(t * FPS)], lambda t: 1000, 8.0)         # sits 20 px left of the line, +-8
        _, events, crossings = self.run_rules({1: path}, [self.LINE_SOLID])
        self.assertEqual((events, crossings), ([], []))

    def test_real_crossing_with_jitter_is_exactly_one(self):
        rng = np.random.default_rng(2)
        noise = rng.normal(0, 6, 400)
        path = drive(lambda t: 400 + 200 * t / 8.0 + noise[int(t * FPS)], lambda t: 1000, 8.0)
        _, events, crossings = self.run_rules({1: path}, [self.LINE_SOLID])
        self.assertEqual(len(crossings), 1)
        self.assertEqual(len(events), 1)

    def test_weaving_back_and_forth_counts_each_clear_crossing(self):
        path = drive(lambda t: 500 + 90 * np.sin(2 * np.pi * t / 6.0), lambda t: 1000, 12.0)
        _, events, crossings = self.run_rules({1: path}, [self.LINE_SOLID])
        self.assertEqual(len(crossings), 3)
        self.assertEqual([c["direction"] for c in crossings], ["left", "right", "left"])

    def test_going_round_the_end_of_a_line_is_not_a_crossing(self):
        short = line("S", [[500, 1900], [500, 1300]], [seg(0, 1, "solid")])      # ends at y = 1300
        # drives up the left of the line, passes the end, then moves to the right of the (extended) line, above the end
        path = drive(lambda t: 400 if t < 3 else 400 + (t - 3) * 70, lambda t: 1700 - 130 * t, 6.0)
        _, events, crossings = self.run_rules({1: path}, [short])
        self.assertEqual((events, crossings), ([], []))
        # the same lateral move beside the line does count
        path = drive(lambda t: 400 + 200 * t / 6.0, lambda t: 1600, 6.0)
        _, events, crossings = self.run_rules({1: path}, [short])
        self.assertEqual(len(events), 1)

    def test_a_line_that_changes_type_is_judged_where_it_is_crossed(self):
        two = line("T", [[500, 1900], [500, 1000], [500, 100]], [seg(0, 1, "solid"), seg(1, 2, "dashed")])
        low = self.lateral(y=1700)                         # crosses the solid half
        high = self.lateral(y=400)                         # crosses the dashed half
        _, events, crossings = self.run_rules({1: low, 2: high}, [two])
        by_tid = {c["tid"]: c["decision"] for c in crossings}
        self.assertEqual(by_tid, {1: "V5", 2: "V12"})
        self.assertEqual(sorted(e["code"] for e in events), ["V12", "V5"])

    def test_decisive_lane_change_is_more_confident_than_drifting_across_the_line(self):
        decisive = drive(lambda t: 500 + 150 * np.tanh((t - 4.0) / 0.8), lambda t: 1000, 8.0)      # 150 px = 1.5 widths each side
        drift = drive(lambda t: 500 + 35 * np.tanh((t - 4.0) / 2.0), lambda t: 1000, 8.0)          # 35 px = 1.2 margins
        _, ev_d, cr_d = self.run_rules({1: decisive}, [self.LINE_SOLID])
        _, ev_w, cr_w = self.run_rules({1: drift}, [self.LINE_SOLID])
        self.assertEqual((len(ev_d), len(ev_w)), (1, 1))
        self.assertGreater(cr_d[0]["reach"], 3.0)
        self.assertLess(cr_w[0]["reach"], 1.6)
        self.assertGreater(ev_d[0]["confidence"], ev_w[0]["confidence"] + 0.25)
        self.assertGreater(cr_w[0]["transit_sec"], cr_d[0]["transit_sec"])

    def test_crossing_next_to_a_type_change_is_flagged_and_less_confident(self):
        two = line("T", [[500, 1900], [500, 1000], [500, 100]], [seg(0, 1, "solid"), seg(1, 2, "dashed")])
        _, ev_far, cr_far = self.run_rules({1: self.lateral(y=1700)}, [two])
        _, ev_near, cr_near = self.run_rules({1: self.lateral(y=1010)}, [two])
        self.assertFalse(cr_far[0]["near_type_change"])
        self.assertTrue(cr_near[0]["near_type_change"])
        self.assertLess(ev_near[0]["confidence"], ev_far[0]["confidence"])

    def test_track_id_switch_jump_is_not_a_crossing(self):
        path = drive(lambda t: 400 if t < 3.0 else 600, lambda t: 1000, 6.0)       # teleports across the line
        _, events, crossings = self.run_rules({1: path}, [self.LINE_SOLID])
        self.assertEqual((events, crossings), ([], []))

    def test_too_short_a_stay_on_the_far_side_is_not_a_crossing(self):
        # a smooth 0.4 s excursion across the line and back: too short to be "clearly on the other side"
        path = drive(lambda t: 400 + 200 * max(0.0, 1 - abs(t - 3.0) / 0.4), lambda t: 1000, 6.0)
        _, events, crossings = self.run_rules({1: path}, [self.LINE_SOLID])
        self.assertEqual(crossings, [])

    # ---- reference space ---------------------------------------------------------------------------------------

    def test_motion_transform_is_applied(self):
        """The line is in reference pixels; the camera has moved by (+100, -50): the car crosses x=500 in the
        reference picture when it is at frame x=400."""
        moved = lambda f, t: (0, [1, 0, 100, 0, 1, -50])
        path = drive(lambda t: 300 + 200 * t / 6.0, lambda t: 1000, 6.0)          # frame x: 300 -> 500
        _, events, crossings = self.run_rules({1: path}, [self.LINE_SOLID], motion=moved)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0]["t"], 3.0, delta=0.25)
        px, py = events[0]["path"][0]
        self.assertGreater(px, 380)                                               # reference coords: x + 100
        self.assertAlmostEqual(py, 950, delta=1)                                  # y - 50
        _, events, _ = self.run_rules({1: path}, [self.LINE_SOLID])               # without the transform: no crossing
        self.assertEqual(events, [])

    def test_direction_is_relative_to_the_line_not_to_the_vehicles_own_x(self):
        """The line slants (perspective: converging towards the far end). A vehicle driving down the picture while its x
        decreases slightly but slower than the line's does move RIGHT relative to the line: V12 must ask about the right
        indicator."""
        slant = line("D", [[800, 100], [200, 1900]], [seg(0, 1, "dashed")])
        path = drive(lambda t: 560 - 10 * t, lambda t: 300 + 220 * t, 7.0)           # x: 560 -> 490; the line at y=300+220t moves 733 -> 331
        self.signal.update(left=False, right=True)
        _, events, crossings = self.run_rules({1: path}, [slant])
        self.assertEqual(crossings[0]["direction"], "right")
        self.assertEqual(crossings[0]["vehicle_side"], "right")
        self.assertEqual(events, [])                                                  # right indicator was blinking

    def test_scaled_motion_scales_the_margin_with_the_vehicle(self):
        """Zoom 2x: the box is twice as wide in the reference picture, so the clear margin (a fraction of the box) is too."""
        zoom = lambda f, t: (0, [2, 0, 0, 0, 2, 0])
        path = drive(lambda t: 200 + 100 * t / 6.0, lambda t: 500, 6.0)           # frame 200 -> 300 = ref 400 -> 600
        _, events, crossings = self.run_rules({1: path}, [self.LINE_SOLID], motion=zoom)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(crossings[0]["box_width_ref"], 200, delta=5)

    def test_samples_while_the_camera_moves_are_ignored(self):
        def mv(f, t):
            return (0, [1, 0, 0, 0, 1, 0]) if t < 2.0 else (-1, [1, 0, 0, 0, 1, 0])
        _, events, crossings = self.run_rules({1: self.lateral()}, [self.LINE_SOLID], motion=mv)
        self.assertEqual((events, crossings), ([], []))

    def test_box_cut_by_the_frame_edge_uses_the_uncut_edge(self):
        """A 300 px wide car drifts left out of the picture (frame x 0): its visible box is narrower and its centre is NOT
        the centre of the visible part. Line at x=150: only the true centre (down to 0) is clearly on the left side."""
        wide = line("S", [[150, 1900], [150, 100]], [seg(0, 1, "solid")])
        cx = lambda t: 500 - 500 * t / 8.0 if t < 8.0 else 0.0
        samples = []
        for k in range(int(10 * FPS)):
            t = k / FPS
            c = max(cx(t), 0.0) if t < 8.0 else 0.0
            x1, x2 = max(c - 150, 0.0), c + 150
            samples.append((2 * k, t, "Car", (x1, 900.0, x2, 1000.0)))
        _, events, crossings = self.run_rules({1: samples}, [wide])
        self.assertEqual(len(events), 1, crossings)
        # both sides cut, or cut at the bottom: no contact point, nothing is invented
        bottom = [(f, t, c, (b[0], b[1] + 1100, b[2], float(H))) for f, t, c, b in samples]
        _, events, crossings = self.run_rules({1: bottom}, [wide])
        self.assertEqual((events, crossings), ([], []))

    def test_vehicles_do_not_influence_each_other(self):
        _, events, crossings = self.run_rules({1: self.lateral(), 2: self.lateral(x0=600, x1=400, y=1500)}, [self.LINE_SOLID])
        self.assertEqual(sorted((c["tid"], c["direction"]) for c in crossings), [(1, "right"), (2, "left")])

    def test_close_dashed_crossings_are_merged(self):
        two = [line("D1", [[500, 1900], [500, 100]], [seg(0, 1, "dashed")]),
               line("D2", [[640, 1900], [640, 100]], [seg(0, 1, "dashed")])]
        path = drive(lambda t: 400 + 300 * t / 4.5, lambda t: 1000, 4.5)
        path += [(f + 2 * 200, t + 4.5, c, (b[0] + 0, b[1], b[2], b[3])) for f, t, c, b in
                 drive(lambda t: 700, lambda t: 1000, 2.0)]
        _, events, crossings = self.run_rules({1: path}, two)
        self.assertEqual(len(crossings), 2)
        self.assertEqual([e["code"] for e in events], ["V12"])
        self.assertEqual(events[0]["details"]["also_crossed"][0]["line"], "D2")
        self.assertEqual({c["event"] for c in crossings}, {0})

    def test_diagonal_line_and_polyline_bend(self):
        diag = line("G", [[300, 1900], [900, 1100], [900, 100]], [seg(0, 2, "solid")])    # bends at (900, 1100)
        path = drive(lambda t: 500 + 350 * t / 6.0, lambda t: 1500, 6.0)         # crosses the diagonal part near y=1500
        _, events, _ = self.run_rules({1: path}, [diag])
        self.assertEqual(len(events), 1)

    # ---- the turns hook ---------------------------------------------------------------------------------------

    def test_turns_module_missing_is_skipped(self):
        summary, events, _ = self.run_rules({1: self.lateral()}, [self.LINE_SOLID])
        self.assertEqual(summary["turns"]["status"], "missing")
        self.assertEqual(len(events), 1)

    def test_turns_events_are_appended_and_errors_reported_not_swallowed(self):
        fake = types.ModuleType(TURNS)
        v13 = {"code": "V13", "title": "Prohibited turn", "tid": 9, "cls": "Car", "f": 4, "t": 0.1, "view": 0,
               "bbox": [0, 0, 1, 1], "path": [], "confidence": 0.7, "details": {}}
        fake.detect = lambda cache_dir, opts: [v13]
        with mock.patch.dict(sys.modules, {TURNS: fake}):
            summary, events, _ = self.run_rules({1: self.lateral()}, [self.LINE_SOLID])
        self.assertEqual([e["code"] for e in events], ["V5", "V13"])
        self.assertEqual(summary["turns"], {"status": "ok", "events": 1})
        self.assertEqual(summary["events"], {"V5": 1, "V12": 0, "V13": 1})

        def boom(cache_dir, opts):
            raise RuntimeError("turn analysis broke")
        fake.detect = boom
        with mock.patch.dict(sys.modules, {TURNS: fake}):
            summary, events, _ = self.run_rules({1: self.lateral()}, [self.LINE_SOLID])
        self.assertEqual(summary["turns"]["status"], "error")
        self.assertIn("turn analysis broke", summary["turns"]["error"])
        self.assertIn("RuntimeError", summary["turns"]["traceback"])
        self.assertEqual([e["code"] for e in events], ["V5"])                    # the lane events are still written

    def test_no_roadmarks_file_is_reported_not_fatal(self):
        write_meta(self.dir, {"video": "n", "width": W, "height": H, "fps": 30.0, "n_frames": 1, "rotation": 0, "step": 2,
                              "det_imgsz": 960, "tracker": "b", "reid": True, "model": "m", "names": [], "n_processed": 0,
                              "f0": 0, "f1": 0, "version": 1})
        with TrackWriter(self.dir):
            pass
        (self.dir / "mo.jsonl").write_text("")
        summary = rules.run(self.dir, {"roadmarks": str(self.dir / "missing.json"), "motion": str(self.dir / "mo.jsonl")},
                            log=lambda *_: None)
        self.assertIn("skipped", summary)
        self.assertEqual(json.loads((self.dir / "rules" / "events.json").read_text())["events"], [])


class VetLinesTests(unittest.TestCase):
    """rules.vet_lines uses the same paint test as roadmarks (linepaint.py) and only lines the lane engine accepted."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        rng = np.random.default_rng(3)
        img = np.full((800, 600, 3), 105, np.uint8)
        img = np.clip(img.astype(int) + rng.integers(-5, 6, img.shape), 0, 255).astype(np.uint8)
        img[:, :200] = 45                                                       # a flyover shadow: left of x=200 is dark ...
        edge = 200 + np.round(3 * np.sin(np.arange(800) / 9.0)).astype(int)     # ... with a slightly wobbly edge
        for y in range(800):
            img[y, edge[y]:edge[y] + 1] = 105
        cv2.line(img, (330, 780), (340, 20), (235, 235, 235), 9)                # real paint: white stripe, brighter on both sides
        cv2.line(img, (480, 780), (488, 20), (235, 235, 235), 9)                # a second painted stripe
        (self.dir / "background").mkdir()
        cv2.imwrite(str(self.dir / "background" / "view0.jpg"), img)
        cv2.imwrite(str(self.dir / "background" / "view0_cov.png"), np.full((800, 600), 255, np.uint8))
        (self.dir / "background" / "views.json").write_text(json.dumps({"version": 1, "views": [
            {"id": 0, "image": "background/view0.jpg", "coverage": "background/view0_cov.png", "scale": 1.0, "size": [600, 800],
             "t0": 0.0, "t1": 60.0}]}))
        shadow = [[float(edge[y] + 0.5), float(y)] for y in range(20, 780, 20)]
        self.lines = [line("P1", [[330, 780], [335, 400], [340, 20]], [seg(0, 2, "solid")]),
                      line("P2", [[480, 780], [484, 400], [488, 20]], [seg(0, 2, "solid")]),
                      line("S1", shadow, [seg(0, len(shadow) - 1, "solid")])]
        self.rm = {"version": 1, "views": [{"id": 0, "lines": self.lines}]}
        self.size = (600, 800)

    def vet(self, opts=None):
        return rules.vet_lines(self.dir, self.rm, rules.load_lines(self.rm), self.size, opts or {})

    def test_a_shadow_edge_is_dropped_and_paint_is_kept(self):
        kept, dropped = self.vet()
        self.assertEqual(sorted(l.id for l in kept[0]), ["P1", "P2"])
        self.assertIn("not paint", dropped[0]["S1"])

    def test_the_lane_engine_must_have_accepted_a_fitted_views_line(self):
        (self.dir / "roadrules").mkdir()
        lanes = {"version": 1, "views": [{"id": 0, "status": "fitted", "real_lines": ["P1"]}]}
        (self.dir / "roadrules" / "lanes.json").write_text(json.dumps(lanes))
        kept, dropped = self.vet()
        self.assertEqual([l.id for l in kept[0]], ["P1"])
        self.assertIn("lane engine", dropped[0]["P2"])
        lanes["views"][0]["status"] = "inherited"                              # line ids of another view mean nothing here
        (self.dir / "roadrules" / "lanes.json").write_text(json.dumps(lanes))
        kept, _ = self.vet()
        self.assertEqual(sorted(l.id for l in kept[0]), ["P1", "P2"])

    def test_switched_off_or_hand_made_roadmarks_are_not_vetted(self):
        kept, dropped = self.vet({"vet_lines": "0"})
        self.assertEqual(sorted(l.id for l in kept[0]), ["P1", "P2", "S1"])
        self.assertEqual(dropped, {})
        kept, _ = self.vet({"roadmarks": "x.json"})
        self.assertEqual(len(kept[0]), 3)

    def test_a_missing_background_picture_does_not_veto_and_does_not_crash(self):
        (self.dir / "background" / "view0.jpg").unlink()
        kept, _ = self.vet()
        self.assertEqual(sorted(l.id for l in kept[0]), ["P1", "P2", "S1"])      # no picture: only the other tests apply

    def test_the_lane_engines_trusted_lines_use_the_same_test(self):
        from surveillance.fieldtest import roadrules
        cov = np.full((800, 600), 255, np.uint8)
        img = cv2.imread(str(self.dir / "background" / "view0.jpg"))
        ok, why = roadrules.trusted_lines(self.lines, self.size, cov, 1.0, img)
        self.assertEqual(sorted(st["id"] for st in ok), ["P1", "P2"])
        self.assertIn("not paint", why["S1"])
        ok, why = roadrules.trusted_lines(self.lines, self.size, cov, 1.0)               # without the picture: only the old tests
        self.assertEqual(sorted(st["id"] for st in ok), ["P1", "P2", "S1"])

    def test_roadmarks_and_rules_use_one_test(self):
        from surveillance.fieldtest import linepaint, roadmarks
        self.assertIs(roadmarks.linepaint, linepaint)
        with mock.patch.object(linepaint, "is_paint", return_value=(False, "not paint: test", {})) as m:
            kept, dropped = self.vet()
        self.assertEqual(kept[0], [])
        self.assertTrue(m.called)


class RuleStatusTests(unittest.TestCase):
    """stage_rules.json rule_status: per rule and view, ran or abstained with a plain reason."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.meta = {"fps": 30.0, "n_frames": 3000, "n_processed": 0, "f0": 0, "f1": 0}
        self.info = {"lines_by_view": {"0": {"found": 3, "trusted": 2, "solid": 1, "dashed": 1}}, "view_tracks": {"0": 20}}
        self.ww = {"views": {"0": {"status": "ran", "reason": None}}}
        self.turns = {"views": {"0": {"lanes": [{"id": "LN1", "allowed": ["straight"]}]}}}

    def status(self, meta=None, info=None, events=(), ww_info=None, turns_info=None, views=None):
        (self.dir / "rules").mkdir(exist_ok=True)
        (self.dir / "rules" / "wrongway.json").write_text(json.dumps(self.ww))
        (self.dir / "turns").mkdir(exist_ok=True)
        (self.dir / "turns" / "movements.json").write_text(json.dumps(self.turns))
        if views is not None:
            (self.dir / "background").mkdir(exist_ok=True)
            (self.dir / "background" / "views.json").write_text(json.dumps(views))
        return rules.rule_status(self.dir, meta or self.meta, info or self.info, list(events), ww_info or {"status": "ok"},
                                 turns_info or {"status": "ok"})

    def reasons(self, st, code):
        return {v: r["reason"] for v, r in st[code].items() if r["status"] == "abstained"}

    def test_every_rule_with_what_it_needs_ran(self):
        st = self.status(events=[{"code": "V5", "view": 0}])
        self.assertEqual(sorted(st), ["V12", "V13", "V4", "V5"])
        for code in st:
            self.assertEqual(st[code]["0"]["status"], "ran", code)
        self.assertEqual(st["V5"]["0"]["events"], 1)
        json.dumps(st)

    def test_clip_too_short(self):
        st = self.status(meta={**self.meta, "n_frames": 150})
        for code in st:
            self.assertIn("video too short", st[code]["0"]["reason"])

    def test_moving_camera_whole_video_and_one_short_view(self):
        st = self.status(views={"views": [{"id": 0, "t0": 0, "t1": 100}], "n_unregistered_frames": 2500})
        for code in st:
            self.assertIn("camera moving", st[code]["0"]["reason"])
        info = {"lines_by_view": {"0": {"found": 2, "trusted": 2, "solid": 1, "dashed": 1}, "1": {"found": 2, "trusted": 2, "solid": 1, "dashed": 1}},
                "view_tracks": {"0": 30, "1": 30}}
        st = self.status(info=info, views={"views": [{"id": 0, "t0": 0, "t1": 100}, {"id": 1, "t0": 100, "t1": 102.5}],
                                           "n_unregistered_frames": 3})
        self.assertEqual(st["V5"]["0"]["status"], "ran")
        self.assertIn("lasted only 2.5 s", st["V5"]["1"]["reason"])

    def test_too_few_vehicles(self):
        st = self.status(info={**self.info, "view_tracks": {"0": 2}})
        self.assertIn("too few vehicles", st["V5"]["0"]["reason"])
        self.assertIn("too few vehicles", st["V4"]["0"]["reason"])

    def test_no_paint_lines_and_missing_line_types(self):
        st = self.status(info={**self.info, "lines_by_view": {"0": {"found": 0, "trusted": 0, "solid": 0, "dashed": 0}}})
        self.assertEqual(st["V5"]["0"]["reason"], "no paint lines found in this view")
        st = self.status(info={**self.info, "lines_by_view": {"0": {"found": 5, "trusted": 0, "solid": 0, "dashed": 0}}})
        self.assertIn("5 candidate lines were checked and none passed", st["V12"]["0"]["reason"])
        st = self.status(info={**self.info, "lines_by_view": {"0": {"found": 1, "trusted": 1, "solid": 0, "dashed": 1}}})
        self.assertIn("no solid line", st["V5"]["0"]["reason"])
        self.assertEqual(st["V12"]["0"]["status"], "ran")

    def test_turn_rule_needs_lanes_and_arrows(self):
        self.turns = {"views": {"0": {"lanes": []}}}
        self.assertIn("no lanes", self.status()["V13"]["0"]["reason"])
        self.turns = {"views": {"0": {"lanes": [{"id": "LN1", "allowed": []}]}}}
        self.assertIn("no arrow", self.status()["V13"]["0"]["reason"])

    def test_wrong_way_reasons_come_from_its_own_audit(self):
        self.ww = {"views": {"0": {"status": "abstained", "reason": "too few vehicles passed to learn a majority direction"}}}
        self.assertIn("majority direction", self.status()["V4"]["0"]["reason"])
        self.ww = {"views": {}}
        self.assertIn("no usable vehicle tracks", self.status()["V4"]["0"]["reason"])

    def test_off_missing_and_failed_rules_say_so(self):
        st = self.status(ww_info={"status": "off"}, turns_info={"status": "missing"})
        self.assertEqual(st["V4"]["0"]["reason"], "switched off")
        self.assertIn("not installed", st["V13"]["0"]["reason"])
        st = self.status(info={**self.info, "error": "ValueError: x"}, ww_info={"status": "error", "error": "KeyError: y"})
        self.assertIn("internal error", st["V5"]["0"]["reason"])
        self.assertIn("KeyError: y", st["V4"]["0"]["reason"])

    def test_skipped_road_markings(self):
        st = self.status(info={"skipped": "roadmarks.json does not exist"})
        self.assertIn("not analysed", st["V5"]["0"]["reason"])


class DegenerateInputTests(unittest.TestCase):
    """Whatever is uploaded, the rules stage finishes and says what it could not do."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.dict(sys.modules, {TURNS: None})
        patcher.start()
        self.addCleanup(patcher.stop)

    def meta(self, w=W, h=H, **kw):
        write_meta(self.dir, {"video": "n", "width": w, "height": h, "fps": 30.0, "n_frames": 900, "rotation": 0, "step": 1,
                              "det_imgsz": 960, "tracker": "b", "reid": True, "model": "m", "names": [], "n_processed": 0,
                              "f0": 0, "f1": 0, "version": 1, **kw})

    def test_zero_tracks_and_zero_lines_without_any_other_stage(self):
        self.meta()
        with TrackWriter(self.dir):
            pass
        summary = rules.run(self.dir, {}, log=lambda *_: None)
        self.assertEqual(json.loads((self.dir / "rules" / "events.json").read_text())["events"], [])
        st = summary["rule_status"]
        for code in ("V4", "V5", "V12", "V13"):
            self.assertEqual(st[code]["0"]["status"], "abstained", code)
            self.assertTrue(st[code]["0"]["reason"])
        json.dumps(summary, default=str)

    def test_no_track_file_at_all_does_not_raise(self):
        self.meta()
        (self.dir / "rm.json").write_text(json.dumps({"version": 1, "views": [{"id": 0, "lines": []}]}))
        (self.dir / "mo.jsonl").write_text("")
        summary = rules.run(self.dir, {"roadmarks": str(self.dir / "rm.json"), "motion": str(self.dir / "mo.jsonl")},
                            log=lambda *_: None)
        self.assertIn("error", summary)
        self.assertEqual(summary["events"]["V5"], 0)
        self.assertIn("internal error", summary["rule_status"]["V5"]["0"]["reason"])

    def test_zero_lines_in_roadmarks_and_a_tiny_portrait_frame(self):
        self.meta(w=48, h=64)
        frames = {}
        for k in range(12):
            for f in range(0, 40, 2):
                frames.setdefault((f, f / 30.0), []).append(Obj(k + 1, "Car", 0.9, (4 + 3 * k, 5 + f, 12 + 3 * k, 14 + f)))
        with TrackWriter(self.dir) as w:
            for (f, t), objs in sorted(frames.items()):
                w.write(f, t, objs)
        (self.dir / "rm.json").write_text(json.dumps({"version": 1, "views": [{"id": 0, "lines": []}]}))
        (self.dir / "mo.jsonl").write_text("".join(json.dumps({"f": f, "view": 0, "M": [1, 0, 0, 0, 1, 0]}) + "\n" for f in range(0, 40, 2)))
        summary = rules.run(self.dir, {"roadmarks": str(self.dir / "rm.json"), "motion": str(self.dir / "mo.jsonl")}, log=lambda *_: None)
        self.assertEqual(summary["lines"], 0)
        self.assertEqual(summary["rule_status"]["V5"]["0"]["status"], "abstained")          # 8 px cars: too small to use, said in words
        self.assertIn("too few vehicles", summary["rule_status"]["V5"]["0"]["reason"])

    def test_zero_lines_with_enough_vehicles_says_no_paint_lines(self):
        self.meta()
        frames = {}
        for k in range(8):
            for f in range(0, 90, 3):
                frames.setdefault((f, f / 30.0), []).append(Obj(k + 1, "Car", 0.9, (200 + 100 * k, 300 + 3 * f, 300 + 100 * k, 400 + 3 * f)))
        with TrackWriter(self.dir) as w:
            for (f, t), objs in sorted(frames.items()):
                w.write(f, t, objs)
        (self.dir / "rm.json").write_text(json.dumps({"version": 1, "views": [{"id": 0, "lines": []}]}))
        (self.dir / "mo.jsonl").write_text("".join(json.dumps({"f": f, "view": 0, "M": [1, 0, 0, 0, 1, 0]}) + "\n" for f in range(0, 90, 3)))
        summary = rules.run(self.dir, {"roadmarks": str(self.dir / "rm.json"), "motion": str(self.dir / "mo.jsonl")}, log=lambda *_: None)
        self.assertEqual(summary["rule_status"]["V5"]["0"]["reason"], "no paint lines found in this view")
        self.assertEqual(summary["rule_status"]["V12"]["0"]["reason"], "no paint lines found in this view")


class MotionHelperTests(unittest.TestCase):
    def test_motion_lookup(self):
        m = rules.Motion({0: (0, np.array([[1, 0, 5.0], [0, 1, 7.0]])), 2: (-1, np.eye(3)[:2])})
        self.assertEqual(m.to_ref(0, (10, 10)), (0, (15.0, 17.0)))
        self.assertEqual(m.to_ref(2, (10, 10)), (-1, None))
        self.assertEqual(m.to_ref(1, (10, 10))[0], 0)             # between processed frames: the previous one
        self.assertEqual(m.to_ref(500, (1, 1)), (-1, None))


if __name__ == "__main__":
    unittest.main()
