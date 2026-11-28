"""Render and report stages (surveillance/fieldtest/render.py, report.py) on tiny synthetic caches.

    python -m unittest tests.test_fieldtest_render -v

Covers: the affine inversion that puts reference-pixel paint back on a shifted/zoomed frame, event windows at step 1 and 2,
the renderer on a cache that lacks each optional input in turn, the report from a complete tiny cache and from an empty one,
relative links that resolve inside the cache, and no external URL in the page. Runs in seconds, no model, no GPU.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import render, report  # noqa: E402

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
W, H, FPS, N, STEP = 320, 192, 20.0, 40, 2


def make_video(path):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(N):
        img = np.full((H, W, 3), 90, np.uint8)
        cv2.rectangle(img, (40 + 4 * i, 80), (110 + 4 * i, 140), (200, 200, 200), -1)
        wr.write(img)
    wr.release()


def make_cache(root, video, with_motion=True, with_marks=True, with_lanes=True, with_events=True, with_plates=True,
               with_ind=True):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    fr = list(range(0, N, STEP))
    meta = {"video": str(video), "width": W, "height": H, "fps": FPS, "n_frames": N, "rotation": 0, "step": STEP,
            "det_imgsz": 960, "tracker": "botsort", "reid": True, "model": "m.pt", "names": ["Car"], "n_processed": len(fr),
            "f0": 0, "f1": fr[-1], "version": 1, "decoder": "ffmpeg"}
    (root / "meta.json").write_text(json.dumps(meta))
    with open(root / "tracks.jsonl", "w") as fh:
        for f in fr:
            x = 40 + 4 * f
            fh.write(json.dumps({"f": f, "t": f / FPS, "objs": [[1, "Car", 0.9, x, 80, x + 70, 140],
                                                                [2, "Bus", 0.8, 200, 20, 260, 60]]}) + "\n")
    if with_motion:
        (root / "background").mkdir()
        (root / "background" / "views.json").write_text(json.dumps(
            {"version": 1, "views": [{"id": 0, "f0": 0, "f1": fr[-1], "ref_f": 0, "image": "x", "coverage": "x", "scale": 1.0}],
             "motion": "background/motion.jsonl", "n_unregistered_frames": 0}))
        with open(root / "background" / "motion.jsonl", "w") as fh:
            for f in fr:
                fh.write(json.dumps({"f": f, "view": 0, "M": [1.0, 0.0, 20.0, 0.0, 1.0, -5.0]}) + "\n")
    line = {"id": "L1", "points": [[150, 10], [150, 180]], "color": "white", "width_px": 3,
            "segments": [{"i0": 0, "i1": 1, "type": "solid", "paint_fraction": 1.0, "confidence": 0.9}]}
    lane = {"id": "LN1", "left": None, "right": "L1", "polygon": [[150, 10], [250, 10], [250, 180], [150, 180]],
            "allowed": ["straight"], "evidence": ["M1"], "source": "arrows"}
    marking = {"id": "M1", "kind": "arrow", "arrow": "straight", "polygon": [[180, 100], [200, 100], [190, 80]],
               "bbox": [180, 80, 200, 100], "crop": "roadmarks/view0_M1.jpg", "confidence": 0.8, "source": "shape"}
    if with_marks:
        (root / "roadmarks").mkdir()
        (root / "roadmarks" / "roadmarks.json").write_text(json.dumps(
            {"version": 1, "views": [{"id": 0, "lines": [line], "markings": [marking], "lanes": [lane]}]}))
        cv2.imwrite(str(root / "roadmarks" / "view0_overlay.jpg"), np.full((60, 100, 3), 120, np.uint8))
        cv2.imwrite(str(root / "roadmarks" / "view0_M1.jpg"), np.full((20, 20, 3), 200, np.uint8))
    if with_lanes:
        (root / "roadrules").mkdir()
        (root / "roadrules" / "lanes.json").write_text(json.dumps(
            {"version": 1, "views": [{"id": 0, "lanes": [dict(lane, allowed=["straight", "left"])]}]}))
        (root / "roadrules" / "roadrules.json").write_text(json.dumps(
            {"version": 1, "views": [{"id": 0, "lanes": [{"id": "LN1", "allowed": ["straight"], "source": "arrows", "confidence": 0.8,
                                                           "summary": "LN1 is straight-only"}], "notes": ["LN1: 2 vehicles turn left"]}],
             "notes": ["vlm off"]}))
    if with_events:
        evs = [{"code": "V12", "title": "Changed lane without indicator", "tid": 1, "cls": "Car", "f": 20, "t": 1.0, "view": 0,
                "bbox": [120, 80, 190, 140], "path": [[150, 140], [160, 140]], "confidence": 0.7,
                "details": {"line": "L1", "side": "left", "direction": "left", "samples": 9, "signal": {"reason": "no blinking seen"}}},
               {"code": "V13", "title": "Prohibited turn", "tid": 2, "cls": "Bus", "f": 24, "t": 1.2, "view": 0, "bbox": [200, 20, 260, 60],
                "path": [[230, 60], [220, 60]], "confidence": 0.3,
                "details": {"origin_lane": "LN1", "allowed": ["straight"], "lane_source": "arrows", "movement": "turn_left",
                            "boundaries_crossed": 4, "exit_side": "left", "sweep_t0": 0.0, "sweep_t1": 12.0, "heading_deg": 30,
                            "occupied_s": 3.0}}]
        (root / "rules").mkdir()
        (root / "rules" / "events.json").write_text(json.dumps({"version": 1, "events": evs}))
        (root / "rules" / "crossings.json").write_text(json.dumps({"version": 1, "crossings": [
            {"tid": 1, "decision": "V12"}, {"tid": 3, "decision": "legal_indicator_seen"},
            {"tid": 4, "decision": "undetermined_indicator_not_judgeable"}]}))
        (root / "turns").mkdir()
        (root / "turns" / "movements.json").write_text(json.dumps({"counts": {"straight": 5, "turn_left": 1}, "events": 1, "tracks": []}))
    if with_plates:
        (root / "plates" / "best").mkdir(parents=True)
        for k in ("raw", "fused", "final"):
            cv2.imwrite(str(root / "plates" / "best" / f"1_{k}.png"), np.full((20, 60, 3), 100, np.uint8))
        (root / "plates" / "plates.json").write_text(json.dumps({"1": {
            "cls": "Car", "n_samples": 6, "source_plate_px": 70.0, "stack": {"frames_stacked": 5},
            "sharpness": {"raw": 0.1, "fused": 0.15, "final": 0.2},
            "images": {k: f"plates/best/1_{k}.png" for k in ("raw", "fused", "final")},
            "ocr_old": {"label": "old model", "final": {"text": "12-3456", "confidence": 0.4}},
            "final": {"text": "12-3456", "status": "indicative", "confidence": 0.4}, "rectify": {"applied": True},
            "deblur": {"applied": False}, "id_switch_suspected": False}}))
    if with_ind:
        (root / "indicators" / "strips").mkdir(parents=True)
        cv2.imwrite(str(root / "indicators" / "strips" / "1.jpg"), np.full((50, 200, 3), 80, np.uint8))
        (root / "indicators" / "summary.json").write_text(json.dumps({
            "version": 1, "facing_prior": "rear", "strips": {"1": "indicators/strips/1.jpg"},
            "tracks": {"1": {"cls": "Car", "blinking": True, "side": "left", "confidence": 0.8, "strip": "indicators/strips/1.jpg",
                             "spans": [{"t0": 0.5, "t1": 1.5, "side": "left", "pulses": 3, "confidence": 0.8}], "facing": "rear"},
                       "2": {"cls": "Bus", "blinking": False, "spans": []},
                       "3": {"cls": "Bicycle", "blinking": None, "spans": [], "reason": "class without indicators"}}}))
    (root / "stage_plates.json").write_text(json.dumps({"tracks_with_samples": 1}))
    (root / "stage_rules.json").write_text(json.dumps({"error": "RuntimeError: boom", "traceback": "tb"}))
    return root


class Geometry(unittest.TestCase):
    def test_inverse_puts_reference_polyline_back_on_a_zoomed_shifted_frame(self):
        M = np.array([[1.2, 0, 30.0], [0, 1.2, -10.0]])       # frame -> reference: zoom 1.2 and a shift
        frame_pts = np.array([[10.0, 20.0], [50.0, 90.0]])
        ref = render.apply_affine(M, frame_pts)                # where the paint is, in reference pixels
        back = render.apply_affine(render.invert_affine(M), ref)
        np.testing.assert_allclose(back, frame_pts, atol=1e-9)
        R2C = render.ref_to_canvas(M, render.scale_matrix(0.5, 3.0, 4.0))
        np.testing.assert_allclose(render.apply_affine(R2C, ref), frame_pts * 0.5 + [3.0, 4.0], atol=1e-9)

    def test_painted_line_lands_on_the_shifted_position(self):
        vm = render.ViewMarks(0)
        vm.lines.append({"id": "L1", "pts": np.array([[100.0, 20.0], [100.0, 180.0]]), "segs": [("solid", 0, 1)]})
        img = np.zeros((200, 200, 3), np.uint8)
        M = np.array([[1.0, 0, 20.0], [0, 1.0, 0]])            # reference = frame + 20: the line is at frame x = 80
        pt = render.Painter(1.0, None, {}, {})
        pt.marks(img, vm, render.ref_to_canvas(M, render.scale_matrix(1.0)), legend=False)
        self.assertTrue((img[100, 78:83] == render.SOLID_BGR).all(axis=1).any())
        self.assertFalse(img[100, 98:103].any())

    def test_event_windows_at_step_1_and_2(self):
        a = render.window_frames(100, 30.0, 3.0, 3.0, 0, 1000, 1)
        self.assertEqual((a[0], a[-1], len(a)), (10, 190, 181))
        b = render.window_frames(100, 30.0, 3.0, 3.0, 0, 1000, 2)
        self.assertEqual((b[0], b[-1], len(b)), (10, 190, 91))
        c = render.window_frames(100, 30.0, 3.0, 3.0, 1, 1000, 2)       # grid starting at an odd frame
        self.assertTrue(all(f % 2 == 1 for f in c) and c[0] == 11 and c[-1] == 189)
        d = render.window_frames(10, 30.0, 3.0, 3.0, 0, 50, 2)          # clipped to the processed range
        self.assertEqual((d[0], d[-1]), (0, 50 - 50 % 2))

    def test_segments_merge_close_windows(self):
        segs = render.merge_segments([(0, 50), (60, 120), (900, 960)], 0, 2000, 2, 30)
        self.assertEqual(segs, [(0, 121), (900, 961)])

    def test_crop_stays_inside_the_frame(self):
        self.assertEqual(render.clip_crop((10, 10), 400, 300, 1000, 800), (0, 0, 400, 300))
        self.assertEqual(render.clip_crop((990, 790), 400, 300, 1000, 800), (600, 500, 400, 300))

    def test_badge_side_flips_for_vehicles_facing_the_camera(self):
        self.assertEqual(render.badge_side("left", "front"), "right")
        self.assertEqual(render.badge_side("left", "rear"), "left")
        self.assertEqual(render.badge_side("hazard", "rear"), "both")
        self.assertEqual(render.badge_side("image_right", "front"), "right")


class Render(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.video = self.tmp / "v.mp4"
        make_video(self.video)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    OPTS = {"long_side": "320", "pre": "0.5", "post": "0.5", "clip_side": "320"}

    def test_full_cache_makes_video_stills_and_clips(self):
        c = make_cache(self.tmp / "c", self.video)
        r = render.run(c, self.OPTS)
        self.assertEqual(r["status"], "ok", r)
        self.assertEqual(r["annotated"]["frames"], N // STEP)
        self.assertEqual(r["events"]["with_still"], 2)
        self.assertEqual(r["events"]["with_clip"], 2)
        self.assertEqual(r["layer_errors"], {})
        self.assertTrue((c / "render" / "annotated.mp4").is_file())
        self.assertTrue((c / "render" / "events" / "V12_1_f20.jpg").is_file())
        idx = json.loads((c / "render" / "index.json").read_text())
        self.assertEqual(len(idx["events"]), 2)
        img = cv2.imread(str(c / "render" / "events" / "V12_1_f20.jpg"))
        self.assertIsNotNone(img)
        if HAVE_FFMPEG:
            out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt,nb_frames",
                                  "-of", "csv=p=0", str(c / "render" / "annotated.mp4")], capture_output=True, text=True).stdout.strip()
            self.assertTrue(out.startswith("h264,yuv420p"), out)
            self.assertTrue(out.endswith(str(N // STEP)), out)

    def test_every_optional_input_may_be_missing(self):
        for missing in ("with_motion", "with_marks", "with_lanes", "with_events", "with_plates", "with_ind"):
            with self.subTest(missing=missing):
                c = make_cache(self.tmp / f"c_{missing}", self.video, **{missing: False})
                r = render.run(c, self.OPTS)
                self.assertEqual(r["status"], "ok", r)
                self.assertTrue((c / "render" / "annotated.mp4").is_file())
                self.assertEqual(r["layer_errors"], {})
                if missing == "with_events":
                    self.assertEqual(r["events"]["total"], 0)
                if missing in ("with_motion", "with_marks"):
                    self.assertTrue(r["missing"])           # the gap is reported, not silent

    def test_only_events_skips_the_annotated_video(self):
        c = make_cache(self.tmp / "c", self.video)
        r = render.run(c, dict(self.OPTS, only="events"))
        self.assertIsNone(r["annotated"])
        self.assertFalse((c / "render" / "annotated.mp4").exists())
        self.assertEqual(r["events"]["with_clip"], 2)

    def test_start_stop_step_limit_the_annotated_video(self):
        c = make_cache(self.tmp / "c", self.video)
        r = render.run(c, dict(self.OPTS, start="8", stop="28", step="2", events="0"))
        self.assertEqual(r["annotated"]["frames"], 5)      # frames 8, 12, 16, 20, 24
        self.assertEqual(r["events"]["total"], 0)

    def test_missing_video_or_meta_is_a_skip_not_a_crash(self):
        c = make_cache(self.tmp / "c", self.tmp / "nope.mp4")
        r = render.run(c, self.OPTS)
        self.assertEqual(r["status"], "skipped")
        self.assertIn("video", r["reason"])
        self.assertEqual(render.run(self.tmp / "empty", self.OPTS)["status"], "skipped")


class Report(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def page(self, root):
        return (Path(root) / "report" / "index.html").read_text(encoding="utf-8")

    def test_full_cache_has_every_section_and_links_resolve(self):
        video = self.tmp / "v.mp4"
        make_video(video)
        c = make_cache(self.tmp / "c", video)
        render.run(c, Render.OPTS)
        r = report.run(c, {})
        self.assertEqual(r["section_errors"], {})
        html = self.page(c)
        for sid in ("overview", "video", "marks", "violations", "plates", "indicators", "noeval"):
            self.assertIn(f"id='{sid}'", html.replace('"', "'"))
        self.assertIn("2 flagged events", html)
        self.assertIn("straight-only lane", html)                     # V13 sentence names the lane in plain words
        self.assertIn("crossing 4 lane lines to the left in 12 s", html)
        self.assertIn("indicative", html)
        self.assertIn("3 lane-line crossings", html.replace("<b>", "").replace("</b>", ""))
        self.assertIn("rules", html) and self.assertIn("RuntimeError: boom", html)   # a failed stage is shown
        self.assertIn("needs a closer look", html.lower())              # the 0.3-confidence V13 event
        doc = json.loads((c / "report" / "report.json").read_text())
        self.assertEqual(doc["violations"]["by_code"]["V12"]["confident"], 1)
        self.assertEqual(doc["violations"]["by_code"]["V13"]["needs_a_closer_look"], 1)
        # relative links resolve inside the cache folder
        refs = re.findall(r"(?:src|href|poster)='([^']+)'", html.replace('"', "'"))
        self.assertTrue(any("render/events" in x for x in refs) and any(x.startswith("thumbs/") for x in refs))
        for ref in refs:
            if ref.startswith("#"):
                continue
            target = (c / "report" / ref).resolve()
            self.assertTrue(target.is_file(), ref)
            self.assertTrue(str(target).startswith(str(c.resolve())), ref)
        self.assertNotRegex(html, r"https?://|//cdn|@import")           # nothing external

    def test_empty_cache_says_not_available_everywhere(self):
        c = self.tmp / "empty"
        c.mkdir()
        r = report.run(c, {})
        self.assertEqual(r["section_errors"], {})
        html = self.page(c)
        self.assertGreaterEqual(html.count("not available"), 6)
        for sid in ("overview", "marks", "violations", "plates", "indicators"):
            self.assertIn(sid, html)
        self.assertNotRegex(html, r"https?://")
        self.assertTrue((c / "report" / "report.json").is_file())

    def test_a_cache_with_only_tracks_still_builds(self):
        c = make_cache(self.tmp / "c", self.tmp / "v.mp4", with_motion=False, with_marks=False, with_lanes=False,
                       with_events=False, with_plates=False, with_ind=False)
        r = report.run(c, {})
        self.assertEqual(r["section_errors"], {})
        self.assertIn("2 vehicles and people tracked", re.sub(r"<[^>]+>", "", self.page(c)))
        self.assertIn("not available", self.page(c))

    def test_the_report_says_which_rules_could_not_judge_and_why(self):
        c = self.tmp / "c"
        c.mkdir()
        (c / "stage_rules.json").write_text(json.dumps({"rule_status": {
            "V4": {"0": {"status": "ran", "reason": None, "events": 3}},
            "V5": {"0": {"status": "abstained", "reason": "no paint lines found: 7 candidate lines were checked and none passed"}},
            "V12": {"0": {"status": "abstained", "reason": "camera moving: this view lasted only 2.5 s before the camera moved"},
                    "1": {"status": "ran", "reason": None, "events": 0}},
            "V13": {"0": {"status": "abstained", "reason": "no arrow marking was read in any lane, so no turn can be called prohibited"}}}}))
        report.run(c, {})
        html = self.page(c)
        self.assertIn("Which rules could judge this video", html)
        self.assertIn("did not judge this view: no paint lines found", html)
        self.assertIn("camera moving", html)
        self.assertIn("ran, 3 flagged", html)
        self.assertIn("zero events there means", html)                 # zero is not "nothing happened"
        doc = json.loads((c / "report" / "report.json").read_text())
        self.assertEqual(doc["violations"]["rule_status"]["V5"]["0"]["status"], "abstained")
        shutil.rmtree(c / "report")
        (c / "stage_rules.json").write_text("{}")                      # an older run without the field
        report.run(c, {})
        self.assertIn("Not recorded", self.page(c))

    def test_event_wording(self):
        s = report.describe({"code": "V5", "details": {"line": "L2", "direction": "right", "transit_sec": 1.5, "facing": "rear"}})
        self.assertIn("solid line L2", s)
        self.assertIn("1.5 s", s)
        self.assertEqual(report.lane_phrase(["straight"]), "a straight-only lane")
        self.assertIn("left-turn", report.lane_phrase(["straight", "left"]))


if __name__ == "__main__":
    unittest.main()
