"""Prohibited turns (V13) and the lane-purpose engine (roadrules), on synthetic lanes and trajectories.

    python -m unittest tests.test_fieldtest_turns -v

No video and no GPU: lanes are plain polygons, vehicles are boxes moving along made-up paths, written into a temporary
track cache. The VLM's HTTP layer is replaced by a fake, so nothing touches the network.

Scene: a 1000 x 1000 picture, four lanes 100 px wide side by side (x 0-100 = LN1 ... 300-400 = LN4, left to right),
traffic driving up the picture. LN3 (x 200-300) is straight-only (arrow painted at y 800-900, the near end of the lane),
the others have no known purpose. Lane width on screen is 100 px; with the default foreshortening (0.12) 100 px of
forward travel is ~29 m, so a "cut" that moves 30 px forward while crossing 3 lanes is a 50-degree manoeuvre.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import cache, roadrules, turns  # noqa: E402
from surveillance.fieldtest.cache import Obj  # noqa: E402

FPS, STEP, W, H = 30.0, 2, 1000, 1000
BOX = 40.0


def strip(i, y0=0, y1=1000):
    x0 = 100 * i
    return [[x0, y0], [x0 + 100, y0], [x0 + 100, y1], [x0, y1]]


def arrow_poly(cx=250, y0=800, y1=900):
    return [[cx, y0], [cx + 20, y0 + 30], [cx + 6, y0 + 30], [cx + 6, y1], [cx - 6, y1], [cx - 6, y0 + 30],
            [cx - 20, y0 + 30]]


def roadmarks(allowed=None, source="arrows", with_arrow=True, kinds=None):
    """Four lanes; allowed = {lane index: [..]}, default LN3 straight-only."""
    allowed = {2: ["straight"]} if allowed is None else allowed
    lanes = [{"id": f"LN{i + 1}", "left": None, "right": None, "polygon": strip(i), "allowed": allowed.get(i, []),
              "evidence": ["M1"] if (i == 2 and with_arrow) else [],
              "source": source if allowed.get(i) else "default"} for i in range(4)]
    marks = [{"id": "M1", "kind": "arrow", "arrow": "straight", "polygon": arrow_poly(), "bbox": [230, 800, 270, 900],
              "crop": None, "confidence": 0.9, "source": "shape"}] if with_arrow else []
    return {"version": 1, "views": [{"id": 0, "lines": [], "markings": marks, "lanes": lanes}]}


def interp(pts):
    """Path from [(t, x, y), ...] corner points: a function of t (held before the first and after the last)."""
    pts = sorted(pts)
    ts = [p[0] for p in pts]
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    return lambda t: (float(np.interp(t, ts, xs)), float(np.interp(t, ts, ys)))


class Scene:
    """Builds a cache directory: meta.json, tracks.jsonl from {tid: (cls, path, t0, t1)} and optional extra files."""

    def __init__(self, tmp, vehicles, rm=None, motion_rows=None, lanes_json=None, n_seconds=12.0):
        self.dir = Path(tmp)
        cache.write_meta(self.dir, {"video": "x.mp4", "width": W, "height": H, "fps": FPS, "n_frames": int(n_seconds * FPS),
                                    "rotation": 0, "step": STEP, "det_imgsz": 960, "tracker": "t", "reid": False,
                                    "model": "m", "names": ["Car"], "n_processed": 0, "f0": 0,
                                    "f1": int(n_seconds * FPS), "version": 1})
        with cache.TrackWriter(self.dir) as tw:
            for f in range(0, int(n_seconds * FPS), STEP):
                t = f / FPS
                objs = []
                for tid, (cls, path, t0, t1) in vehicles.items():
                    if t0 <= t <= t1:
                        x, y = path(t)
                        objs.append(Obj(tid, cls, 0.9, (x - BOX / 2, y - BOX, x + BOX / 2, y)))
                tw.write(f, t, objs)
        (self.dir / "roadmarks").mkdir()
        (self.dir / "roadmarks" / "roadmarks.json").write_text(json.dumps(rm or roadmarks()))
        if motion_rows is not None:
            (self.dir / "background").mkdir()
            with open(self.dir / "background" / "motion.jsonl", "w") as fh:
                for f in range(0, int(n_seconds * FPS), STEP):
                    fh.write(json.dumps({"f": f, "view": motion_rows(f)[0], "M": motion_rows(f)[1]}) + "\n")
        if lanes_json is not None:
            (self.dir / "roadrules").mkdir()
            (self.dir / "roadrules" / "lanes.json").write_text(json.dumps(lanes_json))


STRAIGHT = interp([(0, 250, 950), (10, 250, 350)])
# 3 s in LN3 going straight (x 250), then a diagonal sweep across LN3, LN2, LN1 and out of the carriageway on the left
CUT = interp([(0, 250, 950), (3, 250, 800), (3.5, 250, 760), (6.0, -60, 730), (8, -140, 700)])
# the same, but out of LN4 (no purpose known)
CUT_LN4 = interp([(0, 350, 950), (3, 350, 800), (3.5, 350, 760), (6.0, -60, 730), (8, -140, 700)])
# LN3 -> LN2 over 3 s, then straight in LN2
LANE_CHANGE = interp([(0, 250, 950), (3, 250, 800), (6, 150, 700), (10, 150, 400)])
# first seen halfway through the sweep
MID_SWEEP = interp([(0, 230, 760), (2.5, -60, 730), (4.5, -140, 700)])


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


class TurnsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_scene(self, vehicles, **kw):
        sc = Scene(self.tmp.name, vehicles, **kw)
        an = turns.analyse(sc.dir, {})
        return sc, an, turns.detect(sc.dir, {}, an)

    def movement(self, an, tid):
        return next(m for m in an["movements"] if m["tid"] == tid)

    def test_straight_through_is_straight_and_silent(self):
        _, an, ev = self.run_scene({1: ("Car", STRAIGHT, 0, 10)})
        self.assertEqual(self.movement(an, 1)["movement"], "straight")
        self.assertEqual(ev, [])

    def test_lane_change_is_not_a_turn(self):
        _, an, ev = self.run_scene({1: ("Car", LANE_CHANGE, 0, 10)})
        m = self.movement(an, 1)
        self.assertEqual(m["movement"], "lane_change_left")
        self.assertEqual(m["sweeps"][0]["boundaries"], 1)
        self.assertEqual(ev, [])

    def test_cut_across_lanes_from_straight_only_lane_fires_v13(self):
        sc, an, ev = self.run_scene({1: ("Car", CUT, 0, 8)})
        self.assertEqual(self.movement(an, 1)["movement"], "turn_left")
        self.assertEqual(len(ev), 1)
        e = ev[0]
        self.assertEqual((e["code"], e["title"], e["tid"], e["view"]), ("V13", "Prohibited turn", 1, 0))
        d = e["details"]
        self.assertEqual(d["origin_lane"], "LN3")
        self.assertEqual(d["allowed"], ["straight"])
        self.assertEqual(d["movement"], "turn_left")
        self.assertGreaterEqual(d["boundaries_crossed"], 2)
        self.assertEqual(d["exit_side"], "left")
        self.assertGreaterEqual(d["occupied_s"], 2.0)
        self.assertGreater(e["confidence"], 0.6)
        self.assertEqual(len(e["bbox"]), 4)
        self.assertGreaterEqual(len(e["path"]), 10)
        # it left LN3 where the sweep starts, not at the end of the track
        self.assertLess(e["t"], 6.0)
        mv = json.loads((sc.dir / "turns" / "movements.json").read_text())
        row = next(r for r in mv["tracks"] if r["tid"] == 1)
        self.assertTrue(row["v13"]["fired"])
        self.assertIn("lanes", row)
        self.assertTrue(row["lanes"][0]["lane"] == "LN3")

    def test_same_cut_from_a_lane_with_no_purpose_is_a_turn_but_no_event(self):
        _, an, ev = self.run_scene({1: ("Car", CUT_LN4, 0, 8)})
        self.assertEqual(self.movement(an, 1)["movement"], "turn_left")
        self.assertEqual(ev, [])

    def test_track_that_starts_mid_sweep_is_not_blamed(self):
        sc, an, ev = self.run_scene({1: ("Car", MID_SWEEP, 0, 4.5)})
        self.assertEqual(ev, [])
        mv = json.loads((sc.dir / "turns" / "movements.json").read_text())
        why = next(r for r in mv["tracks"] if r["tid"] == 1)["v13"]["why"]
        self.assertIn("mid-manoeuvre", why)

    def test_split_track_is_one_event(self):
        # the vehicle is lost for 0.6 s in the middle of the sweep and picked up under a new id
        a = ("Car", CUT, 0, 4.6)
        b = ("Car", CUT, 5.2, 8)
        _, an, ev = self.run_scene({1: a, 2: b})
        self.assertEqual(len(ev), 1)
        self.assertEqual(sorted(ev[0]["details"]["tids"]), [1, 2])
        self.assertEqual(len([m for m in an["movements"] if m["movement"] == "turn_left"]), 1)

    def test_duplicate_ids_on_one_vehicle_are_one_event(self):
        # two live tracks over the same vehicle (a ghost id), shifted 12 px: stitching cannot join them, merging does
        ghost = interp([(0, 262, 950), (3, 262, 800), (3.5, 262, 760), (6.0, -48, 730), (8, -128, 700)])
        _, an, ev = self.run_scene({1: ("Car", CUT, 0, 8), 2: ("Car", ghost, 0, 8)})
        self.assertEqual(len(ev), 1)
        self.assertIn(2, ev[0]["details"].get("merged_tids", []) + ev[0]["details"]["tids"])

    def test_two_different_vehicles_stay_two_events(self):
        other = interp([(0, 270, 950), (4, 270, 800), (4.5, 270, 760), (7.0, -60, 730), (9, -140, 700)])
        # starts a lane-width and a second later behind the first (further down the picture)
        later = interp([(0, 215, 990), (5, 215, 840), (5.5, 215, 800), (8, -60, 770), (10, -140, 740)])
        _, an, ev = self.run_scene({1: ("Car", CUT, 0, 8), 3: ("Car", later, 0.0, 10)})
        self.assertEqual(sorted(e["tid"] for e in ev), [1, 3])
        del other

    def test_motion_transform_is_applied(self):
        # in frame pixels the cutter sits 60 px left of where the lanes are drawn (camera panned); with the motion
        # file (ref = frame + 60) it is in LN3 and fires, without it it would sit in LN2 (no purpose) and not fire
        shifted = lambda t: (CUT(t)[0] - 60, CUT(t)[1])      # noqa: E731
        with tempfile.TemporaryDirectory() as d2:
            sc = Scene(d2, {1: ("Car", shifted, 0, 8)}, motion_rows=lambda f: (0, [1, 0, 60, 0, 1, 0]))
            ev = turns.detect(sc.dir, {}, turns.analyse(sc.dir, {}))
            self.assertEqual(len(ev), 1)
            self.assertEqual(ev[0]["details"]["origin_lane"], "LN3")
            self.assertGreater(ev[0]["bbox"][0], shifted(0)[0] - BOX)           # box was moved into reference pixels
        sc = Scene(self.tmp.name, {1: ("Car", shifted, 0, 8)})
        self.assertEqual(turns.detect(sc.dir, {}, turns.analyse(sc.dir, {})), [])

    def test_motion_override_path_and_unregistered_frames(self):
        # opts["motion"] points at a file elsewhere; frames with view -1 (camera moving) are dropped
        sc = Scene(self.tmp.name, {1: ("Car", CUT, 0, 8)})
        mf = Path(self.tmp.name) / "elsewhere.jsonl"
        with open(mf, "w") as fh:
            for f in range(0, 12 * 30, STEP):
                fh.write(json.dumps({"f": f, "view": 0 if f / FPS < 7 else -1, "M": [1, 0, 0, 0, 1, 0]}) + "\n")
        an = turns.analyse(sc.dir, {"motion": str(mf)})
        mv = self.movement(an, 1)
        self.assertLess(mv["t1"], 7.1)

    def test_origin_must_be_established_at_least_a_second(self):
        # 0.6 s in LN3 (starts at y 800) before the diagonal sweep begins
        quick = interp([(0, 250, 800), (0.6, 250, 780), (3.1, -60, 750), (5, -140, 720)])
        sc, an, ev = self.run_scene({1: ("Car", quick, 0, 5)})
        self.assertEqual(ev, [])
        mv = json.loads((sc.dir / "turns" / "movements.json").read_text())
        self.assertIn("mid-manoeuvre", next(r for r in mv["tracks"] if r["tid"] == 1)["v13"]["why"])

    def test_leaving_before_the_arrow_is_not_blamed(self):
        # the arrow is painted at y 300-400 (further up the lane): the cut at y 760 happens before it
        rm = roadmarks()
        rm["views"][0]["markings"][0]["polygon"] = arrow_poly(250, 300, 400)
        sc, an, ev = self.run_scene({1: ("Car", CUT, 0, 8)}, rm=rm)
        self.assertEqual(self.movement(an, 1)["movement"], "turn_left")
        self.assertEqual(ev, [])

    def test_lane_that_allows_the_turn_is_silent(self):
        rm = roadmarks(allowed={2: ["straight", "left"]})
        _, an, ev = self.run_scene({1: ("Car", CUT, 0, 8)}, rm=rm)
        self.assertEqual(ev, [])

    def test_guess_from_traffic_is_not_enforced(self):
        rm = roadmarks(allowed={2: ["straight"]}, source="traffic")
        rm["views"][0]["lanes"][2]["source"] = "traffic"
        _, an, ev = self.run_scene({1: ("Car", CUT, 0, 8)}, rm=rm)
        self.assertEqual(ev, [])

    def test_partial_cut_is_a_candidate_not_an_event(self):
        # one line crossed steeply out of the straight-only lane and the track ends while still moving sideways
        part = interp([(0, 250, 950), (3, 250, 800), (3.5, 250, 780), (5.6, 165, 760)])
        sc, an, ev = self.run_scene({1: ("Car", part, 0, 5.6)})
        self.assertEqual(ev, [])
        mv = json.loads((sc.dir / "turns" / "movements.json").read_text())
        row = next(r for r in mv["tracks"] if r["tid"] == 1)
        self.assertEqual(row["movement"], "lane_change_left")
        self.assertIn("possible cut in progress", row["v13"]["why"])
        self.assertIn("possible_cut_in_progress", row["flags"])

    def test_box_over_several_vehicles_is_unknown(self):
        with mock.patch.object(sys.modules[__name__], "BOX", 260.0):
            sc, an, ev = self.run_scene({1: ("Car", CUT, 0, 8)})
        self.assertEqual(self.movement(an, 1)["movement"], "unknown")
        self.assertEqual(self.movement(an, 1)["reason"], "oversize_box")
        self.assertEqual(ev, [])

    def test_reversing_without_a_turn_is_not_a_u_turn(self):
        back = interp([(0, 250, 600), (8, 250, 950)])            # drives down the picture, against the flow, straight
        # two ordinary vehicles set the flow of the road, the third goes the other way
        _, an, ev = self.run_scene({1: ("Car", back, 0, 8), 2: ("Car", STRAIGHT, 0, 10),
                                    3: ("Car", interp([(0, 150, 950), (10, 150, 350)]), 0, 10)})
        self.assertEqual(self.movement(an, 1)["movement"], "unknown")
        self.assertEqual(self.movement(an, 1)["reason"], "against_flow")

    def test_pedestrian_is_not_a_vehicle(self):
        _, an, ev = self.run_scene({1: ("Pedestrian", CUT, 0, 8)})
        self.assertEqual(self.movement(an, 1)["movement"], "unknown")
        self.assertEqual(ev, [])

    def test_lanes_json_is_preferred_over_roadmarks(self):
        # roadmarks.json says LN3 has no purpose; roadrules/lanes.json (refined) says straight-only
        rm = roadmarks(allowed={})
        refined = roadmarks()
        with tempfile.TemporaryDirectory() as d2:
            sc = Scene(d2, {1: ("Car", CUT, 0, 8)}, rm=rm)
            self.assertEqual(turns.detect(sc.dir, {}, turns.analyse(sc.dir, {})), [])
        sc = Scene(self.tmp.name, {1: ("Car", CUT, 0, 8)}, rm=rm, lanes_json=refined)
        ev = turns.detect(sc.dir, {}, turns.analyse(sc.dir, {}))
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["details"]["origin_lane"], "LN3")
        # and the path overrides win over both
        other = Path(self.tmp.name) / "my_lanes.json"
        other.write_text(json.dumps(roadmarks(allowed={})))
        self.assertEqual(turns.detect(sc.dir, {"lanes": str(other)}), [])

    def test_no_roadmarks_is_not_an_error(self):
        sc = Scene(self.tmp.name, {1: ("Car", CUT, 0, 8)})
        (sc.dir / "roadmarks" / "roadmarks.json").unlink()
        ev = turns.detect(str(sc.dir), {})                      # str path and no analysis: how rules.py calls it
        self.assertEqual(ev, [])
        mv = json.loads((sc.dir / "turns" / "movements.json").read_text())
        self.assertEqual(mv["tracks"][0]["movement"], "unknown")
        self.assertEqual(mv["tracks"][0]["reason"], "no_lane_model_for_view")

    def test_every_track_gets_a_movement(self):
        vehicles = {1: ("Car", STRAIGHT, 0, 10), 2: ("Car", CUT, 0, 8), 3: ("Car", LANE_CHANGE, 0, 10),
                    4: ("Car", interp([(0, 50, 900), (1, 50, 900)]), 11.5, 12)}
        sc, an, ev = self.run_scene(vehicles)
        mv = json.loads((sc.dir / "turns" / "movements.json").read_text())
        self.assertEqual({t["tid"] for t in mv["tracks"]}, {1, 2, 3, 4})
        self.assertTrue(all(t["movement"] in ("straight", "lane_change_left", "lane_change_right", "turn_left",
                                              "turn_right", "u_turn", "unknown") for t in mv["tracks"]))
        self.assertEqual(next(t for t in mv["tracks"] if t["tid"] == 4)["movement"], "unknown")

    def test_fan_shaped_lanes_get_a_horizon_and_the_same_answer(self):
        # lanes that converge on a point above the picture: the horizon is found and the cut still fires
        vp = np.array([250.0, -800.0])

        def fan(i):
            xs = [100 * i, 100 * (i + 1)]
            pts = []
            for x in xs:
                pts.append([vp[0] + (x - vp[0]) * (0 - vp[1]) / (1000 - vp[1]), 0.0])
            for x in xs[::-1]:
                pts.append([float(x), 1000.0])
            return pts
        rm = roadmarks()
        for i, ln in enumerate(rm["views"][0]["lanes"]):
            ln["polygon"] = fan(i)
        sc = Scene(self.tmp.name, {1: ("Car", interp([(0, 250, 950), (3, 250, 800), (3.5, 250, 760), (6, 100, 730),
                                                       (8, 20, 700)]), 0, 8)}, rm=rm)
        an = turns.analyse(sc.dir, {})
        self.assertIsNotNone(an["models"][0].horizon_y)
        self.assertAlmostEqual(an["models"][0].horizon_y, -800, delta=5)


class GeometryTests(unittest.TestCase):
    def test_lateral_coordinate_counts_lane_widths_from_the_left(self):
        m = turns.LaneModel(0, roadmarks()["views"][0]["lanes"], (W, H))
        s, w, d = m.locate(np.array([[50.0, 500], [250.0, 500], [399.0, 500], [-50.0, 500], [450.0, 500]]))
        np.testing.assert_allclose(s, [0.5, 2.5, 3.99, -0.5, 4.5], atol=1e-6)
        np.testing.assert_allclose(w, 100.0)
        self.assertTrue(np.all(d[:, 1] < -0.99))             # traffic drives up the picture

    def test_flow_orients_the_model(self):
        # tracks moving DOWN the picture flip the forward direction (vehicles driving towards the camera)
        tr = [{"x": np.array([250.0, 250.0, 250.0]), "y": np.array([100.0, 400.0, 900.0])}]
        m = turns.LaneModel.build(0, roadmarks()["views"][0]["lanes"], (W, H), tr)
        self.assertGreater(m.forward[1], 0.9)
        self.assertEqual([ln.id for ln in m.lanes], ["LN4", "LN3", "LN2", "LN1"])     # left of a downward driver

    def test_sweeps_ignore_drift_and_split_on_direction_change(self):
        t = np.arange(0, 12, 1 / 15)
        s = np.interp(t, [0, 4, 6.5, 8.5, 12], [2.5, 2.5, 1.5, 1.5, 2.1])        # left 1 lane, settle 2 s, back right
        v = turns._slope(t, s, turns.VEL_WINDOW_S)
        sw = turns.find_sweeps(t, s, v)
        self.assertEqual([x[2] for x in sw], [-1, 1])
        self.assertAlmostEqual(t[sw[0][0]], 4.0, delta=0.6)             # starts at the departure, not at t=0
        drift = 2.5 + 0.05 * np.sin(t)
        self.assertEqual(turns.find_sweeps(t, drift, turns._slope(t, drift, turns.VEL_WINDOW_S)), [])

    def test_slow_creep_across_two_lanes_is_one_sweep_even_with_pauses_on_a_line(self):
        # a queue: 2 lanes in 20 s, stopped for 3 s while straddling the first line (not aligned = not settled)
        t = np.arange(0, 22, 1 / 15)
        s = np.interp(t, [0, 3, 8, 11, 21, 22], [2.5, 2.5, 1.95, 1.95, 0.5, 0.5])
        sw = turns.find_sweeps(t, s, turns._slope(t, s, turns.VEL_WINDOW_S))
        self.assertEqual(len(sw), 1)
        # the same pause in the middle of a lane splits it into two lane changes
        s2 = np.interp(t, [0, 3, 8, 11, 21, 22], [2.5, 2.5, 1.5, 1.5, 0.5, 0.5])
        self.assertEqual(len(turns.find_sweeps(t, s2, turns._slope(t, s2, turns.VEL_WINDOW_S))), 2)


# ---------------------------------------------------------------------------------------------------- roadrules

def fake_ok(answer):
    """HTTP layer that answers every call with `answer` in a chat-completion body."""
    def post(url, headers, body, timeout):
        return 200, json.dumps({"choices": [{"message": {"content": answer}}]})
    return post


class VlmTests(unittest.TestCase):
    ENV = {"QWEN_BASE_URL": "https://example.invalid/compatible-mode/v1", "DASHSCOPE_API_KEY": "k"}

    def img(self):
        return np.full((40, 40, 3), 128, np.uint8)

    def test_constrain_accepts_only_the_format(self):
        c = roadrules.constrain
        self.assertEqual(c("straight"), "straight")
        self.assertEqual(c(' "Straight_Left". '), "straight_left")
        self.assertEqual(c("straight-right"), "straight_right")
        self.assertEqual(c("text:Bus Only"), "text:bus only")
        self.assertEqual(c("not_a_marking"), "not_a_marking")
        for bad in ("It is a straight arrow", "go straight", "", "  ", "forward", "diagonal", None, 5,
                    "text:", "straight or left"):
            self.assertEqual(c(bad), "cannot_tell", bad)
        self.assertEqual(c("straight\nbecause the arrow points up"), "straight")      # first line only
        self.assertEqual(c("text:x", allow_text=False), "cannot_tell")

    def test_request_is_openai_compatible_and_answer_is_constrained(self):
        seen = {}

        def post(url, headers, body, timeout):
            seen.update(url=url, headers=headers, body=json.loads(body))
            return 200, json.dumps({"choices": [{"message": {"content": "Straight."}}]})
        with mock.patch.object(roadrules, "_http_post", post):
            cl = roadrules.VlmClient({"vlm_model": "qwen-test"}, env=self.ENV)
            self.assertTrue(cl.available)
            self.assertEqual(cl.ask(self.img(), roadrules.CROP_QUESTION), "straight")
        self.assertEqual(seen["url"], self.ENV["QWEN_BASE_URL"] + "/chat/completions")
        self.assertEqual(seen["headers"]["Authorization"], "Bearer k")
        self.assertEqual(seen["body"]["model"], "qwen-test")
        parts = seen["body"]["messages"][0]["content"]
        self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertIn("text:<the words", parts[1]["text"])

    def test_default_model_name(self):
        self.assertEqual(roadrules.VlmClient({}, env=self.ENV).model, "qwen3-vl-plus")

    def test_off_format_reply_is_cannot_tell(self):
        with mock.patch.object(roadrules, "_http_post", fake_ok("I think this is probably a left arrow")):
            cl = roadrules.VlmClient({}, env=self.ENV)
            self.assertEqual(cl.ask(self.img(), "q"), "cannot_tell")
            self.assertTrue(cl.available)                    # a bad answer is not an outage

    def test_missing_env_means_unavailable_without_any_call(self):
        with mock.patch.object(roadrules, "_http_post", side_effect=AssertionError("no call expected")):
            cl = roadrules.VlmClient({}, env={})
            self.assertFalse(cl.available)
            self.assertIn("QWEN_BASE_URL", cl.status)
            self.assertIn("DASHSCOPE_API_KEY", cl.status)
            self.assertEqual(cl.ask(self.img(), "q"), "cannot_tell")

    def test_account_refusal_turns_it_off_once(self):
        calls = []

        def post(url, headers, body, timeout):
            calls.append(1)
            return 403, json.dumps({"error": {"code": "AccessDenied.Unpurchased", "message": "no"}})
        with mock.patch.object(roadrules, "_http_post", post):
            cl = roadrules.VlmClient({}, env=self.ENV)
            self.assertEqual(cl.ask(self.img(), "q"), "cannot_tell")
            self.assertFalse(cl.available)
            self.assertIn("AccessDenied.Unpurchased", cl.status)
            self.assertEqual(cl.ask(self.img(), "q"), "cannot_tell")
            self.assertEqual(len(calls), 1)                  # no second request

    def test_http_errors_and_dead_network_degrade(self):
        for status, text, frag in ((500, "oops", "HTTP 500"), (401, "bad key", "HTTP 401"),
                                   (0, "TimeoutError: slow", "no answer"), (200, "<html>", "not a chat completion")):
            with mock.patch.object(roadrules, "_http_post", lambda *a, s=status, t=text: (s, t)):
                cl = roadrules.VlmClient({}, env=self.ENV)
                self.assertEqual(cl.ask(self.img(), "q"), "cannot_tell")
                self.assertFalse(cl.available)
                self.assertIn(frag, cl.status)

    def test_lane_reply_parsing_drops_anything_off_format(self):
        reply = "LN1: straight\nLN2: left_right\n* LN3: cannot_tell\nLN9: straight\nLN4: maybe left\nLN5 straight"
        self.assertEqual(roadrules.parse_lane_answers(reply, {"LN1", "LN2", "LN3", "LN4", "LN5"}),
                         {"LN1": "straight", "LN2": "left_right", "LN3": "cannot_tell"})


class RoadrulesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def stage(self, vehicles, rm=None, opts=None, env=None):
        sc = Scene(self.tmp.name, vehicles, rm=rm)
        with mock.patch.dict("os.environ", env or {}, clear=False), \
                mock.patch.object(roadrules.os, "environ", {} if env is None else env):
            summary = quiet(roadrules.run, sc.dir, {"complete": "0", **(opts or {})})
        rr = json.loads((sc.dir / "roadrules" / "roadrules.json").read_text())
        lanes = json.loads((sc.dir / "roadrules" / "lanes.json").read_text())
        return sc, summary, rr, lanes

    @staticmethod
    def lane(rr, lid, view=0):
        return next(r for v in rr["views"] if v["id"] == view for r in v["lanes"] if r["id"] == lid)

    def test_arrow_evidence_sets_the_rule_and_summary(self):
        _, summary, rr, lanes = self.stage({1: ("Car", STRAIGHT, 0, 10)})
        ln = self.lane(rr, "LN3")
        self.assertEqual((ln["source"], ln["allowed"]), ("arrows", ["straight"]))
        self.assertGreater(ln["confidence"], 0.5)
        self.assertIn("LN3", ln["summary"])
        self.assertIn("straight ahead only", ln["summary"])
        self.assertEqual(summary["sources"]["arrows"], 1)
        refined = next(l for l in lanes["views"][0]["lanes"] if l["id"] == "LN3")
        self.assertEqual(refined["allowed"], ["straight"])
        self.assertEqual(set(refined) >= {"id", "left", "right", "polygon", "allowed", "evidence", "source"}, True)

    def test_arrow_wins_over_traffic(self):
        # every vehicle turns left out of LN3, yet the arrow says straight: the rule stays, a contradiction is noted
        vehicles = {i: ("Car", interp([(0, 250 + (i % 3) * 5, 950), (3, 250 + (i % 3) * 5, 800), (3.5, 250, 760),
                                       (6, -60, 730), (8, -140, 700)]), 0, 8) for i in range(1, 9)}
        _, _, rr, lanes = self.stage(vehicles)
        ln = self.lane(rr, "LN3")
        self.assertEqual((ln["source"], ln["allowed"]), ("arrows", ["straight"]))
        self.assertIn("contradiction", ln["evidence"])
        self.assertGreater(ln["evidence"]["contradiction"]["share"], 0.5)
        self.assertTrue(any("LN3" in n and "turn left" in n for v in rr["views"] for n in v["notes"]))
        self.assertIn("turn left", ln["summary"])

    def test_traffic_guess_where_no_marking_exists_is_low_confidence_and_not_enforced(self):
        vehicles = {i: ("Car", interp([(0, 150, 950), (10, 150, 400)]), 0, 10) for i in range(1, 9)}
        _, _, rr, lanes = self.stage(vehicles)
        ln = self.lane(rr, "LN2")
        self.assertEqual(ln["source"], "traffic")
        self.assertLessEqual(ln["confidence"], roadrules.GUESS_MAX_CONF)
        self.assertEqual(ln["allowed_guess"], ["straight"])
        refined = next(l for l in lanes["views"][0]["lanes"] if l["id"] == "LN2")
        self.assertEqual(refined["allowed"], [])             # unknown, enforce nothing
        self.assertEqual(refined["allowed_guess"], ["straight"])
        self.assertEqual(self.lane(rr, "LN1")["source"], "default")

    def test_traffic_never_overrides_a_marking(self):
        # LN3 straight arrow; 8 vehicles in LN3 going straight -> still arrows, same confidence class
        vehicles = {i: ("Car", STRAIGHT, 0, 10) for i in range(1, 9)}
        _, _, rr, _ = self.stage(vehicles)
        self.assertEqual(self.lane(rr, "LN3")["source"], "arrows")
        self.assertNotIn("contradiction", self.lane(rr, "LN3")["evidence"])

    def test_direction_of_travel_is_in_the_summary(self):
        vehicles = {1: ("Car", STRAIGHT, 0, 10)}
        _, _, rr, _ = self.stage(vehicles)
        self.assertIn("away from the camera", self.lane(rr, "LN3")["summary"])

    def test_vlm_unavailable_is_noted_once_and_stage_completes(self):
        _, summary, rr, lanes = self.stage({1: ("Car", STRAIGHT, 0, 10)}, env={})
        vlm_notes = [n for n in rr["notes"] if "vlm" in n.lower()]
        self.assertEqual(len(vlm_notes), 1)
        self.assertFalse(rr["vlm"]["available"])
        self.assertFalse(summary["vlm_available"])
        self.assertEqual(self.lane(rr, "LN3")["source"], "arrows")

    def test_account_refusal_is_recorded_once_and_the_stage_still_completes(self):
        env = {"QWEN_BASE_URL": "https://example.invalid/v1", "DASHSCOPE_API_KEY": "k"}
        rm = roadmarks()
        rm["views"][0]["markings"][0]["crop"] = "roadmarks/view0_M1.jpg"
        calls = []

        def post(url, headers, body, timeout):
            calls.append(1)
            return 403, '{"code": "AccessDenied.Unpurchased"}'
        import cv2
        sc = Scene(self.tmp.name, {1: ("Car", STRAIGHT, 0, 10)}, rm=rm)
        cv2.imwrite(str(sc.dir / "roadmarks" / "view0_M1.jpg"), np.full((30, 30, 3), 200, np.uint8))
        with mock.patch.object(roadrules, "_http_post", post), mock.patch.object(roadrules.os, "environ", env):
            summary = quiet(roadrules.run, sc.dir, {"complete": "0"})
        rr = json.loads((sc.dir / "roadrules" / "roadrules.json").read_text())
        self.assertEqual(len(calls), 1)
        self.assertEqual(len([n for n in rr["notes"] if "AccessDenied.Unpurchased" in n]), 1)
        self.assertEqual(self.lane(rr, "LN3")["source"], "arrows")
        self.assertFalse(summary["vlm_available"])

    def test_vlm_reads_a_marking_the_shape_stage_could_not(self):
        env = {"QWEN_BASE_URL": "https://example.invalid/v1", "DASHSCOPE_API_KEY": "k"}
        rm = roadmarks(allowed={})
        rm["views"][0]["markings"][0]["arrow"] = None
        rm["views"][0]["markings"][0]["kind"] = "unknown"
        rm["views"][0]["markings"][0]["crop"] = "roadmarks/view0_M1.jpg"
        import cv2
        sc = Scene(self.tmp.name, {1: ("Car", STRAIGHT, 0, 10)}, rm=rm)
        cv2.imwrite(str(sc.dir / "roadmarks" / "view0_M1.jpg"), np.full((30, 30, 3), 200, np.uint8))
        with mock.patch.object(roadrules, "_http_post", fake_ok("straight_left")), \
                mock.patch.object(roadrules.os, "environ", env):
            quiet(roadrules.run, sc.dir, {"complete": "0"})
        rr = json.loads((sc.dir / "roadrules" / "roadrules.json").read_text())
        ln = self.lane(rr, "LN3")
        self.assertEqual((ln["source"], ln["allowed"]), ("vlm", ["straight", "left"]))
        self.assertIn("vision model", ln["summary"])
        lanes = json.loads((sc.dir / "roadrules" / "lanes.json").read_text())
        self.assertEqual(next(l for l in lanes["views"][0]["lanes"] if l["id"] == "LN3")["allowed"], ["straight", "left"])

    def test_vlm_disagreeing_with_an_arrow_does_not_override_it(self):
        env = {"QWEN_BASE_URL": "https://example.invalid/v1", "DASHSCOPE_API_KEY": "k"}
        rm = roadmarks()
        rm["views"][0]["markings"][0]["crop"] = "roadmarks/view0_M1.jpg"
        import cv2
        sc = Scene(self.tmp.name, {1: ("Car", STRAIGHT, 0, 10)}, rm=rm)
        cv2.imwrite(str(sc.dir / "roadmarks" / "view0_M1.jpg"), np.full((30, 30, 3), 200, np.uint8))
        with mock.patch.object(roadrules, "_http_post", fake_ok("left")), mock.patch.object(roadrules.os, "environ", env):
            quiet(roadrules.run, sc.dir, {"complete": "0"})
        rr = json.loads((sc.dir / "roadrules" / "roadrules.json").read_text())
        ln = self.lane(rr, "LN3")
        self.assertEqual((ln["source"], ln["allowed"]), ("arrows", ["straight"]))
        self.assertTrue(any("differs from the arrow shape" in n for n in rr["views"][0]["notes"]))

    def test_missing_roadmarks_is_not_an_error(self):
        d = Path(self.tmp.name)
        out = quiet(roadrules.run, d, {})
        self.assertEqual(out["views"], 0)
        self.assertTrue((d / "roadrules" / "roadrules.json").exists())

    def test_the_refined_lanes_drive_turns_detect(self):
        # the whole chain: roadmarks says LN3 unknown, roadrules reads the arrow marking, detect fires from lanes.json
        rm = roadmarks(allowed={})                 # the lane carries no `allowed`, but lists the arrow as evidence
        sc, _, rr, lanes = self.stage({1: ("Car", CUT, 0, 8)}, rm=rm)
        self.assertEqual(self.lane(rr, "LN3")["allowed"], ["straight"])
        ev = turns.detect(sc.dir, {})
        self.assertEqual([e["details"]["origin_lane"] for e in ev], ["LN3"])
        self.assertEqual(ev[0]["details"]["lane_source"], "arrows")


# ---------------------------------------------------------------------------------------------------- lane completion

VP = (1500.0, -1000.0)
DU = 0.30            # lane width in u = (x - x_vp) / (y - y_vp), equal for equal lanes


def fan_x(u, y):
    return VP[0] + u * (y - VP[1])


def line_dict(lid, u, y0=0, y1=1000, n=20, wiggle=0.0, seed=0, kind="solid"):
    rs = np.random.RandomState(seed)
    ys = np.linspace(y0, y1, n)
    xs = fan_x(u, ys) + rs.randn(n) * wiggle
    return {"id": lid, "points": [[float(x), float(y)] for x, y in zip(xs, ys)], "color": "white", "width_px": 20.0,
            "segments": [{"i0": 0, "i1": n - 1, "type": kind, "paint_fraction": 1.0, "confidence": 0.9}]}


def car_samples(n=1500, seed=1, lanes=(-0.75, -0.45, -0.15, 0.15)):
    """Car contact points at lane centres (u), rows 200-900, boxes as wide as a car is: DU/1.9 in u."""
    rs = np.random.RandomState(seed)
    y = rs.uniform(200, 900, n)
    u = rs.choice(lanes, n) + rs.randn(n) * 0.02
    return np.stack([fan_x(u, y), y], 1), np.stack([fan_x(u, y), y, (DU / 1.9) * (y - VP[1])], 1)


class LaneCompletionTests(unittest.TestCase):
    def test_two_real_lines_complete_a_fan_with_three_virtual_boundaries(self):
        xy, cars = car_samples()
        r = roadrules.complete_view([line_dict("L1", 0.3), line_dict("L2", 0.0, kind="dashed")], (1000, 1000), None, 1.0,
                                    xy, cars)
        self.assertNotIn("fail", r)
        self.assertEqual([v["id"] for v in r["virtual_lines"]], ["VB1", "VB2", "VB3"])
        for v, u in zip(r["virtual_lines"], (-0.9, -0.6, -0.3)):
            for (x, y) in v["points"]:
                self.assertAlmostEqual(x, fan_x(u, y), delta=0.03 * DU * (y - VP[1]))
            self.assertTrue(0 < v["confidence"] <= 0.9)
        self.assertEqual(len(r["lanes"]), 4)
        self.assertEqual([ln["id"] for ln in r["lanes"]], ["LN4", "LN3", "LN2", "LN1"])
        for a, b in zip(r["lanes"][:-1], r["lanes"][1:]):                 # gap-free: shared boundary
            self.assertEqual(a["right"], b["left"])
            self.assertEqual(a["polygon"][1], b["polygon"][0])
            self.assertEqual(a["polygon"][2], b["polygon"][3])
        self.assertEqual(r["real_lines"], ["L2", "L1"])
        self.assertIn("virtual", r["basis"]["virtual"])

    def test_false_short_lines_kerb_zigzag_and_half_lane_line_are_ignored(self):
        xy, cars = car_samples()
        lines = [line_dict("L1", 0.3), line_dict("L2", 0.0, kind="dashed"),
                 line_dict("L3", -0.5, y0=500, y1=560, n=5),                     # short piece off a vehicle
                 line_dict("L4", 0.36, wiggle=70.0, seed=3),                     # kerb zig-zag
                 line_dict("L5", -0.15, y0=100, y1=900)]                         # long, straight, but half a lane away
        r = roadrules.complete_view(lines, (1000, 1000), None, 1.0, xy, cars)
        self.assertEqual(r["real_lines"], ["L2", "L1"])
        self.assertIn("short", r["ignored"]["L3"])
        self.assertIn("not straight", r["ignored"]["L4"])
        self.assertIn("lattice", r["ignored"]["L5"])
        self.assertEqual(len(r["lanes"]), 4)

    def test_one_line_or_no_agreement_fails_without_guessing(self):
        r = roadrules.complete_view([line_dict("L1", 0.3)], (1000, 1000), None, 1.0, np.zeros((0, 2)))
        self.assertIn("fail", r)

    def test_short_pieces_that_agree_with_a_virtual_boundary_are_support_not_boundaries(self):
        xy, cars = car_samples()
        lines = [line_dict("L1", 0.3), line_dict("L2", 0.0, kind="dashed"), line_dict("L9", -0.3, y0=300, y1=380, n=5)]
        r = roadrules.complete_view(lines, (1000, 1000), None, 1.0, xy, cars)
        vb = next(v for v in r["virtual_lines"] if abs(v["u"] + 0.3) < 0.01)
        self.assertEqual(vb["support"], ["L9"])
        self.assertEqual(vb["kind"], "virtual")


def write_completion_cache(d, views, size=(1000, 1000), fps=30.0, tracks=None, images=None):
    """views: [(id, t0, t1, [lines], [markings])]; images {id: BGR array}; one pass of tracks (id, [(f, x, y, w)])."""
    import cv2
    d = Path(d)
    n_f = int(max(v[2] for v in views) * fps)
    cache.write_meta(d, {"video": "x.mp4", "width": size[0], "height": size[1], "fps": fps, "n_frames": n_f, "rotation": 0,
                         "step": 2, "det_imgsz": 960, "tracker": "t", "reid": False, "model": "m", "names": ["Car"],
                         "n_processed": 0, "f0": 0, "f1": n_f, "version": 1})
    with cache.TrackWriter(d) as tw:
        for f in range(0, n_f, 60):
            objs = [Obj(tid, "Car", 0.9, (x - w / 2, y - 0.6 * w, x + w / 2, y)) for tid, rows in (tracks or {}).items()
                    for (ff, x, y, w) in rows if ff == f]
            tw.write(f, f / fps, objs)
    (d / "background").mkdir(exist_ok=True)
    (d / "roadmarks").mkdir(exist_ok=True)
    vj = []
    for vid, t0, t1, lines, marks in views:
        vj.append({"id": vid, "f0": int(t0 * fps), "f1": int(t1 * fps), "t0": t0, "t1": t1,
                   "image": f"background/view{vid}.jpg", "coverage": f"background/view{vid}_cov.png", "scale": 1.0})
        if images and vid in images:
            cv2.imwrite(str(d / vj[-1]["image"]), images[vid])
            cv2.imwrite(str(d / vj[-1]["coverage"]), np.full(images[vid].shape[:2], 255, np.uint8))
    (d / "background" / "views.json").write_text(json.dumps({"version": 1, "views": vj}))
    (d / "roadmarks" / "roadmarks.json").write_text(json.dumps({"version": 1, "views": [
        {"id": vid, "lines": lines, "markings": marks, "lanes": []} for vid, t0, t1, lines, marks in views]}))


def textured(seed, size=1000):
    import cv2
    rs = np.random.RandomState(seed)
    img = np.full((size, size, 3), 120, np.uint8)
    for _ in range(250):
        x, y = rs.randint(0, size - 60, 2)
        w, h = rs.randint(10, 60, 2)
        cv2.rectangle(img, (x, y), (x + w, y + h), tuple(int(c) for c in rs.randint(0, 255, 3)), -1)
    return img


def arrow_marking(mid, u, y=500, conf=0.8):
    cx = fan_x(u, y)
    poly = [[cx, y - 60], [cx + 20, y - 20], [cx + 5, y - 20], [cx + 5, y + 60], [cx - 5, y + 60], [cx - 5, y - 20],
            [cx - 20, y - 20]]
    return {"id": mid, "kind": "arrow", "arrow": "straight", "polygon": poly, "bbox": [cx - 20, y - 60, cx + 20, y + 60],
            "crop": None, "confidence": conf, "source": "shape"}


class CompletionStageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)

    def tracks(self):
        xy, cars = car_samples(600)
        rows = {}
        for i, (x, y, w) in enumerate(cars):
            rows.setdefault(i // 6, []).append((60 * (i % 6 + 1), x, y, w))
        return {tid: [(f, x, y, w) for f, x, y, w in r] for tid, r in rows.items()}

    def run_stage(self, **kw):
        quiet(roadrules.run, self.d, {})
        return (json.loads((self.d / "roadrules" / "roadrules.json").read_text()),
                json.loads((self.d / "roadrules" / "lanes.json").read_text()))

    def test_arrow_in_a_virtual_bounded_lane_sets_allowed_and_lanes_json_carries_virtual_lines(self):
        lines = [line_dict("L1", 0.3), line_dict("L2", 0.0, kind="dashed")]
        # the arrow is in the lane between VB2 (u -0.6) and VB3 (u -0.3): neither boundary is paint
        write_completion_cache(self.d, [(0, 0, 100, lines, [arrow_marking("M1", -0.45)])], tracks=self.tracks())
        rr, lanes = self.run_stage()
        lv = lanes["views"][0]
        self.assertEqual([v["id"] for v in lv["virtual_lines"]], ["VB1", "VB2", "VB3"])
        ln = next(x for x in lv["lanes"] if x["left"] == "VB2" and x["right"] == "VB3")
        self.assertEqual((ln["allowed"], ln["source"]), (["straight"], "arrows"))
        self.assertEqual(ln["evidence"], ["M1"])
        others = [x for x in lv["lanes"] if x is not ln]
        self.assertTrue(all(x["allowed"] == [] for x in others))              # no marking: nothing enforced
        self.assertEqual(rr["views"][0]["status"], "fitted")
        self.assertEqual(set(rr["views"][0]["lane_basis"]), {"real", "virtual", "inherited"})
        # turns.detect reads the completed lanes and their virtual lines from the same file
        an = turns.analyse(self.d, {})
        self.assertEqual(an["models"][0].K, 4)
        self.assertEqual([v["id"] for v in an["virtual_lines"][0]], ["VB1", "VB2", "VB3"])

    def test_arrow_cut_by_the_picture_edge_or_unsure_is_not_used(self):
        lines = [line_dict("L1", 0.3), line_dict("L2", 0.0, kind="dashed")]
        edge = arrow_marking("M1", -0.45)
        edge["bbox"][0] = 0.0
        weak = arrow_marking("M2", -0.15, conf=0.2)
        write_completion_cache(self.d, [(0, 0, 100, lines, [edge, weak])], tracks=self.tracks())
        _, lanes = self.run_stage()
        self.assertTrue(all(x["allowed"] == [] for x in lanes["views"][0]["lanes"]))

    def test_short_view_inherits_through_a_known_transform(self):
        import cv2
        img0 = textured(0)
        shift = np.float32([[1, 0, 25], [0, 1, 10]])
        img1 = cv2.warpAffine(img0, shift, (1000, 1000), borderValue=(120, 120, 120))
        lines0 = [line_dict("L1", 0.3), line_dict("L2", 0.0, kind="dashed")]
        write_completion_cache(self.d, [(0, 0, 100, lines0, [arrow_marking("M1", -0.15)]), (1, 100, 104, [], [])],
                               images={0: img0, 1: img1})
        rr, lanes = self.run_stage()
        v1 = next(v for v in rr["views"] if v["id"] == 1)
        self.assertEqual(v1["status"], "inherited")
        self.assertIn("inherited from view 0", v1["lane_basis"]["inherited"])
        l0 = next(v for v in lanes["views"] if v["id"] == 0)["lanes"]
        l1 = next(v for v in lanes["views"] if v["id"] == 1)["lanes"]
        self.assertEqual(len(l0), len(l1))
        for a, b in zip(l0, l1):
            np.testing.assert_allclose(np.array(b["polygon"]) - np.array(a["polygon"]), [[25, 10]] * 4, atol=1.5)
            self.assertEqual(a["allowed"], b["allowed"])                      # the arrow's purpose travels with the lane

    def test_short_view_is_refused_when_registration_is_bad(self):
        lines0 = [line_dict("L1", 0.3), line_dict("L2", 0.0, kind="dashed")]
        write_completion_cache(self.d, [(0, 0, 100, lines0, []), (1, 100, 104, [], [])],
                               images={0: textured(0), 1: textured(7)})       # a different scene altogether
        rr, lanes = self.run_stage()
        v1 = next(v for v in rr["views"] if v["id"] == 1)
        self.assertEqual(v1["status"], "none")
        self.assertEqual(next(v for v in lanes["views"] if v["id"] == 1)["lanes"], [])
        self.assertTrue(any("could not be registered" in n and "no lanes" in n for n in rr["notes"]))

    def test_no_trustworthy_view_means_no_lanes_and_a_note(self):
        # both views are short on a long cache: nothing to inherit from, nothing is guessed
        write_completion_cache(self.d, [(0, 0, 20, [line_dict("L1", 0.3), line_dict("L2", 0.0)], []), (1, 20, 24, [], [])])
        meta = json.loads((self.d / "meta.json").read_text())
        meta["f1"] = 300 * 30
        (self.d / "meta.json").write_text(json.dumps(meta))
        rr, lanes = self.run_stage()
        self.assertTrue(all(v["status"] == "none" for v in rr["views"]))
        self.assertTrue(all(v["lanes"] == [] for v in lanes["views"]))
        self.assertTrue(any("too short to trust" in n for n in rr["notes"]))


if __name__ == "__main__":
    unittest.main()
