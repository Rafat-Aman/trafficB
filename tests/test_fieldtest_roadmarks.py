"""Persistent road markings (surveillance/fieldtest/background.py + roadmarks.py) on a synthetic road.

    python -m unittest tests.test_fieldtest_roadmarks -v

A road is drawn with known paint: a solid edge line, a dashed line, a line that is solid near the camera and dashed
further away, a curved solid line, and a straight / left / right arrow, with perspective (lines converge, dashes shrink
with distance). Rectangles stand for vehicles: some drive through, one never leaves a stretch of the dashed line and a
stretch of the edge line. A second sequence zooms and shifts the camera half way. No video, no GPU, no model; the
harvester is fed frames and boxes directly, so this runs in seconds and checks the logic, not the real footage.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import background, cache, linepaint, roadmarks  # noqa: E402
from surveillance.fieldtest.cache import Obj  # noqa: E402

W, H = 1600, 1200                  # "full-resolution" synthetic frame
VPX, VPY = 800.0, -1000.0          # vanishing point of the lane lines
FPS = 10.0
ASPHALT = 92


# ------------------------------------------------------------------ the synthetic road

def lane_x(x0, y):
    """x of a straight line that is at x0 on the bottom row, converging to the vanishing point."""
    return VPX + (x0 - VPX) * (y - VPY) / (H - VPY)


def lane_w(w0, y):
    return w0 * (y - VPY) / (H - VPY)


def curve_x(x0, y):
    """The curved line: a straight line plus an S-bend that grows with distance."""
    return lane_x(x0, y) + 70.0 * np.sin((H - y) / 330.0)


def depth(y):
    """Ground depth: uniform paint periods are uniform in this coordinate (1 unit ~ 2.2 px near, 0.45 px far)."""
    return 2.2e6 / (y - VPY)


def y_of_depth(g):
    return VPY + 2.2e6 / g


DASH, GAP = 60.0, 100.0            # in depth units


def _poly(img, xs, ys, widths, color):
    """A thick polyline drawn as quads so the width can change along it (perspective)."""
    for i in range(len(xs) - 1):
        w0, w1 = widths[i] / 2, widths[i + 1] / 2
        quad = np.array([[xs[i] - w0, ys[i]], [xs[i] + w0, ys[i]], [xs[i + 1] + w1, ys[i + 1]],
                         [xs[i + 1] - w1, ys[i + 1]]], np.float32)
        cv2.fillConvexPoly(img, np.round(quad * 8).astype(np.int32), color, cv2.LINE_AA, 3)


def draw_line(img, xfun, x0, y_from, y_to, w0=20.0, color=(235, 235, 235)):
    ys = np.linspace(y_from, y_to, max(8, int(abs(y_from - y_to) / 6)))
    _poly(img, [xfun(x0, y) for y in ys], ys, [lane_w(w0, y) for y in ys], color)


def draw_dashed(img, xfun, x0, y_from, y_to, w0=20.0, color=(235, 235, 235)):
    """Dashes of DASH depth units every DASH+GAP, between image rows y_from (near) and y_to (far)."""
    g = depth(y_from) + 20.0
    while g < depth(y_to):
        ya, yb = y_of_depth(g), y_of_depth(min(g + DASH, depth(y_to)))
        draw_line(img, xfun, x0, ya, yb, w0, color)
        g += DASH + GAP


def arrow_polygon(kind, cx, cy, s):
    """Arrow outline (points, head first) with the tail at (cx, cy) and the head up; s = size factor (1.0 = 220 px long)."""
    sw, hw, hl = 13 * s, 36 * s, 80 * s

    def straight(base_x, base_y, length, angle):
        a = np.radians(angle)
        d = np.array([np.sin(a), -np.cos(a)])
        n = np.array([np.cos(a), np.sin(a)])
        base = np.array([base_x, base_y], float)
        tip = base + d * length
        neck = tip - d * hl
        return [tip, neck + n * hw, neck + n * sw, base + n * sw, base - n * sw, neck - n * sw, neck - n * hw]
    if kind == "straight":
        return np.array(straight(cx, cy, 220 * s, 0))
    # turn arrows: a vertical shaft, then a 40-degree branch ending in the head
    sgn = -1 if kind == "left" else 1
    shaft_top = (cx, cy - 110 * s)
    base = [cx - sw, cy], [cx + sw, cy]
    branch = straight(shaft_top[0], shaft_top[1], 130 * s, sgn * 40)
    # shaft rectangle + branch polygon are returned as two polygons for fillPoly
    return [np.array([base[0], base[1], [cx + sw, cy - 110 * s], [cx - sw, cy - 110 * s]]), np.array(branch)]


def draw_arrow(img, kind, cx, cy, color=(235, 235, 235)):
    s = (cy - VPY) / (H - VPY)
    poly = arrow_polygon(kind, cx, cy, s)
    polys = poly if isinstance(poly, list) else [poly]
    for p in polys:
        cv2.fillPoly(img, [np.round(p * 8).astype(np.int32)], color, cv2.LINE_AA, 3)


EDGE_X0, DASH_X0, MIX_X0, CURVE_X0 = 150.0, 550.0, 950.0, 1350.0
MIX_SPLIT_Y = 700.0     # the mixed line is solid below this row (near), dashed above


def make_road(seed=0):
    """(picture, truth). truth: x0 of each line, the arrows (kind, cx, cy) and the vehicle-free picture's size."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), ASPHALT, np.uint8)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 3, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
    img[:, :60] = (60, 90, 60)           # a grass verge on the left, a kerb on the right: not road
    img[:, W - 60:] = (130, 130, 130)
    draw_line(img, lane_x, EDGE_X0, H, 140)
    draw_dashed(img, lane_x, DASH_X0, H, 140)
    draw_line(img, lane_x, MIX_X0, H, MIX_SPLIT_Y)
    draw_dashed(img, lane_x, MIX_X0, MIX_SPLIT_Y, 140)
    draw_line(img, curve_x, CURVE_X0, H, 140)
    arrows = [("right", 350.0, 1000.0), ("straight", 750.0, 1000.0), ("left", 1150.0, 1000.0)]
    for kind, cx, cy in arrows:
        draw_arrow(img, kind, lane_x(cx, cy), cy)
    return img, {"arrows": arrows}


def lane_of_lines(y):
    """The x of the four lane boundaries + the curve at row y (for reading truth back)."""
    return [lane_x(EDGE_X0, y), lane_x(DASH_X0, y), lane_x(MIX_X0, y), curve_x(CURVE_X0, y)]


# vehicles: (x centre at bottom row, speed px/frame at the bottom row, y start, width at bottom, height at bottom)
TRAFFIC = [(750.0, -9.0, 1180, 220, 150), (1150.0, -7.0, 1100, 220, 150), (350.0, -8.0, 1150, 220, 150)]
PARKED = [(DASH_X0, 520.0, 160, 110),      # sits on the dashed line at row 520: x0, y, w, h (never leaves)
          (EDGE_X0, 800.0, 140, 200)]      # and one on the solid edge line at row 800


def veh_rect(x0, y, w0, h0):
    s = (y - VPY) / (H - VPY)
    cx = lane_x(x0, y)
    return cx - w0 * s / 2, y - h0 * s, cx + w0 * s / 2, y


def frame_world(base, k, n_frames):
    """The picture at frame k (vehicles drawn) and the boxes in the same coordinates."""
    img = base.copy()
    boxes = []
    for x0, v, y_start, w0, h0 in TRAFFIC:
        y = y_start + v * k
        if 200 < y < H + 40:
            x1, y1, x2, y2 = veh_rect(x0, y, w0, h0)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (40, 50, 140), -1)
            boxes.append((x1, y1, x2, y2))
    for x0, y, w0, h0 in PARKED:
        x1, y1, x2, y2 = veh_rect(x0, y, w0, h0)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (150, 120, 40), -1)
        boxes.append((x1, y1, x2, y2))
    return img, boxes


def camera(zoom, tx, ty):
    """2x3 world -> frame transform: zoom about the centre, then shift."""
    return np.array([[zoom, 0, (1 - zoom) * W / 2 + tx], [0, zoom, (1 - zoom) * H / 2 + ty]], np.float64)


def objs_of(boxes):
    return [Obj(i + 1, "Car", 0.9, tuple(b)) for i, b in enumerate(boxes)]


def run_harvester(cam_for_frame, n_frames, work_side=800, sample_hz=2.0, out=None):
    """Feed the harvester frames of the road seen through cam_for_frame(k) -> 2x3. Returns (cache dir, harvester)."""
    base, truth = make_road()
    out = Path(out)
    meta = {"video": "synthetic", "width": W, "height": H, "fps": FPS, "n_frames": n_frames, "rotation": 0, "step": 1,
            "det_imgsz": 960, "tracker": "none", "reid": False, "model": "none", "names": ["Car"], "n_processed": 0,
            "f0": 0, "f1": n_frames - 1, "version": 1}
    cache.write_meta(out, meta)
    h = background.BackgroundHarvester(sample_hz=sample_hz, work_side=work_side)
    h.start(meta, out)
    writer = cache.TrackWriter(out)
    for k in range(n_frames):
        img, boxes = frame_world(base, k, n_frames)
        M = cam_for_frame(k)
        fr = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fboxes = []
        for x1, y1, x2, y2 in boxes:
            c = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]) @ M[:, :2].T + M[:, 2]
            fboxes.append((c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()))
        objs = objs_of(fboxes)
        writer.write(k, k / FPS, objs)
        fr.flags.writeable = False
        h.on_frame(fr, k, k / FPS, objs)
    writer.close()
    h.finish()
    return out, h


class BackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "static"
        cls.n = 120
        cls.out, cls.h = run_harvester(lambda k: camera(1.0, 0, 0), cls.n, out=cls.dir)
        cls.doc = json.loads((cls.out / "background" / "views.json").read_text())
        cls.base, _ = make_road()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_one_view_and_files(self):
        self.assertEqual(len(self.doc["views"]), 1)
        v = self.doc["views"][0]
        self.assertEqual((v["f0"], v["ref_f"]), (0, 0))
        self.assertAlmostEqual(v["scale"], 0.5)
        for key in ("image", "coverage"):
            self.assertTrue((self.out / v[key]).is_file())
        self.assertEqual(self.doc["motion"], "background/motion.jsonl")

    def test_motion_has_every_frame_and_identity(self):
        rows = [json.loads(line) for line in (self.out / "background" / "motion.jsonl").read_text().splitlines()]
        self.assertEqual([r["f"] for r in rows], list(range(self.n)))
        self.assertTrue(all(r["view"] == 0 for r in rows))
        for r in rows:
            np.testing.assert_allclose(r["M"], [1, 0, 0, 0, 1, 0], atol=1e-6)     # a steady camera snaps to the identity

    def test_vehicles_are_removed(self):
        v = self.doc["views"][0]
        pic = cv2.imread(str(self.out / v["image"]))
        cov = cv2.imread(str(self.out / v["coverage"]), cv2.IMREAD_UNCHANGED)
        k = v["scale"]
        err = np.abs(pic.astype(np.int16) - cv2.resize(self.base, pic.shape[1::-1], interpolation=cv2.INTER_AREA))
        ok = (cov >= 3)
        ok[:, :40] = False
        # everywhere that was seen bare at least 3 times the picture equals the empty road
        self.assertLess(np.percentile(err.max(-1)[ok], 99.5), 40)
        self.assertLess(float(err.max(-1)[ok].mean()), 8.0)

    def test_zero_coverage_under_the_parked_vehicle(self):
        v = self.doc["views"][0]
        cov = cv2.imread(str(self.out / v["coverage"]), cv2.IMREAD_UNCHANGED)
        x1, y1, x2, y2 = (np.array(veh_rect(DASH_X0, 520.0, 160, 110)) * v["scale"]).round().astype(int)
        inner = cov[y1 + 4:y2 - 4, x1 + 4:x2 - 4]
        self.assertTrue((inner == 0).all(), f"coverage under the parked vehicle: max {inner.max()}")
        # and a free road area was seen bare most of the time
        self.assertGreaterEqual(int(cov[int(1100 * v["scale"]), int(900 * v["scale"])]), 3)

    def test_load_motion_maps_a_point_through_a_known_transform(self):
        d = Path(self.tmp.name) / "known"
        (d / "background").mkdir(parents=True)
        M = [1.1, 0.0, 20.0, 0.0, 1.1, -30.0]
        (d / "background" / "views.json").write_text(json.dumps(
            {"version": 1, "views": [{"id": 0, "f0": 0, "f1": 2, "ref_f": 0}], "motion": "background/motion.jsonl"}))
        (d / "background" / "motion.jsonl").write_text(
            '{"f":0,"view":0,"M":[1,0,0,0,1,0]}\n{"f":2,"view":0,"M":%s}\n{"f":4,"view":-1,"M":[1,0,0,0,1,0]}\n' % json.dumps(M))
        mo = background.load_motion(d)
        self.assertEqual(mo.to_ref(0, (100, 100)), (0, (100.0, 100.0)))
        v, (x, y) = mo.to_ref(2, (100, 200))
        self.assertEqual(v, 0)
        self.assertAlmostEqual(x, 1.1 * 100 + 20)
        self.assertAlmostEqual(y, 1.1 * 200 - 30)
        self.assertEqual(mo.to_ref(4, (5, 5)), (-1, None))
        v, back = mo.to_frame(2, (x, y))
        self.assertAlmostEqual(back[0], 100, places=4)
        self.assertAlmostEqual(back[1], 200, places=4)
        _, arr = mo.to_ref_pts(2, [[0, 0], [10, 10]])
        np.testing.assert_allclose(arr, [[20, -30], [31, -19]])


class ViewSplitTests(unittest.TestCase):
    def test_zoom_and_shift_make_two_views_with_sensible_motion(self):
        """Frames 0-69: camera A with a little jitter; 70-79: the camera is moving (zoom 1 -> 1.3, shifting);
        80-149: camera B (zoom 1.3, shifted)."""
        def cam(k):
            if k < 70:
                return camera(1.0, 2.0 * np.sin(k / 6.0), 1.5 * np.cos(k / 7.0))
            if k < 80:
                a = (k - 69) / 10.0
                return camera(1.0 + 0.3 * a, 120 * a, -60 * a)
            return camera(1.3, 120 + 1.0 * np.sin(k / 6.0), -60)
        with tempfile.TemporaryDirectory() as tmp:
            out, h = run_harvester(cam, 150, out=Path(tmp) / "zoom")
            doc = json.loads((out / "background" / "views.json").read_text())
            self.assertEqual(len(doc["views"]), 2, [(v["id"], v["f0"], v["f1"]) for v in doc["views"]])
            mo = background.load_motion(out)
            v0, v1 = doc["views"]
            self.assertLess(v0["f1"], 80)
            self.assertGreaterEqual(v1["f0"], 70)
            self.assertEqual(mo.view_of(10), 0)
            self.assertEqual(mo.view_of(140), 1)
            self.assertTrue(any(mo.view_of(f) == -1 for f in range(70, 90)), "the frames while the camera moves are -1")
            # inside view 0 a point of the road keeps its reference position although the camera jitters
            world = np.array([800.0, 900.0])
            for k in (5, 20, 45):
                M = cam(k)
                p_frame = M[:, :2] @ world + M[:, 2]
                v, (x, y) = mo.to_ref(k, p_frame)
                self.assertEqual(v, 0)
                ref_M = cam(v0["ref_f"])
                p_ref = ref_M[:, :2] @ world + ref_M[:, 2]
                self.assertLess(np.hypot(x - p_ref[0], y - p_ref[1]), 2.5, f"frame {k}")
            # and in view 1 likewise (its reference is a frame of camera B)
            ref_M = cam(v1["ref_f"])
            M = cam(130)
            _, (x, y) = mo.to_ref(130, M[:, :2] @ world + M[:, 2])
            p_ref = ref_M[:, :2] @ world + ref_M[:, 2]
            self.assertLess(np.hypot(x - p_ref[0], y - p_ref[1]), 2.5)


# ------------------------------------------------------------------ road markings

ROT180 = np.array([[-1.0, 0.0, W], [0.0, -1.0, H]])     # the same road seen with traffic coming TOWARD the camera


def truth_x(name, y):
    return {"edge": lane_x(EDGE_X0, y), "dash": lane_x(DASH_X0, y), "mix": lane_x(MIX_X0, y),
            "curve": curve_x(CURVE_X0, y)}[name]


def match_lines(lines, rotated=False):
    """{truth name: detected line} by mean horizontal distance of the detected points to the true curve (full-res px);
    asserts that every detected line matches exactly one truth line within 10 px."""
    out = {}
    for ln in lines:
        pts = np.array(ln["points"])
        best, bd = None, 1e9
        for name in ("edge", "dash", "mix", "curve"):
            ys = H - pts[:, 1] if rotated else pts[:, 1]
            tx = np.array([truth_x(name, y) for y in ys])
            tx = W - tx if rotated else tx
            d = float(np.abs(pts[:, 0] - tx).mean())
            if d < bd:
                best, bd = name, d
        assert bd < 10.0, f"line {ln['id']} matches no true line (best {best}, {bd:.1f} px)"
        assert best not in out, f"two detected lines for the true line {best}"
        out[best] = ln
    return out


def seg_rows(ln, sg):
    """(y_min, y_max) of the polyline points covered by a segment."""
    ys = np.array(ln["points"])[sg["i0"]:sg["i1"] + 1, 1]
    return float(ys.min()), float(ys.max())


class RoadmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.runs = {}
        for key, cam in (("up", lambda k: camera(1.0, 0, 0)), ("down", lambda k: ROT180)):
            out, _ = run_harvester(cam, 120, out=Path(cls.tmp.name) / key)
            roadmarks.run(out, {})
            cls.runs[key] = (out, json.loads((out / "roadmarks" / "roadmarks.json").read_text())["views"][0])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ---- lines
    def test_exactly_the_four_true_lines_and_nothing_on_the_verge(self):
        for key in ("up", "down"):
            view = self.runs[key][1]
            found = match_lines(view["lines"], rotated=(key == "down"))
            self.assertEqual(sorted(found), ["curve", "dash", "edge", "mix"], key)
            for ln in view["lines"]:      # the grass verge (x < 60) and the kerb (x > W-60) are not road
                xs = np.array(ln["points"])[:, 0]
                self.assertTrue((xs > 60).all() and (xs < W - 60).all(), ln["id"])

    def test_solid_dashed_unknown_labels(self):
        view = self.runs["up"][1]
        f = match_lines(view["lines"])
        types = lambda ln: [sg["type"] for sg in ln["segments"]]
        self.assertNotIn("dashed", types(f["curve"]))
        self.assertEqual(set(types(f["curve"])), {"solid"})
        self.assertEqual(set(types(f["dash"])) - {"unknown"}, {"dashed"})            # dashed, maybe an unknown stretch
        self.assertNotIn("solid", types(f["dash"]))
        # the mixed line: solid near the camera (large y), dashed far
        mix = f["mix"]
        solid = [sg for sg in mix["segments"] if sg["type"] == "solid"]
        dashed = [sg for sg in mix["segments"] if sg["type"] == "dashed"]
        self.assertTrue(solid and dashed, types(mix))
        self.assertGreater(min(seg_rows(mix, sg)[0] for sg in solid), 640)
        self.assertLess(max(seg_rows(mix, sg)[1] for sg in dashed), 780)
        for sg in mix["segments"]:
            self.assertLessEqual(sg["i0"], sg["i1"])
            self.assertLess(sg["i1"], len(mix["points"]))
            self.assertTrue(0.0 <= sg["confidence"] <= 1.0 and 0.0 <= sg["paint_fraction"] <= 1.0)

    def test_unknown_where_a_vehicle_never_leaves(self):
        """The parked rectangle covers rows ~636-800 of the solid edge line: coverage 0 there, so those stretches are
        UNKNOWN (never a gap, never solid, and never turning the line into a dashed one)."""
        view = self.runs["up"][1]
        edge = match_lines(view["lines"])["edge"]
        self.assertEqual({sg["type"] for sg in edge["segments"]} - {"unknown"}, {"solid"})
        unk = [sg for sg in edge["segments"] if sg["type"] == "unknown"]
        self.assertTrue(unk, "the covered stretch of the edge line must be unknown")
        y0, y1 = min(seg_rows(edge, sg)[0] for sg in unk), max(seg_rows(edge, sg)[1] for sg in unk)
        self.assertTrue(y0 < 740 and y1 > 700, (y0, y1))
        sol = [sg for sg in edge["segments"] if sg["type"] == "solid"]
        self.assertTrue(any(seg_rows(edge, sg)[0] > 770 for sg in sol) and any(seg_rows(edge, sg)[1] < 670 for sg in sol),
                        "solid on both sides of the unknown stretch")

    # ---- profile rules of evidence (no picture)
    def test_profile_rules_of_evidence(self):
        cls = roadmarks.classify_profile
        w = np.full(2000, 6.0)

        def prof(runs):
            return np.concatenate([np.full(n, v, np.int8) for v, n in runs])

        def types(runs):
            st = prof(runs)
            return [t for _, _, t, _, _ in cls(st, np.full(len(st), 6.0))]
        # regular dashes with perspective: lengths shrink 8 % per period
        runs, d, g = [], 90.0, 140.0
        for _ in range(7):
            runs += [(1, int(d)), (0, int(g))]
            d, g = d * 0.92, g * 0.92
        runs.append((1, int(d)))
        self.assertEqual(types(runs), ["dashed"])
        # worn solid paint: irregular holes of 4-14 px (< 2.5 line widths) are still solid
        rng = np.random.default_rng(3)
        runs = []
        for _ in range(12):
            runs += [(1, int(rng.integers(40, 200))), (0, int(rng.integers(4, 14)))]
        runs.append((1, 80))
        self.assertEqual(types(runs), ["solid"])
        # two dashes and one gap are not a pattern; nor are three gaps of wildly different lengths
        self.assertNotIn("dashed", types([(1, 100), (0, 60), (1, 100)]))
        self.assertNotIn("dashed", types([(1, 100), (0, 30), (1, 90), (0, 200), (1, 110), (0, 25), (1, 120)]))
        # unknown is never a gap: paint, 200 px of unknown, paint = no dashes, and the unknown stretch is reported
        t = types([(1, 150), (2, 200), (1, 150)])
        self.assertNotIn("dashed", t)
        self.assertIn("unknown", t)
        # solid then dashed on one line: two segments, in that order
        runs = [(1, 500)]
        d, g = 80.0, 120.0
        for _ in range(5):
            runs += [(0, int(g)), (1, int(d))]
            d, g = d * 0.93, g * 0.93
        self.assertEqual(types(runs), ["solid", "dashed"])

    # ---- arrows and lanes
    def test_arrow_directions_and_lane_allowed(self):
        for key in ("up", "down"):
            view = self.runs[key][1]
            arrows = [m for m in view["markings"] if m["kind"] == "arrow"]
            self.assertEqual(sorted(m["arrow"] for m in arrows), ["left", "right", "straight"], key)
            self.assertEqual(len([m for m in view["markings"] if m["kind"] != "arrow"]), 0, "no spurious markings")
            by_lane = {}
            for ln in view["lanes"]:
                by_lane[ln["id"]] = ln
                self.assertEqual(ln["source"], "arrows" if ln["allowed"] else "default")
            self.assertEqual(len(view["lanes"]), 3, key)
            # which arrow sits in which lane: right arrow in the lane between edge and dashed line, etc.
            want = {("edge", "dash"): ["right"], ("dash", "mix"): ["straight"], ("mix", "curve"): ["left"]}
            lines = match_lines(view["lines"], rotated=(key == "down"))
            ids = {name: ln["id"] for name, ln in lines.items()}
            for (a, b), allowed in want.items():
                lane = [ln for ln in view["lanes"] if {ln["left"], ln["right"]} == {ids[a], ids[b]}]
                self.assertEqual(len(lane), 1, (key, a, b))
                self.assertEqual(lane[0]["allowed"], allowed, (key, a, b))
                self.assertEqual(len(lane[0]["evidence"]), 1)

    def test_left_and_right_are_the_drivers(self):
        """Traffic going up the picture: the driver's left is the picture's left (smaller x). Traffic toward the camera
        (the same road turned 180 degrees): the driver's left is the picture's right."""
        for key, left_is_smaller_x in (("up", True), ("down", False)):
            view = self.runs[key][1]
            xs = {ln["id"]: np.array(ln["points"])[:, 0].mean() for ln in view["lines"]}
            for lane in view["lanes"]:
                self.assertEqual(xs[lane["left"]] < xs[lane["right"]], left_is_smaller_x, (key, lane["id"]))

    def test_json_contract(self):
        out, view = self.runs["up"]
        doc = json.loads((out / "roadmarks" / "roadmarks.json").read_text())
        self.assertEqual(doc["version"], 1)
        self.assertEqual(view["id"], 0)
        for ln in view["lines"]:
            self.assertTrue({"id", "points", "color", "width_px", "segments"} <= set(ln))
            self.assertIn(ln["color"], ("white", "yellow"))
            self.assertTrue(all(0 <= x <= W and 0 <= y <= H for x, y in ln["points"]), "full-resolution coordinates")
        for m in view["markings"]:
            self.assertTrue({"id", "kind", "arrow", "polygon", "bbox", "crop", "confidence", "source"} <= set(m))
            self.assertTrue((out / m["crop"]).is_file(), m["crop"])
            x1, y1, x2, y2 = m["bbox"]
            self.assertTrue(0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H)
            self.assertEqual(m["source"], "shape")
        for ln in view["lanes"]:
            self.assertTrue({"id", "left", "right", "polygon", "allowed", "evidence", "source"} <= set(ln))
        self.assertTrue((out / "roadmarks" / "view0_overlay.jpg").is_file())


class StopBarTests(unittest.TestCase):
    """A stop line that is square to the road but skewed against the MEAN flow (perspective: the mean of converging lanes
    points a little sideways) used to stay glued to the lane line that ends on it; the glued blob is too big to be a
    line, so that lane line was lost. Seen on the full footbridge video 1: the central lane line, solid from the stop
    line up to the middle of the picture, was missing while its far dashes were found."""
    FLOW = np.array([-0.18, 0.98]) / np.hypot(0.18, 0.98)       # 10 degrees off the vertical
    BAR_Y = (1100, 1120)                                          # rows of the horizontal stop bar

    def _paint(self):
        P = np.zeros((1200, 800), np.uint8)
        P[100:1100, 296:305] = 255                                # a lane line that ends on the bar
        P[self.BAR_Y[0]:self.BAR_Y[1], 60:740] = 255              # the bar, level in the picture
        return P

    def test_tilted_bar_is_cut_off_the_lane_line(self):
        P = self._paint()
        P2, bars = roadmarks.split_stop_lines(P, self.FLOW, int(roadmarks.STOP_MIN_FRAC * 1200))
        self.assertTrue(bars[1110, 200] > 0 and bars[1110, 600] > 0, "the bar was not found")
        self.assertEqual(int(bars[300:1000, 296:305].sum()), 0, "the lane line was taken for part of the bar")
        n, _, st, _ = cv2.connectedComponentsWithStats(P2, connectivity=8)
        tall = [st[i] for i in range(1, n) if st[i][3] > 800]
        self.assertEqual(len(tall), 1)
        self.assertLess(int(tall[0][2]), 20, "the lane line is still glued to something wide")

    def test_no_bar_without_a_long_straight_run(self):
        P = np.zeros((1200, 800), np.uint8)
        P[100:1100, 296:305] = 255                                # a lane line alone
        for x in range(60, 740, 60):
            P[1100:1120, x:x + 25] = 255                          # a row of stubby dashes is not a stop bar
        _, bars = roadmarks.split_stop_lines(P, self.FLOW, int(roadmarks.STOP_MIN_FRAC * 1200))
        self.assertEqual(int((bars > 0).sum()), 0)

    def test_the_lane_line_survives_the_whole_pipeline(self):
        rng = np.random.default_rng(1)
        img = np.clip(np.full((1200, 800, 3), ASPHALT, np.int16) + rng.normal(0, 3, (1200, 800, 3)), 0, 255).astype(np.uint8)
        img[100:1100, 296:305] = (235, 235, 235)
        img[1100:1126, 40:780] = (235, 235, 235)                   # a bar too thick and long to pass for a line piece
        cov = np.full((1200, 800), 60, np.uint8)
        pts = np.array([(x, y) for y in range(200, 1150, 40) for x in range(120, 700, 40)], np.float64)
        tr = {"pts": pts, "w": np.full(len(pts), 50.0), "tid": np.arange(len(pts)), "f": np.arange(len(pts))}
        flow = np.array([-0.36, 0.93]) / np.hypot(0.36, 0.93)       # 21 degrees off: the old kernel would miss the bar
        view, _ = roadmarks.analyse_view(img, cov, tr, 1.0, flow=flow)
        longest = max(view["lines"], key=lambda ln: abs(ln["points"][-1][1] - ln["points"][0][1]), default=None)
        self.assertIsNotNone(longest, "no line found")
        ys = [p[1] for p in longest["points"]]
        self.assertGreater(max(ys) - min(ys), 900)
        self.assertEqual({sg["type"] for sg in longest["segments"]}, {"solid"})
        self.assertTrue(any(m["kind"] == "stop_line" for m in view["markings"]))


class EvictionTests(unittest.TestCase):
    def test_a_rare_bare_moment_survives_the_memory_bound(self):
        """A pixel block is under a vehicle in every sample except one. With room for 4 samples and 20 offered, the
        sample that saw it bare must still be stored (plain thinning would drop it), so that block keeps coverage >= 1."""
        h, w = 24, 32
        ident = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
        b = None
        for k in range(20):
            veh = np.full((h, w), 255, np.uint8)
            if k != 7:
                veh[:, :16] = 0                         # the left half is covered, except in sample 7
            small = np.full((h, w, 3), 100, np.uint8)
            small[:, :16] = (30, 30, 30) if k != 7 else (200, 200, 200)   # what is under the vehicle vs the bare paint
            smp = background._Sample(k, k * 0.5, small, veh, None)
            if b is None:
                b = background.ViewBuilder(0, smp, max_samples=4)
            b.add(smp, ident)
        self.assertEqual(len(b.images), 4)
        pic, cov = b.finish()
        self.assertTrue((cov[:, :16] >= 1).all(), "the rare sample was evicted")
        self.assertTrue((cov[:, 17:] == 4).all())
        # one bare vote, so the picture there is the bare paint (the covered pixels never voted)
        self.assertTrue((pic[:, :16] == 200).all())


class LinePaintTests(unittest.TestCase):
    """linepaint.py: ONE test that a line is paint (ridge on both sides, white/yellow, smooth), shared by roadmarks and rules."""

    def asphalt(self, w=300, h=400, level=100, seed=0):
        rng = np.random.default_rng(seed)
        return np.clip(level + rng.integers(-5, 6, (h, w, 3)), 0, 255).astype(np.uint8)

    def stripe(self, img, color=(235, 235, 235), x0=150, x1=160, width=8, dashes=None):
        if dashes is None:
            cv2.line(img, (x0, 380), (x1, 20), color, width)
        else:
            for y in range(380, 20, -dashes[0] - dashes[1]):
                f = (380 - y) / 360.0
                cv2.line(img, (int(x0 + (x1 - x0) * f), y), (int(x0 + (x1 - x0) * (380 - y + dashes[0]) / 360.0), y - dashes[0]),
                         color, width)
        return img

    def poly(self, x0=150, x1=160, n=30):
        return [(x0 + (x1 - x0) * k / (n - 1), 380 - 360 * k / (n - 1)) for k in range(n)]

    def test_a_painted_stripe_is_paint(self):
        ok, why, ev = linepaint.is_paint(self.stripe(self.asphalt()), self.poly(), 8)
        self.assertTrue(ok, why)
        self.assertGreater(ev["ridge_p80"], 60)
        self.assertEqual(ev["colour"], "white")
        self.assertLess(ev["roughness"], 0.2)

    def test_a_dashed_stripe_is_paint_although_half_of_it_is_gap(self):
        img = self.stripe(self.asphalt(), dashes=(30, 40))
        ok, why, ev = linepaint.is_paint(img, self.poly(), 8)
        self.assertTrue(ok, why)
        self.assertLess(ev["ridge_frac"], 0.7)

    def test_yellow_paint_is_paint_and_a_red_stripe_is_not(self):
        self.assertTrue(linepaint.is_paint(self.stripe(self.asphalt(), color=(40, 200, 240)), self.poly(), 8)[0])     # BGR yellow
        ok, why, _ = linepaint.is_paint(self.stripe(self.asphalt(level=40), color=(40, 40, 230)), self.poly(), 8)     # BGR red
        self.assertFalse(ok)
        self.assertIn("colour", why)

    def test_a_shadow_step_is_not_paint_however_the_line_is_drawn_on_it(self):
        """Dark on one side, light on the other: no ridge. This is what the flyover and bus shadows of video 103754 were."""
        img = self.asphalt()
        img[:, :150] = 45
        straight = [(150.0, 380 - 360 * k / 29) for k in range(30)]
        rng = np.random.default_rng(1)
        jagged = [(150.0 + float(rng.integers(-9, 10)), 380 - 360 * k / 29) for k in range(30)]
        for pts in (straight, jagged):
            ok, why, ev = linepaint.is_paint(img, pts, 8)
            self.assertFalse(ok)
            self.assertIn("not brighter than the asphalt on both sides", why)
            self.assertLess(ev["ridge_p80"], 10)

    def test_a_ridge_that_zigzags_is_not_a_painted_line(self):
        img = self.asphalt()
        pts = []
        for k in range(40):
            x = 150 + (12 if k % 2 else -12)
            pts.append((x, 380 - 9 * k))
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (235, 235, 235), 8)
        ok, why, ev = linepaint.is_paint(img, pts, 8)
        self.assertFalse(ok)
        self.assertGreater(ev["roughness"], linepaint.ROUGH_MAX)

    def test_polyline_on_bare_asphalt_is_not_paint(self):
        ok, why, _ = linepaint.is_paint(self.asphalt(), self.poly(), 8)
        self.assertFalse(ok)

    def test_cannot_judge_is_none_not_false_and_never_raises(self):
        img = self.asphalt()
        self.assertIsNone(linepaint.is_paint(img, [(150, 100)], 8)[0])                         # one point
        self.assertIsNone(linepaint.is_paint(img, [(150, 380), (151, 370)], 8)[0])             # 10 px of line: too short
        self.assertIsNone(linepaint.is_paint(img[:5, :5], self.poly(), 8)[0])                  # tiny picture
        self.assertIsNone(linepaint.is_paint(None, self.poly(), 8)[0])
        self.assertIsNone(linepaint.is_paint(img, [(1e9, 1e9), (2e9, 2e9)] * 5, 8)[0])         # far outside
        self.assertIsNone(linepaint.is_paint(img, [(float("nan"), 0), (1, 1)] * 5, 8)[0])
        self.assertIsNone(linepaint.is_paint(np.zeros((100, 100), np.uint8), self.poly(), 8)[0])   # grey picture
        edge = [(2.0, 380 - 360 * k / 29) for k in range(30)]                                  # hugging the picture edge
        self.assertIsNone(linepaint.is_paint(img, edge, 8)[0])

    def test_roadmarks_throws_away_a_line_that_fails_the_test_and_lists_it(self):
        """analyse_view applies the shared test to every line it builds (the real-footage run is in the 2026-11-21 notes)."""
        img, cov, tr, flow = _road_with_one_dashed_line()
        view, _ = roadmarks.analyse_view(img, cov, tr, 1.0, flow=flow)
        self.assertGreaterEqual(len(view["lines"]), 1)
        with mock.patch.object(linepaint, "is_paint", return_value=(False, "not paint: test", {"ridge_p80": 1})):
            view2, _ = roadmarks.analyse_view(img, cov, tr, 1.0, flow=flow)
        self.assertEqual(view2["lines"], [])
        self.assertEqual(len(view2["rejected_lines"]), len(view["lines"]))
        self.assertIn("not paint", view2["rejected_lines"][0]["why"])
        with mock.patch.object(linepaint, "is_paint", return_value=(None, "cannot judge", {})):
            view3, _ = roadmarks.analyse_view(img, cov, tr, 1.0, flow=flow)
        self.assertEqual(len(view3["lines"]), len(view["lines"]))                                  # unjudgeable: kept


def _road_with_one_dashed_line():
    rng = np.random.default_rng(1)
    img = np.clip(np.full((1200, 800, 3), ASPHALT, np.int16) + rng.normal(0, 3, (1200, 800, 3)), 0, 255).astype(np.uint8)
    img[100:1100, 296:305] = (235, 235, 235)                      # one long painted line
    cov = np.full((1200, 800), 60, np.uint8)
    pts = np.array([(x, y) for y in range(200, 1150, 40) for x in range(120, 700, 40)], np.float64)
    tr = {"pts": pts, "w": np.full(len(pts), 50.0), "tid": np.arange(len(pts)), "f": np.arange(len(pts))}
    return img, cov, tr, np.array([0.0, -1.0])


class DashJoinTests(unittest.TestCase):
    """Collinear dash pieces become ONE line (chain_pieces' second acceptance test: the pieces' fitted axes along the gap)."""

    def chains(self, dash, gap, n, tilt=0.0, w=7, seed=1, noise=1.2):
        P = np.zeros((1200, 500), np.uint8)
        rng = np.random.default_rng(seed)
        for k in range(n):
            y1 = 1150 - k * (dash + gap)
            y0 = y1 - dash
            x1, x0 = 250 + tilt * (1150 - y1), 250 + tilt * (1150 - y0)
            cv2.line(P, (int(round(x1 + rng.normal(0, noise))), y1), (int(round(x0 + rng.normal(0, noise))), y0), 255, w)
        flow = np.array([0.0, -1.0])
        pieces, _, _ = roadmarks.components(P, flow)
        return len(pieces), sorted(len(c) for c in roadmarks.chain_pieces(pieces, np.full(P.shape, 255, np.uint8), 3, flow, 1200))

    def test_a_row_of_short_dashes_is_one_line(self):
        n, ch = self.chains(20, 60, 6, tilt=0.12, w=6, noise=0.3)
        self.assertEqual((n, ch), (6, [6]))

    def test_dashes_of_two_parallel_lines_are_not_joined(self):
        P = np.zeros((900, 500), np.uint8)
        for k in range(5):
            for x in (150, 300):
                cv2.line(P, (x, 850 - 80 * k), (x, 825 - 80 * k), 255, 6)
        flow = np.array([0.0, -1.0])
        pieces, _, _ = roadmarks.components(P, flow)
        ch = roadmarks.chain_pieces(pieces, np.full(P.shape, 255, np.uint8), 3, flow, 900)
        self.assertEqual(sorted(len(c) for c in ch), [5, 5])

    def test_the_axis_rule_joins_stubby_noisy_dashes_that_the_end_tangent_rule_splits(self):
        """Eight dashes of 16 px with 30 px gaps and 1 px of noise in their ends: the end tangents of such short pieces point
        anywhere, the pieces' fitted axes do not. (Found by search over 162 stub / gap / tilt / noise cases: the axis rule joins
        more in 4 of them and never fewer; on the real 8K background of video 103754 it joined the dashes of two lane lines.)"""
        with mock.patch.object(roadmarks, "LINK_AXIS_ANGLE", -1.0):
            old = self.chains(16, 30, 8, tilt=0.0, w=7, seed=2)[1]
        new = self.chains(16, 30, 8, tilt=0.0, w=7, seed=2)[1]
        self.assertGreater(len(old), 1)
        self.assertEqual(new, [8])


class DegenerateRoadmarkTests(unittest.TestCase):
    def view(self, h, w, n_pts=0):
        img = np.full((h, w, 3), ASPHALT, np.uint8)
        cov = np.full((h, w), 255, np.uint8)
        pts = np.array([[w * (0.3 + 0.4 * (k % 2)), h * (0.9 - 0.01 * k)] for k in range(n_pts)], float).reshape(-1, 2)
        tr = {"pts": pts, "w": np.full(len(pts), max(w * 0.1, 2.0)), "tid": np.arange(len(pts)), "f": np.arange(len(pts))}
        return roadmarks.analyse_view(img, cov, tr, 1.0)

    def test_zero_tracks_tiny_portrait_and_single_pixel_pictures(self):
        for h, w, n in ((400, 300, 0), (48, 64, 5), (64, 48, 5), (8, 8, 0), (1, 1, 0), (1600, 700, 30)):
            with self.subTest(h=h, w=w, n=n):
                view, dbg = self.view(h, w, n)
                self.assertEqual(view["lines"], [])
                self.assertEqual(view["rejected_lines"], [])
                json.dumps(roadmarks._jsonable(view, 0, 1.0, np.zeros((h, w, 3), np.uint8), Path(tempfile.mkdtemp()) / "roadmarks"),
                           default=str)


if __name__ == "__main__":
    unittest.main()
