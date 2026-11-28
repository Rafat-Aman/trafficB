"""V4 wrong-way driving of the field test (surveillance/fieldtest/wrongway.py) and its hooks in rules.py.

    .venv/bin/python -m unittest tests.test_fieldtest_wrongway -v

Synthetic data only, no video: a pinhole camera 8 m above a flat road looks down it (pitch 20 degrees, 2200 px focal length,
1920x1080 frame); vehicles are boxes of the right size at the right row, so the learned scale and direction field are tested
against an independent camera model, not against the module's own. Scenes: a one-way road with a few wrong-way vehicles; two
carriageways where the far one flows the other way; U-turns; a slow pusher; a track that jumps (ID switch).
"""

import json
import math
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import report, rules, wrongway  # noqa: E402
from surveillance.fieldtest.cache import Obj, TrackWriter, write_meta  # noqa: E402

W, H, FPS = 1920, 1080, 15.0
CAM_H, PITCH, FOCAL = 8.0, math.radians(20.0), 2200.0     # metres, radians, pixels
CAR_W_M = 1.8
TURNS = "surveillance.fieldtest.turns"


# ============================================================ a camera and a road

def project(X, D):
    """Ground point (X metres right of the camera, D metres ahead along the ground) -> pixel (x, y), width px of a 1.8 m car."""
    z = D * math.cos(PITCH) + CAM_H * math.sin(PITCH)             # depth along the optical axis
    down = CAM_H * math.cos(PITCH) - D * math.sin(PITCH)
    return W / 2 + FOCAL * X / z, H / 2 + FOCAL * down / z, FOCAL * CAR_W_M / z


def box_of(X, D, width_m=CAR_W_M):
    x, y, w = project(X, D)
    w = w * width_m / CAR_W_M
    return (x - w / 2, y - 0.8 * w, x + w / 2, y)


def walk(waypoints, kph, cls="Car", t0=0.0, tid=1, weave=0.0, width_m=CAR_W_M, seed=0):
    """Samples [(f, t, cls, box)] of a vehicle that follows ground waypoints [(X, D), ...] at `kph`, a frame every 1/FPS s.
    weave = sideways wobble in metres (traffic here does not keep lanes). Frames where the box would fall outside the frame
    are dropped, as the real tracker's cut boxes are."""
    rng = np.random.default_rng(seed + tid)
    pts = np.array(waypoints, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.r_[0, np.cumsum(seg)]
    v = kph / 3.6
    out = []
    for k in range(int(cum[-1] / v * FPS) + 1):
        s = min(k * v / FPS, cum[-1])
        X = np.interp(s, cum, pts[:, 0]) + (weave * math.sin(0.7 * s + rng.uniform(0, 6)) if weave else 0.0)
        D = np.interp(s, cum, pts[:, 1])
        b = box_of(X, D, width_m)
        if b[0] < 5 or b[2] > W - 5 or b[3] > H - 5 or b[1] < 0:
            continue
        f = int(round((t0 + k / FPS) * FPS))
        out.append((f, f / FPS, cls, tuple(round(float(c), 1) for c in b)))
    return out


def with_jump(samples, at, dX_px=0, dY_px=0):
    """Same track, but from sample `at` on its boxes sit elsewhere: the tracker followed another vehicle (ID switch)."""
    out = list(samples[:at])
    for f, t, cls, b in samples[at:]:
        out.append((f, t, cls, (b[0] + dX_px, b[1] + dY_px, b[2] + dX_px, b[3] + dY_px)))
    return out


def write_cache(root, tracks, frame_size=(W, H)):
    """tracks: {tid: samples}. A cache with no background stage (one static view, identity motion)."""
    root = Path(root)
    write_meta(root, {"video": "none.mp4", "width": frame_size[0], "height": frame_size[1], "fps": FPS, "n_frames": 100000,
                      "rotation": 0, "step": 1, "det_imgsz": 960, "tracker": "botsort", "reid": True, "model": "m",
                      "names": [], "n_processed": 0, "f0": 0, "f1": 0, "version": 1})
    frames = {}
    for tid, samples in tracks.items():
        for f, t, cls, box in samples:
            frames.setdefault((f, t), []).append(Obj(tid, cls, 0.9, box))
    with TrackWriter(root) as w:
        for (f, t), objs in sorted(frames.items()):
            w.write(f, t, objs)


D_NEAR, D_FAR = 15.0, 55.0           # the stretch of road the camera sees well


def traffic(n, lanes_x, toward=True, tid0=1, seed=1, kph=(25, 50), classes=("Car",), t_spread=60.0):
    """n legal vehicles spread over `lanes_x`, driving toward (or away from) the camera, mixed speeds and classes."""
    rng = np.random.default_rng(seed)
    tracks = {}
    for i in range(n):
        x = float(rng.choice(lanes_x)) + rng.normal(0, 0.3)
        wps = [(x, D_FAR), (x, D_NEAR)] if toward else [(x, D_NEAR), (x, D_FAR)]
        cls = classes[i % len(classes)]
        tracks[tid0 + i] = walk(wps, float(rng.uniform(*kph)), cls, t0=float(rng.uniform(0, t_spread)), tid=tid0 + i,
                                weave=0.3, width_m=CAR_W_M if cls in ("Car", "MPV", "Pickup") else 1.2, seed=seed)
    return tracks


class Scene(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def detect(self, tracks, **opts):
        shutil.rmtree(self.dir / "rules", ignore_errors=True)
        write_cache(self.dir, tracks)
        return wrongway.detect(self.dir, {"debug": "0", **opts})

    def tids(self, events):
        return sorted(e["tid"] for e in events)


# ============================================================ the scale and the field

class LearningTests(Scene):
    def test_width_line_recovers_the_horizon_of_the_camera(self):
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        write_cache(self.dir, tracks)
        an = wrongway.analyse(self.dir, {})
        g = an["grounds"][0]
        self.assertEqual(g.model, "perspective")
        true_horizon = H / 2 - FOCAL * math.tan(PITCH)               # -262 px: above the picture
        self.assertAlmostEqual(g.y_h, true_horizon, delta=0.15 * abs(true_horizon))
        # lateral scale at a row, against the camera's own number
        row = 600.0
        x, y, w = project(0.0, 25.0)
        self.assertAlmostEqual(float(g.sx(y)), w / CAR_W_M, delta=0.1 * w / CAR_W_M)

    def test_one_way_road_is_learned_as_one_direction_and_judged(self):
        write_cache(self.dir, traffic(40, [-3.0, 0.0, 3.0], toward=True))
        an = wrongway.analyse(self.dir, {})
        f = an["fields"][0]
        self.assertGreater(int(f.judged.sum()), 10)
        ix = np.argwhere(f.judged)
        dirs = f.dir[f.judged]
        self.assertTrue((dirs[:, 1] < -0.9).all(), "toward the camera = decreasing D")

    def test_mixed_flow_is_not_judged(self):
        a = traffic(20, [0.0], toward=True, seed=1)
        b = traffic(20, [0.0], toward=False, tid0=100, seed=2)                    # same lane, opposite way, half and half
        write_cache(self.dir, {**a, **b})
        an = wrongway.analyse(self.dir, {})
        f = an["fields"][0]
        self.assertEqual(int(f.judged.sum()), 0)
        self.assertGreater(f.summary()["cells_with_traffic"], 5)

    def test_no_cars_no_fit_is_not_judged_not_a_crash(self):
        write_cache(self.dir, {1: walk([(0, D_FAR), (0, D_NEAR)], 30, "Car")})
        self.assertEqual(wrongway.detect(self.dir, {"debug": "0"}), [])
        doc = json.loads((self.dir / "rules" / "wrongway.json").read_text())
        self.assertEqual(doc["events"], 0)


# ============================================================ the four scenes of the brief

class SceneTests(Scene):
    def test_one_way_road_with_wrong_way_vehicles(self):
        tracks = traffic(45, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = walk([(1.5, D_NEAR), (1.5, D_FAR)], 15, "Rickshaw", t0=5, tid=900, weave=0.3, width_m=1.2)
        tracks[901] = walk([(-1.0, D_NEAR), (-1.0, D_FAR)], 35, "Motorbike", t0=20, tid=901, weave=0.3, width_m=0.8)
        tracks[902] = walk([(3.0, D_NEAR), (3.0, D_FAR)], 28, "Car", t0=35, tid=902, weave=0.3)
        ev = self.detect(tracks)
        self.assertEqual(self.tids(ev), [900, 901, 902])
        e = {x["tid"]: x for x in ev}[900]
        self.assertEqual((e["code"], e["title"], e["cls"], e["view"]), ("V4", "Wrong-way driving", "Rickshaw", 0))
        for key in ("confidence", "tid", "cls", "f", "t", "view", "bbox", "path", "details"):
            self.assertIn(key, e)
        self.assertEqual(len(e["bbox"]), 4)
        self.assertGreaterEqual(len(e["path"]), 2)
        self.assertGreater(e["details"]["wrong_m"], wrongway.MIN_TRAVEL_M)
        self.assertGreaterEqual(e["details"]["straightness"], wrongway.STRAIGHTNESS)
        self.assertGreater(e["confidence"], 0.6)
        self.assertEqual(e["details"]["flow"], "towards the camera")

    def test_far_carriageway_flowing_the_other_way_is_not_flagged(self):
        near = traffic(30, [2.5, 5.5], toward=True, tid0=1, seed=1)                 # right of the camera: toward it
        far = traffic(30, [-2.5, -5.5], toward=False, tid0=200, seed=2)              # the other carriageway: legal, away
        wrong = {900: walk([(4.0, D_NEAR), (4.0, D_FAR)], 30, "Motorbike", t0=10, tid=900, weave=0.3, width_m=0.8)}
        write_cache(self.dir, {**near, **far, **wrong})
        an = wrongway.analyse(self.dir, {})
        self.assertEqual(self.tids(an["events"]), [900])                            # not one of the 30 far vehicles
        f = an["fields"][0]
        g = an["grounds"][0]
        right = f.lookup(4.0, 30.0)                                                   # ground cell on the near carriageway
        left = f.lookup(-4.0, 30.0)                                                   # ... and on the far one
        self.assertTrue(right[0] and left[0])
        self.assertLess(right[1][1], -0.9)                                           # toward the camera
        self.assertGreater(left[1][1], 0.9)                                          # away from it: its own, opposite direction

    def test_u_turn_through_the_median_gap_is_legal(self):
        near = traffic(30, [2.5, 5.5], toward=True, tid0=1, seed=1)
        far = traffic(30, [-2.5, -5.5], toward=False, tid0=200, seed=2)
        # drives toward the camera on the near carriageway, turns across the (empty) median at D~22, leaves on the far one
        uturn = walk([(4.0, 50), (4.0, 28), (2.0, 24), (-2.0, 24), (-4.0, 28), (-4.0, 50)], 20, "Car", t0=12, tid=900,
                     weave=0.0)
        self.assertEqual(self.tids(self.detect({**near, **far, 900: uturn})), [])

    def test_u_turn_then_driving_against_a_one_way_flow_is_flagged_after_the_turn(self):
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        # first 12 m with the traffic, turns round, then away from the camera for 30 m against the flow
        # (changed: the leg after the turn used to end at D=52, 10.8 m against the flow, enough for the old fixed 8 m; a car now
        # needs ~2.5 of its own lengths, 11.25 m, so the car drives on to D=56: 13.8 m)
        tracks[900] = walk([(0.5, 52), (0.5, 40), (1.0, 38), (1.0, 40), (1.0, 56)], 25, "Car", t0=15, tid=900, weave=0.0)
        ev = self.detect(tracks)
        self.assertEqual(self.tids(ev), [900])
        d = ev[0]["details"]
        self.assertLess(d["wrong_m"], 20)                                               # only the part after the turn
        self.assertGreater(d["wrong_m"], wrongway.min_travel_m("Car"))

    def test_slow_pusher_and_pedestrian_are_never_flagged(self):
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = walk([(1.0, D_NEAR), (1.0, D_FAR)], 3.0, "Bicycle", t0=2, tid=900, width_m=0.6)   # pushed: 3 km/h
        tracks[901] = walk([(-1.0, D_NEAR), (-1.0, D_FAR)], 15, "Pedestrian", t0=4, tid=901, width_m=0.5)
        tracks[902] = walk([(2.0, D_NEAR), (2.0, D_FAR)], 15, "Wheelbarrow", t0=8, tid=902, width_m=0.8)
        self.assertEqual(self.tids(self.detect(tracks)), [])

    def test_id_switch_jumps_are_not_a_wrong_way_vehicle(self):
        """One id that keeps hopping onto the next vehicle ahead of it in a platoon: each fragment drives toward the camera
        (legal) but the id as a whole 'moves away' by teleporting 14 m up the road every 0.8 s. A track that jumps like this
        must be cut at the jumps, never read as a 100 km/h wrong-way vehicle."""
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        hop = []
        for k in range(6):
            frag = walk([(0.0, 24.0 + 6 * k), (0.0, 16.0 + 6 * k)], 36, "Car", t0=10 + 0.8 * k, tid=900)
            hop.extend(frag[:12])
        tracks[900] = hop
        ev = self.detect(tracks)
        self.assertEqual(self.tids(ev), [])
        # (changed: the guards are now three, the cut at a jump, the speed gate and the whole-track rejection JUMP_REJECT_BOXES;
        # the test switches all of them off to show it means something)
        saved = (wrongway.JUMP_BOXES, wrongway.MAX_KPH, wrongway.JUMP_REJECT_BOXES)
        wrongway.JUMP_BOXES, wrongway.MAX_KPH, wrongway.JUMP_REJECT_BOXES = 1e9, 1e9, 1e9
        try:
            self.assertEqual(self.tids(self.detect(tracks)), [900])
        finally:
            wrongway.JUMP_BOXES, wrongway.MAX_KPH, wrongway.JUMP_REJECT_BOXES = saved

    def test_a_vehicle_that_keeps_to_the_flow_while_weaving_is_not_flagged(self):
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = walk([(-4.0, D_FAR), (4.0, 25), (-4.0, D_NEAR)], 30, "Motorbike", t0=7, tid=900, width_m=0.8)
        self.assertEqual(self.tids(self.detect(tracks)), [])

    def test_zigzag_across_the_road_is_not_straight_enough(self):
        """The live rule's straightness gate: 27 m net 'against' the flow, but more than twice that much path (swinging 6 m
        from side to side every 3 m)."""
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        zig = [(-3.0 if k % 2 == 0 else 3.0, 20.0 + 3.0 * k) for k in range(10)]
        tracks[900] = walk(zig, 20, "Motorbike", t0=9, tid=900, width_m=0.8)
        self.assertEqual(self.tids(self.detect(tracks)), [])
        saved = wrongway.STRAIGHTNESS
        wrongway.STRAIGHTNESS = 0.0
        try:
            self.assertEqual(self.tids(self.detect(tracks)), [900])                # the gate is what stops it
        finally:
            wrongway.STRAIGHTNESS = saved

    def test_one_window_of_evidence_is_not_enough(self):
        """A 1.3 s fragment that passes 8 m / 1 s / 5 km/h is still only one velocity window (far-away box jitter looked like
        this): not reported, whereas the same vehicle seen for 4 s is."""
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = walk([(1.0, 30.0), (1.0, 44.0)], 40, "Car", t0=9, tid=900)
        self.assertEqual(self.tids(self.detect(tracks)), [])
        tracks[900] = walk([(1.0, 16.0), (1.0, 54.0)], 36, "Car", t0=9, tid=900)
        self.assertEqual(self.tids(self.detect(tracks)), [900])

    def test_duplicate_track_of_one_wrong_way_vehicle_is_merged(self):
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        a = walk([(1.0, D_NEAR), (1.0, D_FAR)], 20, "Car", t0=5, tid=900)
        tracks[900] = a
        tracks[901] = [(f, t, cls, (b[0] + 4, b[1], b[2] + 4, b[3])) for f, t, cls, b in a]      # a second id, a few px off
        ev = self.detect(tracks)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["details"].get("merged_tids"), [901] if ev[0]["tid"] == 900 else [900])


class FalseAlarmTests(Scene):
    """The three false V4 events found by eye on the real videos (2026-11-17): a track that jumps between vehicles, a car
    in a jam whose box jitter read as 9-10 m backwards, a box whose bottom edge ran away while its top stayed."""

    def test_track_whose_box_hops_more_than_a_width_is_dropped_whole(self):
        base = walk([(1.0, D_NEAR + 4), (1.0, D_FAR)], 18, "Car", t0=5, tid=900)
        n = len(base)
        hop = with_jump(base, n // 2, dX_px=int(1.3 * (base[n // 2][3][2] - base[n // 2][3][0])))   # next vehicle, 1.3 widths away
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = hop
        write_cache(self.dir, tracks)
        an = wrongway.analyse(self.dir, {})
        self.assertEqual(self.tids(an["events"]), [])
        self.assertEqual(an["views"][0]["id_switch_tracks_dropped"], 1)
        tracks[900] = base                                                             # the same vehicle without the hop is found
        self.assertEqual(self.tids(self.detect(tracks)), [900])

    def test_has_id_switch_looks_only_at_close_observations(self):
        t = np.array([0.0, 0.1, 0.2, 1.4, 1.5, 1.6])
        box = np.array([[100 + 10 * k, 100, 200 + 10 * k, 180] for k in range(6)], float)
        r = {"t": t, "box": box, "x": (box[:, 0] + box[:, 2]) / 2, "y": box[:, 3], "w": box[:, 2] - box[:, 0]}
        self.assertFalse(wrongway.has_id_switch(r))
        r2 = {**r, "box": box.copy()}
        r2["box"][3:, [0, 2]] += 150                                                   # 1.5 widths in 1.2 s later: a long gap, not a hop
        r2["x"] = (r2["box"][:, 0] + r2["box"][:, 2]) / 2
        self.assertFalse(wrongway.has_id_switch(r2))
        r3 = {**r, "box": box.copy()}
        r3["box"][2:, [0, 2]] += 150                                                   # 1.5 widths between two frames 0.1 s apart
        r3["x"] = (r3["box"][:, 0] + r3["box"][:, 2]) / 2
        self.assertTrue(wrongway.has_id_switch(r3))

    def test_a_car_creeping_a_few_metres_in_a_jam_is_not_wrong_way_but_a_bike_doing_it_is(self):
        """About 9 m measured against the flow in 6 s passed the old fixed 8 m / 5 km/h gates for any vehicle. A car must now cover
        ~2.5 car lengths (11 m); a motorbike (1.9 m long) still only the live rule's 8 m."""
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = walk([(1.0, 22.0), (1.0, 34.0)], 12, "Car", t0=9, tid=900)
        self.assertEqual(self.tids(self.detect(tracks)), [])
        why = self._why(tracks)
        self.assertTrue(any("jam jitter" in k for k in why), why)                          # and the audit says why
        tracks[900] = walk([(1.0, 22.0), (1.0, 34.0)], 12, "Motorbike", t0=9, tid=900, width_m=0.8)
        self.assertEqual(self.tids(self.detect(tracks)), [900])

    def test_gates_grow_with_the_vehicle(self):
        self.assertEqual(wrongway.min_travel_m("Car"), 11.25)
        self.assertEqual(wrongway.min_travel_m("Bus"), wrongway.MIN_TRAVEL_CAP_M)
        self.assertEqual(wrongway.min_travel_m("Motorbike"), wrongway.MIN_TRAVEL_M)
        self.assertEqual(wrongway.min_travel_m("UFO"), wrongway.MIN_TRAVEL_M)
        self.assertGreater(wrongway.min_speed_kph("Car"), wrongway.min_speed_kph("Motorbike"))
        self.assertEqual(wrongway.min_speed_kph("Motorbike"), wrongway.MIN_KPH)
        self.assertEqual(wrongway.min_speed_kph("Bus"), wrongway.MIN_KPH_CAP)

    def _why(self, tracks):
        write_cache(self.dir, tracks)
        return wrongway.analyse(self.dir, {})["views"][0]["rejected"]

    def test_real_kerb_riders_and_rickshaws_going_against_traffic_still_count(self):
        tracks = traffic(45, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = walk([(3.2, D_NEAR), (3.2, D_FAR)], 14, "Rickshaw", t0=5, tid=900, weave=0.2, width_m=1.2)
        tracks[901] = walk([(-3.4, D_NEAR), (-3.4, D_FAR)], 25, "Motorbike", t0=20, tid=901, weave=0.2, width_m=0.8)
        tracks[902] = walk([(0.0, D_NEAR), (0.0, D_FAR)], 11, "Bicycle", t0=30, tid=902, weave=0.2, width_m=0.6)
        self.assertEqual(self.tids(self.detect(tracks)), [900, 901, 902])

    def test_the_box_shape_and_pixel_gates_are_wired_into_the_judgement(self):
        """The gates themselves are tested on plain arrays below; here: a candidate that fails one is dropped and the audit says
        why, and the same vehicle passes when the gate says yes."""
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = walk([(1.0, D_NEAR), (1.0, D_FAR)], 20, "Car", t0=9, tid=900)
        write_cache(self.dir, tracks)
        self.assertEqual(self.tids(wrongway.analyse(self.dir, {})["events"]), [900])
        with mock.patch.object(wrongway, "box_rigid", return_value=(False, 0.0)):
            an = wrongway.analyse(self.dir, {})
        self.assertEqual(self.tids(an["events"]), [])
        self.assertTrue(any("box changed size" in k for k in an["views"][0]["rejected"]))
        with mock.patch.object(wrongway, "moved_enough_px", return_value=(False, 0.01)):
            an = wrongway.analyse(self.dir, {})
        self.assertEqual(self.tids(an["events"]), [])
        self.assertTrue(any("barely moved in the picture" in k for k in an["views"][0]["rejected"]))

    def test_box_rigid_and_moved_enough_px_on_plain_arrays(self):
        t = np.linspace(0, 4, 40)
        w = 100.0
        top = 1000 + 10 * t
        box = np.column_stack([np.full(40, 500.0), top, np.full(40, 600.0), top + 80 + 40 * t])      # bottom runs 4x faster: ratio 0.25
        r = {"t": t, "box": box}
        ok, ratio = wrongway.box_rigid(r, 0, 4)
        self.assertFalse(ok)
        self.assertAlmostEqual(ratio, 0.25, places=1)
        box2 = box.copy()
        box2[:, 1] = box2[:, 3] - 80                                                      # whole box moves together
        self.assertTrue(wrongway.box_rigid({"t": t, "box": box2}, 0, 4)[0])
        box3 = box.copy()
        box3[:, 1] = 0.0                                                                  # top cut by the frame: not judged
        self.assertEqual(wrongway.box_rigid({"t": t, "box": box3}, 0, 4), (True, None))
        self.assertEqual(wrongway.box_rigid({"t": t[:4], "box": box[:4]}, 0, 1), (True, None))     # too few rows
        pcs = [{"xs": np.array([500.0, 501.0]), "ys": np.array([900.0, 901.0]), "t0": 0.0, "t1": 1.0},
               {"xs": np.array([502.0, 503.0]), "ys": np.array([907.0, 908.0]), "t0": 1.0, "t1": 4.0}]
        rows = {"t": t, "w": np.full(40, w)}
        ok, ratio = wrongway.moved_enough_px(rows, pcs, [0, 1])
        self.assertFalse(ok)                                                              # 7 px of a 100 px wide box: flicker
        pcs[1]["ys"] = np.array([960.0, 961.0])
        self.assertTrue(wrongway.moved_enough_px(rows, pcs, [0, 1])[0])


class AbstainTests(Scene):
    """V4 says why it judged nothing; degenerate inputs never crash."""

    def analyse(self, tracks, size=(W, H)):
        write_cache(self.dir, tracks, frame_size=size)
        return wrongway.analyse(self.dir, {})

    def test_zero_tracks(self):
        an = self.analyse({})
        self.assertEqual((an["events"], an["views"]), ([], {}))
        self.assertEqual(self.detect({}), [])                                              # and detect() writes its files
        self.assertTrue((self.dir / "rules" / "wrongway.json").is_file())

    def test_a_handful_of_cars_cannot_give_a_majority_direction(self):
        an = self.analyse(traffic(3, [0.0], toward=True))
        v = an["views"][0]
        self.assertEqual(v["status"], "abstained")
        self.assertTrue(v["reason"])
        self.assertEqual(an["events"], [])

    def test_a_judged_road_says_ran(self):
        an = self.analyse(traffic(45, [-3.0, 0.0, 3.0], toward=True))
        self.assertEqual(an["views"][0]["status"], "ran")
        self.assertIsNone(an["views"][0]["reason"])

    def test_only_jumping_tracks_say_so(self):
        base = walk([(1.0, D_NEAR + 4), (1.0, D_FAR)], 18, "Car", t0=5, tid=1)
        n = len(base)
        wide = base[n // 2][3][2] - base[n // 2][3][0]
        an = self.analyse({1: with_jump(base, n // 2, dX_px=int(1.4 * wide))})
        v = an["views"][0]
        self.assertEqual(v["status"], "abstained")
        self.assertIn("jumping", v["reason"])

    def test_tiny_frames_and_portrait_frames_do_not_crash(self):
        for size in ((64, 48), (48, 64), (1080, 1920), (4320, 7680)):
            sx, sy = size[0] / W, size[1] / H
            tracks = {}
            for k in range(12):
                x0 = 0.1 + 0.06 * k
                smp = [(f, f / FPS, "Car", (size[0] * x0, size[1] * (0.3 + 0.02 * f), size[0] * (x0 + 0.05), size[1] * (0.36 + 0.02 * f)))
                       for f in range(20)]
                tracks[k + 1] = smp
            with self.subTest(size=size):
                an = self.analyse(tracks, size)
                self.assertIsInstance(an["events"], list)
                for v in an["views"].values():
                    self.assertIn(v["status"], ("ran", "abstained"))

    def test_single_short_track_and_nan_free_output(self):
        an = self.analyse({1: walk([(1.0, D_NEAR), (1.0, 20.0)], 30, "Car", tid=1)})
        self.assertEqual(an["events"], [])
        json.dumps(an["views"], default=str)


class ConstantScaleTests(Scene):
    def px_track(self, x, y0, y1, px_per_frame, t0, tid, w=400, cls="Car"):
        """A telephoto-like view: the box keeps one size from the top to the bottom of the picture."""
        n = max(int(abs(y1 - y0) / px_per_frame), 12)
        out = []
        for k in range(n):
            y = y0 + (y1 - y0) * k / (n - 1)
            f = int(round((t0 + k / FPS) * FPS))
            out.append((f, f / FPS, cls, (x - w / 2, y - 0.8 * w, x + w / 2, y)))
        return out

    def test_no_perspective_falls_back_to_a_constant_scale_with_lower_confidence(self):
        tracks = {}
        rng = np.random.default_rng(4)
        for i in range(40):                                  # away from the camera = up the picture, 20 px per frame
            tracks[i + 1] = self.px_track(float(rng.choice([500, 960, 1400])) + rng.normal(0, 20), 1000, 350, 20.0,
                                          float(rng.uniform(0, 40)), i + 1)
        tracks[900] = self.px_track(960.0, 350, 1000, 20.0, 8.0, 900, cls="Rickshaw")           # down = against
        write_cache(self.dir, tracks)
        an = wrongway.analyse(self.dir, {})
        self.assertEqual(an["grounds"][0].model, "constant")
        self.assertEqual(self.tids(an["events"]), [900])
        e = an["events"][0]
        self.assertEqual(e["details"]["scale"], "constant")
        self.assertEqual(e["details"]["flow"], "away from the camera")
        self.assertLessEqual(e["confidence"], wrongway.CONST_FACTOR + 1e-9)


# ============================================================ small pieces

class PieceTests(unittest.TestCase):
    def test_confidence_grows_with_distance_straightness_speed_and_majority(self):
        base = wrongway.confidence(10, 0.8, 6, 0.8, False)
        self.assertGreater(wrongway.confidence(30, 0.8, 6, 0.8, False), base)
        self.assertGreater(wrongway.confidence(10, 0.97, 6, 0.8, False), base)
        self.assertGreater(wrongway.confidence(10, 0.8, 20, 0.8, False), base)
        self.assertGreater(wrongway.confidence(10, 0.8, 6, 0.97, False), base)
        self.assertLess(wrongway.confidence(30, 0.97, 20, 0.97, True), wrongway.confidence(30, 0.97, 20, 0.97, False))
        self.assertTrue(0.0 < base < wrongway.confidence(80, 1.0, 40, 1.0, False) <= 1.0)

    def test_width_line_refuses_a_flat_scene(self):
        ys = np.random.default_rng(0).uniform(200, 900, 4000)
        ws = 150 + np.random.default_rng(1).normal(0, 5, 4000)                           # width does not grow with row
        m, y_h, info = wrongway.fit_width_line(ys, ws, (W, H))
        self.assertIsNone(m)
        self.assertIn("why", info)

    def test_median_smooth_keeps_length_and_removes_a_spike(self):
        a = np.array([1, 1, 1, 50, 1, 1, 1], float)
        out = wrongway._median_smooth(a)
        self.assertEqual(len(out), 7)
        self.assertEqual(float(out[3]), 1.0)


# ============================================================ outputs and the rules hook

class OutputTests(Scene):
    def test_debug_picture_and_audit_file_are_written(self):
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = walk([(1.5, D_NEAR), (1.5, D_FAR)], 20, "Rickshaw", t0=5, tid=900, width_m=1.2)
        write_cache(self.dir, tracks)
        events = wrongway.detect(self.dir, {})
        self.assertEqual(len(events), 1)
        import cv2
        img = cv2.imread(str(self.dir / "rules" / "wrongway_view0.jpg"))
        self.assertIsNotNone(img)
        self.assertEqual(img.shape[:2], (H, W))                           # no background picture: blank canvas of the view size
        red = (img[..., 2] > 200) & (img[..., 1] < 60) & (img[..., 0] < 60)
        self.assertGreater(int(red.sum()), 50)                            # the flagged path is drawn in red
        doc = json.loads((self.dir / "rules" / "wrongway.json").read_text())
        v = doc["views"]["0"]
        self.assertEqual(v["scale"]["model"], "perspective")
        self.assertIn("cars_median_kph", v["speed_check"])
        self.assertEqual(v["events"], 1)


class RulesHookTests(Scene):
    def setUp(self):
        super().setUp()
        p = mock.patch.dict(sys.modules, {TURNS: None})
        p.start()
        self.addCleanup(p.stop)

    def run_rules(self, tracks, **opts):
        shutil.rmtree(self.dir / "rules", ignore_errors=True)
        write_cache(self.dir, tracks)
        summary = rules.run(self.dir, {"debug": "0", "roadmarks": str(self.dir / "none.json"), **opts}, log=lambda *_: None)
        events = json.loads((self.dir / "rules" / "events.json").read_text())["events"]
        return summary, events

    def test_v4_events_are_appended_by_rules(self):
        tracks = traffic(40, [-3.0, 0.0, 3.0], toward=True)
        tracks[900] = walk([(1.5, D_NEAR), (1.5, D_FAR)], 20, "Rickshaw", t0=5, tid=900, width_m=1.2)
        summary, events = self.run_rules(tracks)
        self.assertEqual([(e["code"], e["tid"]) for e in events], [("V4", 900)])
        self.assertEqual(summary["wrongway"], {"status": "ok", "events": 1})
        self.assertEqual(summary["events"]["V4"], 1)
        self.assertEqual({k: summary["events"][k] for k in ("V5", "V12", "V13")}, {"V5": 0, "V12": 0, "V13": 0})

    def test_wrongway_off_and_error_are_reported(self):
        tracks = traffic(10, [0.0], toward=True)
        summary, events = self.run_rules(tracks, wrongway="0")
        self.assertEqual(summary["wrongway"], {"status": "off"})
        fake = types.ModuleType("surveillance.fieldtest.wrongway")

        def boom(cache_dir, opts):
            raise RuntimeError("wrong-way analysis broke")
        fake.detect = boom
        with mock.patch.dict(sys.modules, {"surveillance.fieldtest.wrongway": fake}):
            summary, events = self.run_rules(tracks)
        self.assertEqual(summary["wrongway"]["status"], "error")
        self.assertIn("RuntimeError", summary["wrongway"]["traceback"])
        self.assertEqual(events, [])

    def test_helmet_events_are_merged_when_the_file_exists(self):
        tracks = traffic(10, [0.0], toward=True)
        summary, events = self.run_rules(tracks)
        self.assertEqual(summary["helmet"], {"status": "absent"})
        v6 = {"code": "V6", "title": "No helmet", "tid": 7, "cls": "Motorbike", "f": 10, "t": 0.5, "view": 0,
              "bbox": [0, 0, 5, 5], "path": [], "confidence": 0.8, "details": {"bare_head_sightings": 5, "n_crops": 6}}
        (self.dir / "helmet").mkdir(exist_ok=True)
        (self.dir / "helmet" / "events.json").write_text(json.dumps({"version": 1, "events": [v6, "junk", {"no": "code"}]}))
        summary, events = self.run_rules(tracks)
        self.assertEqual([e["code"] for e in events], ["V6"])
        self.assertEqual(summary["helmet"], {"status": "ok", "events": 1, "dropped": 2})
        self.assertEqual(summary["events"]["V6"], 1)
        (self.dir / "helmet" / "events.json").write_text("{not json")
        summary, events = self.run_rules(tracks)
        self.assertEqual(summary["helmet"]["status"], "error")
        self.assertEqual(events, [])


class ReportWordsTests(unittest.TestCase):
    def test_codes_titles_and_sentences(self):
        self.assertIn("V4", report.CODES)
        self.assertIn("V6", report.CODES)
        self.assertEqual(report.CODE_TITLES["V4"], "Wrong-way driving")
        self.assertEqual(report.CODE_TITLES["V6"], "No helmet")
        s = report.describe({"code": "V4", "details": {"flow": "towards the camera", "wrong_m": 41.3, "duration_s": 6.2,
                                                       "kph": 24.0, "local_share": 0.93}})
        for part in ("against the direction", "towards the camera", "41 m", "6 s", "24 km/h", "93%"):
            self.assertIn(part, s)
        s = report.describe({"code": "V6", "details": {"bare_head_sightings": 5, "n_crops": 6, "helmet_sightings": 0,
                                                       "max_probability": 0.97, "direction": "toward"}})
        for part in ("without a helmet", "5 of 6", "0.97", "toward the camera"):
            self.assertIn(part, s)
        self.assertEqual(report.describe({"code": "V6", "details": {}}), "Rider or passenger without a helmet.")

    def test_render_colours_exist_for_the_new_codes(self):
        from surveillance.fieldtest import render
        self.assertIn("V4", render.CODE_BGR)
        self.assertIn("V6", render.CODE_BGR)
        self.assertEqual(len({tuple(c) for c in render.CODE_BGR.values()}), len(render.CODE_BGR))


if __name__ == "__main__":
    unittest.main()
