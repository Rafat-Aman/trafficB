"""Corridor (multi-camera 3D + re-ID): the core maths, with no videos, network or GPU.

Run: .venv/bin/python -m unittest tests.test_corridor -v
"""
import math
import unittest

import numpy as np

from surveillance.corridor import calib, export, match, stabilize, trajectories
from surveillance.corridor.osm import Polyline


def _path(t0, t1, s0, v, d=0.0, cls="Car", vec=None, colour="white", width=1.75, cam="kuril", tid=1):
    t = np.arange(t0, t1 + 1e-9, 0.1)
    p = {"tid": tid, "cls": cls, "cls_votes": {cls: len(t)}, "n": len(t), "t": t.tolist(),
         "s": (s0 + v * (t - t0)).tolist(), "d": [d] * len(t), "v": [v] * len(t), "s_sd": [0.2] * len(t),
         "f": list(range(len(t))), "boxes": [[0, 0, 1, 1]] * len(t), "t0": float(t[0]), "t1": float(t[-1]),
         "speed_kmh": 3.6 * v, "width_m": width, "lateral_m": d, "moving": True, "colour": colour, "camera": cam}
    if vec is not None:
        p["vec"] = np.asarray(vec, np.float32)
    return p


def _quiet(*_):
    pass


class Stabilisation(unittest.TestCase):
    def test_interpolate_blends_between_anchors_and_refuses_stale_frames(self):
        H0 = np.eye(3)
        H1 = np.array([[1, 0, 10.0], [0, 1, -4.0], [0, 0, 1]])
        recs = [{"f": 0, "H": H0.ravel().tolist()}, {"f": 10, "H": H1.ravel().tolist()}, {"f": 500, "H": None}]
        out = stabilize.interpolate(recs, [0, 5, 10, 200], max_gap=90)
        self.assertTrue(np.allclose(out[0], H0))
        self.assertTrue(np.allclose(out[10], H1))
        p = out[5] @ np.array([100.0, 100.0, 1.0])
        self.assertTrue(np.allclose(p[:2] / p[2], [105.0, 98.0], atol=1e-6))       # half way
        self.assertIsNone(out[200])                                               # 190 frames from the last good anchor

    def test_scale_h_matches_full_resolution_mapping(self):
        H = np.array([[1.01, 0.002, 3.0], [-0.001, 0.99, -2.0], [1e-6, 2e-6, 1.0]])
        s = 1 / 3
        Hf = stabilize.scale_h(H, s)
        q = np.array([1200.0, 900.0, 1.0])
        a = Hf @ q
        b = H @ np.array([q[0] * s, q[1] * s, 1.0])
        self.assertTrue(np.allclose(a[:2] / a[2], (b[:2] / b[2]) / s))


class CameraModel(unittest.TestCase):
    def test_ground_and_picture_round_trip(self):
        for pitch, yaw, roll in [(30.0, 0.0, 0.0), (35.9, -0.3, 0.0), (22.8, 0.5, 0.14), (40.0, 5.0, -2.0)]:
            with self.subTest(pitch=pitch, yaw=yaw, roll=roll):
                cam = calib.Camera(972.0, math.radians(pitch), math.radians(yaw), math.radians(roll), 8.0, (1280, 720))
                X = np.array([-5.0, -1.5, 0.0, 2.0, 6.0])
                Y = np.array([8.0, 12.0, 20.0, 35.0, 60.0])
                uv, z = cam.project(X, Y)
                self.assertTrue(np.all(z > 0))
                gx, gy = cam.ground(uv[:, 0], uv[:, 1])
                self.assertTrue(np.allclose(gx, X, atol=1e-6) and np.allclose(gy, Y, atol=1e-6))
                G = cam.H_img_to_ground()
                P = np.c_[uv, np.ones(len(uv))] @ G.T
                self.assertTrue(np.allclose(P[:, :2] / P[:, 2:3], np.c_[X, Y], atol=1e-6))

    def test_points_above_the_horizon_have_no_ground(self):
        cam = calib.Camera(972.0, math.radians(10), 0.0, 0.0, 8.0, (1280, 720))
        gx, gy = cam.ground(np.array([640.0]), np.array([0.0]))
        self.assertTrue(np.isnan(gy[0]))

    def test_lines_only_fit_recovers_a_synthetic_camera(self):
        """Five painted lines 3.5 m apart seen by a known camera; with the true focal length as the prior the fit
        returns the height and the angles (the real fits are made this way, docs/CORRIDOR.md)."""
        true = calib.Camera(972.0, math.radians(31.0), math.radians(1.0), math.radians(0.5), 9.0, (1280, 720))
        vp = true.project(0.0, 1e7)[0]
        rays = []
        for k, X in enumerate([-7.0, -3.5, 0.0, 3.5, 7.0]):
            Y = np.linspace(8, 60, 80)
            uv, _ = true.project(np.full(len(Y), X), Y)
            ok = (uv[:, 0] > 0) & (uv[:, 0] < 1280) & (uv[:, 1] > 0) & (uv[:, 1] < 720)
            pts = uv[ok]
            a = pts[len(pts) // 2] - vp
            rays.append({"id": k, "alpha_deg": math.degrees(math.atan2(a[0], a[1])), "paint_share": 1.0, "support": 1,
                         "runs": [], "points": pts.round(2).tolist()})
        cal = calib.fit({"vp": vp.tolist(), "rays": rays}, [0, 1, 2, 3, 4], (1280, 720), kinds=["solid"] * 5,
                        ref_pair=(1, 2), f_prior=972.0, use_dashes=False)
        c = cal["camera"]
        self.assertAlmostEqual(c["height_m"], 9.0, delta=0.05)
        self.assertAlmostEqual(c["theta_deg"], 31.0, delta=0.1)
        # Lines alone hardly see the roll (here 0.5 deg): the fit trades it for yaw. What matters is where it puts
        # the road: over the whole picture out to 60 m the ground positions agree within 0.4 m across, 2% along.
        fitted = calib.camera_from(cal)
        uu, vv = np.meshgrid(np.linspace(0, 1279, 17), np.linspace(200, 719, 12))
        gx0, gy0 = true.ground(uu.ravel(), vv.ravel())
        gx1, gy1 = fitted.ground(uu.ravel(), vv.ravel())
        ok = np.isfinite(gy0) & (gy0 < 60)
        self.assertLess(float(np.abs(gx1 - gx0)[ok].max()), 0.4)
        self.assertLess(float((np.abs(gy1 - gy0) / gy0)[ok].max()), 0.02)
        self.assertTrue(np.allclose(cal["spacings"], [3.5] * 4, atol=0.06))


class Paths(unittest.TestCase):
    def test_rts_smoother_recovers_constant_speed(self):
        rng = np.random.default_rng(0)
        t = np.arange(0, 6, 1 / 15)
        y = 5 + 11.0 * t + rng.normal(0, 0.4, len(t))
        pos, vel, _ = trajectories.rts_smooth(t, y, np.full(len(t), 0.16), 2.5)
        self.assertAlmostEqual(float(np.median(vel)), 11.0, delta=0.3)
        self.assertLess(float(np.std(pos - (5 + 11.0 * t))), 0.25)

    def test_join_bridges_a_short_loss_and_keeps_other_vehicles_apart(self):
        a = _path(0, 3, 940, 10.0, tid=1)
        b = _path(4.0, 7, 940 + 10.0 * 4.0 + 0.5, 10.0, tid=2)           # 1 s later, where a would be
        c = _path(4.0, 7, 940 + 10.0 * 4.0 + 0.5, 10.0, d=6.0, tid=3)     # same moment, other side of the road
        out = trajectories.join_fragments([a, b, c], log=_quiet)
        self.assertEqual(sorted(tuple(p["tids"]) for p in out), [(1, 2), (3,)])

    def test_duplicate_ids_on_one_vehicle_are_merged_but_neighbours_are_not(self):
        a = _path(0, 6, 940, 8.0, tid=1)                       # the main track
        stub = _path(0.2, 1.0, 940 + 8.0 * 0.2 + 0.8, 8.0, tid=2)  # a short second id on the same vehicle
        other = _path(0.5, 5, 940 + 8.0 * 0.5 + 16.0, 8.0, tid=3)  # 16 m ahead: another vehicle
        out = trajectories.merge_duplicates([a, stub, other], log=_quiet)
        self.assertEqual(sorted(tuple(p.get("tids", [p["tid"]])) for p in out), [(1, 2), (3,)])

    def test_join_chains_three_fragments_in_order(self):
        a = _path(0, 2, 940, 10.0, tid=7)
        b = _path(3.0, 5, 940 + 30.0, 10.0, tid=8)
        c = _path(6.0, 8, 940 + 60.0, 10.0, tid=9)
        out = trajectories.join_fragments([c, a, b], log=_quiet)
        self.assertEqual([p["tids"] for p in out], [[7, 8, 9]])
        self.assertTrue(all(x <= y for x, y in zip(out[0]["t"], out[0]["t"][1:])))


class Matching(unittest.TestCase):
    def test_pair_cost_gates_and_plates(self):
        a = _path(0, 4, 950, 9.0, cam="kuril")
        b = _path(60, 64, 1495, 9.0, cam="shewra")                        # ~505 m in ~56 s
        c, terms = match.pair_cost(a, b)
        self.assertIsNotNone(c)
        self.assertAlmostEqual(terms["implied_kmh"], 3.6 * (1495 - a["s"][-1]) / (60 - a["t"][-1]), delta=0.2)
        self.assertIsNone(match.pair_cost(a, dict(b, cls="Bus"))[0])      # class group gate
        self.assertIsNone(match.pair_cost(a, _path(1, 4, 1495, 9.0))[0])  # 500 m in a few seconds
        a["plate"] = {"text": "DHAKA METRO GA 11-2233", "confidence": 0.95}
        b["plate"] = {"text": "DHAKA METRO GA 11-2233", "confidence": 0.9}
        self.assertEqual(match.pair_cost(a, b)[1]["plate"], -50.0)
        b["plate"] = {"text": "DHAKA METRO KHA 15-9081", "confidence": 0.9}
        self.assertIsNone(match.pair_cost(a, b)[0])                       # two confident, different plates
        self.assertIsNotNone(match.pair_cost(a, b, use_plates=False)[0])

    def test_link_gives_one_id_across_three_cameras(self):
        v1 = np.zeros(8, np.float32)
        v1[0] = 1
        v2 = np.zeros(8, np.float32)
        v2[1] = 1
        cams = {"kuril": [_path(0, 4, 950, 9.0, vec=v1), _path(10, 14, 950, 9.0, cls="Bus", vec=v2, colour="blue")],
                "shewra": [_path(62, 66, 1495, 9.0, vec=v1, cam="shewra"),
                           _path(80, 84, 1495, 8.0, cls="Bus", vec=v2, colour="blue", cam="shewra")],
                "kurmitola": [_path(106, 110, 1860, 9.0, vec=v1, cam="kurmitola")]}
        links = match.link(cams, log=_quiet)
        self.assertEqual(cams["kuril"][0]["gid"], cams["shewra"][0]["gid"])
        self.assertEqual(cams["shewra"][0]["gid"], cams["kurmitola"][0]["gid"])
        self.assertEqual(cams["kuril"][1]["gid"], cams["shewra"][1]["gid"])
        self.assertNotEqual(cams["kuril"][1]["gid"], cams["kuril"][0]["gid"])
        self.assertEqual(len(links), 3)


class Export(unittest.TestCase):
    def test_estimated_segment_never_drives_backwards(self):
        a = _path(0, 3, 950, 12.0)                                        # fast when it left Kuril
        b = _path(120, 123, 1495, 12.0, cam="shewra")                     # but took 2 minutes (a stop on the way)
        seg = export.estimated(a, b)
        s = np.array(seg["s"])
        self.assertAlmostEqual(s[0], a["s"][-1], delta=0.01)
        self.assertAlmostEqual(s[-1], b["s"][0], delta=0.01)
        self.assertTrue(np.all(np.diff(s) >= -1e-6))

    def test_road_photo_puts_ground_paint_back_where_it_is(self):
        # a synthetic phone over a road with one painted stripe across it 30 m ahead and one along it 2 m right of
        # the camera; the photo laid flat must show both where they are on the road
        cam = calib.Camera(972.0, math.radians(30.0), 0.0, 0.0, 9.0, (1280, 720))
        G = cam.H_img_to_ground()
        Gi = np.linalg.inv(G)
        img = np.full((720, 1280, 3), 60, np.uint8)
        vv, uu = np.mgrid[0:720, 0:1280]
        p = np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3).astype(float) @ G.T
        X, Y = (p[:, 0] / p[:, 2]).reshape(720, 1280), (p[:, 1] / p[:, 2]).reshape(720, 1280)
        img[(np.abs(Y - 30.0) < 0.3) & (p[:, 2].reshape(720, 1280) * np.sign(np.linalg.det(Gi)) != 0)] = 255
        img[np.abs(X - 2.0) < 0.15] = (0, 0, 255)
        rec = {"H_img_to_ground": G.tolist(), "work_size": [1280, 720], "x_mid": 0.0,
               "lines": [{"X": -5.0}, {"X": 5.0}]}
        rgba, (s0, s1, d0, d1) = export.ground_texture(rec, img, 1000.0, 0.0)
        res = export.GROUND_RES
        self.assertLessEqual(d0, -5.0); self.assertGreaterEqual(d1, 5.0)
        row = int(round((1030.0 - s0) / res))                 # the cross stripe: s = camera + 30 m
        self.assertGreater(rgba[row, :, 0].astype(int).mean(), 150)
        self.assertGreater(rgba[row, :, 3].mean(), 100)       # still opaque there
        col = int(round((2.0 - d0) / res))                    # the red stripe along the road
        rows = slice(int(round((1015.0 - s0) / res)), int(round((1025.0 - s0) / res)))
        self.assertGreater(rgba[rows, col, 2].mean(), 200)
        self.assertLess(rgba[rows, col, 0].mean(), 60)
        # nothing beyond the road strip (outermost line + footpath 4.5 m / median 2.5 m + the fade): trees and walls
        # standing beside the road would smear when laid flat
        self.assertGreaterEqual(d0, -5.0 - 4.5 - export.GROUND_EDGE_M - res)
        self.assertLessEqual(d1, 5.0 + 2.5 + export.GROUND_EDGE_M + res)

    def test_polyline_frame_and_projection_agree(self):
        pl = Polyline([[0, 0], [100, 0], [100, 100]])
        p = pl.frame(50, 3.0)                     # 3 m right of travel along +x is -y
        self.assertTrue(np.allclose(p, [50, -3.0]))
        s, lat, dist = pl.project(p)
        self.assertAlmostEqual(s, 50)
        self.assertAlmostEqual(lat, 3.0)
        self.assertAlmostEqual(dist, 3.0)


class Website(unittest.TestCase):
    def test_landing_sites_finds_when_all_three_cameras_recorded(self):
        from surveillance.api_corridor import landing_sites
        rec = lambda stem, t0, t1: {"stem": stem, "t0": t0, "t1": t1, "footprint": [[100.0, -5.0], [140.0, 5.0]]}
        scene = {"origin": {"lat": 23.818, "lon": 90.4135}, "corridor": {"line": [[0.0, 0.0], [0.0, 1000.0]]},
                 "timeline_start": "2026-12-11T12:25:05+06:00", "site": "x", "title": "x",
                 "cameras": [{"id": "a", "name": "A", "s": 100.0, "recordings": [rec("a1", 0, 300), rec("a2", 400, 900)]},
                             {"id": "b", "name": "B", "s": 400.0, "recordings": [rec("b1", 50, 650)]},
                             {"id": "c", "name": "C", "s": 700.0, "recordings": [rec("c1", 100, 250), rec("c2", 450, 800)]}]}
        out = landing_sites(scene)
        self.assertEqual((out["all_three"]["t0"], out["all_three"]["t1"]), (450, 650))   # a2 & b1 & c2: 200 s, longer than 150
        self.assertEqual(out["all_three"]["start"], "2026-12-11T12:32:35+06:00")
        lat, lon = out["cameras"][0]["recordings"][0]["footprint"][0]
        self.assertAlmostEqual(lat, 23.818 + 100 / 111195.0, places=5)              # 100 m north of the origin
        self.assertNotIn("vehicles", out)

    def test_the_dashboard_summary_is_numbers_only_and_staff_only(self):
        import json as J
        import tempfile
        from pathlib import Path as P
        from fastapi import FastAPI
        from surveillance.api_corridor import make_router
        from tests.test_citation import asgi_call
        from tests.test_map import FakeAuth
        rec = lambda stem, t0, t1: {"stem": stem, "t0": t0, "t1": t1, "footprint": []}
        scene = {"origin": {"lat": 23.818, "lon": 90.4135}, "corridor": {"line": [[0.0, 0.0], [0.0, 1000.0]]},
                 "timeline_start": "2026-12-11T12:25:05+06:00", "site": "x", "title": "Test road",
                 "cameras": [{"id": "a", "name": "A", "s": 100.0, "recordings": [rec("a1", 0, 300)]},
                             {"id": "b", "name": "B", "s": 400.0, "recordings": [rec("b1", 50, 650)]}]}
        vehicles = [{"id": 1, "cls": "Car", "plate": "DHAKA METRO-GA 12-3456", "seen": ["a", "b"]},
                    {"id": 2, "cls": "Bus", "plate": None, "seen": ["b"]}]
        stats = {"journeys": {"a->b": {"n": 1, "travel_s": {"median": 30.0}, "kmh": {"median": 36.0, "p15": 30, "p85": 40}}},
                 "matching": {"links": 1}}
        with tempfile.TemporaryDirectory() as d:
            fa, app = FakeAuth(), FastAPI()
            app.include_router(make_router(fa.current_user, fa.require, data_dir=d))
            self.assertEqual(J.loads(asgi_call(app, "GET", "/api/corridor/summary", {"x-role": "admin"})[2]), {"available": False})
            base = P(d) / "corridor" / "view"
            base.mkdir(parents=True)
            for name, obj in (("scene.json", scene), ("vehicles.json", {"vehicles": vehicles}), ("stats.json", stats)):
                (base / name).write_text(J.dumps(obj))
            self.assertEqual(asgi_call(app, "GET", "/api/corridor/summary", {})[0], 401)
            self.assertEqual(asgi_call(app, "GET", "/api/corridor/summary", {"x-role": "driver"})[0], 403)
            status, _, body = asgi_call(app, "GET", "/api/corridor/summary", {"x-role": "controller"})
            out = J.loads(body)
            self.assertEqual((status, out["vehicles"], out["sightings"], out["followed"], out["plates"], out["links"]), (200, 2, 3, 1, 1, 1))
            self.assertEqual(out["journeys"][0], {"from": "a", "to": "b", "from_name": "A", "to_name": "B", "vehicles": 1,
                                                  "travel_s": 30.0, "kmh": 36.0, "kmh_p15": 30, "kmh_p85": 40, "adjacent": True})
            self.assertEqual([c["vehicles"] for c in out["cameras"]], [1, 2])
            self.assertNotIn("DHAKA", body.decode())                         # numbers only: no plate leaves this way

    def test_file_route_only_serves_known_files_under_the_view_folder(self):
        import tempfile
        from pathlib import Path as P
        from surveillance.api_corridor import resolve
        with tempfile.TemporaryDirectory() as d:
            base = P(d) / "view"
            (base / "thumbs" / "rec").mkdir(parents=True)
            (base / "scene.json").write_text("{}")
            (base / "thumbs" / "rec" / "1_0.jpg").write_bytes(b"x")
            (base / "notes.txt").write_text("x")
            (P(d) / "secret.json").write_text("{}")
            self.assertIsNotNone(resolve(base, "scene.json"))
            self.assertIsNotNone(resolve(base, "thumbs/rec/1_0.jpg"))
            for bad in ("../secret.json", "/etc/passwd", "thumbs/../../secret.json", "notes.txt", ".hidden.json",
                        "thumbs//rec/1_0.jpg", "missing.json", "thumbs\\rec\\1_0.jpg", ""):
                self.assertIsNone(resolve(base, bad), bad)


if __name__ == "__main__":
    unittest.main()
