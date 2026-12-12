"""The control room's charts (GET /api/dashboard, surveillance/api_dashboard.py): staff only, counts only, and each
figure counted the way the dashboard says. Plus the corridor's plate data staying behind a staff session.
Scratch store and data folder; invented cases and plates only."""

import json
import unittest
from datetime import date

from tests.test_citation import ServerScratch
from surveillance import api_dashboard

PLATE = "DHAKA METRO-GA 12-3456"


def corridor_view(root, plate=PLATE):
    """A tiny built corridor: two cameras, two vehicles (one with a plate), journeys with samples."""
    view = root / "corridor" / "view"
    view.mkdir(parents=True, exist_ok=True)
    rec = lambda stem, t0, t1: {"stem": stem, "t0": t0, "t1": t1, "footprint": []}
    scene = {"origin": {"lat": 23.818, "lon": 90.4135}, "corridor": {"line": [[0.0, 0.0], [0.0, 1000.0]]},
             "timeline_start": "2026-12-11T12:25:05+06:00", "site": "t", "title": "Test road",
             "cameras": [{"id": "a", "name": "Alpha", "s": 100.0, "recordings": [rec("a1", 0, 300)]},
                         {"id": "b", "name": "Beta", "s": 400.0, "recordings": [rec("b1", 50, 650)]}]}
    vehicles = [{"id": 1, "cls": "Car", "plate": plate, "seen": ["a", "b"]},
                {"id": 2, "cls": "Bus", "plate": None, "seen": ["b"]}]
    stats = {"journeys": {"a->b": {"n": 2, "travel_s": {"median": 30.0}, "kmh": {"median": 36.0, "p15": 30, "p85": 40},
                                   "samples": [[28.0, 34.0, "Car"], [33.0, 41.0, "Bus"]]}},
             "per_minute": {"a": {"0": {"Car": 2}, "1": {"Bus": 1}}, "b": {"1": {"Car": 3, "Bus": 1}}},
             "matching": {"links": 1}}
    for name, obj in (("scene.json", scene), ("vehicles.json", {"vehicles": vehicles}), ("stats.json", stats)):
        (view / name).write_text(json.dumps(obj))
    return view


class DashboardTests(ServerScratch):
    def test_staff_only_and_not_public(self):
        self.assertNotIn("/api/dashboard", self.srv.PUBLIC_API)
        self.assertEqual(self.call("GET", "/api/dashboard")[0], 401)
        self.assertEqual(self.call("GET", "/api/dashboard", self.drv)[0], 403)
        for who in (self.ctrl, self.boss):
            self.assertEqual(self.call("GET", "/api/dashboard", who)[0], 200)

    def test_cases_are_counted_by_status_rule_day_route_and_wait(self):
        pending = self.case(status="pending")
        police = self.case(status="confirmed")
        ai = self.case(status="confirmed", code="V4")
        self.store.set_vlm(ai, "done", {"verdict": "violation", "route": "auto_issued"})
        self.store.set_vlm(police, "done", {"verdict": "unsure", "route": "police"})
        rejected = self.case(status="rejected")
        self.store.set_vlm(rejected, "done", {"route": "police_not_violation"})
        row, _, _ = self.issue(police, issued_at="2026-10-26T10:00:00")
        self.store.x("UPDATE citations SET status='paid' WHERE citation_no=?", (row["citation_no"],))
        out = api_dashboard.enforcement(self.store, today=date(2026, 10, 30))
        by = {s["key"]: s["n"] for s in out["by_status"]}
        self.assertEqual((out["total"], by["pending"], by["auto_issued"], by["confirmed"], by["rejected"], by["paid"]),
                         (4, 1, 1, 1, 1, 1))
        self.assertEqual({c["code"]: c["n"] for c in out["by_code"]}["V3"], 3)
        self.assertEqual(len(out["by_code"]), 13)                         # every rule, also the ones never seen
        self.assertEqual(len(out["per_day"]), 30)
        self.assertEqual({d["day"]: d["n"] for d in out["per_day"]}["2026-10-25"], 4)   # the camera's clock
        self.assertEqual((out["ai"]["issued"], out["ai"]["police"], out["ai"]["not_violation"]), (1, 1, 1))
        self.assertEqual(out["wait"]["decided"], 3)
        self.assertEqual(out["wait"]["pending"], 1)
        self.assertNotIn(pending, [])                                     # (the pending case is only counted)
        t = api_dashboard.time_patterns(self.store)
        self.assertEqual(t["by_hour"][9], 4)                              # 09:30 on the camera's clock
        self.assertEqual(t["weekdays"][0], "Sat")
        self.assertEqual(t["weekday_hour"][1][9], 4)                      # 25 Oct 2026 was a Sunday

    def test_the_answer_holds_counts_not_plates_or_names(self):
        corridor_view(self.root)
        self.case(status="pending")
        status, _, body = self.call("GET", "/api/dashboard", self.ctrl)
        text = body.decode()
        self.assertEqual(status, 200)
        for secret in (PLATE, "12-3456", "Karim", "Sgt Rahman", "Farmgate"):
            self.assertNotIn(secret, text)
        out = json.loads(text)
        c = out["corridor"]
        self.assertEqual((c["vehicles"], c["followed"], c["seen_by"]), (2, 1, {"1": 1, "2": 1}))
        self.assertEqual(c["per_minute"]["labels"], ["12:25", "12:26"])
        self.assertEqual([s["values"] for s in c["per_minute"]["series"]], [[2, 1], [0, 4]])
        self.assertEqual(c["legs"][0]["travel_hist"]["counts"][5:7], [1, 1])     # 28 s and 33 s in 5-second bins
        self.assertEqual(c["speed"]["median"], 37.5)
        self.assertEqual({k: v for k, v in out["system"].items() if k == "accounts"}["accounts"][1]["role"], "controller")


class CorridorPlatesStayStaffOnly(ServerScratch):
    """The corridor page is a public shell; its vehicles, plates and the Journeys panel's plate search come only from
    /api/corridor/*, which needs a staff session."""

    def test_a_visitor_gets_no_plate_from_any_corridor_route(self):
        corridor_view(self.root)
        status, _, page = self.call("GET", "/corridor")
        self.assertEqual(status, 200)                                     # the page itself is public
        self.assertNotIn(PLATE.encode(), page)
        for path in ("/api/corridor/vehicles.json", "/api/corridor/stats.json", "/api/corridor/scene.json",
                     "/api/corridor/boxes/a1.json", "/api/dashboard"):
            status, _, body = self.call("GET", path)
            self.assertEqual(status, 401, path)
            self.assertNotIn(b"12-3456", body, path)
            self.assertEqual(self.call("GET", path, self.drv)[0], 403, path)
        status, _, body = self.call("GET", "/api/landing/sites")          # public: places and times only
        self.assertEqual(status, 200)
        self.assertIn(b"Alpha", body)
        self.assertNotIn(b"12-3456", body)
        self.assertNotIn(b"vehicles", body)
        status, _, body = self.call("GET", "/api/corridor/vehicles.json", self.ctrl)   # staff: the plates are there
        self.assertEqual(status, 200)
        self.assertIn(PLATE.encode(), body)


if __name__ == "__main__":
    unittest.main()
