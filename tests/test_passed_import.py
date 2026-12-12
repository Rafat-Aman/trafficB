"""Passed vehicles imported from results processed elsewhere (surveillance/passed_import.py): the table's new shape and
its migration, building rows from corridor and field-test folders, the bundle file, and loading it idempotently.
Synthetic folders only (temp dirs); no real plate is used."""

import base64
import gzip
import json
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from surveillance import passed as pv, passed_import as PI  # noqa: E402
from surveillance.store import Store  # noqa: E402

DHAKA = PI.DHAKA


def png(path, w=240, h=60, value=200):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((h, w, 3), value, np.uint8))


def jpeg(value=128):
    return cv2.imencode(".jpg", np.full((20, 60, 3), value, np.uint8))[1].tobytes()


def make_corridor(root: Path):
    """A two-camera corridor: vehicle 1 seen at Kuril and Shewra (plate read at Kuril, number-only at Shewra),
    vehicle 2 only at Kuril with an unreadable plate, vehicle 3 at Shewra with no plate entry at all."""
    view, res = root / "view", root / "results"
    view.mkdir(parents=True)
    scene = {"site": "test_rd", "title": "Test Road", "timeline_start": "2026-12-11T12:25:05+06:00",
             "cameras": [{"id": "kuril", "name": "Kuril", "recordings": []}, {"id": "shewra", "name": "Shewra", "recordings": []}]}
    seg = lambda cam, stem, tids, t: {"kind": "seen", "camera": cam, "stem": stem, "tids": tids, "t": t, "s": [0] * len(t),
                                      "d": [0] * len(t), "v": [10.0, 12.0, -1.0][:len(t)]}
    vehicles = [
        {"id": 1, "cls": "Car", "colour": "white", "plate": "DHAKA METRO-GA 12-3456", "seen": ["kuril", "shewra"],
         "thumbs": {"kuril": "thumbs/K1/5_0.jpg", "shewra": "thumbs/S1/7_0.jpg"},
         "segments": [seg("kuril", "K1", [5, 6], [10.0, 11.0, 12.0]),
                      {"kind": "estimated", "t": [12.0, 30.0], "from": "kuril", "to": "shewra"},
                      seg("shewra", "S1", [7], [40.0, 41.0])]},
        {"id": 2, "cls": "Bus", "colour": None, "plate": None, "seen": ["kuril"], "thumbs": {"kuril": "../../etc/passwd"},
         "segments": [seg("kuril", "K1", [9], [100.0, 101.0])]},
        {"id": 3, "cls": "CNG", "colour": "green", "plate": None, "seen": ["shewra"], "thumbs": {},
         "segments": [seg("shewra", "S1", [11], [200.0])]},
    ]
    (view / "scene.json").write_text(json.dumps(scene))
    (view / "vehicles.json").write_text(json.dumps({"vehicles": vehicles}))
    plates_k1 = {"5": {"best_plate_px": 120.4, "final": {"text": "DHAKA METRO-GA 12-3456", "confidence": 0.93, "status": "read",
                                                         "image": "plates/best/5_final.png"}},
                 "6": {"final": {"text": "DHAKA METRO-GA 12-3458", "confidence": 0.80, "status": "read",
                                 "image": "plates/best/6_final.png"}},
                 "9": {"final": {"text": None, "confidence": 0.3, "status": "unreadable", "image": "plates/best/9_final.png"}}}
    plates_s1 = {"7": {"final": {"text": "DHAKA METRO-? 12-3456", "confidence": 0.71, "status": "read",
                                 "image": "plates/best/7_final.png"}}}
    for stem, plates in (("K1", plates_k1), ("S1", plates_s1)):
        (res / stem / "plates").mkdir(parents=True)
        (res / stem / "plates" / "plates.json").write_text(json.dumps(plates))
        for tid in plates:
            png(res / stem / "plates" / "best" / f"{tid}_final.png", w=400)
    return view, res


def make_fieldtest(root: Path):
    """v1: two tracks reading the same six digits (one vehicle), a conflict, an unreadable; v1_old: a partial earlier
    session of the same video (skipped); IMG_0210_slice: a slice of a video without a time in its name."""
    def run(name, video, entries, n, fps=30.0, source=None):
        d = root / name
        (d / "plates" / "best").mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"video": f"/root/data/{video}", "fps": fps, "n_processed": n}))
        if source:
            (d / "SOURCE.json").write_text(json.dumps(source))
        (d / "plates" / "plates.json").write_text(json.dumps(entries))
        for tid in entries:
            png(d / "plates" / "best" / f"{tid}_final.png")
    entry = lambda text, st, conf, f0, f1, cls="Car": {"cls": cls, "track_frames": [f0, f1], "best_plate_px": 99.6,
                                                        "final": {"text": text, "confidence": conf, "status": st,
                                                                  "image": f"plates/best/{{}}_final.png"}}
    v1 = {"10": entry("DHAKA METRO-GA 31-7582", "read", 0.90, 300, 330),
          "11": entry("DHAKA METRO-KA 31-7582", "read", 0.96, 340, 360),
          "12": entry("DHAKA METRO-GA 11-1111", "conflict", 0.88, 30, 60),
          "13": entry(None, "unreadable", 0.2, 90, 95, "Motorbike")}
    for tid, e in v1.items():
        e["final"]["image"] = f"plates/best/{tid}_final.png"
    run("v1", "20261116_141252.mp4", v1, 36644)
    run("v1_old", "20261116_141252.mp4", {"1": entry("DHAKA METRO-GA 22-2222", "read", 0.9, 0, 10)}, 1000)
    sl = {"20": entry("DHAKA METRO-HA 44-4444", "read", 0.9, 600, 660)}
    sl["20"]["final"]["image"] = "plates/best/20_final.png"
    run("IMG_0210_slice", "slice.mov", sl, 5000, fps=120.0, source={"video": "IMG_0210.MOV", "slice": {"start_s": 120}})
    return root


class Scratch(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data = self.root / "data"
        self.store = Store(self.data / "surveillance.db")
        self.addCleanup(self.store.db.close)
        PI.ensure_schema(self.store)
        self.log = []

    def bundle(self, **kw):
        view, res = make_corridor(self.root / "corridor")
        ft = make_fieldtest(self.root / "ft")
        return PI.build(view, res, ft, log=self.log.append, **kw)

    def rows(self, where="1=1", args=()):
        return self.store.q(f"SELECT * FROM passed_vehicles WHERE {where} ORDER BY import_key", args)


class SchemaTests(unittest.TestCase):
    def test_an_old_table_is_rebuilt_with_its_rows_and_a_camera_may_now_be_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.db"
            store = Store(path)
            cam = store.add_camera("Farmgate", "file", "/x.mp4", "")
            old = """CREATE TABLE passed_vehicles (id INTEGER PRIMARY KEY,
                camera_id INTEGER NOT NULL REFERENCES cameras(id) ON DELETE CASCADE, run_id INTEGER, track_id INTEGER NOT NULL,
                cls TEXT DEFAULT '', colour TEXT DEFAULT '', first_video_t REAL, last_video_t REAL, first_wall TEXT DEFAULT '',
                last_wall TEXT DEFAULT '', first_epoch REAL, last_epoch REAL, frames INTEGER DEFAULT 0, width_px INTEGER DEFAULT 0,
                thumb TEXT DEFAULT '', plate_status TEXT DEFAULT '', plate_bn TEXT DEFAULT '', plate_en TEXT DEFAULT '',
                plate_norm TEXT DEFAULT '', plate_conf REAL, plate_px INTEGER, look_vlm TEXT DEFAULT '', created_at REAL NOT NULL);
                CREATE INDEX ix_passed_cam ON passed_vehicles(camera_id, run_id, first_epoch);"""
            store.db.executescript(old)
            store.db.execute("INSERT INTO passed_vehicles (camera_id, run_id, track_id, cls, plate_en, created_at)"
                             " VALUES (?, 3, 7, 'Car', 'DHAKA METRO-GA 12-3456', 1.0)", (cam,))
            store.db.commit()
            pv.ensure_schema(store)
            cols = {r[1]: r[3] for r in store.db.execute("PRAGMA table_info(passed_vehicles)")}
            self.assertEqual(cols["camera_id"], 0)                          # NULL allowed now
            for c in ("source", "dataset", "import_key", "place", "vehicle_ref", "plate_img", "thumb_area", "speed_kmh"):
                self.assertIn(c, cols)
            row = store.q("SELECT * FROM passed_vehicles")[0]
            self.assertEqual((row["camera_id"], row["run_id"], row["track_id"], row["plate_en"], row["source"]),
                             (cam, 3, 7, "DHAKA METRO-GA 12-3456", "camera"))
            idx = {r[1] for r in store.db.execute("PRAGMA index_list(passed_vehicles)")}
            self.assertTrue({"ix_passed_cam", "ix_passed_import", "ix_passed_time"} <= idx)
            pv.ensure_schema(store)                                         # a second start changes nothing
            self.assertEqual(len(store.q("SELECT * FROM passed_vehicles")), 1)
            store.delete_camera(cam)                                        # the cascade still holds
            self.assertEqual(store.q("SELECT COUNT(*) AS n FROM passed_vehicles")[0]["n"], 0)
            with self.assertRaises(sqlite3.IntegrityError):                 # and so does the key to cameras
                store.x("INSERT INTO passed_vehicles (camera_id, track_id, created_at) VALUES (999, 1, 1)")
            store.db.close()


class BuildTests(Scratch):
    def test_corridor_rows_are_one_per_camera_sighting(self):
        b = self.bundle(sources=["corridor"])
        ds = b["datasets"][0]
        self.assertEqual((ds["id"], ds["source"], ds["title"]), ("corridor:test_rd", "corridor", "Test Road"))
        rows = {r["key"]: r for r in ds["rows"]}
        self.assertEqual(sorted(rows), ["K1:5", "K1:9", "S1:11", "S1:7"])
        k, s = rows["K1:5"], rows["S1:7"]
        self.assertEqual((k["place"], s["place"], k["vehicle_ref"], s["vehicle_ref"]), ("Kuril footbridge", "Shewra footbridge", "1", "1"))
        # the most confident reading among the joined tracker ids, and its confidence
        self.assertEqual((k["plate_status"], k["plate_en"], k["plate_conf"], k["plate_px"]), ("read", "DHAKA METRO-GA 12-3456", 0.93, 120))
        self.assertEqual((s["plate_status"], s["plate_en"]), ("partial", "DHAKA METRO-? 12-3456"))   # number only
        self.assertEqual(datetime.fromtimestamp(k["first_epoch"], DHAKA).strftime("%H:%M:%S"), "12:25:15")
        self.assertEqual(k["speed_kmh"], 39.6)                              # median of the positive speeds, m/s -> km/h
        self.assertEqual((k["thumb"], k["thumb_area"]), ("thumbs/K1/5_0.jpg", "corridor"))
        self.assertNotIn("thumb", rows["K1:9"])                             # a path that leaves the folder is dropped
        self.assertEqual((rows["K1:9"]["plate_status"], rows["K1:9"]["plate_en"]), ("unreadable", ""))
        self.assertEqual(rows["S1:11"]["plate_status"], "no plate seen")
        pics = b["images"]["corridor:test_rd"]
        self.assertEqual(sorted(pics), ["K1_5.jpg", "S1_7.jpg"])            # pictures only of the readings
        img = cv2.imdecode(np.frombuffer(base64.b64decode(pics["K1_5.jpg"]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img.shape[1], PI.PLATE_IMG_PX)

    def test_field_test_tracks_with_the_same_number_are_one_vehicle(self):
        b = self.bundle(sources=["fieldtest"])
        by = {d["id"]: d for d in b["datasets"]}
        self.assertEqual(sorted(by), ["fieldtest:IMG_0210_slice", "fieldtest:v1"])     # v1_old: a partial copy of v1
        rows = by["fieldtest:v1"]["rows"]
        self.assertEqual(len(rows), 3)
        car = next(r for r in rows if r["plate_en"].endswith("31-7582"))
        self.assertEqual((car["key"], car["plate_conf"], car["first_video_t"], car["last_video_t"]), ("v1:11", 0.96, 10.0, 12.0))
        self.assertEqual(datetime.fromtimestamp(car["first_epoch"], DHAKA).strftime("%Y-%m-%d %H:%M:%S"), "2026-11-16 14:13:02")
        self.assertEqual(car["place"], PI.FIELDTEST_PLACES["20261116_141252"])
        self.assertEqual({r["plate_status"] for r in rows}, {"read", "conflict", "unreadable"})
        sl = by["fieldtest:IMG_0210_slice"]["rows"][0]                    # start from KNOWN_STARTS, plus the slice
        self.assertEqual(datetime.fromtimestamp(sl["first_epoch"], DHAKA).strftime("%H:%M:%S"), "16:16:08")
        self.assertEqual(sl["place"], PI.STAGED_PLACE)
        self.assertEqual(sorted(b["images"]["fieldtest:v1"]), ["11.jpg", "12.jpg", "13.jpg"])

    def test_places_can_be_named(self):
        b = self.bundle(places={"20261116_141252": "Banani footbridge", "K1": "Kuril north"})
        places = {r["recording"]: r["place"] for d in b["datasets"] for r in d["rows"]}
        self.assertEqual((places["20261116_141252"], places["K1"]), ("Banani footbridge", "Kuril north"))

    def test_the_file_round_trips(self):
        b = self.bundle()
        path = PI.write(b, self.root / "out" / PI.BUNDLE_NAME)
        self.assertEqual(PI.read(path.read_bytes()), json.loads(json.dumps(b)))
        self.assertEqual(PI.read(json.dumps(b).encode()), json.loads(json.dumps(b)))     # plain JSON works too


class LoadTests(Scratch):
    def setUp(self):
        super().setUp()
        self.b = self.bundle()
        self.cam = self.store.add_camera("Farmgate", "file", "/x.mp4", "")
        self.own = pv.add_record(self.store, {"camera_id": self.cam, "run_id": 1, "track_id": 1, "cls": "Car",
                                              "thumb": "", "plate_status": pv.NOT_READ, "created_at": 1.0})

    def test_load_writes_rows_and_pictures_and_loading_again_changes_nothing(self):
        out = PI.load(self.store, self.data, self.b, sha256="abc", who="Admin")
        n = sum(len(d["rows"]) for d in self.b["datasets"])
        self.assertEqual(sum(d["inserted"] for d in out["datasets"]), n)
        self.assertEqual(len(self.rows("source != 'camera'")), n)
        k = self.rows("import_key=?", ("corridor:test_rd|K1:5",))[0]
        self.assertIsNone(k["camera_id"])
        self.assertEqual((k["place"], k["first_wall"], k["plate_img"], k["thumb_area"]),
                         ("Kuril footbridge", "2026-12-11 12:25:15", "import/corridor_test_rd/K1_5.jpg", "corridor"))
        self.assertTrue((self.data / "passed" / k["plate_img"]).is_file())
        f = self.rows("import_key=?", ("fieldtest:v1|v1:11",))[0]
        self.assertEqual((f["thumb"], f["plate_img"], f["thumb_area"]), ("import/fieldtest_v1/11.jpg",) * 2 + ("",))
        self.assertIn("317582", f["plate_norm"])                            # searchable by the digits
        self.assertEqual(self.store.q("SELECT bundle_sha256, imported_by FROM passed_imports WHERE dataset='fieldtest:v1'")[0],
                         {"bundle_sha256": "abc", "imported_by": "Admin"})
        again = PI.load(self.store, self.data, self.b, sha256="abc")
        self.assertEqual(sum(d["inserted"] + d["updated"] + d["deleted"] for d in again["datasets"]), 0)
        self.assertEqual((again["pictures_written"], again["pictures_removed"]), (0, 0))
        self.assertEqual(len(self.rows("source='camera'")), 1)              # the recorder's own row is untouched

    def test_a_newer_bundle_adds_changes_and_removes(self):
        PI.load(self.store, self.data, self.b)
        ds = next(d for d in self.b["datasets"] if d["id"] == "corridor:test_rd")
        ds["rows"] = [r for r in ds["rows"] if r["key"] != "K1:9"]           # gone
        ds["rows"][0]["cls"] = "MPV"                                        # changed
        ds["rows"].append({**ds["rows"][-1], "key": "S1:99", "track_id": 99})  # new
        del self.b["images"]["corridor:test_rd"]["S1_7.jpg"]
        for r in ds["rows"]:
            if r.get("image") == "S1_7.jpg":
                del r["image"]
        out = PI.load(self.store, self.data, self.b)
        got = next(d for d in out["datasets"] if d["id"] == "corridor:test_rd")
        self.assertEqual((got["inserted"], got["updated"], got["deleted"]), (1, 2, 1))
        self.assertEqual(out["pictures_removed"], 1)
        self.assertFalse((self.data / "passed" / "import" / "corridor_test_rd" / "S1_7.jpg").exists())
        self.assertFalse(self.rows("import_key=?", ("corridor:test_rd|K1:9",)))
        v1 = next(d for d in out["datasets"] if d["id"] == "fieldtest:v1")
        self.assertEqual(v1["unchanged"], v1["rows"])                       # the other datasets: untouched

    def test_a_dry_run_changes_nothing(self):
        out = PI.load(self.store, self.data, self.b, dry_run=True)
        self.assertGreater(sum(d["inserted"] for d in out["datasets"]), 0)
        self.assertFalse(self.rows("source != 'camera'"))
        self.assertFalse((self.data / "passed" / "import").exists())
        self.assertFalse(PI.imports(self.store))

    def test_bad_bundles_are_refused_whole(self):
        def broken(fn):
            b = json.loads(json.dumps(self.b))
            fn(b)
            with self.assertRaises(PI.BundleError):
                PI.load(self.store, self.data, b)
            self.assertFalse(self.rows("source != 'camera'"))
        broken(lambda b: b["datasets"][0].update(source="elsewhere"))
        broken(lambda b: b["datasets"][0]["rows"][0].update(thumb="thumbs/../../secret.jpg", thumb_area="corridor"))
        broken(lambda b: b["datasets"][0]["rows"][0].update(plate_status="made up"))
        broken(lambda b: b["datasets"][0]["rows"][0].update(image="missing.jpg"))
        broken(lambda b: b["images"]["corridor:test_rd"].update({"../x.jpg": base64.b64encode(jpeg()).decode()}))
        broken(lambda b: b["images"]["corridor:test_rd"].update({"K1_5.jpg": base64.b64encode(b"<svg/>").decode()}))
        broken(lambda b: b["datasets"][0].update(id="corridor:'; DROP TABLE x"))
        for raw in (b"not json", json.dumps({"format": "other"}).encode(), b"\x1f\x8b broken gzip"):
            with self.assertRaises(PI.BundleError):
                PI.read(raw)
        with mock.patch.object(PI, "MAX_BUNDLE_BYTES", 1000):
            with self.assertRaises(PI.BundleError):
                PI.read(gzip.compress(b"[" + b"0," * 5000 + b"0]"))

    def test_retention_leaves_imported_rows_and_their_pictures_alone(self):
        PI.load(self.store, self.data, self.b, now=1.0)                    # imported long ago
        n = len(self.rows("source != 'camera'"))
        res = pv.purge(self.store, self.data, days=1, now=10 * pv.DAY)
        self.assertEqual(res["rows"], 1)                                    # only the recorder's own row
        self.assertEqual(len(self.rows("source != 'camera'")), n)
        self.assertTrue((self.data / "passed" / "import" / "fieldtest_v1" / "11.jpg").is_file())

    def test_clear_removes_imports_only(self):
        PI.load(self.store, self.data, self.b)
        self.assertEqual(PI.clear(self.store, self.data, dataset="fieldtest:v1", dry_run=True)["rows"], 3)
        self.assertEqual(len(self.rows("dataset='fieldtest:v1'")), 3)
        PI.clear(self.store, self.data, dataset="fieldtest:v1")
        self.assertFalse(self.rows("dataset='fieldtest:v1'"))
        self.assertFalse((self.data / "passed" / "import" / "fieldtest_v1").exists())
        PI.clear(self.store, self.data)
        self.assertEqual([r["source"] for r in self.rows()], ["camera"])
        self.assertFalse(PI.imports(self.store))

    def test_a_bundle_left_in_the_data_folder_is_loaded_once_at_start(self):
        path = PI.write(self.b, PI.pending_path(self.data))
        self.assertFalse(PI.pending(self.store, self.data)["loaded"])
        out = PI.load_pending(self.store, self.data, log=self.log.append)
        self.assertGreater(sum(d["inserted"] for d in out["datasets"]), 0)
        self.assertTrue(PI.pending(self.store, self.data)["loaded"])
        self.assertIsNone(PI.load_pending(self.store, self.data, log=self.log.append))   # same file: skipped
        self.assertTrue(any(a["action"] == "passed.import" for a in self.store.audit_trail()))
        path.write_bytes(b"garbage")                                        # a bad file is logged, never raised
        self.assertIsNone(PI.load_pending(self.store, self.data, log=self.log.append))
        self.assertIn("not loaded", self.log[-1])


if __name__ == "__main__":
    unittest.main()
