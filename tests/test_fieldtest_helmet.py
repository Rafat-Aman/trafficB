"""No-helmet check (V6) of the field-test pipeline (surveillance/fieldtest/helmet.py) on synthetic frames and caches.

    python -m unittest tests.test_fieldtest_helmet -v

Everything is synthetic and runs in seconds: noise frames and made-up tracks for the consumer, a fake track cache with
flat-grey crops (the grey level IS the stub classifier's P(bare)) for the stage. One test loads the real classifier
(models/helmet_cls.pt) on a small random crop on the CPU; it is skipped when the model file is absent.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import cache, harvest, helmet, stages  # noqa: E402
from surveillance.fieldtest.cache import Obj  # noqa: E402
from violations.helmet import context_box, is_rider, rider_box  # noqa: E402

W, H, FPS = 1000, 1400, 30.0
META = {"video": "x.mp4", "width": W, "height": H, "fps": FPS, "n_frames": 0, "rotation": 0, "step": 1,
        "det_imgsz": 960, "tracker": "botsort", "reid": True, "model": "m.pt", "names": ["Motorbike"], "n_processed": 0,
        "f0": 0, "f1": 0, "version": 1}
EVENT_KEYS = {"code", "title", "confidence", "tid", "cls", "f", "t", "view", "bbox", "path", "details"}


def noise_frame(seed=0, h=H, w=W):
    """A textured frame (so the sharpness measure has something to see), read-only like the harvest hands it over."""
    f = np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)
    f.flags.writeable = False
    return f


def bike(tid, x, y, h=200, w=100, conf=0.9, cls="Motorbike"):
    return Obj(tid, cls, conf, (float(x), float(y), float(x + w), float(y + h)))


def quiet(*a, **k):
    pass


class Harvest:
    """Run a HelmetHarvester over (f, objs) pairs on one shared frame; returns (consumer, crops.json dict, cache dir)."""

    def __init__(self, test):
        self.dir = Path(tempfile.mkdtemp(prefix="ft_helmet_"))
        test.addCleanup(lambda: __import__("shutil").rmtree(self.dir, ignore_errors=True))
        self.c = helmet.HelmetHarvester()
        self.c.start(dict(META), self.dir)

    def feed(self, frames, frame=None):
        frame = frame if frame is not None else noise_frame()
        for f, objs in frames:
            self.c.on_frame(frame, f, f / FPS, objs)
        return self

    def done(self):
        self.c.finish()
        return json.loads((self.dir / "helmet" / "crops.json").read_text())


def walking(tid, n, **k):
    """A bike driving down the picture: n frames, 4 px per frame."""
    return [(f, [bike(tid, 450, 300 + 4 * f, **k)]) for f in range(n)]


# ---------------------------------------------------------------- geometry shared with the live rule

class LiveParityTests(unittest.TestCase):
    """The classifier was trained on the live rule's crops: ours must be the same pixels, and the same bikes excluded."""

    def live(self, box, others=(), frame=None):
        from violations.helmet import NoHelmet
        frame = frame if frame is not None else noise_frame(h=800, w=800)
        got = []
        rule = NoHelmet(detector=lambda crop: got.append(crop.copy()) or 0.1)
        obs = SimpleNamespace(tid=1, cls="Motorbike", road=SimpleNamespace(contains=lambda p: True), purity=1.0,
                              heading=1, point=(0, 0), time_s=0.0, bbox=box, kph=20.0)
        ctx = SimpleNamespace(scene=SimpleNamespace(observations=[obs, *others]), frame=frame)
        rule.update(obs, ctx)
        return got, frame

    def test_the_numbers(self):
        self.assertEqual(helmet.head_crop_box((100, 200, 200, 400), 1000, 1000), (92, 110, 208, 400))
        self.assertEqual((helmet.EXPAND_TOP, helmet.EXPAND_SIDE, helmet.BARE_P, helmet.HELMET_P, helmet.MIN_JUDGE_PX),
                         (0.45, 0.08, 0.6, 0.5, 100))

    def test_same_pixels_as_the_live_crop(self):
        for box in [(300, 300, 400, 520), (0, 5, 90, 150), (700, 600, 799, 799), (10.5, 100.2, 80.7, 260.9)]:
            got, frame = self.live(box)
            x0, y0, x1, y1 = helmet.head_crop_box(box, 800, 800)
            self.assertEqual(len(got), 1)
            self.assertTrue(np.array_equal(got[0], frame[y0:y1, x0:x1]), box)

    def test_same_exclusions_as_the_live_rule(self):
        box = (300, 400, 400, 600)
        other = lambda cls, b: SimpleNamespace(tid=2, cls=cls, bbox=b)
        cases = [
            ("bike right above", other("Motorbike", (310, 250, 410, 450)), True),
            ("rickshaw beside", other("Rickshaw", (350, 420, 520, 620)), True),
            ("van above", other("Van", (300, 200, 400, 420)), True),
            ("car overlapping is not head level", other("Car", (300, 250, 400, 450)), False),
            ("bike far away", other("Motorbike", (600, 400, 700, 600)), False),
            ("bike above whose bottom ends over the added headroom's top", other("Motorbike", (300, 100, 400, 300)), False),
        ]
        for name, o, excluded in cases:
            got, _ = self.live(box, [o])
            objs = [Obj(1, "Motorbike", 0.9, box), Obj(2, o.cls, 0.9, o.bbox)]
            self.assertEqual(not got, excluded, f"live: {name}")
            self.assertEqual(helmet.crowded(box, 1, objs), excluded, f"ours: {name}")


# ---------------------------------------------------------------- consumer

class SlotsTests(unittest.TestCase):
    def test_best_sighting_wins_a_time_bucket_and_losers_are_never_built(self):
        s, built = helmet.Slots(k=4, gap=1.0), []
        make = lambda tag: lambda: built.append(tag) or {"tag": tag}
        self.assertTrue(s.offer(0.1, 10.0, make("a")))
        self.assertTrue(s.offer(0.5, 50.0, make("b")))
        self.assertFalse(s.offer(0.9, 5.0, make("c")))
        self.assertEqual(built, ["a", "b"])
        self.assertEqual([it["tag"] for it in s.items.values()], ["b"])

    def test_the_slots_cover_the_whole_life_whatever_its_length(self):
        for life in (3.0, 40.0, 600.0):
            s = helmet.Slots(k=8, gap=0.5)
            for i in range(int(life * 4)):
                s.offer(i * 0.25, 1.0 + (i % 7), lambda: {})
            ts = sorted(it["t"] for it in s.items.values())
            self.assertLessEqual(len(ts), 8)
            self.assertGreaterEqual(len(ts), 4)
            self.assertLess(ts[0], life * 0.2, life)
            self.assertGreater(ts[-1], life * 0.8, life)


class ConsumerTests(unittest.TestCase):
    def test_saves_crops_spread_over_the_track_and_an_index(self):
        h = Harvest(self).feed(walking(1, 90))          # 3 s
        doc = h.done()
        rec = doc["tracks"]["1"]
        crops = rec["crops"]
        self.assertTrue(4 <= len(crops) <= helmet.MAX_CROPS, len(crops))
        self.assertEqual(rec["n_seen"], 12)             # one look per 0.25 s
        self.assertLess(crops[0]["t"], 0.6)
        self.assertGreater(crops[-1]["t"], 2.3)
        self.assertEqual((doc["version"], doc["geometry"]), (1, "context"))
        for c in crops:
            p = h.dir / c["file"]
            self.assertEqual(c["file"], f"helmet/crops/1_{c['f']}.jpg")
            img = cv2.imread(str(p))
            x0, y0, x1, y1 = c["crop_box"]
            self.assertEqual(img.shape[:2], (y1 - y0, x1 - x0))
            self.assertEqual((x0, y0, x1, y1), context_box(c["box"], W, H))     # riders are found by the stage
            self.assertEqual(c["height"], 200.0)
        self.assertEqual(len(list((h.dir / "helmet" / "crops").glob("*.jpg"))), len(crops))

    def test_a_long_track_keeps_at_most_eight_spread_over_its_life(self):
        doc = Harvest(self).feed([(f, [bike(3, 450, 300, h=200)]) for f in range(1200)]).done()    # 40 s standing
        ts = [c["t"] for c in doc["tracks"]["3"]["crops"]]
        self.assertTrue(4 <= len(ts) <= 8)
        self.assertLess(ts[0], 8)
        self.assertGreaterEqual(ts[-1], 30)

    def test_a_box_cut_by_the_frame_edge_gives_no_crop_and_says_why(self):
        for name, box in [("right", bike(1, W - 100, 500)), ("left", bike(1, 0, 500)), ("bottom", bike(1, 450, H - 200)),
                          ("top", bike(1, 450, 0)), ("headroom mostly outside", bike(1, 450, 40, h=300))]:
            doc = Harvest(self).feed([(f, [box]) for f in range(30)]).done()
            rec = doc["tracks"]["1"]
            self.assertEqual(rec["crops"], [], name)
            self.assertEqual(rec["skipped"], {"edge": rec["n_seen"]}, name)
        ok = Harvest(self).feed([(f, [bike(1, 450, 200, h=300)]) for f in range(30)]).done()      # headroom fits
        self.assertTrue(ok["tracks"]["1"]["crops"])

    def test_a_bike_with_another_bike_right_above_it_is_skipped_but_a_car_is_not(self):
        below = bike(1, 450, 500)
        for other, expect_crops in [(bike(2, 450, 300), False), (bike(2, 450, 300, cls="Car"), True)]:
            doc = Harvest(self).feed([(f, [below, other]) for f in range(30)]).done()
            self.assertEqual(bool(doc["tracks"]["1"]["crops"]), expect_crops, other.cls)
            if not expect_crops:
                self.assertEqual(doc["tracks"]["1"]["skipped"], {"overlap": doc["tracks"]["1"]["n_seen"]})

    def test_tiny_boxes_and_non_motorbikes(self):
        doc = Harvest(self).feed([(f, [bike(1, 450, 500, h=40, w=20), bike(2, 100, 500, cls="Car"),
                                       bike(3, 700, 500, cls="Bicycle")]) for f in range(30)]).done()
        self.assertEqual(list(doc["tracks"]), ["1"])
        self.assertEqual(doc["tracks"]["1"]["crops"], [])
        self.assertEqual(list(doc["tracks"]["1"]["skipped"]), ["tiny"])

    def test_the_sharper_sighting_of_the_same_moment_is_kept(self):
        sharp = noise_frame(1)
        blurred = cv2.GaussianBlur(np.asarray(sharp), (0, 0), 6)
        blurred.flags.writeable = False
        h = Harvest(self)
        h.c.on_frame(blurred, 0, 0.0, [bike(1, 450, 500)])
        h.c.on_frame(sharp, 8, 8 / FPS, [bike(1, 450, 500)])          # 0.27 s later: same 0.5 s bucket
        crops = h.done()["tracks"]["1"]["crops"]
        self.assertEqual([c["f"] for c in crops], [8])

    def test_a_lost_track_is_written_before_finish_and_a_reappearing_id_is_merged(self):
        h = Harvest(self).feed(walking(5, 30))
        h.feed([(f, []) for f in range(30, 30 * 6)])                  # 5 s with nothing: the track is closed
        self.assertTrue(list((h.dir / "helmet" / "crops").glob("5_*.jpg")))
        self.assertNotIn(5, h.c.live)
        h.feed([(f, [bike(5, 450, 500)]) for f in range(30 * 7, 30 * 8)])
        crops = h.done()["tracks"]["5"]["crops"]
        self.assertEqual([c["t"] for c in crops], sorted(c["t"] for c in crops))
        self.assertGreater(crops[-1]["t"], 6.5)

    def test_start_removes_the_crops_of_an_earlier_run(self):
        h = Harvest(self).feed(walking(1, 60))
        h.done()
        stale = h.dir / "helmet" / "crops" / "99_1.jpg"
        stale.write_bytes(b"x")
        h2 = helmet.HelmetHarvester()
        h2.start(dict(META), h.dir)
        self.assertFalse(stale.exists())
        self.assertEqual(list((h.dir / "helmet" / "crops").glob("*.jpg")), [])
        self.assertFalse((h.dir / "helmet" / "crops.json").exists())

    def test_big_crops_are_shrunk_for_disk(self):
        big = np.random.default_rng(0).integers(0, 255, (3000, 2000, 3), dtype=np.uint8)
        big.flags.writeable = False
        h = Harvest(self)
        h.c.start({**META, "width": 2000, "height": 3000}, h.dir)
        h.c.on_frame(big, 0, 0.0, [bike(1, 600, 800, h=1500, w=800)])
        c = h.done()["tracks"]["1"]["crops"][0]
        img = cv2.imread(str(h.dir / c["file"]))
        self.assertLessEqual(max(img.shape[:2]), helmet.MAX_SIDE)
        self.assertLess(c["scale"], 1.0)
        self.assertEqual(c["height"], 1500.0)

    def test_replay_can_find_it_as_a_consumer(self):
        self.assertIn("surveillance.fieldtest.helmet:HelmetHarvester", harvest.DEFAULT_CONSUMERS)
        got = harvest.discover_consumers(harvest.DEFAULT_CONSUMERS, only=["helmet"], log=quiet)
        self.assertEqual([c.name for c in got], ["helmet"])
        self.assertIsInstance(got[0], helmet.HelmetHarvester)


# ---------------------------------------------------------------- decision rule

def crops_p(*ps, height=250.0):
    return [{"height": height, "p": p} for p in ps]


class DecisionTests(unittest.TestCase):
    def test_bare_headed(self):
        d = helmet.decide(crops_p(0.95, 0.9, 0.85, 0.82, 0.1, 0.55))
        self.assertEqual((d["status"], d["code"]), ("bare_headed", "bare"))
        self.assertEqual((d["votes"]["bare"], d["votes"]["helmet"], d["votes"]["unsure"]), (4, 1, 1))
        self.assertEqual([c["p"] for c in d["bare"]], [0.95, 0.9, 0.85, 0.82])    # strongest first
        self.assertTrue(0.5 < d["confidence"] <= 1.0)

    def test_helmeted(self):
        d = helmet.decide(crops_p(0.05, 0.1, 0.2, 0.3, 0.55))
        self.assertEqual((d["status"], d["code"]), ("helmeted", "helmet"))
        self.assertEqual(d["bare"], [])

    def test_bare_headed_needs_four_votes_and_three_quarters_of_the_confident_crops(self):
        status = lambda *ps, **k: helmet.decide(crops_p(*ps), **k)["status"]
        self.assertEqual(status(0.9, 0.9, 0.9, 0.1, 0.1), "cannot_tell")             # only 3 bare
        self.assertEqual(status(0.9, 0.9, 0.9, 0.9, 0.1, 0.1), "cannot_tell")        # 4 of 6 = 0.67 < 0.75
        self.assertEqual(status(0.9, 0.9, 0.9, 0.9, 0.1), "bare_headed")             # 4 of 5 = 0.8
        self.assertEqual(status(*[0.9] * 6 + [0.1] * 2), "bare_headed")              # 6 of 8 = exactly 0.75
        self.assertEqual(status(*[0.9] * 4 + [0.1] * 5), "helmeted")                 # helmets outnumber bare heads
        self.assertEqual(status(*[0.9] * 4 + [0.1] * 4), "cannot_tell")              # tie: neither
        self.assertEqual(status(0.9, 0.9, 0.9, 0.1, 0.1, 0.1), "cannot_tell")        # exactly half, was a report at 3 / 0.5
        self.assertEqual(status(0.9, 0.9, 0.9, 0.1, 0.1, 0.1, min_votes=3, min_ratio=0.5), "bare_headed")   # looser, by option

    def test_thresholds_are_the_live_ones(self):
        from violations.helmet import NoHelmet
        live = NoHelmet.DEFAULTS
        self.assertEqual((helmet.MIN_BARE_VOTES, helmet.MIN_BARE_RATIO), (live["min_votes"], live["min_ratio"]))
        self.assertEqual(helmet.decide(crops_p(0.6, 0.6, 0.6, 0.6))["status"], "bare_headed")       # P >= 0.6 counts
        self.assertEqual(helmet.decide(crops_p(0.59, 0.59, 0.59, 0.59))["code"], "unsure")
        self.assertEqual(helmet.decide(crops_p(0.5, 0.5, 0.5, 0.5))["status"], "helmeted")          # P <= 0.5 counts

    def test_cannot_tell_when_the_classifier_is_unsure_or_the_crops_disagree(self):
        d = helmet.decide(crops_p(0.55, 0.57, 0.52, 0.58))
        self.assertEqual((d["status"], d["code"]), ("cannot_tell", "unsure"))
        self.assertIn("unsure on 4 of 4", d["reason"])
        d = helmet.decide(crops_p(0.95, 0.95, 0.1, 0.1, 0.55, 0.55))
        self.assertEqual((d["status"], d["code"]), ("cannot_tell", "mixed"))
        self.assertIn("2 bare, 2 helmet, 2 unsure", d["reason"])

    def test_too_few_crops_says_how_many_and_why(self):
        rec = {"n_seen": 14, "skipped": {"edge": 9, "overlap": 3}}
        d = helmet.decide(crops_p(0.95, 0.95), rec)
        self.assertEqual((d["status"], d["code"]), ("cannot_tell", "too_few"))
        self.assertIn("only 2 of 2 crops", d["reason"])
        self.assertIn("9 cut by the frame edge", d["reason"])
        self.assertIn("14 sightings", d["reason"])

    def test_too_small_crops(self):
        d = helmet.decide([{"height": 70.0, "p": None}, {"height": 90.0, "p": None}, {"height": 80.0, "p": None}])
        self.assertEqual((d["status"], d["code"]), ("cannot_tell", "too_small"))
        self.assertIn("under 100 px", d["reason"])
        self.assertIn("largest 90 px", d["reason"])
        mixed = crops_p(0.95, 0.95, 0.95, 0.95, height=250.0) + [{"height": 70.0, "p": None}] * 3
        self.assertEqual(helmet.decide(mixed)["status"], "bare_headed")     # small ones are simply not counted
        d = helmet.decide(crops_p(0.95, 0.95, height=250.0) + [{"height": 70.0, "p": None}] * 3)
        self.assertEqual(d["code"], "too_few")
        self.assertIn("only 2 of 5 crops are at least 100 px", d["reason"])

    def test_no_crops_at_all_explains_the_skips(self):
        d = helmet.decide([], {"n_seen": 15, "skipped": {"edge": 12, "tiny": 3}})
        self.assertEqual((d["status"], d["code"]), ("cannot_tell", "no_crops"))
        self.assertIn("12 cut by the frame edge", d["reason"])
        self.assertIn("3 under 60 px tall", d["reason"])


# ---------------------------------------------------------------- stage on a fake cache

class FakeCache:
    """A cache directory with tracks.jsonl, meta.json and helmet/crops (+crops.json) for made-up motorbike tracks.
    Each bike spec: dict(tid, motion="toward"|"away"|"static"|"across", crops=[(P(bare) or None, box height px)], skipped={},
    car_frames=0). A crop is a flat grey image whose level is P(bare) x 255, which is all the stub classifier reads."""

    N = 60       # frames per track

    def __init__(self, test, bikes):
        self.dir = Path(tempfile.mkdtemp(prefix="ft_helmet_stage_"))
        test.addCleanup(lambda: __import__("shutil").rmtree(self.dir, ignore_errors=True))
        cache.write_meta(self.dir, {**META, "n_frames": self.N, "n_processed": self.N, "f1": self.N - 1})
        (self.dir / "helmet" / "crops").mkdir(parents=True)
        frames = {f: [] for f in range(self.N)}
        index = {}
        for b in bikes:
            tid, hgt = b["tid"], 200.0
            for f in range(self.N):
                k = f * 10.0
                x, y = {"toward": (400, 300 + k), "away": (400, 900 - k), "static": (400, 500),
                        "across": (100 + k, 500)}[b.get("motion", "toward")]
                cls = "Car" if f < b.get("car_frames", 0) else "Motorbike"
                frames[f].append(Obj(tid, cls, 0.9, (x, y, x + 100.0, y + hgt)))
            crops = []
            for j, (p, height) in enumerate(b.get("crops", [])):
                f = 5 + 8 * j
                name = f"helmet/crops/{tid}_{f}.jpg"
                level = 128 if p is None else int(round(p * 255))
                cv2.imwrite(str(self.dir / name), np.full((120 + j, 80, 3), level, np.uint8))
                crops.append({"file": name, "f": f, "t": round(f / FPS, 3), "box": [400.0, 300.0 + 10 * f, 500.0, 500.0 + 10 * f],
                              "crop_box": [392, 210, 508, 500], "height": height, "conf": 0.9, "sharp": 100.0,
                              "scale": 1.0, "score": round(height * (1 + 0.01 * j), 2)})
            index[str(tid)] = {"first_f": 0, "last_f": self.N - 1, "n_seen": b.get("n_seen", 12), "skipped": b.get("skipped", {}),
                               "crops": crops}
        with cache.TrackWriter(self.dir) as w:
            for f in range(self.N):
                w.write(f, f / FPS, frames[f])
        (self.dir / "helmet" / "crops.json").write_text(json.dumps({"version": 1, "tracks": index}))

    def run(self, opts=None):
        return helmet.run(self.dir, dict(opts or {}), classifier=lambda crop: float(crop.mean()) / 255.0, log=quiet)

    def helmet_json(self):
        return json.loads((self.dir / "helmet" / "helmet.json").read_text())

    def events(self):
        return json.loads((self.dir / "helmet" / "events.json").read_text())


def six(p, height=250.0):
    return [(p, height)] * 6


BIKES = [
    {"tid": 1, "crops": six(0.95)},                                                   # bare-headed, coming toward
    {"tid": 2, "crops": six(0.1)},                                                    # helmeted
    {"tid": 3, "crops": [(0.95, 250.0)] * 2, "n_seen": 14, "skipped": {"edge": 9}},   # too few crops
    {"tid": 4, "crops": [(None, 70.0)] * 5},                                          # all too small
    {"tid": 5, "motion": "static", "crops": six(0.95)},                               # parked
    {"tid": 6, "motion": "away", "crops": six(0.95)},                                 # from behind
    {"tid": 7, "crops": [(0.95, 250.0)] * 2 + [(0.1, 250.0)] * 2 + [(0.56, 250.0)] * 2},   # disagree
    {"tid": 8, "crops": six(0.95), "car_frames": 25},                                 # 58% Motorbike: not a motorbike
    {"tid": 9, "crops": [], "n_seen": 15, "skipped": {"edge": 12, "tiny": 3}},        # nothing usable was seen
    {"tid": 10, "crops": [(0.95, 250.0)] * 3 + [(0.1, 250.0)] * 5},                   # mostly helmets
    {"tid": 11, "crops": six(0.56)},                                                  # classifier unsure
    {"tid": 12, "motion": "across", "crops": six(0.95)},                              # sideways
]


class StageTests(unittest.TestCase):
    """Run with directions=toward (the default before 2026-12-13) so the direction exclusion is still exercised; the
    default (toward and away) is test_default_judges_bikes_from_behind."""

    def setUp(self):
        self.fc = FakeCache(self, BIKES)
        self.summary = self.fc.run({"directions": "toward"})
        self.tracks = self.fc.helmet_json()["tracks"]

    def test_stage_is_registered_after_indicators_and_before_rules(self):
        s = stages.STAGES
        self.assertEqual(s.index("helmet"), s.index("indicators") + 1)
        self.assertLess(s.index("helmet"), s.index("rules"))
        self.assertTrue(callable(helmet.run))

    def test_verdicts(self):
        got = {int(t): (e["status"], e["code"]) for t, e in self.tracks.items()}
        self.assertEqual(got, {
            1: ("bare_headed", "bare"), 2: ("helmeted", "helmet"), 3: ("cannot_tell", "too_few"),
            4: ("cannot_tell", "too_small"), 5: ("cannot_tell", "not_moving"), 6: ("cannot_tell", "direction"),
            7: ("cannot_tell", "mixed"), 9: ("cannot_tell", "no_crops"), 10: ("helmeted", "helmet"),
            11: ("cannot_tell", "unsure"), 12: ("cannot_tell", "direction")})

    def test_a_track_that_is_mostly_not_a_motorbike_is_counted_not_listed(self):
        self.assertNotIn("8", self.tracks)
        self.assertEqual(self.summary["excluded"], {"not_motorbike": 1})

    def test_every_cannot_tell_has_a_reason(self):
        for e in self.tracks.values():
            if e["status"] == "cannot_tell":
                self.assertTrue(e["reason"], e["tid"])
        self.assertIn("only 2 of 2 crops", self.tracks["3"]["reason"])
        self.assertIn("9 cut by the frame edge", self.tracks["3"]["reason"])
        self.assertIn("under 100 px", self.tracks["4"]["reason"])
        self.assertIn("parked", self.tracks["5"]["reason"])
        self.assertIn("moving away", self.tracks["6"]["reason"])
        self.assertIn("moving across", self.tracks["12"]["reason"])
        self.assertIn("12 cut by the frame edge", self.tracks["9"]["reason"])

    def test_parked_bikes_are_not_classified_and_from_behind_ones_keep_their_vote(self):
        self.assertTrue(all(c["p"] is None for c in self.tracks["5"]["crops"]))
        self.assertEqual(self.tracks["5"]["moving"], False)
        self.assertEqual(self.tracks["6"]["direction"], "away")
        self.assertEqual(self.tracks["6"]["vote_if_judged"]["status"], "bare_headed")
        self.assertEqual(self.tracks["6"]["confidence"], 0.0)
        self.assertEqual(self.tracks["1"]["direction"], "toward")
        self.assertNotIn("vote_if_judged", self.tracks["1"])

    def test_probabilities_are_recorded_per_crop(self):
        crops = self.tracks["7"]["crops"]
        self.assertEqual([round(c["p"], 1) for c in crops], [0.9, 0.9, 0.1, 0.1, 0.6, 0.6])      # JPEG moves the grey a little
        self.assertTrue(all({"file", "f", "t", "height", "p"} <= set(c) for c in crops))
        self.assertEqual(self.tracks["4"]["crops"][0]["p"], None)
        self.assertEqual(self.tracks["7"]["votes"], {"bare": 2, "helmet": 2, "unsure": 2, "judged": 6, "crops": 6})

    def test_summary(self):
        s = self.summary
        self.assertEqual((s["tracks"], s["bare_headed"], s["helmeted"], s["cannot_tell"]), (11, 1, 2, 8))
        self.assertEqual(s["cannot_tell_reasons"], {"too_few": 1, "too_small": 1, "not_moving": 1, "direction": 2, "mixed": 1,
                                                    "no_crops": 1, "unsure": 1})
        self.assertEqual(s["events"], 1)
        self.assertEqual(s["directions_judged"], ["toward"])
        self.assertEqual(self.fc.helmet_json()["summary"]["tracks"], 11)
        json.dumps(s)

    def test_events_have_the_format_of_rules_events(self):
        doc = self.fc.events()
        self.assertEqual(doc["version"], 1)
        self.assertEqual(len(doc["events"]), 1)
        ev = doc["events"][0]
        self.assertEqual(set(ev), EVENT_KEYS)
        self.assertEqual((ev["code"], ev["title"], ev["tid"], ev["cls"]), ("V6", "No helmet", 1, "Motorbike"))
        self.assertTrue(0.0 < ev["confidence"] <= 1.0)
        self.assertIsInstance(ev["f"], int)
        self.assertIsInstance(ev["view"], int)
        self.assertEqual(len(ev["bbox"]), 4)
        self.assertTrue(ev["path"] and all(len(p) == 2 for p in ev["path"]) and len(ev["path"]) <= helmet.PATH_MAX_POINTS)
        d = ev["details"]
        self.assertEqual((d["bare_head_sightings"], d["helmet_sightings"], d["n_crops"]), (6, 0, 6))
        self.assertEqual(len(d["crops"]), 6)
        self.assertTrue(all(0.9 <= c["p"] <= 1.0 for c in d["crops"]))
        self.assertTrue((self.fc.dir / d["best_crop"]).is_file())
        self.assertEqual(d["best_crop"], self.tracks["1"]["best_crop"])
        self.assertEqual(ev["f"], next(c["f"] for c in d["crops"] if c["file"] == d["best_crop"]))
        self.assertEqual(d["thresholds"], {"bare_p": 0.6, "helmet_p": 0.5, "min_votes": 4, "min_ratio": 0.75})
        json.dumps(doc)

    def test_default_judges_bikes_from_behind(self):
        s = self.fc.run()
        self.assertEqual(s["directions_judged"], ["toward", "away"])
        got = {int(t): e["status"] for t, e in self.fc.helmet_json()["tracks"].items()}
        self.assertEqual(got[6], "bare_headed")
        self.assertEqual(got[12], "cannot_tell")
        self.assertEqual([e["tid"] for e in self.fc.events()["events"]], [1, 6])
        with self.assertRaises(ValueError):
            self.fc.run({"directions": "sideways"})

    def test_vote_options(self):
        fc = FakeCache(self, [{"tid": 1, "crops": [(0.95, 250.0)] * 3 + [(0.1, 250.0)] * 3}])
        fc.run()
        self.assertEqual(fc.helmet_json()["tracks"]["1"]["code"], "mixed")             # 3 bare of 6: not enough at 4 / 0.75
        self.assertEqual(fc.events()["events"], [])
        s = fc.run({"min_votes": "3", "min_ratio": "0.5"})
        self.assertEqual(fc.helmet_json()["tracks"]["1"]["status"], "bare_headed")
        self.assertEqual(s["events"], 1)
        self.assertEqual(fc.events()["events"][0]["details"]["thresholds"]["min_votes"], 3)

    def test_label_pool_format(self):
        pool = self.fc.dir / "helmet" / "label_pool"
        # moving bikes with at least one classified crop: 1, 2, 3, 6, 7, 10, 11, 12
        self.assertEqual(self.summary["label_pool"], 8)
        self.assertEqual(sorted(p.name for p in pool.glob("*.jpg")), [f"{i:04d}.jpg" for i in range(8)])
        lines = (pool / "labels.txt").read_text().splitlines()
        self.assertEqual(lines[0], helmet.LABEL_HEADER)
        real = ROOT / "training" / "helmet_labels.txt"
        if real.exists():
            self.assertEqual(lines[0], real.read_text().splitlines()[0])
        self.assertEqual(lines[1:], [f"{i} ?" for i in range(8)])
        doc = json.loads((pool / "pool.json").read_text())
        self.assertEqual(doc["n"], 8)
        self.assertEqual(sorted(doc["pool"], key=int), [str(i) for i in range(8)])
        tids = [v["tid"] for v in doc["pool"].values()]
        self.assertEqual(sorted(tids), [1, 2, 3, 6, 7, 10, 11, 12])          # one per motorbike
        for i, v in doc["pool"].items():
            self.assertTrue({"tid", "f", "t", "crop", "height"} <= set(v))
            src = (self.fc.dir / v["crop"]).read_bytes()
            self.assertEqual((pool / f"{int(i):04d}.jpg").read_bytes(), src)
            self.assertEqual(v["crop"], f"helmet/crops/{v['tid']}_{v['f']}.jpg")

    def test_label_pool_is_limited_varied_in_size_and_deterministic(self):
        bikes = [{"tid": 100 + i, "crops": [(0.1, 100.0 + 50 * i)] * 3} for i in range(12)]       # 100 ... 650 px
        fc = FakeCache(self, bikes)
        s = fc.run({"n_label": "4"})
        self.assertEqual(s["label_pool"], 4)
        self.assertEqual(s["label_pool_candidates"], 12)
        pool = json.loads((fc.dir / "helmet" / "label_pool" / "pool.json").read_text())["pool"]
        heights = sorted(v["height"] for v in pool.values())
        self.assertEqual(len(set(heights)), 4)
        self.assertEqual((heights[0], heights[-1]), (100.0, 650.0))          # smallest and largest both in
        self.assertGreater(heights[1] - heights[0], 100)
        first = {i: v["tid"] for i, v in pool.items()}
        fc.run({"n_label": "4"})
        again = json.loads((fc.dir / "helmet" / "label_pool" / "pool.json").read_text())["pool"]
        self.assertEqual({i: v["tid"] for i, v in again.items()}, first)

    def test_existing_labels_are_never_overwritten(self):
        labels = self.fc.dir / "helmet" / "label_pool" / "labels.txt"
        text = helmet.LABEL_HEADER + "\n0 H\n1 N\n2 ?\n"
        labels.write_text(text)
        s = self.fc.run()
        self.assertEqual(labels.read_text(), text)
        self.assertIsNone(s["label_pool"])
        self.assertEqual(len(list(labels.parent.glob("*.jpg"))), 8)         # the pool the labels belong to stays

    def test_a_pool_with_only_question_marks_is_replaced(self):
        labels = self.fc.dir / "helmet" / "label_pool" / "labels.txt"
        self.fc.run({"n_label": "3"})
        self.assertEqual(len(labels.read_text().splitlines()), 4)
        self.assertEqual(len(list(labels.parent.glob("*.jpg"))), 3)

    def test_missing_crops_index_is_a_skip_and_removes_stale_events(self):
        (self.fc.dir / "helmet" / "crops.json").unlink()
        s = helmet.run(self.fc.dir, {}, classifier=lambda c: 0.0, log=quiet)
        self.assertIn("skipped", s)
        self.assertIn("--only-consumers helmet", s["skipped"])
        self.assertFalse((self.fc.dir / "helmet" / "events.json").exists())    # rules must not merge last run's events

    def test_no_classifier_is_loaded_when_there_is_nothing_to_classify(self):
        fc = FakeCache(self, [{"tid": 1, "motion": "static", "crops": six(0.95)}])
        s = helmet.run(fc.dir, {}, log=quiet)            # no stub, no model path: would raise if it tried to load one
        self.assertEqual((s["tracks"], s["classified_crops"], s["cannot_tell"]), (1, 0, 1))

    def test_runs_through_run_stage_and_saves_the_summary(self):
        # the real stage runner calls run(cache_dir, opts) with no classifier: cache with nothing to classify
        fc = FakeCache(self, [{"tid": 1, "motion": "static", "crops": six(0.95)}])
        with contextlib.redirect_stdout(io.StringIO()):
            out = stages.run_stage("helmet", fc.dir, {})
        self.assertEqual(out["tracks"], 1)
        self.assertEqual(json.loads((fc.dir / "stage_helmet.json").read_text())["tracks"], 1)


class ChainTests(unittest.TestCase):
    """What the consumer writes is what the stage reads: harvest synthetic frames, then run the stage on the result."""

    def test_consumer_output_feeds_the_stage(self):
        frames = [(f, [bike(1, 450, 300 + 4 * f), bike(2, 100, 900, h=220)]) for f in range(90)]   # bike 2 stands still
        h = Harvest(self).feed(frames)
        doc = h.done()
        with cache.TrackWriter(h.dir) as w:
            for f, objs in frames:
                w.write(f, f / FPS, objs)
        s = helmet.run(h.dir, {}, classifier=lambda crop: 0.95, log=quiet)
        n1 = len(doc["tracks"]["1"]["crops"])
        t = json.loads((h.dir / "helmet" / "helmet.json").read_text())["tracks"]
        self.assertEqual((t["1"]["status"], t["1"]["votes"]["bare"], t["1"]["votes"]["judged"]), ("bare_headed", n1, n1))
        self.assertEqual((t["2"]["status"], t["2"]["code"]), ("cannot_tell", "not_moving"))
        ev = json.loads((h.dir / "helmet" / "events.json").read_text())["events"]
        self.assertEqual([e["tid"] for e in ev], [1])
        self.assertTrue((h.dir / ev[0]["details"]["best_crop"]).is_file())
        self.assertEqual(s["label_pool"], 1)


class FacingTests(unittest.TestCase):
    def facts(self, pts, h=200.0):
        return helmet.track_facts([(i, i / FPS, "Motorbike", (x, y, x + 100, y + h)) for i, (x, y) in enumerate(pts)])

    def test_direction_and_movement(self):
        n = range(30)
        self.assertEqual(self.facts([(400, 300 + 8 * i) for i in n])["direction"], "toward")
        self.assertEqual(self.facts([(400, 900 - 8 * i) for i in n])["direction"], "away")
        self.assertEqual(self.facts([(100 + 8 * i, 500) for i in n])["direction"], "across")
        fa = self.facts([(400 + (i % 3), 500 + (i % 2)) for i in n])
        self.assertEqual((fa["direction"], fa["moving"]), ("static", False))       # jitter is not movement
        self.assertEqual(self.facts([(400, 500 + 2 * i) for i in n])["moving"], False)   # 48 px < half a bike height

    def test_purity(self):
        s = [(i, i / FPS, "Motorbike" if i % 4 else "Car", (0, 0, 100, 200)) for i in range(40)]
        self.assertEqual(helmet.track_facts(s)["purity"], 0.75)


# ---------------------------------------------------------------- the real classifier

MODEL = ROOT / "models" / "helmet_cls.pt"


@unittest.skipUnless(MODEL.exists(), "models/helmet_cls.pt not present")
class RealClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.det = helmet.load_classifier()

    def crops(self, n=3):
        rng = np.random.default_rng(7)
        return [rng.integers(0, 255, (170 + 20 * i, 110, 3), dtype=np.uint8) for i in range(n)]

    def test_runs_on_a_small_crop_and_gives_a_probability(self):
        p = self.det(self.crops(1)[0])
        self.assertTrue(0.0 <= p <= 1.0)

    def test_batched_classification_matches_one_by_one(self):
        crops = self.crops(3)
        batched = helmet.classify(self.det, crops, batch=2)
        single = [self.det(c) for c in crops]
        self.assertEqual(len(batched), 3)
        np.testing.assert_allclose(batched, single, atol=2e-3)

    def test_stage_with_the_real_model_on_a_fake_cache(self):
        fc = FakeCache(self, [{"tid": 1, "crops": six(0.5)}, {"tid": 2, "crops": six(0.5)}])
        for tid in (1, 2):                       # replace the flat-grey crops by noise the model can look at
            for c in json.loads((fc.dir / "helmet" / "crops.json").read_text())["tracks"][str(tid)]["crops"]:
                cv2.imwrite(str(fc.dir / c["file"]), self.crops(1)[0])
        s = helmet.run(fc.dir, {}, log=quiet)
        self.assertEqual(s["classified_crops"], 12)
        self.assertEqual(s["tracks"], 2)
        for e in json.loads((fc.dir / "helmet" / "helmet.json").read_text())["tracks"].values():
            self.assertTrue(all(0.0 <= c["p"] <= 1.0 for c in e["crops"]))
            self.assertIn(e["status"], ("bare_headed", "helmeted", "cannot_tell"))


# ---------------------------------------------------------------- rider crop (2026-12-13)

class RiderCropTests(unittest.TestCase):
    """The classifier crop is the bike + the people on it: a box that stops at the riders' shoulders must still give a
    crop with their heads (20261127_163642 track 1164: the fixed 0.45 headroom cut both bare heads off)."""

    BOX = (400.0, 500.0, 500.0, 700.0)        # bike box 100 x 200, ending at the shoulders

    def test_no_rider_found_gives_the_old_fixed_crop(self):
        self.assertEqual(rider_box(self.BOX, [], 1000, 1000), ((392, 410, 508, 700), 0))

    def test_riders_heads_above_the_box_are_inside_the_crop(self):
        driver = (410.0, 300.0, 490.0, 650.0, 0.9)         # head 200 px above the box top: 1.0 x its height
        (x0, y0, x1, y1), n = rider_box(self.BOX, [driver], 1000, 1000)
        self.assertEqual(n, 1)
        self.assertLess(y0, 300)                             # the head and a little room above it
        self.assertEqual(y0, int(300 - 0.08 * 400))         # padded like the training crops
        self.assertEqual((x0, x1, y1), (int(400 - 0.04 * 100), int(500 + 0.04 * 100), 700))

    def test_a_pillion_hidden_behind_the_driver_counts(self):
        pillion = (420.0, 380.0, 480.0, 495.0, 0.8)          # head and shoulders only, ending at the bike's top
        self.assertTrue(is_rider(self.BOX, pillion))

    def test_people_who_are_not_on_the_bike_are_left_out(self):
        for name, p in [("beside it", (520.0, 450.0, 600.0, 700.0)), ("far above", (410.0, 100.0, 490.0, 260.0)),
                        ("only clipping its edge", (470.0, 400.0, 600.0, 690.0)), ("low confidence", (410.0, 300.0, 490.0, 650.0, 0.1))]:
            self.assertEqual(rider_box(self.BOX, [p], 1000, 1000)[1], 0, name)

    def test_live_rule_crops_bike_and_riders_when_the_detector_finds_people(self):
        from violations.helmet import NoHelmet
        frame = noise_frame(h=1000, w=1000)
        got, seen = [], []

        class Det:
            def __call__(self, crop):
                got.append(crop.copy())
                return 0.1

            def persons(self, img):                            # one person, in the context crop's pixels
                seen.append(img.shape)
                x0, y0, _, _ = context_box(RiderCropTests.BOX, 1000, 1000)
                return [(410.0 - x0, 300.0 - y0, 490.0 - x0, 650.0 - y0, 0.9)]

        obs = SimpleNamespace(tid=1, cls="Motorbike", road=SimpleNamespace(contains=lambda p: True), purity=1.0,
                              heading=1, point=(0, 0), time_s=0.0, bbox=self.BOX, kph=20.0)
        NoHelmet(detector=Det()).update(obs, SimpleNamespace(scene=SimpleNamespace(observations=[obs]), frame=frame))
        (x0, y0, x1, y1), _ = rider_box(self.BOX, [(410.0, 300.0, 490.0, 650.0, 0.9)], 1000, 1000)
        self.assertEqual(len(seen), 1)
        self.assertTrue(np.array_equal(got[0], frame[y0:y1, x0:x1]))

    def test_stage_cuts_the_rider_crop_out_of_the_saved_context_crop(self):
        box = list(self.BOX)
        cb = list(context_box(self.BOX, 1000, 1000))
        img = np.zeros((cb[3] - cb[1], cb[2] - cb[0], 3), np.uint8)
        img[300 - cb[1]:, :] = 255                       # white from the head down: the rider crop is mostly white
        for scale in (1.0, 0.5):
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            person = [(v - o) * scale for v, o in zip((410.0, 300.0, 490.0, 650.0), cb[:2] * 2)] + [0.9]
            crop, n = helmet.cut_rider_crop({"box": box, "crop_box": cb, "scale": scale}, small, [person])
            self.assertEqual(n, 1)
            (x0, y0, x1, y1), _ = rider_box(self.BOX, [(410.0, 300.0, 490.0, 650.0, 0.9)], 1000, 1000)
            self.assertAlmostEqual(crop.shape[0], (y1 - y0) * scale, delta=2)
            self.assertAlmostEqual(crop.shape[1], (x1 - x0) * scale, delta=2)
            self.assertGreater(crop.mean(), 200)

    def test_the_classifier_sees_the_whole_crop(self):
        # Ultralytics classifiers centre-crop a square: a tall crop lost the heads at its top. square() pads instead.
        from surveillance.detector import square
        tall = np.full((250, 100, 3), 7, np.uint8)
        sq = square(tall)
        self.assertEqual(sq.shape, (250, 250, 3))
        self.assertTrue(np.array_equal(sq[:, 75:175], tall))
        self.assertTrue((sq[:, :75] == 114).all() and (sq[:, 175:] == 114).all())
        self.assertEqual(square(np.zeros((40, 90, 3), np.uint8)).shape, (90, 90, 3))
        self.assertIs(square(sq), sq)

    def test_stage_uses_riders_only_for_context_crops(self):
        fc = FakeCache(self, [{"tid": 1, "crops": six(0.95)}])
        calls = []
        stub = lambda imgs: calls.append(len(imgs)) or [[] for _ in imgs]
        s = helmet.run(fc.dir, {}, classifier=lambda c: float(c.mean()) / 255.0, log=quiet, persons=stub)
        self.assertEqual((calls, s["crop"]), ([], "fixed (crops.json made before the rider crop)"))
        doc = json.loads((fc.dir / "helmet" / "crops.json").read_text())
        doc["geometry"] = "context"
        (fc.dir / "helmet" / "crops.json").write_text(json.dumps(doc))
        s = helmet.run(fc.dir, {}, classifier=lambda c: float(c.mean()) / 255.0, log=quiet, persons=stub)
        self.assertEqual((sum(calls), s["crop"], s["bare_headed"]), (6, "riders", 1))


if __name__ == "__main__":
    unittest.main()
