"""Plate OCR v5 data pipeline: labels -> boxes, public datasets, writing, blur, scoring (docs/OCR_V5.md)."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import labelling as L  # noqa: E402
from surveillance.fieldtest import ocr_dataset as D  # noqa: E402
from surveillance.fieldtest import ocr_eval as E  # noqa: E402
from surveillance.fieldtest import plate_degrade as G  # noqa: E402

sys.path.insert(0, str(ROOT / "training" / "ocr_v5"))
import pick  # noqa: E402

NAMES = [str(d) for d in range(10)] + ["Ga", "Gha", "Ta", "TA", "Metro", "Dhaka", "Chattogram", "Bogura", "Cox's Bazar"]


def digit_dets(y=40.0, conf=0.9, n=6, x0=10.0, step=20.0, h=20.0, name="5"):
    return [(name, conf, x0 + i * step, y, x0 + i * step + 15, y + h) for i in range(n)]


def head_dets(district=0.9, metro=0.9, letter=0.9):
    out = []
    if district:
        out.append(("Dhaka", district, 10.0, 5.0, 60.0, 25.0))
    if metro:
        out.append(("Metro", metro, 65.0, 5.0, 100.0, 25.0))
    if letter:
        out.append(("Gha", letter, 105.0, 5.0, 120.0, 25.0))
    return out


LABEL = {"status": "ok", "digits": "123456", "district": "Dhaka", "metro": "yes", "letter": "Ga"}


class MapLabel(unittest.TestCase):
    def test_person_reading_goes_onto_v4_boxes_in_reading_order(self):
        dets = list(reversed(digit_dets())) + head_dets()        # detection order must not matter
        boxes, masks, why = D.map_label(dets, LABEL)
        self.assertIsNone(why)
        self.assertEqual([b[0] for b in boxes[:6]], list("123456"))
        self.assertEqual([b[1] for b in boxes[:6]], [10.0 + 20 * i for i in range(6)])
        self.assertEqual({b[0] for b in boxes[6:]}, {"Dhaka", "Metro", "Ga"})   # the person's letter, not v4's Gha
        self.assertEqual(masks, [])

    def test_lower_floor_used_only_to_reach_six_digits(self):
        dets = digit_dets(n=5) + [("7", 0.2, 130.0, 40.0, 145.0, 60.0)] + head_dets()
        boxes, _, why = D.map_label(dets, LABEL)
        self.assertIsNone(why)
        self.assertEqual(boxes[5][1], 130.0)

    def test_wrong_digit_count_is_rejected_not_guessed(self):
        self.assertEqual(D.map_label(digit_dets(n=7) + head_dets(), LABEL)[2], "7 digit boxes")
        self.assertEqual(D.map_label(digit_dets(n=5) + head_dets(), LABEL)[2], "5 digit boxes")

    def test_digit_boxes_must_line_up(self):
        dets = digit_dets()
        dets[3] = ("5", 0.9, dets[2][2] + 2, 40.0, dets[2][4] + 2, 60.0)     # sits on its neighbour
        self.assertEqual(D.map_label(dets + head_dets(), LABEL)[2], "digit boxes don't line up")
        dets = digit_dets()
        dets[1] = ("5", 0.9, 30.0, 40.0, 45.0, 90.0)                           # far too tall
        self.assertEqual(D.map_label(dets + head_dets(), LABEL)[2], "digit boxes don't line up")

    def test_symbols_nobody_could_read_are_painted_over(self):
        lab = {**LABEL, "district": "?", "letter": "?", "metro": "?"}
        boxes, masks, why = D.map_label(digit_dets() + head_dets(), lab)
        self.assertIsNone(why)
        self.assertEqual(len(boxes), 6)
        self.assertEqual(len(masks), 3)

    def test_known_symbol_without_a_box_is_rejected(self):
        self.assertEqual(D.map_label(digit_dets() + head_dets(letter=0), LABEL)[2], "no letter box")
        self.assertEqual(D.map_label(digit_dets() + head_dets(district=0), LABEL)[2], "no district box")
        self.assertEqual(D.map_label(digit_dets() + head_dets(metro=0), LABEL)[2], "no Metro box")

    def test_metro_disagreement(self):
        lab = {**LABEL, "metro": "no"}
        self.assertIn("v4 is sure", D.map_label(digit_dets() + head_dets(metro=0.95), lab)[2])
        boxes, masks, why = D.map_label(digit_dets() + head_dets(metro=0.3), lab)   # weak Metro: just dropped
        self.assertIsNone(why)
        self.assertNotIn("Metro", [b[0] for b in boxes])
        self.assertEqual(masks, [])


class Boxes(unittest.TestCase):
    def test_paint_over_touches_only_the_box(self):
        img = np.zeros((60, 100, 3), np.uint8)
        img[20:30, 40:50] = 255
        out = D.paint_over(img.copy(), [(40, 20, 50, 30)])
        self.assertLess(out[20:30, 40:50].mean(), 50)
        self.assertTrue((out[:15] == 0).all())
        self.assertIs(D.paint_over(img, []), img)

    def test_yolo_lines(self):
        idx = {n: i for i, n in enumerate(NAMES)}
        (line,) = D.yolo_lines([("Ga", 10, 20, 30, 60)], 100, 80, idx)
        self.assertEqual(line, f"{idx['Ga']} 0.200000 0.500000 0.200000 0.500000")
        (line,) = D.yolo_lines([("1", -10, 0, 20, 80)], 100, 80, idx)            # clipped to the picture
        self.assertTrue(line.startswith("1 0.100000 0.500000 0.200000"))
        with self.assertRaises(D.BuildError):
            D.yolo_lines([("1", 120, 0, 130, 10)], 100, 80, idx)

    def test_plate_from_boxes(self):
        boxes = [(d, 10.0 + 20 * i, 40.0, 25.0 + 20 * i, 60.0) for i, d in enumerate("908172")]
        boxes += [("Dhaka", 10, 5, 60, 25), ("Metro", 65, 5, 100, 25), ("Gha", 105, 5, 120, 25)]
        p = D.plate_from_boxes(list(reversed(boxes)))
        self.assertEqual((p["digits"], p["district"], p["metro"], p["letter"]), ("908172", "Dhaka", "yes", "Gha"))


class Widen(unittest.TestCase):
    def test_stretched_plates_are_widened_into_our_range(self):
        tall = [(d, 10 + 20 * i, 0, 20 + 20 * i, 22) for i, d in enumerate("123456")]     # h/w 2.2
        for key in ("a", "b", "c", "d"):
            f = D.widen_factor(tall, key)
            self.assertTrue(D.DIGIT_HW_TARGET[0] - 1e-9 <= 2.2 / f <= D.DIGIT_HW_TARGET[1] + 1e-9)
        self.assertEqual(D.widen_factor(tall, "a"), D.widen_factor(tall, "a"))           # same picture, same answer
        normal = [(d, 10 + 20 * i, 0, 20 + 20 * i, 15) for i, d in enumerate("123456")]  # h/w 1.5
        self.assertEqual(D.widen_factor(normal, "a"), 1.0)

    def test_sample_loads_widened(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_png(Path(tmp) / "p.png", 40, 50)
            s = D.Sample("x", "train", "demo", path, [], xscale=1.4)
            self.assertEqual(s.load().shape[:2], (40, 70))


class Snap(unittest.TestCase):
    def test_label_class_with_v4_geometry(self):
        boxes = [("1", 10, 10, 20, 30), ("Dhaka", 0, 0, 40, 8)]
        dets = [("7", 0.9, 11, 9, 21, 31), ("Dhaka", 0.8, 1, 0, 41, 9)]
        out, misplaced = D.snap_to_v4(boxes, dets)
        self.assertEqual(misplaced, 0)
        self.assertEqual(out, [("1", 11.0, 9.0, 21.0, 31.0), ("Dhaka", 1.0, 0.0, 41.0, 9.0)])   # class kept

    def test_misplaced_digit_found(self):
        out, misplaced = D.snap_to_v4([("1", 10, 10, 20, 30), ("Metro", 50, 0, 90, 8)], [("1", 0.9, 30, 10, 40, 30)])
        self.assertEqual(misplaced, 1)                          # no v4 box under the digit
        self.assertEqual(out[1], ("Metro", 50, 0, 90, 8))       # an unmatched word keeps its own box


class Duplicates(unittest.TestCase):
    def test_near_duplicates(self):
        nd = D.NearDuplicates(3)
        self.assertIsNone(nd.seen(0b1011 << 40, "a"))
        self.assertEqual(nd.seen((0b1011 << 40) ^ 0b111, "b"), "a")            # 3 bits apart
        self.assertIsNone(nd.seen((0b1011 << 40) ^ 0b1111, "c"))                # 4 bits apart
        with self.assertRaises(ValueError):
            D.NearDuplicates(4)

    def test_dhash_stable_under_small_changes(self):
        rng = np.random.RandomState(0)
        img = cv2.resize(rng.randint(0, 255, (8, 16, 3)).astype(np.uint8), (160, 80), interpolation=cv2.INTER_NEAREST)
        noisy = np.clip(img.astype(int) + rng.randint(-3, 4, img.shape), 0, 255).astype(np.uint8)
        self.assertLessEqual(bin(D.dhash(img) ^ D.dhash(noisy)).count("1"), 3)


class Names(unittest.TestCase):
    def test_mapping(self):
        m = D.map_names(["0", "Ga", "Ta", "Metro", "Bagura", "Cox-s Bazar", "Chatto"], NAMES, D.ALIASES["blpd"])
        self.assertEqual(m["Bagura"], "Bogura")
        self.assertEqual(m["Cox-s Bazar"], "Cox's Bazar")
        self.assertEqual(m["Chatto"], "Chattogram")
        self.assertEqual(m["Ta"], "Ta")
        self.assertEqual(D.map_names(["Dha"], NAMES + ["Dha", "DHA"], D.ALIASES["blpd"]), {"Dha": "DHA"})   # alias first
        self.assertEqual(D.map_names(["Dha"], NAMES + ["Dha", "DHA"]), {"Dha": "Dha"})
        with self.assertRaises(D.BuildError):
            D.map_names(["Bagura"], NAMES)                                    # no alias given: unknown

    def test_letters_never_matched_loosely(self):
        with self.assertRaises(D.BuildError):
            D.map_names(["ta"], NAMES)          # could be Ta or TA: refuse rather than guess
        with self.assertRaises(D.BuildError):
            D.map_names(["Sylhet"], NAMES)      # not a class of this model


def key(img):
    return hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()


class FakeReader:
    """Stands in for v4: detect() returns preset detections for a picture, looked up by its content."""

    def __init__(self, by_key):
        self.by_shape = by_key

    def detect(self, img, conf=0.25):
        return [d for d in self.by_shape.get(key(img), []) if d[1] >= conf]


def write_png(path, h, w, seed=0):
    rng = np.random.RandomState(seed)
    img = cv2.resize(rng.randint(0, 255, (max(2, h // 10), max(2, w // 10), 3)).astype(np.uint8), (w, h),
                     interpolation=cv2.INTER_NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return path


class OwnSamples(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.items, labels = {}, []
        specs = [("r1~1", "train", "ok", 100), ("r1~2", "train", "unreadable", 110), ("r2~3", "val", "ok", 120),
                 ("r3~4", "test", "ok", 130), ("r1~5", "train", "ok", 140)]
        for n, (iid, split, status, w) in enumerate(specs):
            imgs = {k: write_png(t / f"{iid.replace('~', '_')}_{k}.png", 60, w + i, seed=10 * n + i)
                    for i, k in enumerate(L.KINDS)}
            self.items[iid] = L.Item(iid, iid.split("~")[0], iid.split("~")[1], split, float(w), "Car", imgs,
                                     None, 0.0, False)
            labels.append({"id": iid, "split": split, "status": status, **({k: LABEL[k] for k in LABEL if k != "status"}
                                                                           if status == "ok" else {})})
        self.store = L.LabelStore(t / "plates.jsonl")
        for rec in labels:
            self.store.add(rec)
        good = digit_dets() + head_dets()
        shapes = {}
        for iid, it in self.items.items():
            for k, p in it.images.items():
                shapes[key(cv2.imread(str(p)))] = good if iid != "r1~5" else digit_dets(n=5) + head_dets()
        self.reader = FakeReader(shapes)

    def tearDown(self):
        self.tmp.cleanup()

    def test_samples_rejects_and_negatives(self):
        rejects = []
        got = list(D.own_samples(self.items, self.store, self.reader, rejects=rejects))
        by = {(s.meta["plate"], s.meta["kind"]): s for s in got}
        self.assertEqual({k for k in by if k[0] == "r1~1"}, {("r1~1", k) for k in L.KINDS})
        self.assertEqual(by[("r1~2", "raw")].boxes, [])                  # Can't read -> nothing to read here
        self.assertEqual(by[("r2~3", "raw")].split, "val")
        self.assertFalse(any(k[0] == "r3~4" for k in by))                # the test road never appears
        self.assertEqual({(r["id"], r["why"]) for r in rejects}, {("r1~5", "5 digit boxes")})
        img = by[("r1~1", "raw")].load()
        self.assertEqual(img.shape[:2], (60, 100))

    def test_test_road_refused(self):
        with self.assertRaises(D.BuildError):
            list(D.own_samples(self.items, self.store, self.reader, split_map={"test": "train"}))
        with self.assertRaises(D.BuildError):
            list(D.eval_plates(self.items, self.store, ("val", "test")))
        plates = list(D.eval_plates(self.items, self.store, ("val",)))
        self.assertEqual([p["id"] for p in plates], ["r2~3"])


def make_public(root, n_plates=14, ta_vs_TA=True):
    """A tiny YOLO plate set: train/ and test/ subsets, classes partly spelled differently from ours."""
    theirs = [str(d) for d in range(10)] + ["Bagura", "Metro", "Ta", "Ga"]
    shapes = {}
    for i in range(n_plates):
        subset = "test" if i >= n_plates - 2 else "train"
        h, w = 100, 200 + i
        img = write_png(root / subset / "images" / f"p{i}.jpg", h, w, seed=i)
        digits = f"{i:02d}{(i * 7) % 10000:04d}"
        letter = "Ta" if i < 12 else "Ga"
        boxes = [(d, 20 + 25 * k, 50, 40 + 25 * k, 80) for k, d in enumerate(digits)]
        boxes += [("Bagura", 20, 10, 90, 40), ("Metro", 95, 10, 140, 40), (letter, 150, 10, 170, 40)]
        lines = [f"{theirs.index(n)} {(x1 + x2) / 2 / w} {(y1 + y2) / 2 / h} {(x2 - x1) / w} {(y2 - y1) / h}"
                 for n, x1, y1, x2, y2 in boxes]
        (root / subset / "labels").mkdir(parents=True, exist_ok=True)
        (root / subset / "labels" / f"p{i}.txt").write_text("\n".join(lines) + "\n")
        # what "v4" sees: the same crop public_samples makes, with each box named the v4 way
        pic = cv2.imread(str(img))
        named = [("Bogura" if n == "Bagura" else n, *b) for n, *b in D.read_yolo_boxes(root / subset / "labels" /
                                                                                         f"p{i}.txt", w, h, theirs)]
        crop, cboxes, _ = D.crop_to_plate(pic, named)
        shapes[key(crop)] = [("TA" if (ta_vs_TA and n == "Ta") else n, 0.9, *b) for n, *b in cboxes]
    return theirs, FakeReader(shapes)


class PublicSamples(unittest.TestCase):
    def test_audit_flags_a_naming_mismatch_and_leaves_it_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            theirs, reader = make_public(Path(tmp))
            report = {}
            got = D.public_samples("demo", Path(tmp), theirs, NAMES, reader, report=report, aliases=D.ALIASES["blpd"])
            self.assertIn("Ta", report["flagged"])
            self.assertEqual(len(report["held_back"]), 12)                   # kept aside for the letter sheet
            self.assertEqual(report["flagged"]["Ta"]["v4_says"], "TA")
            self.assertIn("CHECK", report["audit"])
            self.assertTrue(all("Ta" not in [b[0] for b in s.boxes] for s in got))
            self.assertEqual(len(got), 2)                                     # only the two Ga plates
            accepted = D.public_samples("demo", Path(tmp), theirs, NAMES, reader, accept=("Ta",),
                                        aliases=D.ALIASES["blpd"])
            self.assertEqual(len(accepted), 14)
            self.assertEqual(sum(s.split == "check" for s in accepted), 2)
            s = accepted[0]
            self.assertIn("Bogura", [b[0] for b in s.boxes])                  # alias applied
            img = s.load()
            self.assertEqual(img.shape[1], s.rect[2] - s.rect[0])

    def test_agreeing_dataset_passes_and_repeats_are_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            theirs, reader = make_public(Path(tmp), ta_vs_TA=False)
            report = {}
            got = D.public_samples("demo", Path(tmp), theirs, NAMES, reader, report=report, max_per_plate=4,
                                   aliases=D.ALIASES["blpd"])
            self.assertEqual(report["flagged"], {})
            self.assertEqual(len(got), 14)

    def test_missing_labels_are_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            theirs, reader = make_public(Path(tmp), ta_vs_TA=False)
            for shape, dets in reader.by_shape.items():
                dets.append(("Ga", 0.95, 1.0, 1.0, 9.0, 9.0))                 # v4 sees a symbol with no box
            report = {}
            self.assertEqual(D.public_samples("demo", Path(tmp), theirs, NAMES, reader, report=report,
                                              aliases=D.ALIASES["blpd"]), [])
            self.assertEqual(report["dropped"]["v4 sees a symbol with no box"], 14)


class TeamDataset(unittest.TestCase):
    def test_classes_txt_and_split_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "classes.txt").write_text("\ufeff0\n1\nGa\n\n")
            self.assertEqual(D.read_yolo_names(t / "classes.txt"), ["0", "1", "Ga"])
            (t / "plates.csv").write_text("\ufeffkey,split,text\na_1,train,x\na_2,test,y\n,val,z\n", encoding="utf-8")
            self.assertEqual(D.read_split_csv(t / "plates.csv"), {"a_1": "train", "a_2": "test"})

    def test_split_file_decides_train_and_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            theirs, reader = make_public(Path(tmp), ta_vs_TA=False)
            subset_of = {f"p{i}": ("test" if i < 3 else "val") for i in range(13)}       # p13 not listed
            report = {}
            got = D.public_samples("demo", Path(tmp), theirs, NAMES, reader, aliases=D.ALIASES["blpd"],
                                   subset_of=subset_of, report=report)
            self.assertEqual(sum(s.split == "check" for s in got), 3)
            self.assertEqual(sum(s.split == "train" for s in got), 10)              # their val trains
            self.assertEqual(report["dropped"]["not in the split file"], 1)


class Writing(unittest.TestCase):
    def test_write_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            pub, reader = make_public(t / "pub", ta_vs_TA=False)
            samples = D.public_samples("demo", t / "pub", pub, NAMES, reader, aliases=D.ALIASES["blpd"])
            dup = next(x for x in samples if x.split == "train")
            samples.append(D.Sample(dup.sid + "_copy", "train", "demo", dup.path, dup.boxes, dict(dup.meta), rect=dup.rect))
            own_img = write_png(t / "own.png", 60, 150)
            samples.append(D.Sample("own_x_raw", "val", "own", own_img,
                                    [(d, 10 + 20 * i, 30, 25 + 20 * i, 50) for i, d in enumerate("123456")]))
            plate = {"id": "r~9", "width": 150.0, "vehicle": "Car", "label": {"status": "ok", "digits": "123456"},
                     "images": {"raw": own_img}}
            counts = D.write_dataset(t / "out", samples, NAMES, {"val": [plate]}, log=lambda *_: None)
            out = t / "out"
            data = __import__("yaml").safe_load((out / "data" / "data.yaml").read_text())
            self.assertEqual([data["names"][i] for i in range(len(NAMES))], NAMES)
            self.assertEqual(counts["train: near-duplicate skipped"], 1)
            self.assertEqual(len(list((out / "data" / "images" / "train").glob("*.jpg"))), 12)
            self.assertTrue((out / "data" / "labels" / "val" / "own_x_raw.txt").exists())
            check = [json.loads(x) for x in (out / "eval" / "check.jsonl").read_text().splitlines()]
            self.assertEqual(len(check), 2)
            self.assertTrue((out / "eval" / check[0]["images"]["raw"]).exists())
            val = json.loads((out / "eval" / "val.jsonl").read_text())
            self.assertTrue((out / "eval" / val["images"]["raw"]).exists())
            manifest = [json.loads(x) for x in (out / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(len(manifest), 13)


def fake_labels(img, n=3):
    from ultralytics.utils.instance import Instances
    boxes = np.array([[10, 10, 30, 40]] * n, np.float32)
    return {"img": img, "cls": np.zeros((n, 1), np.float32), "ori_shape": (img.shape[0], 120),
            "resized_shape": img.shape[:2], "instances": Instances(boxes, bbox_format="xyxy", normalized=False)}


class Degrade(unittest.TestCase):
    def test_kernels(self):
        self.assertIsNone(G.line_kernel(0.3, 0))
        for length in (0.7, 2.0, 4.5):
            k = G.line_kernel(length, 30)
            self.assertAlmostEqual(float(k.sum()), 1.0, places=5)
            self.assertEqual(k.shape[0] % 2, 1)
        k = G.curved_kernel(4.0, np.random.RandomState(1))
        self.assertAlmostEqual(float(k.sum()), 1.0, places=5)

    def test_sample_respects_the_caps(self):
        rng, p = np.random.RandomState(0), G.Params()
        for _ in range(300):
            s = G.sample(rng, p, source_w=100)
            self.assertLessEqual(s["width"], 100 + 1e-6)
            self.assertGreaterEqual(s["width"], 60 - 1e-6)
            self.assertLessEqual(s["blur"], min(p.blur_max_px, p.blur_max_share * s["width"]) + 1e-9)
            total = (s["soft"] ** 2 + s["blur"] ** 2 / 12) ** 0.5
            self.assertLessEqual(total, p.total_blur_share * s["width"] + 1e-9)    # stays readable
            self.assertGreaterEqual(s["jpeg"], int(p.jpeg_quality[0] + 0.5 * max(0, 100 - s["width"])))
        s = G.sample(rng, p, source_w=40)                                     # small source: never enlarged
        self.assertLessEqual(s["width"], 40 + 1e-6)

    def test_apply_keeps_size(self):
        rng = np.random.RandomState(0)
        img = (rng.rand(320, 320, 3) * 255).astype(np.uint8)
        s = G.sample(rng, G.Params(), source_w=300)
        out = G.apply(img, s, 320, rng)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_transform(self):
        img = np.full((320, 320, 3), 128, np.uint8)
        np.random.seed(0)
        lab = G.Degrade(G.Params(p_sharp=1.0))(fake_labels(img.copy()))
        self.assertTrue((lab["img"] == 128).all())                            # left sharp
        lab = G.Degrade(G.Params(p_unreadable=1.0))(fake_labels(img.copy()))
        self.assertEqual(len(lab["cls"]), 0)                                  # unreadable: no labels left
        self.assertEqual(len(lab["instances"]), 0)
        lab = G.Degrade(G.Params(p_sharp=0.0))(fake_labels(img.copy()))
        self.assertEqual(len(lab["cls"]), 3)                                  # degraded but still labelled

    def test_own_camera_pictures_are_never_blurred_again(self):
        rng = np.random.RandomState(0)
        img = (rng.rand(320, 320, 3) * 255).astype(np.uint8)
        np.random.seed(0)
        own = fake_labels(img.copy())
        own["im_file"] = "/x/data/images/train/own_v2~1_raw.png"
        self.assertTrue((G.Degrade(G.Params(p_sharp=0.0))(own)["img"] == img).all())
        pub = fake_labels(img.copy())
        pub["im_file"] = "/x/data/images/train/blpd_train_p1.jpg"
        self.assertFalse((G.Degrade(G.Params(p_sharp=0.0))(pub)["img"] == img).all())
        own = fake_labels(img.copy())
        own["im_file"] = "own_v2~1_raw.png"
        self.assertEqual(len(G.Degrade(G.Params(p_unreadable=1.0))(own)["cls"]), 0)   # may still be made unreadable

    def test_install_only_touches_training_datasets(self):
        from ultralytics.cfg import get_cfg
        from ultralytics.data import dataset as ds
        from ultralytics.data.augment import Format
        original = ds.YOLODataset.build_transforms
        try:
            with tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                write_png(t / "images" / "a.png", 80, 200)
                (t / "labels").mkdir()
                (t / "labels" / "a.txt").write_text("0 0.5 0.5 0.1 0.3\n")
                d1 = G.install(G.Params())
                d2 = G.install(G.Params(p_sharp=0.9))
                self.assertIs(d1, d2)                                         # installing twice: one transform
                self.assertEqual(d2.p.p_sharp, 0.9)
                hyp = get_cfg()
                data = {"names": {0: "0"}, "nc": 1, "channels": 3}
                train = ds.YOLODataset(img_path=str(t / "images"), imgsz=320, augment=True, hyp=hyp, data=data)
                val = ds.YOLODataset(img_path=str(t / "images"), imgsz=320, augment=False, hyp=hyp, data=data)
                tt = train.transforms.transforms
                self.assertIsInstance(tt[-1], Format)
                self.assertIs(tt[-2], d1)
                self.assertFalse(any(isinstance(x, G.Degrade) for x in val.transforms.transforms))
                batch = train[0]
                self.assertEqual(tuple(batch["img"].shape[1:]), (320, 320))
        finally:
            ds.YOLODataset.build_transforms = original


def row(status, digits=None, reads=None):
    return {"id": "x", "width": 100.0, "vehicle": "", "label": {"status": status, "digits": digits},
            "reads": reads or {}}


def read(digits, conf=0.9):
    return {"ok": True, "digits": digits, "confidence": conf, "district": "Dhaka", "metro": True, "letter": "Ga"}


class Scoring(unittest.TestCase):
    def test_summary_and_cost(self):
        rows = [row("ok", "123456", {"raw": read("123456")}),
                row("ok", "123456", {"raw": read("123450")}),
                row("ok", "123456", {}),
                row("unreadable", None, {"raw": read("999999")}),
                row("not_plate", None, {})]
        s = E.summarize(rows)
        self.assertEqual((s["correct"], s["wrong"], s["no_read"], s["uncheckable_numbers"]), (1, 1, 1, 1))
        self.assertEqual(s["cost"], 1 + E.COST_WRONG * 1 + E.COST_UNCHECKABLE * 1)

    def test_two_agree(self):
        reads = {"raw": read("111111"), "fused": read("111111", 0.5), "final": read("222222", 0.99)}
        self.assertEqual(E.choose(reads, "2agree")["digits"], "111111")
        self.assertEqual(E.choose(reads, "best")["digits"], "222222")
        self.assertIsNone(E.choose({"raw": read("1"), "fused": read("2")}, "2agree"))

    def test_report_on_single_pictures_has_no_vote(self):
        text = E.report([row("ok", "123456", {"raw": read("123456")})], "m", "check")
        self.assertNotIn("2 of 3 pictures agree", text)
        self.assertIn("most confident of 3", text)


class Pick(unittest.TestCase):
    def test_checkpoints_in_epoch_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "B_blur" / "weights"
            w.mkdir(parents=True)
            for n in ("epoch10.pt", "epoch5.pt", "last.pt", "best.pt", "epoch25.pt"):
                (w / n).write_bytes(b"")
            names = [p.name for _, p in pick.checkpoints(tmp)]
            self.assertEqual(names, ["epoch5.pt", "epoch10.pt", "epoch25.pt", "best.pt", "last.pt"])


    def test_live_setting_matches_the_pipeline(self):
        from surveillance import anpr
        from surveillance.fieldtest import ocr_eval
        self.assertEqual(ocr_eval.LIVE, ("2agree", anpr.MIN_DIGIT_CONF))

    def test_judge_needs_the_live_setting_too(self):
        s = lambda wrong, cost: {"wrong": wrong, "cost": cost}
        chk = {"team": {"correct": 87, "readable": 101}}
        base = {"val": s(41, 582), "val_live": s(20, 303), "check": chk}
        # the first real run: better on every reading, worse the pipeline's way
        first = {"val": s(37, 530), "val_live": s(25, 349), "check": {"team": {"correct": 85, "readable": 101}}}
        self.assertEqual(pick.judge(base, first), (True, False, []))
        good = {"val": s(37, 530), "val_live": s(19, 300), "check": chk}
        self.assertEqual(pick.judge(base, good), (True, True, []))
        forgetful = {"val": s(37, 530), "val_live": s(19, 300), "check": {"team": {"correct": 80, "readable": 101}}}
        self.assertEqual(pick.judge(base, forgetful)[2], ["team"])

if __name__ == "__main__":
    unittest.main()
