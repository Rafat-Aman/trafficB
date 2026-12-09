"""Label fixes after a review (tools/fix_plate_labels.py) and the blind check page's plate choice."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import labelling as L  # noqa: E402


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fix = tool("fix_plate_labels")
review = tool("review_plate_mistakes")


def read(digits, conf=0.9):
    return {"ok": True, "digits": digits, "confidence": conf}


def row(iid, label_digits, *reads, status="ok"):
    kinds = ("raw", "fused", "final")
    return {"id": iid, "width": 120.0, "label": {"status": status, "digits": label_digits},
            "reads": {k: r for k, r in zip(kinds, reads)}}


class FromReview(unittest.TestCase):
    def test_note_number_reads_bangla_digits(self):
        self.assertEqual(fix.note_number("১২৩৪৫৬"), "123456")
        self.assertEqual(fix.note_number(" 12-3456 "), "123456")
        self.assertIsNone(fix.note_number("stacked with another plate"))
        self.assertIsNone(fix.note_number("12345"))

    def test_causes(self):
        old = {r["id"]: r for r in [row("a", "111111", read("222222")), row("b", "111111", read("333333")),
                                    row("c", "111111", read("444444")), row("d", "111111", read("555555"))]}
        new = {r["id"]: r for r in [row("a", "111111", read("222222")), row("b", "111111", read("999999")),
                                    row("c", "111111", read("444444")), row("d", "111111", read("555555"))]}
        answers = {"a": {"cause": "label"},                       # both models agree: their number
                   "b": {"cause": "label"},                       # models disagree, no note: unsettled
                   "c": {"cause": "other", "note": "১১১১১৭"},     # a typed number wins, whatever the cause
                   "d": {"cause": "clear"}}                       # the label stands
        res = fix.from_review(answers, old, new)
        self.assertEqual(res["fixes"], {"a": {"digits": "222222"}, "c": {"digits": "111117"}})
        self.assertEqual(sorted(res["settled"]), ["a", "c", "d"])
        self.assertEqual(res["unsettled"], ["b"])


class Apply(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = L.LabelStore(Path(self.tmp.name) / "plates.jsonl")
        self.items = {}
        for iid in ("v2~1", "v2~2", "v2~3"):
            self.items[iid] = L.Item(iid, "v2", iid[3:], "val", 120.0, "car", {}, None, 0.0, False)
            lab = L.clean_label({"status": "ok", "district": "Dhaka", "metro": "yes", "letter": "Ga",
                                 "digits": "123456"})
            self.store.add(L.record(self.items[iid], lab))

    def tearDown(self):
        self.tmp.cleanup()

    def test_dry_run_writes_nothing(self):
        before = self.store.path.read_text(encoding="utf-8")
        counts = fix.apply_fixes(self.store, self.items, {"v2~1": {"digits": "123457"}}, "test")
        self.assertEqual(counts["number corrected"], 1)
        self.assertEqual(self.store.path.read_text(encoding="utf-8"), before)

    def test_fixes(self):
        fixes = {"v2~1": {"digits": "১২৩৪৫৭", "typed": True}, "v2~2": {"digits": "123456"},
                 "v2~3": {"status": "unreadable"}, "v9~9": {"digits": "000000"}}
        counts = fix.apply_fixes(self.store, self.items, fixes, "review x", write=True)
        self.assertEqual(dict(counts), {"number corrected": 1, "label confirmed": 1, "now can't read": 1,
                                        "unknown plate": 1})
        again = L.LabelStore(self.store.path)
        one = again.get("v2~1")
        self.assertEqual((one["digits"], one["mode"], one["fix"]), ("123457", "review", "review x"))
        self.assertEqual(one["district"], "Dhaka")
        self.assertIn("12-3457", one["text"])
        self.assertEqual(again.get("v2~3")["status"], "unreadable")
        self.assertEqual(again.get("v2~2")["mode"], "blind")          # untouched
        self.assertEqual(len(self.store.path.read_text(encoding="utf-8").splitlines()), 5)


class Disputed(unittest.TestCase):
    def test_candidates_and_skip(self):
        old = [row("a", "111111", read("111111")), row("b", "222222", read("222229")),
               row("c", "333333", read("333338")), row("d", "444444", read("444441"), status="unreadable")]
        new = [row("a", "111111", read("111111")), row("b", "222222", read("222228")),
               row("c", "333333", read("333333")), row("d", "444444", read("444441"), status="unreadable")]
        found = review.disputed(old, new, skip={"c"})
        self.assertEqual([r["id"] for r, _ in found], ["b"])                # a agrees, c skipped, d unreadable
        self.assertEqual(sorted(found[0][1]), ["222222", "222228", "222229"])
        self.assertEqual(found[0][1], review.disputed(old, new, skip={"c"})[0][1])   # same order every time


    def test_repeats_become_one_card(self):
        found = [({"id": "v1~1"}, ["111111", "111117"]), ({"id": "v1~2"}, ["222222", "222228"]),
                 ({"id": "v1~3"}, ["111117", "111119"])]          # tracks 1 and 3: one vehicle, read alike
        groups = review.merge_repeats(found)
        self.assertEqual([[r["id"] for r in rows] for rows, _ in groups], [["v1~1", "v1~3"], ["v1~2"]])
        self.assertEqual(sorted(groups[0][1]), ["111111", "111117", "111119"])


class PerVehicle(unittest.TestCase):
    def test_each_vehicle_counts_once(self):
        from surveillance.fieldtest import ocr_eval as E
        rows = [row("v2~1", "111111", read("111111")), row("v2~2", "111111", read("111119")),   # one vehicle
                row("v2~3", "222222", read("222222")),
                row("v1~9", "111111", read("111111")),                                          # other video
                row("v2~4", "333333", read("333333"), status="unreadable"),
                row("v2~5", "333333", read("333333"), status="unreadable")]
        w = E.vehicle_weights(rows)
        self.assertEqual((w["v2~1"], w["v2~2"], w["v2~3"], w["v1~9"], w["v2~4"]), (0.5, 0.5, 1.0, 1.0, 1.0))
        s = E.summarize(rows, per_vehicle=True)
        self.assertEqual((s["readable"], s["correct"], s["wrong"], s["readable_tracks"]), (3.0, 2.5, 0.5, 4))
        self.assertEqual(s["uncheckable_numbers"], 2)                  # unreadable tracks can't be matched up
        self.assertEqual(E.summarize(rows)["wrong"], 1)                # per track, as before

if __name__ == "__main__":
    unittest.main()
