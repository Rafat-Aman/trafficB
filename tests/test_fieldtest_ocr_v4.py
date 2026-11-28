"""The adapter around the team's plate OCR: assembling symbol boxes into a plate text. No model is loaded."""

import unittest

from surveillance.fieldtest.ocr_v4 import kind, parse


def row(names, y, x0=10, w=20, h=30, conf=0.9):
    return [(n, conf, x0 + i * (w + 4), y, x0 + i * (w + 4) + w, y + h) for i, n in enumerate(names)]


class ParseTests(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual([kind(n) for n in ("7", "Metro", "Ga", "Feni", "Dhaka", "DHA")],
                         ["digit", "metro", "letter", "district", "district", "letter"])

    def test_two_row_plate(self):
        dets = row(["Dhaka", "Metro", "Ga"], 5) + row(list("367782"), 50)
        p = parse(dets)
        self.assertTrue(p["ok"])
        self.assertEqual(p["text"], "DHAKA METRO-GA 36-7782")

    def test_digits_are_read_left_to_right_whatever_the_detection_order(self):
        dets = list(reversed(row(list("428171"), 50))) + row(["Dhaka", "Metro", "Gha"], 5)
        self.assertEqual(parse(dets)["text"], "DHAKA METRO-GHA 42-8171")

    def test_five_or_seven_digits_is_not_a_reading(self):
        for digits in ("36778", "3677821"):
            p = parse(row(["Dhaka", "Metro", "Ga"], 5) + row(list(digits), 50))
            self.assertIsNone(p["text"])
            self.assertFalse(p["ok"])
            self.assertIn("six", p["why"])

    def test_confidence_is_the_weakest_digit(self):
        dets = row(["Dhaka", "Ga"], 5) + row(list("123456"), 50)
        dets[4] = (dets[4][0], 0.31, *dets[4][2:])
        p = parse(dets)
        self.assertEqual(p["confidence"], 0.31)
        self.assertEqual(p["text"], "DHAKA-GA 12-3456")     # no "Metro" box: not a metro plate

    def test_missing_head_is_shown_not_guessed(self):
        self.assertEqual(parse(row(list("123456"), 50))["text"], "?-? 12-3456")

    def test_digits_on_two_rows(self):
        dets = row(list("12"), 5) + row(list("3456"), 60)
        self.assertEqual(parse(dets)["digits"], "123456")

    def test_nothing_found(self):
        p = parse([])
        self.assertIsNone(p["text"])
        self.assertEqual(p["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
