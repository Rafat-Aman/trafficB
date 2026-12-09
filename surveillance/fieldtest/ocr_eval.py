"""Plate-level scoring of a plate OCR against people's labels, by the project's rule: an unreadable plate is
acceptable, a wrong number is not.

Used by tools/eval_plate_ocr.py on the laptop and, copied into the training bundle, by the Kaggle notebook that picks
the best checkpoint, so both score the same way. Needs only the standard library (plus ocr_v4 and OpenCV for
`read_images`).

A row is one labelled plate:
    {"id", "width", "vehicle", "label": {"status", "digits", "district", "metro", "letter"},
     "reads": {kind: ocr_v4.parse() result}}       kind = raw (real frame), fused (stacked), final (sharpened)

A row is one track, and the tracker sometimes splits one vehicle into several tracks (on the validation road 713
readable tracks are 253 vehicles). With per_vehicle=True each vehicle counts once: the tracks of a vehicle seen n
times count 1/n each. Tracks of one vehicle are found by the person's label (same video, same six digits), so only
readable plates can be matched up; the others keep weight 1.
"""

import math
from collections import Counter

KINDS = ("raw", "fused", "final")
STRATEGIES = ("raw", "fused", "final", "best", "2agree")
STRATEGY_TEXT = {"raw": "real frame", "fused": "stacked", "final": "sharpened", "best": "most confident of 3",
                 "2agree": "2 of 3 pictures agree"}
WIDTH_BINS = (60, 90, 110, 140, 180)           # same as labelling.WIDTH_BINS
BIN_TEXT = ["60-89", "90-109", "110-139", "140-179", "180+"]
THRESHOLDS = (0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)

# Picking a checkpoint: a wrong number costs as much as ten missed plates; a number given on a plate nobody can
# read (it can't be checked, so it may be wrong) costs two. Change these only before looking at results.
COST_WRONG = 10.0
COST_UNCHECKABLE = 2.0

# How the live pipeline uses readings (surveillance/anpr.py vote: several crops must agree and every digit must be at
# least anpr.MIN_DIGIT_CONF sure). The closest offline setting: 2 of the 3 pictures agree, weakest digit >= 0.7.
# A new model must not lose here either (the first v5 run won without this filter and lost with it).
LIVE = ("2agree", 0.7)


def width_bin(width):
    return sum(width >= b for b in WIDTH_BINS)


def wilson_upper(k, n, z=1.96):
    """Upper end of the 95% Wilson interval for k events in n trials (how bad the rate could really be)."""
    if n == 0:
        return float("nan")
    p = k / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + spread) / (1 + z * z / n)


def choose(reads, strategy):
    """One reading (a parse() dict with six digits) or None, from {kind: parse() result}."""
    ok = {k: r for k, r in reads.items() if r.get("ok")}
    if strategy in KINDS:
        return ok.get(strategy)
    if strategy == "best":
        return max(ok.values(), key=lambda r: r["confidence"]) if ok else None
    if strategy != "2agree":
        raise ValueError(f"unknown strategy {strategy!r}")
    votes = Counter(r["digits"] for r in ok.values())
    if not votes:
        return None
    digits, n = votes.most_common(1)[0]
    if n < 2:
        return None
    return max((r for r in ok.values() if r["digits"] == digits), key=lambda r: r["confidence"])


def outcome(label, read):
    """'correct', 'wrong', 'none' for a plate a person read; 'risk' or 'quiet' for one they could not."""
    if label["status"] == "ok":
        if read is None:
            return "none"
        return "correct" if read["digits"] == label["digits"] else "wrong"
    return "quiet" if read is None else "risk"


def head_matches(label, read):
    """For a correct number: did district, Metro and letter also match, where the person could tell?"""
    res = {}
    if label.get("district") not in (None, "?"):
        res["district"] = read["district"] == label["district"]
    if label.get("metro") in ("yes", "no"):
        res["metro"] = read["metro"] == (label["metro"] == "yes")
    if label.get("letter") not in (None, "?"):
        res["letter"] = read["letter"] == label["letter"]
    return res


def vehicle_key(row):
    """Tracks of one vehicle share this: same video, same six digits in the person's label. None if unreadable."""
    lab = row["label"]
    if lab.get("status") != "ok" or not lab.get("digits"):
        return None
    iid = str(row.get("id", ""))
    return (iid.split("~")[0] if "~" in iid else "", lab["digits"])


def vehicle_weights(rows):
    """{id: weight}: 1/n for each track of a readable vehicle seen in n tracks, 1 for every other row."""
    keys = {r["id"]: vehicle_key(r) for r in rows}
    n = Counter(k for k in keys.values() if k is not None)
    return {iid: (1.0 / n[k] if k is not None else 1.0) for iid, k in keys.items()}


def evaluate(rows, strategy, threshold=0.0, weights=None):
    tally = Counter()
    for row in rows:
        read = choose(row["reads"], strategy)
        if read is not None and read["confidence"] < threshold:
            read = None
        tally[outcome(row["label"], read)] += weights[row["id"]] if weights else 1
    return tally


def summarize(rows, strategy="best", threshold=0.0, per_vehicle=False):
    """The numbers a checkpoint is judged by, as a flat dict. per_vehicle: each vehicle counts once (see top)."""
    w = vehicle_weights(rows) if per_vehicle else None
    size = (lambda rs: sum(w[r["id"]] for r in rs)) if w else len
    num = (lambda x: round(x, 2)) if w else (lambda x: x)
    readable = [r for r in rows if r["label"]["status"] == "ok"]
    unreadable = [r for r in rows if r["label"]["status"] == "unreadable"]
    not_plate = [r for r in rows if r["label"]["status"] == "not_plate"]
    t = evaluate(readable, strategy, threshold, w)
    given = t["correct"] + t["wrong"]
    s = {"plates": num(size(rows)), "readable": num(size(readable)), "unreadable": len(unreadable),
         "not_plate": len(not_plate), "correct": num(t["correct"]), "wrong": num(t["wrong"]), "no_read": num(t["none"]),
         "uncheckable_numbers": evaluate(unreadable, strategy, threshold)["risk"],
         "not_plate_numbers": evaluate(not_plate, strategy, threshold)["risk"],
         "wrong_share_of_given": t["wrong"] / given if given else float("nan"),
         "wrong_share_upper95": wilson_upper(t["wrong"], given)}
    if w:
        s["per_vehicle"], s["readable_tracks"] = True, len(readable)
    s["cost"] = num(cost(s))
    return s


def cost(s):
    """Lower is better: missed readable plates + COST_WRONG x wrong numbers + COST_UNCHECKABLE x numbers given on
    plates nobody could read or that are not plates."""
    return (s["no_read"] + COST_WRONG * s["wrong"]
            + COST_UNCHECKABLE * (s["uncheckable_numbers"] + s["not_plate_numbers"]))


def pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "    -"


def report(rows, model_name, split):
    readable = [r for r in rows if r["label"]["status"] == "ok"]
    unreadable = [r for r in rows if r["label"]["status"] == "unreadable"]
    not_plate = [r for r in rows if r["label"]["status"] == "not_plate"]
    multi = any(len(r["reads"]) > 1 for r in rows)          # a check set of single pictures can't vote
    strategies = [s for s in STRATEGIES if (s in KINDS and any(s in r["reads"] for r in rows))
                  or s == "best" or (s == "2agree" and multi)]
    out = []
    p = out.append
    p(f"Model: {model_name}    set: {split}    labelled plates: {len(rows)}")
    p(f"  people read the number on {len(readable)}, could not read {len(unreadable)}, not a plate {len(not_plate)}")
    p("")
    p("1. Every reading the model gives (detector floor 0.25, six digits needed)")
    p(f"   {'choice':<22}{'correct':>9}{'WRONG':>8}{'no read':>9}   {'wrong of numbers given':>24}   "
      f"{'numbers on unreadable':>22}{'on not-a-plate':>16}")
    for s in strategies:
        t = evaluate(readable, s)
        given = t["correct"] + t["wrong"]
        upper = wilson_upper(t["wrong"], given)
        tu, tn = evaluate(unreadable, s), evaluate(not_plate, s)
        p(f"   {STRATEGY_TEXT[s]:<22}{pct(t['correct'], len(readable)):>9}{pct(t['wrong'], len(readable)):>8}"
          f"{pct(t['none'], len(readable)):>9}   {t['wrong']:>4}/{given:<4} = {pct(t['wrong'], given)} (<= {100 * upper:4.1f}%)"
          f"   {tu['risk']:>8}/{len(unreadable):<8}{tn['risk']:>8}/{len(not_plate):<6}")
    p("   'correct', 'WRONG', 'no read' are shares of the plates people read. '(<= x%)' is the 95% upper bound.")
    p("")
    w = vehicle_weights(rows)
    vehicles = sum(w[r["id"]] for r in readable)
    if round(vehicles) < len(readable):
        p(f"1b. Each vehicle once: the {len(readable)} readable tracks are {vehicles:.0f} vehicles (the tracker split "
          "some vehicles into several tracks; a vehicle seen in n tracks counts 1/n per track)")
        p(f"   {'choice':<40}{'correct':>9}{'WRONG':>8}{'(share)':>9}{'no read':>9}")
        settings = [(x, 0.0) for x in ("best", "2agree") if x in strategies] + ([LIVE] if "2agree" in strategies else [])
        for s, th in settings:
            sm = summarize(rows, s, th, per_vehicle=True)
            name = f"live way: 2 agree, digits >= {th:g}" if th else STRATEGY_TEXT[s]
            p(f"   {name:<40}{pct(sm['correct'], sm['readable']):>9}{sm['wrong']:>8.1f}"
              f"{pct(sm['wrong'], sm['readable']):>9}{pct(sm['no_read'], sm['readable']):>9}")
        p("")
    for s in [x for x in ("best", "2agree") if x in strategies]:
        p(f"2. Dropping low-confidence readings ({STRATEGY_TEXT[s]})")
        p(f"   {'threshold':>9}{'correct':>9}{'WRONG':>7}{'wrong of given':>16}{'upper 95%':>11}"
          f"{'unreadable':>12}{'not-a-plate':>13}")
        for th in THRESHOLDS:
            t, tu, tn = evaluate(readable, s, th), evaluate(unreadable, s, th), evaluate(not_plate, s, th)
            given = t["correct"] + t["wrong"]
            p(f"   {th:>9.2f}{pct(t['correct'], len(readable)):>9}{t['wrong']:>7}{pct(t['wrong'], given):>16}"
              f"{100 * wilson_upper(t['wrong'], given):>10.1f}%{tu['risk']:>12}{tn['risk']:>13}")
        p("")
    p("3. By plate width (most confident of 3, no threshold), plates people read")
    p(f"   {'width px':<10}{'plates':>7}{'correct':>9}{'WRONG':>8}{'no read':>9}   also: people could not read")
    for b, name in enumerate(BIN_TEXT):
        rs = [r for r in readable if width_bin(r["width"]) - 1 == b]
        us = [r for r in unreadable if width_bin(r["width"]) - 1 == b]
        t = evaluate(rs, "best")
        p(f"   {name:<10}{len(rs):>7}{pct(t['correct'], len(rs)):>9}{t['wrong']:>8}{pct(t['none'], len(rs)):>9}"
          f"   {len(us)}")
    p("")
    p("4. The rest of the plate, when the number was right (most confident of 3)")
    agree, seen = Counter(), Counter()
    for r in readable:
        read = choose(r["reads"], "best")
        if read is None or read["digits"] != r["label"]["digits"]:
            continue
        for field, same in head_matches(r["label"], read).items():
            seen[field] += 1
            agree[field] += same
    for field in ("district", "metro", "letter"):
        p(f"   {field:<9} right on {agree[field]:>4} of {seen[field]:<4} {pct(agree[field], seen[field])}"
          "   (only plates where the person could tell)")
    p("")
    wrong = Counter()
    for r in readable:
        read = choose(r["reads"], "best")
        if read is not None and read["digits"] != r["label"]["digits"]:
            wrong[sum(a != b for a, b in zip(read["digits"], r["label"]["digits"]))] += 1
    if wrong:
        p("5. Wrong numbers (most confident of 3): digits that differ  "
          + ", ".join(f"{k}: {v}" for k, v in sorted(wrong.items())))
    return "\n".join(out)


def read_images(reader, images):
    """{kind: parse() result} for {kind: image path}; `reader` is an ocr_v4.PlateOCRv4 (or anything with
    read_detail(image_bgr))."""
    import cv2

    reads = {}
    for kind, path in images.items():
        img = cv2.imread(str(path))
        if img is not None:
            reads[kind] = reader.read_detail(img)
    return reads
