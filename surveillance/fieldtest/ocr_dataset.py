"""Building the plate OCR's next training set (v5): people's plate labels plus public plate datasets, in YOLO
format with the team model's 107 classes in the team model's order (so v5 is fine-tuned from v4 without touching its
output layer). Command line: tools/build_ocr_dataset.py. Background: docs/sessions/2026-11-27_*.md, section 3.

Our own plates (Dataset02, labelled on the labelling page): a person typed the reading, the team model v4 says
where each symbol is. `map_label` puts the person's digits onto v4's six digit boxes (in reading order) and the
person's district, Metro and letter onto v4's boxes for them. A symbol the person could not read ("Can't tell") is
painted over, so the model is never taught that a real symbol is background. A plate whose boxes don't fit (v4 found
5 or 7 digits, a known symbol has no box) is listed in rejects.jsonl to be boxed by hand later; it is never guessed.
"Can't read" and "Not a plate" pictures become pictures with no labels (the model should read nothing there).

Public datasets with character boxes (YOLO format, e.g. BLPD): their class names are mapped onto ours (a letter
must match exactly; districts may differ in spelling, see ALIASES), checked against v4 (`audit`), cropped to the
plate, and de-duplicated. Their own test split becomes a "check" set (clear plates, never trained on) to catch the
new model forgetting what v4 could read.

The test road is never used here: building refuses any test-split plate.
"""

import json
import math
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

try:                                        # in the repo
    from surveillance.fieldtest import ocr_v4
except ImportError:                         # copied flat next to ocr_v4.py
    import ocr_v4

KINDS = ("raw", "fused", "final")
FLOORS = (0.25, 0.15, 0.08)        # detection floors tried in turn until exactly six digit boxes appear
MASK_PAD = 2                       # px around a box painted over
METRO_SURE = 0.8                   # v4 is this sure of a Metro box the person said isn't there: skip the picture
DIGIT_H_RATIO = (0.6, 1.6)         # a digit box's height relative to the median digit height
DIGIT_OVERLAP = 0.3                # neighbouring digit boxes overlapping more than this (IoU) can't both be digits
# Public plates whose digits are taller than this (height / width, median of the six) are widened to a ratio drawn
# from DIGIT_HW_TARGET, as our cameras see plates (Dataset02: p10 1.31, median 1.48, p90 1.76). BLPD's pictures were
# stretched to 640x640 squares: median 1.91 (2026-11-28).
DIGIT_HW_MAX = 1.7
DIGIT_HW_TARGET = (1.35, 1.75)

# Per public dataset: their class name -> ours, where theirs differs. Checked before an exact match, because a name
# can exist in both with different meanings.
# BLPD: "Chatto" and "Raj" are the short forms on metro plates (চট্ট মেট্রো, রাজ মেট্রো); "Nowabganj" is
# Chapainawabganj's old name. BLPD's "Dha" is ঢ (its letter sheet, 2026-11-28), which v4 calls "DHA" (v4's "Dha" is
# ধ); BLPD's other look-alike letters already use v4's names (Ta ট, Da ড, DA দ, Tha থ, THA ঠ).
ALIASES = {
    "blpd": {"Bagura": "Bogura", "Barisal": "Barishal", "Chatto": "Chattogram", "Khagrachari": "Khagrachhari",
             "Kustia": "Kushtia", "Nowabganj": "Chapainawabganj", "Raj": "Rajshahi", "Dha": "DHA"},
}


class BuildError(Exception):
    pass


# ------------------------------------------------------------------ boxes

def iou(a, b):
    """IoU of two (x1, y1, x2, y2) boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def plausible_digits(digits):
    """Six digit detections in reading order: similar heights and no two neighbours on top of each other."""
    hs = [d[5] - d[3] for d in digits]
    med = float(np.median(hs))
    if med <= 0 or any(not (DIGIT_H_RATIO[0] * med <= h <= DIGIT_H_RATIO[1] * med) for h in hs):
        return False
    return all(iou(a[2:6], b[2:6]) <= DIGIT_OVERLAP for a, b in zip(digits, digits[1:]))


def map_label(dets, label, floors=FLOORS):
    """Put a person's reading onto v4's boxes.

    dets: [(name, conf, x1, y1, x2, y2)] from v4 at the lowest floor; label: {"digits", "district", "metro",
    "letter"} as saved by the labelling page. Returns (boxes, masks, why): boxes [(class name, x1, y1, x2, y2)] to
    train on, masks [(x1, y1, x2, y2)] to paint over, and why = None, or the reason the picture can't be used."""
    digits = []
    for floor in floors:
        digits = [d for d in dets if d[1] >= floor and ocr_v4.kind(d[0]) == "digit"]
        if len(digits) == 6:
            break
    if len(digits) != 6:
        return None, None, f"{len(digits)} digit boxes"
    digits = ocr_v4.reading_order(digits)
    if not plausible_digits(digits):
        return None, None, "digit boxes don't line up"
    text = str(label.get("digits") or "")
    if not re.fullmatch(r"\d{6}", text):
        return None, None, "no six-digit reading"
    boxes = [(text[i], *map(float, d[2:6])) for i, d in enumerate(digits)]
    masks = []
    low = [d for d in dets if d[1] >= floors[-1]]
    best = lambda kind: max((d for d in low if ocr_v4.kind(d[0]) == kind), key=lambda d: d[1], default=None)

    district, letter, metro = best("district"), best("letter"), best("metro")
    for want, det, what in ((label.get("district"), district, "district"), (label.get("letter"), letter, "letter")):
        if want not in (None, "", "?"):
            if det is None:
                return None, None, f"no {what} box"
            boxes.append((want, *map(float, det[2:6])))
        elif det is not None:
            masks.append(tuple(map(float, det[2:6])))
    m = label.get("metro")
    if m == "yes":
        if metro is None:
            return None, None, "no Metro box"
        boxes.append((ocr_v4.METRO, *map(float, metro[2:6])))
    elif m == "no":
        if metro is not None and metro[1] >= METRO_SURE:
            return None, None, "person said no Metro, v4 is sure there is"
    elif metro is not None:
        masks.append(tuple(map(float, metro[2:6])))
    return boxes, masks, None


def paint_over(img, masks, pad=MASK_PAD):
    """Inpaint the given boxes so a symbol nobody could read is not shown as unlabelled background."""
    if not masks:
        return img
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in masks:
        mask[max(0, int(y1) - pad):min(h, int(math.ceil(y2)) + pad),
             max(0, int(x1) - pad):min(w, int(math.ceil(x2)) + pad)] = 255
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)


def yolo_lines(boxes, w, h, index):
    """'cls cx cy bw bh' lines (normalised, clipped to the picture) for [(class name, x1, y1, x2, y2)]."""
    out = []
    for name, x1, y1, x2, y2 in boxes:
        x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
        y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
        if x2 - x1 < 1 or y2 - y1 < 1:
            raise BuildError(f"empty box for {name}")
        out.append(f"{index[name]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} "
                   f"{(y2 - y1) / h:.6f}")
    return out


def plate_from_boxes(boxes):
    """A label dict like the labelling page's, read off character boxes [(class name, x1, y1, x2, y2)]."""
    digits = ocr_v4.reading_order([(n, 1.0, *b) for n, *b in boxes if ocr_v4.kind(n) == "digit"])
    pick = lambda kind: next((n for n, *_ in boxes if ocr_v4.kind(n) == kind), None)
    return {"status": "ok", "digits": "".join(d[0] for d in digits), "district": pick("district") or "?",
            "metro": "yes" if pick("metro") else "no", "letter": pick("letter") or "?"}


# ------------------------------------------------------------------ duplicates

def dhash(img):
    """64-bit difference hash of a picture (near-identical pictures differ in a few bits)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


class NearDuplicates:
    """Finds pictures within `dist` bits of one already seen. Four 16-bit chunks: two hashes within 3 bits share
    at least one chunk exactly, so only pictures sharing a chunk are compared."""

    def __init__(self, dist=3):
        if dist > 3:
            raise ValueError("chunk lookup finds every match only up to 3 bits")
        self.dist = dist
        self.buckets = [defaultdict(list) for _ in range(4)]

    def seen(self, h, key=None):
        """The key of an earlier near-duplicate, or None (and then remembers this one under `key`)."""
        chunks = [(h >> (16 * i)) & 0xFFFF for i in range(4)]
        for i, c in enumerate(chunks):
            for other, okey in self.buckets[i].get(c, ()):
                if bin(h ^ other).count("1") <= self.dist:
                    return okey
        for i, c in enumerate(chunks):
            self.buckets[i][c].append((h, key))
        return None


# ------------------------------------------------------------------ samples

@dataclass
class Sample:
    sid: str                 # file stem, unique in the dataset
    split: str               # train / val / check
    source: str              # "own" or a public dataset's name
    path: object             # the picture on disk
    boxes: list              # [(class name, x1, y1, x2, y2)] in the final picture; empty = "nothing to read here"
    meta: dict = field(default_factory=dict)
    rect: tuple = None       # crop (x1, y1, x2, y2) applied when loading
    masks: list = field(default_factory=list)   # boxes painted over after cropping
    xscale: float = 1.0      # widen the cropped picture by this factor (boxes are already widened)

    def load(self):
        """The finished picture (read, cropped, widened, painted over). Only held in memory while written."""
        img = cv2.imread(str(self.path))
        if img is None:
            raise BuildError(f"can't read {self.path}")
        if self.rect:
            x1, y1, x2, y2 = self.rect
            img = img[y1:y2, x1:x2]
        if abs(self.xscale - 1.0) > 1e-6:
            img = cv2.resize(img, (max(1, round(img.shape[1] * self.xscale)), img.shape[0]),
                             interpolation=cv2.INTER_CUBIC)
        return paint_over(img, self.masks)


def safe_id(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)[:120]


def own_samples(items, store, reader, split_map=None, kinds=KINDS, negatives=True, rejects=None):
    """Training/validation pictures from labelled Dataset02 plates. items: {iid: labelling.Item}; store: a
    LabelStore; split_map: labelling split -> dataset split (default train->train, val->val). The test road is
    refused. rejects, if given, collects {"id", "kind", "why"} for plates that need boxes drawn by hand."""
    split_map = split_map or {"train": "train", "val": "val"}
    if "test" in split_map:
        raise BuildError("the test road is the final exam and is never put in a training set")
    for iid, it in sorted(items.items()):
        lab = store.get(iid)
        if lab is None or it.split not in split_map:
            continue
        if it.split == "test" or lab.get("split") == "test":
            raise BuildError(f"{iid} belongs to the test road")
        split = split_map[it.split]
        base = {"plate": iid, "road": it.video, "width": round(it.width, 1), "vehicle": it.cls,
                "status": lab["status"], "labelled_split": it.split}
        if lab["status"] in ("unreadable", "not_plate"):
            if negatives:
                yield Sample(safe_id(f"own_{iid}_raw"), split, "own", it.images["raw"], [], {**base, "kind": "raw"})
            continue
        for kind in kinds:
            path = it.images.get(kind)
            img = cv2.imread(str(path)) if path else None
            if img is None:
                continue
            boxes, masks, why = map_label(reader.detect(img, conf=FLOORS[-1]), lab)
            if why:
                if rejects is not None:
                    rejects.append({"id": iid, "kind": kind, "split": it.split, "why": why})
                continue
            yield Sample(safe_id(f"own_{iid}_{kind}"), split, "own", path, boxes,
                         {**base, "kind": kind, "text": lab.get("text"), "painted_over": len(masks)}, masks=masks)


def eval_plates(items, store, splits=("val",)):
    """Plate records for scoring whole readings (ocr_eval): every labelled plate of `splits`, all statuses."""
    if "test" in splits:
        raise BuildError("the test road is scored on the laptop only, once, with tools/eval_plate_ocr.py")
    for iid, it in sorted(items.items()):
        lab = store.get(iid)
        if lab is None or it.split not in splits:
            continue
        yield {"id": iid, "width": round(it.width, 1), "vehicle": it.cls,
               "label": {k: lab.get(k) for k in ("status", "digits", "district", "metro", "letter", "text")},
               "images": dict(it.images)}


# ------------------------------------------------------------------ public datasets

def map_names(theirs, ours, aliases=None):
    """{their class name: our class name}. `aliases` (the dataset's entry in ALIASES) comes first; otherwise
    digits, letters and Metro must match exactly (case matters: Ta and TA are different letters), and district names
    may differ in case/punctuation."""
    ours = list(ours)
    aliases = aliases or {}
    norm = lambda s: re.sub(r"[^a-z]", "", s.lower())
    districts = {norm(o): o for o in ours if ocr_v4.kind(o) == "district"}
    out, unknown = {}, []
    for t in theirs:
        if t in aliases:
            if aliases[t] not in ours:
                raise BuildError(f"alias {t!r} -> {aliases[t]!r}: not a class of the model")
            out[t] = aliases[t]
        elif t in ours:
            out[t] = t
        elif norm(t) in districts and ocr_v4.kind(t) == "district":
            out[t] = districts[norm(t)]
        else:
            unknown.append(t)
    if unknown:
        raise BuildError(f"class names with no match among the model's: {unknown} (add them to ALIASES)")
    return out


def read_yolo_names(path):
    """Class names from an Ultralytics data.yaml (list or {index: name}) or a classes.txt (one name per line)."""
    path = Path(path)
    if path.suffix.lower() == ".txt":
        return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    import yaml

    names = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    return [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)


def read_split_csv(path):
    """{picture file stem: split} from a plates.csv with 'key' and 'split' columns (the team's own dataset)."""
    import csv

    with open(path, encoding="utf-8-sig", newline="") as f:
        return {row["key"]: row["split"] for row in csv.DictReader(f) if row.get("key") and row.get("split")}


def yolo_items(root):
    """(subset, image path, label path) for every picture under root with a YOLO .txt beside it in a parallel
    labels/ folder. subset = the folder above images/ (train, valid, test, ...)."""
    root = Path(root)
    for img in sorted(root.rglob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp") or "images" not in img.parts:
            continue
        parts = list(img.parts)
        i = len(parts) - 1 - parts[::-1].index("images")
        lab = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        subset = parts[i - 1] if i > 0 else ""
        yield subset, img, lab


def read_yolo_boxes(label_path, w, h, their_names):
    """[(their class name, x1, y1, x2, y2)] in pixels; raises BuildError on a malformed line."""
    out = []
    if not Path(label_path).exists():
        return out
    for n, line in enumerate(Path(label_path).read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise BuildError(f"{label_path}:{n} is not a box (polygon or bad line)")
        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
        if not 0 <= c < len(their_names):
            raise BuildError(f"{label_path}:{n} class {c} out of range")
        out.append((their_names[c], (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def widen_factor(boxes, key):
    """How much to widen a public plate picture whose digits look stretched tall (1.0 = leave it). The target ratio
    is drawn per picture from DIGIT_HW_TARGET, deterministically from `key`."""
    hw = sorted((b[4] - b[2]) / (b[3] - b[1]) for b in boxes if ocr_v4.kind(b[0]) == "digit" and b[3] > b[1])
    if not hw:
        return 1.0
    med = hw[len(hw) // 2]
    if med <= DIGIT_HW_MAX:
        return 1.0
    lo, hi = DIGIT_HW_TARGET
    target = lo + (hi - lo) * (zlib.crc32(key.encode()) / 2 ** 32)
    return min(1.8, med / target)


def crop_to_plate(img, boxes, pad_x=0.08, pad_y=0.15):
    """Crop to the symbols' union plus a margin (as the plate detector's crops are); boxes are shifted along."""
    h, w = img.shape[:2]
    x1 = min(b[1] for b in boxes); y1 = min(b[2] for b in boxes)
    x2 = max(b[3] for b in boxes); y2 = max(b[4] for b in boxes)
    px, py = pad_x * (x2 - x1), pad_y * (y2 - y1)
    cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    cx2, cy2 = min(w, int(math.ceil(x2 + px))), min(h, int(math.ceil(y2 + py)))
    return (img[cy1:cy2, cx1:cx2], [(n, a - cx1, b - cy1, c - cx1, d - cy1) for n, a, b, c, d in boxes],
            (cx1, cy1, cx2, cy2))


@dataclass
class AuditRow:
    gt: Counter = field(default_factory=Counter)          # their (mapped) class -> boxes
    agree: Counter = field(default_factory=Counter)       # ... where v4 says the same class
    other: dict = field(default_factory=lambda: defaultdict(Counter))   # ... v4's other answers


def audit_picture(boxes, dets, row=None, iou_min=0.5, sure=0.5):
    """Compare a picture's boxes (mapped class names) with v4's detections. Returns (located, agreed, unlabelled):
    boxes v4 put any box on, boxes where v4 says the same class, and v4 symbols (conf >= sure) on no box at all."""
    located = agreed = 0
    for name, *b in boxes:
        match = max(dets, key=lambda d: iou(b, d[2:6]), default=None)
        if match is None or iou(b, match[2:6]) < iou_min:
            if row is not None:
                row.gt[name] += 1
                row.other[name]["(nothing)"] += 1
            continue
        located += 1
        agreed += match[0] == name
        if row is not None:
            row.gt[name] += 1
            if match[0] == name:
                row.agree[name] += 1
            else:
                row.other[name][match[0]] += 1
    unlabelled = sum(1 for d in dets if d[1] >= sure and all(iou(d[2:6], b[1:5]) < 0.3 for b in boxes))
    return located, agreed, unlabelled


def snap_to_v4(boxes, dets, iou_min=0.5, digit_min=0.4):
    """Take the class from the label and the box from v4, as for our own plates: each labelled box that overlaps a
    v4 box (any class; digits from IoU digit_min, other symbols from iou_min) is replaced by v4's box. Returns
    (boxes, misplaced): misplaced = digit boxes with no v4 box under them (the picture's labels are off)."""
    out, misplaced = [], 0
    for name, *b in boxes:
        best = max(dets, key=lambda d: iou(b, d[2:6]), default=None)
        score = iou(b, best[2:6]) if best is not None else 0.0
        digit = ocr_v4.kind(name) == "digit"
        if score >= (digit_min if digit else iou_min):
            out.append((name, *map(float, best[2:6])))
        else:
            out.append((name, *b))
            misplaced += digit
    return out, misplaced


def suspicious_classes(row, min_boxes=10):
    """Classes where, when v4 reads a box at all, it more often says one other class than this one: a different
    naming convention (their 'Dha' is our 'DHA') or systematic mislabelling. Boxes v4 finds nothing on don't count
    (v4 can be weak on a class without the labels being wrong). Each needs a look at its pictures before use."""
    out = {}
    for name, n in row.gt.items():
        if n < min_boxes:
            continue
        others = [(k, v) for k, v in row.other[name].most_common() if k != "(nothing)"]
        if others and others[0][1] > row.agree[name]:
            top, top_n = others[0]
            out[name] = {"boxes": n, "v4_agrees": round(row.agree[name] / n, 3), "v4_says": top,
                         "v4_says_share": round(top_n / n, 3)}
    return out


def audit_text(name, row, flagged, dropped):
    lines = [f"Audit of {name} against the team model v4 (IoU >= 0.5)", "",
             f"{'class':<18}{'boxes':>7}{'v4 agrees':>11}   v4 says otherwise (top 3)"]
    for cls, n in sorted(row.gt.items(), key=lambda kv: (-kv[1], kv[0])):
        top = ", ".join(f"{k} {v}" for k, v in row.other[cls].most_common(3))
        flag = "   <-- CHECK" if cls in flagged else ""
        lines.append(f"{cls:<18}{n:>7}{100 * row.agree[cls] / n:>10.1f}%   {top}{flag}")
    lines += ["", "Pictures left out: " + (", ".join(f"{k}: {v}" for k, v in dropped.most_common()) or "none")]
    return "\n".join(lines)


def public_samples(name, root, their_names, ours, reader, *, aliases=None, check_subsets=("test",),
                   accept=(), min_agree=0.2, max_per_plate=4, max_per_number=12, report=None, progress=None,
                   subset_of=None):
    """Pictures from a YOLO-format public dataset with character boxes. Returns Samples: split "train", or "check"
    for their test pictures (never trained on). Pictures are left out when: a box doesn't parse,
    v4 sees a confident symbol on no box (missing labels), v4 agrees with almost none of the boxes (mirrored or
    mislabelled; checked only with 5+ boxes), the picture uses a class flagged by the audit and not in `accept`
    (these go to report["held_back"]), the plate has no six digits, or it is a repeat: the same full plate text
    `max_per_plate` times or the same six digits `max_per_number` times (augmented copies, template plates)."""
    mapping = map_names(their_names, ours, ALIASES.get(name, {}) if aliases is None else aliases)
    row, dropped, per_plate, per_number = AuditRow(), Counter(), Counter(), Counter()
    held_back = []
    kept = []
    for n_seen, (subset, img_path, lab_path) in enumerate(yolo_items(root), 1):
        if subset_of is not None:                # the dataset's own split file decides (e.g. the team's plates.csv)
            subset = subset_of.get(img_path.stem)
            if subset is None:
                dropped["not in the split file"] += 1
                continue
        if progress and n_seen % 500 == 0:
            progress(n_seen)
        img = cv2.imread(str(img_path))
        if img is None:
            dropped["unreadable file"] += 1
            continue
        h, w = img.shape[:2]
        try:
            boxes = [(mapping[n], *b) for n, *b in read_yolo_boxes(lab_path, w, h, their_names)]
        except BuildError:
            dropped["bad label file"] += 1
            continue
        if not boxes:
            dropped["no boxes"] += 1
            continue
        crop, boxes, rect = crop_to_plate(img, boxes)
        dets = reader.detect(crop, conf=FLOORS[-1])
        located, agreed, unlabelled = audit_picture(boxes, dets, row)
        if unlabelled:
            dropped["v4 sees a symbol with no box"] += 1
            continue
        if len(boxes) >= 5 and agreed / len(boxes) < min_agree:
            dropped["v4 agrees with almost nothing"] += 1
            continue
        plate = plate_from_boxes(boxes)
        if len(plate["digits"]) != 6:
            dropped["not six digits"] += 1
            continue
        boxes, misplaced = snap_to_v4(boxes, dets)
        if misplaced:
            dropped["a digit box with no symbol under it"] += 1
            continue
        if len({tuple(b[1:]) for b in boxes}) < len(boxes):
            dropped["two labels snapped onto one symbol"] += 1
            continue
        kept.append((subset, img_path, rect, boxes, plate))
    flagged = {k: v for k, v in suspicious_classes(row).items() if k not in accept}
    if report is not None:
        report.update({"audit": audit_text(name, row, flagged, dropped), "flagged": flagged, "mapping": mapping})
    out = []
    for subset, img_path, rect, boxes, plate in kept:
        sid = safe_id(f"{name}_{subset}_{img_path.stem}")
        xs = widen_factor(boxes, sid)
        if xs != 1.0:
            boxes = [(n, x1 * xs, y1, x2 * xs, y2) for n, x1, y1, x2, y2 in boxes]
        meta = {"origin": str(img_path.relative_to(root)), "subset": subset, "digits": plate["digits"],
                "widened": round(xs, 3)}
        split = "check" if subset in check_subsets else "train"
        sample = Sample(sid, split, name, img_path, boxes, {**meta, "label": plate}, rect=rect, xscale=xs)
        if any(n in flagged for n, *_ in boxes):
            dropped["uses a class flagged by the audit"] += 1
            held_back.append(sample)
            continue
        text = (plate["district"], plate["metro"], plate["letter"], plate["digits"])
        if per_plate[text] >= max_per_plate:
            dropped["same plate seen too often"] += 1
            continue
        if per_number[plate["digits"]] >= max_per_number:
            dropped["same six digits seen too often"] += 1
            continue
        per_plate[text] += 1
        per_number[plate["digits"]] += 1
        out.append(sample)
    if report is not None:
        report["audit"] = audit_text(name, row, flagged, dropped)
        report["dropped"] = dict(dropped)
        report["held_back"] = held_back
    return out


# ------------------------------------------------------------------ writing

def write_dataset(out, samples, names, eval_sets=None, dup_dist=3, log=print):
    """Write YOLO folders (data/images|labels/{train,val}), check pictures (eval/check/), plate records for scoring
    (eval/<set>.jsonl with their pictures), manifest.jsonl and data.yaml. Near-duplicate pictures are kept once
    (training pictures first, so a check picture that copies a training one is dropped from the check set)."""
    out = Path(out)
    index = {n: i for i, n in enumerate(names)}
    dups, counts, manifest = NearDuplicates(dup_dist), Counter(), []
    order = {"train": 0, "val": 1, "check": 2}
    seen_digits = set()
    for s in sorted(samples, key=lambda s: order.get(s.split, 3)):
        try:
            image = s.load()
            h_, w_ = image.shape[:2]
            lines = yolo_lines(s.boxes, w_, h_, index)
        except BuildError as e:
            counts[f"{s.split}: left out ({e})"] += 1
            continue
        h = dhash(image)
        if s.source != "own":                 # own pictures of one plate (raw/fused/final) are meant to be alike
            if dups.seen(h, s.sid) is not None:
                counts[f"{s.split}: near-duplicate skipped"] += 1
                continue
        if s.split == "check":
            if s.meta.get("digits") in seen_digits:
                counts["check: number also in training, skipped"] += 1
                continue
            folder = out / "eval" / "check"
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{s.sid}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rec = {"id": s.sid, "source": s.source, "width": w_, "vehicle": "", "label": s.meta["label"],
                   "images": {"raw": f"check/{s.sid}.jpg"}}
            with open(out / "eval" / "check.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts["check"] += 1
            continue
        if s.source != "own" and s.meta.get("digits"):
            seen_digits.add(s.meta["digits"])
        img_dir, lab_dir = out / "data" / "images" / s.split, out / "data" / "labels" / s.split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        ext = ".png" if s.source == "own" else ".jpg"
        params = [] if ext == ".png" else [cv2.IMWRITE_JPEG_QUALITY, 95]
        cv2.imwrite(str(img_dir / f"{s.sid}{ext}"), image, params)
        (lab_dir / f"{s.sid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[f"{s.split}: {s.source}{'' if s.boxes else ' (nothing to read)'}"] += 1
        manifest.append({"file": f"{s.split}/{s.sid}{ext}", "split": s.split, "source": s.source,
                         "boxes": len(s.boxes), **{k: v for k, v in s.meta.items() if k != "label"}})
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    for set_name, plates in (eval_sets or {}).items():
        folder = out / "eval" / set_name
        folder.mkdir(parents=True, exist_ok=True)
        with open(out / "eval" / f"{set_name}.jsonl", "w", encoding="utf-8") as f:
            for p in plates:
                images = {}
                for kind, path in p["images"].items():
                    dst = folder / f"{safe_id(p['id'])}__{kind}{Path(path).suffix.lower()}"
                    dst.write_bytes(Path(path).read_bytes())
                    images[kind] = f"{set_name}/{dst.name}"
                f.write(json.dumps({**p, "images": images}, ensure_ascii=False) + "\n")
                counts[f"eval {set_name} plates"] += 1
    data = {"path": ".", "train": "images/train", "val": "images/val", "names": {i: n for i, n in enumerate(names)}}
    (out / "data").mkdir(parents=True, exist_ok=True)
    import yaml
    (out / "data" / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
                                            encoding="utf-8")
    for k, v in sorted(counts.items()):
        log(f"  {k}: {v}")
    return counts
