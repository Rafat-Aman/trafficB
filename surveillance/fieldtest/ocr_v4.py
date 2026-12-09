"""The team's own Bangla plate OCR as a reader for the plates stage.

    tools/field_test.py stage plates --out CACHE --opt ocr=surveillance.fieldtest.ocr_v4:PlateOCRv4

The model (`models/bd_plate_ocr_v4_best.pt`, handed over by the team on 2026-11-17 as `bd_plate_ocr_v4_best.zip`,
which is an Ultralytics checkpoint under another file name) is a YOLO11 detector trained at 320 px that finds every
symbol on a plate as one box: the ten digits, 32 vehicle-class letters (Ga, Kha, Cha, ...), the word "Metro" and the
64 district names. This module only turns those boxes into the project's plate text, e.g. "DHAKA METRO-GA 36-7782".

The project's rule stands: an unreadable plate is acceptable, a wrong number is not. So `read` returns a text only
when exactly six digits were found; a plate with five or seven digit boxes is reported as unread, with the
confidence of its weakest digit so the caller can still rank it. Nothing here was tuned on the field-test footage.
"""

import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "models" / "bd_plate_ocr_v4_best.pt"
IMGSZ = 320          # the size the model was trained at
CONF = 0.25          # detector floor; the plates stage applies its own threshold to the returned confidence
IOU = 0.5            # class-agnostic: two different symbols cannot sit on the same spot
MIN_HEIGHT = 64      # crops lower than this are enlarged first, so a digit is not just a few pixels for the detector
ROW_GAP = 0.6        # digit centres further apart vertically than this share of a digit's height are two rows

LETTERS = {"A", "Ba", "Bha", "Cha", "Chha", "Da", "DA", "Dha", "DHA", "E", "Ga", "Gha", "Ha", "I", "Ja", "Jha", "Ka",
           "Kha", "La", "Ma", "Na", "Pa", "Pha", "Ra", "Sa", "Sha", "Ta", "TA", "Tha", "THA", "U", "Ya"}
METRO = "Metro"


def kind(name):
    """'digit', 'letter', 'metro' or 'district' for one of the model's class names."""
    if name.isdigit():
        return "digit"
    if name == METRO:
        return "metro"
    return "letter" if name in LETTERS else "district"


def reading_order(digits):
    """Digit detections [(name, conf, x1, y1, x2, y2)] in reading order: left to right, upper row first when the
    digits sit on two rows (rare)."""
    if not digits:
        return []
    yc = np.array([(d[3] + d[5]) / 2 for d in digits])
    h = float(np.median([d[5] - d[3] for d in digits]))
    if yc.max() - yc.min() > ROW_GAP * h:
        cut = (yc.max() + yc.min()) / 2
        return sorted(digits, key=lambda d: ((d[3] + d[5]) / 2 > cut, d[2]))
    return sorted(digits, key=lambda d: d[2])


def parse(dets):
    """dets: [(name, conf, x1, y1, x2, y2)] on one plate image. Returns a dict with the assembled text and what it
    rests on: digits (reading order), district, metro, letter, confidence (weakest digit), ok (six digits), why."""
    by = {"digit": [], "letter": [], "metro": [], "district": []}
    for d in dets:
        by[kind(d[0])].append(d)
    digits = reading_order(by["digit"])
    best = lambda ds: max(ds, key=lambda d: d[1]) if ds else None
    district, letter, metro = best(by["district"]), best(by["letter"]), best(by["metro"])
    num = "".join(d[0] for d in digits)
    ok = len(num) == 6
    head = (district[0].upper() if district else "?") + (" METRO" if metro else "") + "-" + (letter[0].upper() if letter else "?")
    text = f"{head} {num[:2]}-{num[2:]}" if ok else None
    why = "" if ok else ("no digits found" if not num else f"{len(num)} digits found, a plate has six")
    return {"text": text, "digits": num, "district": district[0] if district else None, "metro": bool(metro),
            "letter": letter[0] if letter else None, "confidence": round(min((d[1] for d in digits), default=0.0), 3),
            "head_confidence": round(min((d[1] for d in (district, letter) if d), default=0.0), 3),
            "ok": ok, "why": why}


class PlateOCRv4:
    """read(image_bgr) -> (text or None, confidence): the interface the plates stage expects from opts["ocr"]."""

    label = "bd_plate_ocr_v4_best (the team's own character model, YOLO11, 107 classes)"

    def __init__(self, weights=None, device=None):
        self.weights, self.device = Path(weights or WEIGHTS), device
        self.model, self.lock = None, threading.Lock()

    def _load(self):
        if self.model is None:
            if not self.weights.exists():
                raise FileNotFoundError(f"{self.weights} is missing (copy bd_plate_ocr_v4_best.zip there as .pt)")
            from ultralytics import YOLO
            self.model = YOLO(str(self.weights), task="detect")
        return self.model

    def detect(self, image_bgr, conf=CONF):
        """[(name, conf, x1, y1, x2, y2)] in the pixels of the image given. A lower `conf` floor is for building
        training labels (finding every symbol's box), never for reading plates."""
        img = np.ascontiguousarray(image_bgr)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        s = 1.0
        if img.shape[0] < MIN_HEIGHT:
            s = MIN_HEIGHT / img.shape[0]
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        with self.lock:
            model = self._load()
            kw = {"device": self.device} if self.device is not None else {}
            r = model.predict(img, imgsz=IMGSZ, conf=conf, iou=IOU, agnostic_nms=True, verbose=False, **kw)[0]
        names = model.names
        return [(names[int(k)], float(c), *(float(v) / s for v in b)) for k, c, b in
                zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]

    def read_detail(self, image_bgr):
        return parse(self.detect(image_bgr))

    def read(self, image_bgr):
        p = self.read_detail(image_bgr)
        return p["text"], p["confidence"]
