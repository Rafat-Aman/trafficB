"""YOLO detection + multi-object tracking, using the fastest backend this Mac has.

On Apple Silicon the PyTorch checkpoint is exported once to CoreML (runs on the Neural Engine): on an M5 that is
~90 FPS at 640 px versus ~66 FPS on the GPU (MPS), with the same detections (99.6% of boxes match at IoU 0.7).
The export is cached in models/. If it fails, the GPU (MPS) is used, then the CPU.

On an x86 CPU server `backend="onnx"` exports the checkpoint once to ONNX (models/<name>_<imgsz>.onnx; add
`models/bd_vehicles_*.onnx` to .gitignore) and runs it with ONNX Runtime. It is opt-in: `backend="auto"` keeps PyTorch on
CPU/CUDA until docs/CAPACITY.md shows the ONNX boxes agree with PyTorch's and it is faster.
"""

import os
import platform
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vehicle_tracker import build_tracker_cfg, select_classes  # noqa: E402

MODELS_DIR = ROOT / "models"


def pick_device(requested=None):
    import torch
    if requested:
        return requested
    if torch.cuda.is_available():
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def coreml_model(pt_path, imgsz, log=print):
    """Path of a CoreML export of `pt_path` at `imgsz` (exported on first use), or None if not possible."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / f"{Path(pt_path).stem}_{imgsz}.mlpackage"
    if out.exists():
        return out
    try:
        log(f"Exporting {Path(pt_path).name} to CoreML at {imgsz}px (one time, ~15 s)...")
        exported = Path(YOLO(str(pt_path)).export(format="coreml", imgsz=imgsz, nms=False, half=True,
                                                  verbose=False))
        exported.rename(out)
        return out
    except Exception as e:  # coremltools missing or unsupported layer
        log(f"CoreML export failed ({e}); using PyTorch instead.")
        return None


def onnx_model(pt_path, imgsz, log=print):
    """Path of an ONNX export of `pt_path` at `imgsz` (exported on first use, ~10 s), or None if not possible.
    Fixed input size, FP32, NMS left to Ultralytics so the tracker sees the same candidate boxes as with PyTorch."""
    out = MODELS_DIR / f"{Path(pt_path).stem}_{imgsz}.onnx"
    if out.exists():
        return out
    try:
        import onnxruntime  # noqa: F401  (fail here, not later, if the runtime is missing)
        MODELS_DIR.mkdir(exist_ok=True)
        log(f"Exporting {Path(pt_path).name} to ONNX at {imgsz}px (one time)...")
        exported = Path(YOLO(str(pt_path)).export(format="onnx", imgsz=imgsz, dynamic=False,
                                                  simplify=False, verbose=False))
        exported.replace(out)
        return out
    except Exception as e:  # onnx / onnxruntime missing or an unsupported layer
        log(f"ONNX export failed ({e}); using PyTorch instead.")
        return None


class Detector:
    def __init__(self, model_path="bd_vehicles_best.pt", imgsz=640, backend="auto", device=None,
                 tracker="bytetrack", conf=None, track_buffer_sec=2.0, fps=30.0, reid=False,
                 classes=None, exclude=None, log=print):
        model_path = Path(model_path)
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        self.imgsz = imgsz
        self.kw = {}
        weights = model_path
        self.backend = "pytorch"
        if backend in ("auto", "coreml") and model_path.suffix == ".pt":
            ml = coreml_model(model_path, imgsz, log)
            if ml is not None:
                weights, self.backend = ml, "coreml"
        if backend == "onnx" and model_path.suffix == ".pt":
            ox = onnx_model(model_path, imgsz, log)
            if ox is not None:
                weights, self.backend = ox, "onnx"
        if model_path.suffix == ".onnx":
            self.backend = "onnx"
        if model_path.suffix == ".mlpackage":
            self.backend = "coreml"
        if self.backend == "pytorch":
            self.device = pick_device(device)
            self.kw["device"] = self.device
            # DETECTOR_FP32=1 keeps full precision on a CUDA card. Needed on GTX 16-series (the team laptop's GTX
            # 1650): half precision there returns NO boxes at all and is 4x slower (measured 2026-12-11).
            if self.device not in ("cpu", "mps") and os.environ.get("DETECTOR_FP32") != "1":
                self.kw["half"] = True
        elif self.backend == "onnx":
            self.device = "cpu"      # ONNX Runtime CPU provider
        else:
            self.device = "ane"
        self.model = YOLO(str(weights), task="detect")
        self.names = self.model.names
        self.class_ids = select_classes(self.names, classes, exclude)
        self.tracker_cfg = build_tracker_cfg(tracker, conf, fps, track_buffer_sec, reid)
        log(f"Detector: {Path(weights).name} on {self.backend.upper()} ({self.device}), {imgsz}px, "
            f"tracker {tracker}")

    def track(self, image):
        """[(x1, y1, x2, y2), track_id, class_name] for every tracked box in `image`. Box edges keep the model's
        sub-pixel precision: far away one pixel is half a metre of road."""
        r = self.model.track(image, persist=True, tracker=self.tracker_cfg, classes=self.class_ids, conf=0.1,
                             imgsz=self.imgsz, agnostic_nms=True, verbose=False, **self.kw)[0]
        b = r.boxes
        if b.id is None:
            return []
        return [(tuple(round(v, 2) for v in xyxy), tid, self.names[c]) for xyxy, tid, c in
                zip(b.xyxy.tolist(), b.id.int().tolist(), b.cls.int().tolist())]

    def close(self):
        Path(self.tracker_cfg).unlink(missing_ok=True)


def square(crop, fill=114):
    """The crop centred on a grey square (letterbox). Ultralytics classifiers resize the SHORT side to imgsz and then
    centre-crop a square, so a tall motorbike crop (about 2.5 x as tall as wide) lost its top and bottom: the riders'
    heads were never seen (found 2026-12-13; on 20261127_163642 and the Kuril clip, padding is what lets the classifier
    see bare heads from behind). Padding keeps the whole crop."""
    h, w = crop.shape[:2]
    if h == w:
        return crop
    n = max(h, w)
    out = np.full((n, n) + crop.shape[2:], fill, crop.dtype)
    y, x = (n - h) // 2, (n - w) // 2
    out[y:y + h, x:x + w] = crop
    return out


PERSON_MODEL = "person_det.pt"   # COCO YOLOv8n: finds the people sitting on a motorbike (violations/helmet.rider_box)
PERSON_IMGSZ = 320


class HelmetDetector:
    """Callable for the V6 rule: motorbike crop -> probability that someone on it has no helmet. If models/person_det.pt
    is there (or person_path is given) it also finds people in an image (persons / persons_batch), so the rule can crop
    the bike together with its riders; person_path=False turns that off."""

    def __init__(self, model_path, imgsz=224, person_path=None):
        model_path = Path(model_path)
        self.model = YOLO(str(model_path), task="classify")
        self.imgsz = imgsz
        self.bare = next(i for i, n in self.model.names.items() if "no" in n.lower())
        self.kw = {} if model_path.suffix == ".mlpackage" else {"device": pick_device()}
        if person_path is None:
            person_path = MODELS_DIR / PERSON_MODEL
        self.person_model = None
        if person_path and Path(person_path).exists():
            self.person_model = YOLO(str(person_path), task="detect")
            self.person_cls = next(i for i, n in self.person_model.names.items() if n == "person")
        if self.person_model is None:
            self.persons = None   # the rule then uses its fixed crop

    def __call__(self, crop):
        r = self.model.predict(square(crop), imgsz=self.imgsz, verbose=False, **self.kw)[0]
        return float(r.probs.data[self.bare])

    def persons_batch(self, imgs, conf=0.2):
        """[[(x1, y1, x2, y2, conf), ...] per image]: the people the person model finds, in each image's pixels."""
        out = []
        for i in range(0, len(imgs), 32):
            for r in self.person_model.predict(imgs[i:i + 32], imgsz=PERSON_IMGSZ, classes=[self.person_cls], conf=conf,
                                               verbose=False, **self.kw):
                out.append([(*map(float, b), float(c)) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())])
        return out

    def persons(self, img):
        return self.persons_batch([img])[0]


def find_helmet_model():
    """The installed helmet classifier (CoreML export preferred), or None."""
    for name in ("helmet_cls.mlpackage", "helmet_cls.pt"):
        if (MODELS_DIR / name).exists():
            return MODELS_DIR / name
    return None
