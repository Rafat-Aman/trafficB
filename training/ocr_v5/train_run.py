"""One training run of the plate OCR v5, fine-tuned from the team model v4 (docs/OCR_V5.md).

    python train_run.py --data DATA/data.yaml --weights bd_plate_ocr_v4_best.pt --name A_sharp --device 0
    python train_run.py --data DATA/data.yaml --weights bd_plate_ocr_v4_best.pt --name B_blur --blur --device 0

Runs A and B are identical except for --blur, so any difference between them comes from the blur. The settings
follow v4's own training (taken from its checkpoint) except: half the learning rate and a gentle warm-up (we
fine-tune a working model; we don't want to shake it), a fixed number of epochs instead of a time limit, and a
checkpoint every 5 epochs for pick.py to score on whole plates.

Lives in training/ocr_v5/ and is copied into the Kaggle bundle's code/ folder next to plate_degrade.py.
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1]))          # the repo root, when run from training/ocr_v5/
try:
    import plate_degrade                             # in the bundle
except ImportError:
    from surveillance.fieldtest import plate_degrade  # in the repo

TRAIN_ARGS = dict(
    imgsz=320, batch=64, optimizer="SGD", lr0=0.001, lrf=0.1, cos_lr=True, momentum=0.9, weight_decay=0.0005,
    warmup_epochs=1.0, warmup_bias_lr=0.001,
    mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0, close_mosaic=0,
    fliplr=0.0, flipud=0.0,                         # text must never be mirrored
    degrees=3.0, translate=0.08, scale=0.25, shear=2.0, perspective=0.0005,
    hsv_h=0.02, hsv_s=0.5, hsv_v=0.4,
    patience=0, seed=0, deterministic=True, save_period=5, plots=False, amp=True,
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True, help="the model to start from (v4)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--blur", action="store_true", help="camera-like degradation (plate_degrade) while training")
    ap.add_argument("--p-unreadable", type=float, default=0.05,
                    help="with --blur: share of pictures made unreadable with all labels removed")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--freeze", type=int, default=0, help="freeze the first N layers (11 = the whole backbone)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    params = None
    if a.blur:
        params = plate_degrade.Params(p_unreadable=a.p_unreadable)
        plate_degrade.install(params)
    from ultralytics import YOLO

    kw = dict(TRAIN_ARGS, data=a.data, epochs=a.epochs, batch=a.batch, device=a.device, workers=a.workers,
              project=a.project, name=a.name, exist_ok=True)
    if a.freeze:
        kw["freeze"] = a.freeze
    run_dir = Path(a.project) / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps({
        "name": a.name, "started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "weights": a.weights,
        "blur": params.as_dict() if params else None, "train_args": {k: v for k, v in kw.items()}},
        indent=1, default=str))
    YOLO(a.weights).train(**kw)


if __name__ == "__main__":
    main()
