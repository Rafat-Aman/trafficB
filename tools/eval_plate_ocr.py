"""Score a plate OCR model against the hand-made labels (docs/LABELLING.md).

    .venv/bin/python tools/eval_plate_ocr.py                                   # v4 on the test road
    .venv/bin/python tools/eval_plate_ocr.py --model models/bd_plate_ocr_v5.pt --split val
    .venv/bin/python tools/eval_plate_ocr.py --rescore Dataset02/labels/eval/bd_plate_ocr_v4_best_test.json
    .venv/bin/python tools/eval_plate_ocr.py --rescore <file> --relabel     # after fixing labels: score again, save

The model reads every labelled plate's three pictures afresh (real frame, stacked, sharpened). It is scored by the
project's rule: an unreadable plate is acceptable, a wrong number is not (surveillance/fieldtest/ocr_eval.py).

- On plates a person read: correct (all six digits), WRONG (six digits, not these), or no read.
- On plates a person could not read, or that are not plates: any number the model gives can't be checked, so it
  is counted as a risk.
- Ways of choosing one reading per plate: each picture on its own; the most confident of the three; and "2 agree"
  (a number only when at least two pictures give the same six digits).
- Confidence sweep: what share of numbers come out, and how many are wrong, if readings below a threshold are
  dropped.

The test road is the final exam: score a new model on it once, after choosing it on the validation road.
Plate numbers identify vehicle owners, so the per-plate file goes under Dataset02/labels/eval/ (git-ignored). The
printed report only has counts.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import labelling as L  # noqa: E402
from surveillance.fieldtest import ocr_eval as E  # noqa: E402
from surveillance.fieldtest import ocr_v4  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=ocr_v4.WEIGHTS)
    ap.add_argument("--split", default="test", choices=L.SPLITS)
    ap.add_argument("--results", type=Path, default=L.RESULTS)
    ap.add_argument("--labels", type=Path, default=L.LABELS)
    ap.add_argument("--out", type=Path, help="per-plate JSON (default Dataset02/labels/eval/<model>_<split>.json)")
    ap.add_argument("--rescore", type=Path, help="print the report again from a saved per-plate JSON (no model run)")
    ap.add_argument("--relabel", action="store_true",
                    help="with --rescore: judge the saved readings by the labels file as it is now (after "
                         "tools/fix_plate_labels.py), and save the file again")
    a = ap.parse_args(argv)

    if a.rescore:
        saved = json.loads(a.rescore.read_text(encoding="utf-8"))
        if a.relabel:
            store = L.LabelStore(a.labels / "plates.jsonl", repair=False)
            changed = 0
            for row in saved["rows"]:
                lab = store.get(row["id"])
                if lab is not None and lab != row["label"]:
                    row["label"], changed = lab, changed + 1
            saved["relabelled"] = L.now_dhaka()
        text = E.report(saved["rows"], Path(saved["model"]).name, saved["split"])
        print(text)
        if a.relabel:
            for src in (a.rescore, a.rescore.with_suffix(".txt")):     # keep the scores as first run, once
                first = src.with_name(src.stem + "_before_fixes" + src.suffix)
                if src.exists() and not first.exists():
                    shutil.copy2(src, first)
            a.rescore.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
            a.rescore.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
            print(f"\n{changed} labels changed since the models read these plates; saved {a.rescore}")
        return

    items = L.build_items(a.results, L.load_split(a.labels / "split.json"))
    store = L.LabelStore(a.labels / "plates.jsonl", repair=False)    # the labelling server may be writing it
    todo = [(it, store.get(iid)) for iid, it in sorted(items.items()) if it.split == a.split and store.get(iid)]
    if not todo:
        sys.exit(f"No labels in the {a.split} set yet.")
    reader = ocr_v4.PlateOCRv4(a.model)
    rows, t0 = [], time.time()
    for n, (it, lab) in enumerate(todo, 1):
        rows.append({"id": it.iid, "width": it.width, "vehicle": it.cls, "label": lab,
                     "reads": E.read_images(reader, it.images)})
        if n % 100 == 0:
            print(f"  read {n} / {len(todo)} plates ({time.time() - t0:.0f} s)", file=sys.stderr)

    text = E.report(rows, a.model.name, a.split)
    print(text)
    out = a.out or a.labels / "eval" / f"{a.model.stem}_{a.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": str(a.model), "split": a.split, "at": L.now_dhaka(), "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    out.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nPer-plate results (contain plate numbers, keep private): {out}")


if __name__ == "__main__":
    main()
