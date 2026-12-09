"""Build the plate OCR v5 training set and the Kaggle bundle (docs/OCR_V5.md).

    .venv/bin/python tools/build_ocr_dataset.py audit  --public blpd=PATH/BLPD/LPNR_Dataset
    .venv/bin/python tools/build_ocr_dataset.py preview                    # is the training blur still readable?
    .venv/bin/python tools/build_ocr_dataset.py build  --public blpd=PATH/BLPD/LPNR_Dataset
    .venv/bin/python tools/build_ocr_dataset.py bundle                     # -> Dataset02/ocr_v5_kaggle.zip

audit    Compares a public dataset's labels with the team model v4 and writes sheets of each look-alike letter's
         pictures (Dataset02/ocr_audit/) so a person can confirm its letter names mean what ours mean.
preview  A sheet of plates with the training blur applied (Dataset02/ocr_audit/degrade_preview.jpg).
build    Own labels (train road -> train, validation road -> val; never the test road) + public datasets ->
         Dataset02/ocr_v5/ (YOLO folders, plate records for scoring, manifest, rejects, audit reports).
bundle   Adds the training code, the v4 weights and a README, and zips it for upload as a PRIVATE Kaggle dataset.

Everything written goes under Dataset02/ (git-ignored): it holds plate pictures and numbers.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import labelling as L  # noqa: E402
from surveillance.fieldtest import ocr_dataset as D  # noqa: E402
from surveillance.fieldtest import ocr_v4  # noqa: E402
from surveillance.fieldtest import plate_degrade as G  # noqa: E402

OUT = L.ROOT / "Dataset02" / "ocr_v5"
AUDIT = L.ROOT / "Dataset02" / "ocr_audit"
LOOK_ALIKE = ("Ta", "TA", "Tha", "THA", "Da", "DA", "Dha", "DHA")
BUNDLE_CODE = [ROOT / "surveillance" / "fieldtest" / n for n in ("ocr_v4.py", "ocr_eval.py", "plate_degrade.py")] + \
              [ROOT / "training" / "ocr_v5" / n for n in ("train_run.py", "pick.py")]


def parse_public(specs):
    """NAME=PATH[,NAMES] -> [(name, root, names file)]; the class names (a data .yaml with names:, or classes.txt)
    are looked for next to and above PATH."""
    out = []
    for spec in specs or []:
        if "=" not in spec:
            sys.exit(f"--public wants NAME=PATH, got {spec!r}")
        name, rest = spec.split("=", 1)
        root, _, yaml_path = rest.partition(",")
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            sys.exit(f"{root} is not a folder")
        if not yaml_path:
            found = sorted(root.glob("*.yaml")) + sorted(root.parent.glob("*.yaml"))
            found = [f for f in found if "names:" in f.read_text(errors="replace")]
            found += [f for f in (root / "classes.txt", root.parent / "classes.txt") if f.exists()]
            if not found:
                sys.exit(f"no class names (data .yaml or classes.txt) in {root} or its parent: give NAME=PATH,FILE")
            yaml_path = found[0]
        out.append((D.safe_id(name), root, Path(yaml_path)))
    return out


def model_names(reader):
    return [reader._load().names[i] for i in range(len(reader._load().names))]


def letter_sheet(samples, out_path, classes=LOOK_ALIKE, per_class=24, cell_h=72):
    """Pictures of each look-alike letter as the dataset labels it, for a person to check the glyphs."""
    rows = []
    for cls in classes:
        cells = []
        for s in samples:
            for name, x1, y1, x2, y2 in s.boxes:
                if name != cls or len(cells) >= per_class:
                    continue
                img = s.load()
                px, py = 0.6 * (x2 - x1), 0.3 * (y2 - y1)
                crop = img[max(0, int(y1 - py)):int(y2 + py), max(0, int(x1 - px)):int(x2 + px)]
                if crop.size:
                    cells.append(cv2.resize(crop, (round(crop.shape[1] * cell_h / crop.shape[0]), cell_h)))
            if len(cells) >= per_class:
                break
        if not cells:
            continue
        bar = np.full((cell_h, 90, 3), 255, np.uint8)
        cv2.putText(bar, f"{cls} ({len(cells)})", (4, cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        rows.append(np.hstack([bar] + [np.hstack([c, np.full((cell_h, 4, 3), 255, np.uint8)]) for c in cells]))
    if not rows:
        return None
    width = max(r.shape[1] for r in rows)
    sheet = np.vstack([np.hstack([r, np.full((cell_h, width - r.shape[1], 3), 255, np.uint8)]) for r in rows])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    return out_path


def load_public(publics, names, reader, accept):
    samples = []
    for name, root, yaml_path in publics:
        theirs = D.read_yolo_names(yaml_path)
        split_file = root / "plates.csv"
        subset_of = D.read_split_csv(split_file) if split_file.exists() else None
        print(f"{name}: {root} ({len(theirs)} classes from {yaml_path.name}"
              + (f", split from {split_file.name}" if subset_of else "") + "); reading with v4 ...", flush=True)
        t0, report = time.time(), {}
        got = D.public_samples(name, root, theirs, names, reader, accept=accept, report=report, subset_of=subset_of,
                               progress=lambda n: print(f"  {n} pictures ({time.time() - t0:.0f} s)", flush=True))
        AUDIT.mkdir(parents=True, exist_ok=True)
        (AUDIT / f"{name}_audit.txt").write_text(report["audit"] + "\n", encoding="utf-8")
        print(report["audit"])
        if report["flagged"]:
            print(f"\n{name}: classes where v4 mostly reads something else were LEFT OUT: {sorted(report['flagged'])}."
                  "\nLook at their pictures; if the names are right, build again with --accept CLASS ...")
        sheet = letter_sheet(got + report["held_back"], AUDIT / f"{name}_look_alike_letters.jpg",
                             classes=tuple(dict.fromkeys(LOOK_ALIKE + tuple(report["flagged"]))))
        if sheet:
            print(f"Look-alike letters (and any flagged classes) as {name} labels them: {sheet}")
        samples += got
    return samples


def cmd_audit(a):
    publics = parse_public(a.public)
    if not publics:
        sys.exit("audit needs --public NAME=PATH")
    reader = ocr_v4.PlateOCRv4()
    load_public(publics, model_names(reader), reader, a.accept)


def cmd_preview(a):
    """The blur is applied to public (sharp) pictures only, so preview those when a built dataset has them."""
    rng = np.random.RandomState(a.seed)
    params = G.Params(p_unreadable=a.p_unreadable)
    public = [p for p in sorted((Path(a.out) / "data" / "images" / "train").glob("*"))
              if not p.name.startswith(params.own_prefix)] if (Path(a.out) / "data").exists() else []
    if public:
        paths = [public[i] for i in rng.choice(len(public), size=min(a.n, len(public)), replace=False)]
        print(f"{len(paths)} public training pictures from {a.out}")
    else:
        items = L.build_items(a.results, L.load_split(a.labels / "split.json"))
        store = L.LabelStore(a.labels / "plates.jsonl", repair=False)
        picks = [it for iid, it in sorted(items.items()) if it.split in ("val", "train")
                 and (store.get(iid) or {}).get("status") == "ok"]
        if not picks:
            sys.exit("no public pictures in a built dataset and no readable labelled plates yet")
        picks = [picks[i] for i in rng.choice(len(picks), size=min(a.n, len(picks)), replace=False)]
        paths = [it.images["raw"] for it in picks]
        print(f"No public pictures built yet: showing {len(paths)} of our own plates. NOTE: in training our own "
              "pictures are never blurred again (they are real video already); this only shows the blur's strength.")
    images = sorted((cv2.imread(str(p)) for p in paths), key=lambda im: im.shape[1])
    sheet = G.preview(images, rng, params)
    out = AUDIT / "degrade_preview.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    print(f"settings {params.as_dict()}\n-> {out}")


def cmd_build(a):
    out = Path(a.out)
    if out.exists():
        if not a.overwrite:
            sys.exit(f"{out} exists: add --overwrite to rebuild it from scratch")
        shutil.rmtree(out)
    split_info = L.load_split(a.labels / "split.json")
    items = L.build_items(a.results, split_info)
    store = L.LabelStore(a.labels / "plates.jsonl", repair=False)    # the labelling server may be writing it
    reader = ocr_v4.PlateOCRv4()
    names = model_names(reader)
    print(f"Own labels: putting people's readings onto v4's boxes ...", flush=True)
    rejects = []
    samples = list(D.own_samples(items, store, reader, negatives=not a.no_negatives, rejects=rejects))
    samples += load_public(parse_public(a.public), names, reader, a.accept)
    if not any(s.split == "train" for s in samples):
        print("WARNING: nothing to train on yet (no train-road labels and no public dataset).")
    print(f"Writing {out} ...", flush=True)
    counts = D.write_dataset(out, samples, names, {"val": list(D.eval_plates(items, store, ("val",)))})
    with open(out / "rejects.jsonl", "w", encoding="utf-8") as f:
        for r in rejects:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    why = Counter(r["why"] for r in rejects)
    print(f"  own pictures that need boxes drawn by hand: {len(rejects)}  ({dict(why.most_common())})")
    (out / "build.json").write_text(json.dumps({
        "built": L.now_dhaka(), "labels_file": str(a.labels / "plates.jsonl"), "split": split_info,
        "public": [{"name": n, "root": str(r)} for n, r, _ in parse_public(a.public)], "accepted": a.accept,
        "counts": dict(counts), "model_classes": names}, ensure_ascii=False, indent=1), encoding="utf-8")
    for f in AUDIT.glob("*_audit.txt") if AUDIT.exists() else []:
        shutil.copy2(f, out / f.name)


def cmd_bundle(a):
    out = Path(a.out)
    if not (out / "data" / "data.yaml").exists():
        sys.exit(f"{out} has no built dataset: run build first")
    code = out / "code"
    code.mkdir(exist_ok=True)
    for f in BUNDLE_CODE:
        shutil.copy2(f, code / f.name)
    (out / "weights").mkdir(exist_ok=True)
    shutil.copy2(ocr_v4.WEIGHTS, out / "weights" / ocr_v4.WEIGHTS.name)
    shutil.copy2(ROOT / "training" / "ocr_v5" / "kaggle_ocr_v5.ipynb", out / "kaggle_ocr_v5.ipynb")
    (out / "README.md").write_text(BUNDLE_README, encoding="utf-8")
    (out / "bundle.json").write_text(json.dumps({"made": L.now_dhaka(), "kind": "plate-ocr-v5-bundle",
                                                 "weights": ocr_v4.WEIGHTS.name}, indent=1), encoding="utf-8")
    zip_path = Path(a.zip)
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=out)
    print(f"{zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB). Upload it to Kaggle as a PRIVATE dataset "
          "(Datasets -> New Dataset -> upload the zip -> keep 'Private').")


BUNDLE_README = """# Plate OCR v5 training bundle (PRIVATE)

Contains real number plates from Dhaka traffic video: personal data. Keep this Kaggle dataset private and don't
share it outside the team.

- data/      YOLO training set (data.yaml, images/, labels/), classes in the team model v4's order
- eval/      whole-plate scoring sets: val.jsonl (the validation road, labelled blind) and check.jsonl (clear public
             plates never trained on)
- code/      train_run.py (one training run), pick.py (scores every checkpoint, picks the best), ocr_v4.py,
             ocr_eval.py, plate_degrade.py
- weights/   bd_plate_ocr_v4_best.pt, the starting point
- kaggle_ocr_v5.ipynb  the notebook: import it into Kaggle, attach this dataset, GPU on, Internet on, Run all

The test road is not in here on purpose: score the chosen model on it once, on the laptop, with
tools/eval_plate_ocr.py --model <file> --split test.
"""


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=L.RESULTS)
    p.add_argument("--labels", type=Path, default=L.LABELS)
    sub = p.add_subparsers(dest="cmd", required=True)
    au = sub.add_parser("audit", help="check a public dataset against v4")
    au.add_argument("--public", action="append", required=True, metavar="NAME=PATH[,YAML]")
    au.add_argument("--accept", nargs="*", default=[], metavar="CLASS")
    pv = sub.add_parser("preview", help="sheet of plates with the training blur")
    pv.add_argument("--n", type=int, default=10)
    pv.add_argument("--seed", type=int, default=0)
    pv.add_argument("--p-unreadable", type=float, default=0.05)
    pv.add_argument("--out", default=str(OUT), help="a built dataset to take public pictures from")
    bd = sub.add_parser("build", help="build the training set")
    bd.add_argument("--public", action="append", metavar="NAME=PATH[,YAML]")
    bd.add_argument("--accept", nargs="*", default=[], metavar="CLASS",
                    help="use classes the audit flagged, after checking their pictures")
    bd.add_argument("--out", default=str(OUT))
    bd.add_argument("--overwrite", action="store_true")
    bd.add_argument("--no-negatives", action="store_true", help="leave out 'Can't read' / 'Not a plate' pictures")
    bu = sub.add_parser("bundle", help="code + weights + README, zipped for Kaggle")
    bu.add_argument("--out", default=str(OUT))
    bu.add_argument("--zip", default=str(OUT.parent / "ocr_v5_kaggle.zip"))
    a = p.parse_args(argv)
    {"audit": cmd_audit, "preview": cmd_preview, "build": cmd_build, "bundle": cmd_bundle}[a.cmd](a)


if __name__ == "__main__":
    main()
