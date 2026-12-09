"""Score every saved checkpoint of the v5 training runs on whole plates and pick the best (docs/OCR_V5.md).

    python pick.py --runs runs --eval BUNDLE/eval --baseline BUNDLE/weights/bd_plate_ocr_v4_best.pt --out out

Whole-plate scoring (ocr_eval.py) on two sets:
- val: the validation road, labelled blind by a person. This picks the checkpoint, by cost = missed plates
  + 10 x wrong numbers + 2 x numbers given on plates nobody could read (ocr_eval.COST_*). It is scored twice: every
  reading (most confident of 3 pictures), and the live pipeline's way (ocr_eval.LIVE: 2 pictures agree, every
  digit >= 0.7). A checkpoint must beat v4 on the first and not lose on the second.
  Each vehicle counts once (ocr_eval per_vehicle): the tracker split some vehicles into many tracks (713 readable
  tracks on the validation road are 253 vehicles), and per track a few vehicles would decide the pick.
- check: plates never trained on, per source (clear BLPD photos; the team's own held-out Dhaka plates). Not used
  for picking; it shows whether the new model forgot what v4 could read.
YOLO's own mAP (best.pt) is only one candidate among the epoch checkpoints: mAP rewards boxes, not whole correct
numbers, and doesn't punish a confident wrong digit enough.

The chosen checkpoint must beat v4 on the validation road (no more wrong numbers and a lower cost) and not lose to
it in the live setting (no more wrong numbers, cost no higher). If none does, it says so and copies nothing. The test road is not here: score the chosen model on it once, on the laptop.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1]))
try:
    import ocr_eval
    import ocr_v4
except ImportError:
    from surveillance.fieldtest import ocr_eval, ocr_v4

FORGET_MARGIN = 0.02          # each check set's correct share may drop at most this much below v4's


def n(x):
    """A count for the report: whole numbers plain, vehicle-weighted ones with one decimal."""
    return f"{x:.1f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x)


def load_set(eval_dir, name):
    path = Path(eval_dir) / f"{name}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(weights, plates, eval_dir, device):
    reader = ocr_v4.PlateOCRv4(weights, device=device)
    rows = []
    for p in plates:
        images = {k: Path(eval_dir) / v for k, v in p["images"].items()}
        rows.append({"id": p["id"], "width": p["width"], "vehicle": p.get("vehicle", ""), "label": p["label"],
                     "reads": ocr_eval.read_images(reader, images)})
    return rows


def judge(base, r, margin=FORGET_MARGIN):
    """(beats v4 on every reading, holds up in the live setting, check sources forgotten) for one result."""
    v, b = r["val"], base["val"]
    better = v["wrong"] <= b["wrong"] and v["cost"] < b["cost"]
    lv, lb = r["val_live"], base["val_live"]
    live_ok = lv["wrong"] <= lb["wrong"] and lv["cost"] <= lb["cost"]
    share = lambda c: c["correct"] / max(1, c["readable"])
    forgot = [s for s in r["check"] if share(r["check"][s]) < share(base["check"][s]) - margin]
    return bool(better), bool(live_ok), forgot


def checkpoints(runs):
    for run in sorted(Path(runs).iterdir()):
        w = run / "weights"
        if not w.is_dir():
            continue
        found = sorted(w.glob("epoch*.pt"), key=lambda p: int("".join(c for c in p.stem if c.isdigit()) or 0))
        found += [p for p in (w / "best.pt", w / "last.pt") if p.exists()]
        for ck in found:
            yield run.name, ck


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--eval", required=True, help="the bundle's eval/ folder")
    ap.add_argument("--baseline", required=True, help="v4 weights")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None, help="e.g. 0 for the first GPU (default: what Ultralytics picks)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    val, check = load_set(a.eval, "val"), load_set(a.eval, "check")
    if not val:
        sys.exit(f"no {a.eval}/val.jsonl: nothing to pick with")
    print(f"Scoring on {len(val)} validation-road plates and {len(check)} check plates", flush=True)

    sources = sorted({p.get("source", "check") for p in check})
    by_source = {s: [p for p in check if p.get("source", "check") == s] for s in sources}
    check_text = lambda c: " | ".join(f"{s} {n(c[s]['correct'])}/{n(c[s]['readable'])} wrong {n(c[s]['wrong'])}"
                                      for s in c)

    results = []
    for run, ck in [("v4 (start)", Path(a.baseline))] + list(checkpoints(a.runs)):
        t0 = time.time()
        rv = score(ck, val, a.eval, a.device)
        r = {"run": run, "checkpoint": str(ck), "val": ocr_eval.summarize(rv, per_vehicle=True),
             "val_live": ocr_eval.summarize(rv, *ocr_eval.LIVE, per_vehicle=True),
             "check": {s: ocr_eval.summarize(score(ck, ps, a.eval, a.device), per_vehicle=True)
                       for s, ps in by_source.items()}}
        results.append(r)
        v, lv = r["val"], r["val_live"]
        print(f"  {run:<12} {ck.name:<12} val: correct {n(v['correct']):>5} WRONG {n(v['wrong']):>5} no read "
              f"{n(v['no_read']):>5} uncheckable {v['uncheckable_numbers']:>3} cost {v['cost']:>7.1f}"
              f" | live: WRONG {n(lv['wrong']):>5} cost {lv['cost']:>7.1f}"
              + (f" | check: {check_text(r['check'])}" if r["check"] else "")
              + f"  ({time.time() - t0:.0f} s)", flush=True)

    base = results[0]
    ok = []
    for r in results[1:]:
        better, live_ok, forgot = judge(base, r)
        r["beats_v4"], r["live_ok"], r["forgot"] = better, live_ok, forgot
        if better and live_ok and not forgot:
            ok.append(r)
    lines = ["# Plate OCR v5: checkpoint scores", "",
             "| run | checkpoint | val correct | val WRONG | val no read | numbers on unreadable | cost "
             "| live WRONG | live cost | check (correct, wrong) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        v, lv, c = r["val"], r["val_live"], r["check"]
        flag = f" forgot: {', '.join(r['forgot'])}" if r.get("forgot") else ""
        flag += " loses live" if r.get("live_ok") is False else ""
        lines.append(f"| {r['run']} | {Path(r['checkpoint']).name} | {n(v['correct'])}/{n(v['readable'])} | "
                     f"{n(v['wrong'])} | {n(v['no_read'])} | {v['uncheckable_numbers']}/{v['unreadable']} | "
                     f"{v['cost']:.1f} | {n(lv['wrong'])} | {lv['cost']:.1f} | "
                     + "; ".join(f"{s} {n(c[s]['correct'])}/{n(c[s]['readable'])}, {n(c[s]['wrong'])}" for s in c)
                     + flag + " |")
    chosen = {}
    for run in sorted({r["run"] for r in ok}):
        chosen[run] = min((r for r in ok if r["run"] == run),
                          key=lambda r: (r["val"]["cost"] + r["val_live"]["cost"], r["val"]["wrong"]))
    lines += ["", f"Cost = missed + {ocr_eval.COST_WRONG:g} x wrong + {ocr_eval.COST_UNCHECKABLE:g} x numbers on "
              "plates nobody could read or that are not plates. Lower is better. 'live' = scored the way the "
              "pipeline uses readings (2 of 3 pictures agree, every digit >= 0.7). Counts are vehicles: a vehicle "
              "seen in n tracks counts 1/n per track.", ""]
    if not chosen:
        lines.append("**No checkpoint beat v4 on the validation road, held up in the live setting and kept the check "
                     "sets.** Keep v4.")
    for run, r in chosen.items():
        dst = out / f"bd_plate_ocr_v5_{run}.pt"
        shutil.copy2(r["checkpoint"], dst)
        lines.append(f"- **{run}**: {Path(r['checkpoint']).name} -> `{dst.name}` (val cost {r['val']['cost']:.1f} vs "
                     f"v4 {base['val']['cost']:.1f}; wrong {n(r['val']['wrong'])} vs {n(base['val']['wrong'])})")
    if chosen:
        best = min(chosen.values(), key=lambda r: (r["val"]["cost"] + r["val_live"]["cost"], r["val"]["wrong"]))
        lines += ["", f"Best overall: **{best['run']}** ({Path(best['checkpoint']).name}). Next: download it and score it "
                  "ONCE on the test road on the laptop: `tools/eval_plate_ocr.py --model <file> --split test`."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "scores.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
