"""Correct plate labels after a review (docs/LABELLING.md), without the labelling server. Stop the server first.

    .venv/bin/python tools/fix_plate_labels.py from-review Dataset02/ocr_audit/val_shared_wrong_review.json \
        Dataset02/labels/eval/bd_plate_ocr_v4_best_val.json Dataset02/labels/eval/bd_plate_ocr_v5_B_blur_val.json
    .venv/bin/python tools/fix_plate_labels.py apply FIXES.json --reason "what the review was" [--write]

from-review turns the answers of a "shared mistakes" page (tools/review_plate_mistakes.py shared) into fixes:
- a six-digit number in the note (Bangla or ASCII digits): that number;
- "My label was wrong" with no number: the number both models gave, if they gave the same one;
- "My label was wrong" where the models disagree and there is no number: unsettled (it goes on the check page);
- any other cause: the label stands.
The check page (review_plate_mistakes.py check) downloads its answers as fixes directly.

apply adds one new answer per changed plate to the labels file. The newest line for a plate wins, so the old answer
stays in the file as history. The new line is marked mode "review", with the reason. A backup is made first.
Without --write it only says what it would do. Output has counts only.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import labelling as L  # noqa: E402
from surveillance.fieldtest import ocr_eval as E  # noqa: E402

TO_ASCII = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def note_number(note):
    """The six digits typed in a note, or None."""
    digits = "".join(c for c in str(note or "").translate(TO_ASCII) if c in "0123456789")
    return digits if len(digits) == 6 else None


def from_review(answers, old_rows, new_rows):
    """{"fixes": {id: {"digits": ...}}, "settled": [ids], "unsettled": [ids]} from a shared-mistakes review."""
    fixes, settled, unsettled = {}, [], []
    for iid, ans in sorted(answers.items()):
        typed = note_number(ans.get("note"))
        if typed:
            fixes[iid] = {"digits": typed}
            settled.append(iid)
        elif ans.get("cause") == "label":
            reads = [E.choose(rows[iid]["reads"], "best") if iid in rows else None for rows in (old_rows, new_rows)]
            if all(reads) and reads[0]["digits"] == reads[1]["digits"]:
                fixes[iid] = {"digits": reads[0]["digits"]}
                settled.append(iid)
            else:
                unsettled.append(iid)
        elif ans.get("cause"):
            settled.append(iid)
    return {"fixes": fixes, "settled": settled, "unsettled": unsettled}


def apply_fixes(store, items, fixes, reason, write=False):
    """Counts of what happened; with write=True the changed answers are appended to the store."""
    counts = Counter()
    for iid, fix in sorted(fixes.items()):
        cur, item = store.get(iid), items.get(iid)
        if cur is None or item is None:
            counts["unknown plate"] += 1
            continue
        if fix.get("status") == "unreadable":
            if cur["status"] == "unreadable":
                counts["already can't read"] += 1
                continue
            lab = L.clean_label({"status": "unreadable"})
        elif cur["status"] != "ok":
            counts["skipped: label is not a readable plate"] += 1
            continue
        else:
            lab = L.clean_label({**{k: cur[k] for k in ("status", "district", "metro", "letter")},
                                 "digits": fix.get("digits")})
            if lab["digits"] == cur["digits"]:
                counts["label confirmed"] += 1
                continue
        if write:
            store.add({**L.record(item, lab), "mode": "review", "fix": reason})
        counts["now can't read" if lab["status"] != "ok" else "number corrected"] += 1
    return counts


def load_rows(path):
    return {r["id"]: r for r in json.loads(Path(path).read_text(encoding="utf-8"))["rows"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    fr = sub.add_parser("from-review")
    fr.add_argument("review")
    fr.add_argument("old")
    fr.add_argument("new")
    fr.add_argument("--out", type=Path)
    apl = sub.add_parser("apply")
    apl.add_argument("fixes")
    apl.add_argument("--reason", required=True)
    apl.add_argument("--labels", type=Path, default=L.LABELS)
    apl.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "from-review":
        review = Path(a.review)
        res = from_review(json.loads(review.read_text(encoding="utf-8")), load_rows(a.old), load_rows(a.new))
        out = a.out or review.with_name(review.stem.replace("_review", "") + "_fixes.json")
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"{len(res['fixes'])} fixes, {len(res['settled']) - len(res['fixes'])} labels stand, "
              f"{len(res['unsettled'])} unsettled -> {out}")
        return

    data = json.loads(Path(a.fixes).read_text(encoding="utf-8"))
    fixes = data["fixes"] if "fixes" in data else data
    items = L.build_items(L.RESULTS, L.load_split(a.labels / "split.json"))
    store = L.LabelStore(a.labels / "plates.jsonl")
    if a.write:
        print(f"backup: {L.backup(store.path) or 'unchanged since the last backup'}")
    counts = apply_fixes(store, items, fixes, a.reason, write=a.write)
    print(("Written" if a.write else "Would do (add --write)") + ": "
          + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
