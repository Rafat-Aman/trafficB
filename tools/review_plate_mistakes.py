"""Local review pages for plate labels and model mistakes (docs/OCR_V5.md, "First result").

    .venv/bin/python tools/review_plate_mistakes.py shared V4_VAL.json V5_VAL.json
    .venv/bin/python tools/review_plate_mistakes.py check V4_TEST.json,V5_TEST.json V4_VAL.json,V5_VAL.json \
        --skip Dataset02/ocr_audit/val_shared_wrong_fixes.json

shared: the plates two models both get wrong, to find out why. One card per plate with its three pictures, the
person's reading and both models' readings (differing digits marked), a cause button and a note. Validation road
only: looking for causes on the test road would mean choosing from the exam.

check: a blind second look at labels, fair to both models. It lists every readable plate where either model's
reading (most confident of 3, or 2 of 3 agree) differs from the label. The candidates (the label and the models'
readings) are shown in a fixed random order, unmarked, so the person can't tell which was theirs. They tap the
number on the plate, type another, or tap "Can't read". The answers download as fixes for
tools/fix_plate_labels.py. Fixing labels this way is allowed on the test road: nothing is chosen from it, and both
models are scored again against the same labels.

Pages go to Dataset02/ocr_audit/ and hold plate pictures and numbers: open them locally, never upload or commit
them. Answers stay in the browser until downloaded.
"""

import argparse
import base64
import hashlib
import html
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surveillance.fieldtest import labelling as L  # noqa: E402
from surveillance.fieldtest import ocr_eval as E  # noqa: E402

BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
KIND_TEXT = {"raw": "real frame", "fused": "stacked", "final": "sharpened"}
CAUSES = [("label", "My label was wrong"), ("blurry", "Too blurry: should be Can't read"),
          ("hidden", "Part of a digit hidden"), ("odd", "Odd plate (font, damage, dirt)"),
          ("clear", "Plate is clear: model just wrong"), ("other", "Other")]


def picture(path, height=110):
    img = cv2.imread(str(path))
    if img is None:
        return ""
    scale = height / img.shape[0]
    img = cv2.resize(img, (max(1, round(img.shape[1] * scale)), height), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def marked(read, truth):
    return "".join(f'<b class="bad">{d.translate(BN)}</b>' if d != t else d.translate(BN)
                   for d, t in zip(read, truth))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pictures(it):
    return "".join(f'<figure><img src="{picture(p)}" alt=""><figcaption>{KIND_TEXT.get(k, k)}</figcaption></figure>'
                   for k, p in (it.images.items() if it else []))


def shared_page(a, items):
    old, new = load(a.old), load(a.new)
    if old["split"] != new["split"]:
        sys.exit("the two files are from different splits")
    split = new["split"]
    if split == "test":
        print("Warning: this is the test road. Looking for causes there means choosing from the exam.", file=sys.stderr)
    names = Path(old["model"]).stem, Path(new["model"]).stem
    ro = {r["id"]: r for r in old["rows"]}
    cards = []
    for row in sorted(new["rows"], key=lambda r: r["width"]):
        lab = row["label"]
        if lab["status"] != "ok" or row["id"] not in ro:
            continue
        reads = [E.choose(ro[row["id"]]["reads"], a.strategy), E.choose(row["reads"], a.strategy)]
        if not all(r is not None and r["digits"] != lab["digits"] for r in reads):
            continue
        same = reads[0]["digits"] == reads[1]["digits"]
        n = len(cards) + 1
        buttons = "".join(f'<button type="button" data-c="{c}">{html.escape(t)}</button>' for c, t in CAUSES)
        cards.append(f"""<section class="card" data-id="{html.escape(row['id'])}">
<h2>#{n} <span>{row['width']:.0f} px wide · {html.escape(row.get('vehicle') or '')}{' · same wrong number' if same else ''}</span></h2>
<div class="pics">{pictures(items.get(row['id']))}</div>
<table><tr><th>You read</th><td class="num">{lab['digits'].translate(BN)}</td><td></td></tr>
<tr><th>{html.escape(names[0])}</th><td class="num">{marked(reads[0]['digits'], lab['digits'])}</td><td>{reads[0]['confidence']:.2f}</td></tr>
<tr><th>{html.escape(names[1])}</th><td class="num">{marked(reads[1]['digits'], lab['digits'])}</td><td>{reads[1]['confidence']:.2f}</td></tr></table>
<div class="causes">{buttons}</div>
<input class="note" placeholder="Note (e.g. the right number, if your label was wrong)">
</section>""")
    out = a.out or ROOT / "Dataset02" / "ocr_audit" / f"{split}_shared_wrong.html"
    key = f"review-{split}-{names[0]}-{names[1]}"
    page = (PAGE.replace("__TITLE__", f"{split} road: {len(cards)} plates both models get wrong")
            .replace("__KEY__", key).replace("__FILE__", f"{split}_shared_wrong_review.json")
            .replace("__CARDS__", "\n".join(cards)))
    return out, page, len(cards)


def disputed(old_rows, new_rows, skip=()):
    """(row, candidate numbers) for readable plates where a model's reading differs from the label."""
    ro = {r["id"]: r for r in old_rows}
    out = []
    for row in sorted(new_rows, key=lambda r: r["width"]):
        lab = row["label"]
        if lab["status"] != "ok" or row["id"] not in ro or row["id"] in skip:
            continue
        reads = {r["digits"] for x in (ro[row["id"]], row) for s in ("best", "2agree")
                 for r in [E.choose(x["reads"], s)] if r is not None}
        if not reads - {lab["digits"]}:
            continue
        order = lambda d: hashlib.sha256(f"{row['id']}|{d}".encode()).hexdigest()   # fixed, unmarked order
        out.append((row, sorted(reads | {lab["digits"]}, key=order)))
    return out


def merge_repeats(found):
    """One vehicle is sometimes several tracks. Disputed tracks that share a number (label or reading) become one
    card: [(rows, candidates)], so the person answers once per vehicle."""
    parent = list(range(len(found)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, (_, cands) in enumerate(found):
        for d in cands:
            if d in first:
                parent[root(i)] = root(first[d])
            else:
                first[d] = i
    groups = {}
    for i in range(len(found)):
        groups.setdefault(root(i), []).append(i)
    out = []
    for idx in sorted(groups.values(), key=min):
        rows = [found[i][0] for i in idx]
        key = rows[0]["id"]
        cands = sorted(set().union(*(found[i][1] for i in idx)),
                       key=lambda d: hashlib.sha256(f"{key}|{d}".encode()).hexdigest())
        out.append((rows, cands))
    return out


def check_page(a, items):
    skip = set()
    if a.skip:
        data = load(a.skip)
        skip = set(data["settled"]) if "settled" in data else set(data)
    sections, total, tracks, splits = [], 0, 0, []
    for pair in a.pairs:
        old, new = (load(p) for p in pair.split(","))
        if old["split"] != new["split"]:
            sys.exit(f"{pair}: the two files are from different splits")
        groups = merge_repeats(disputed(old["rows"], new["rows"], skip))
        cards = []
        for rows, cands in groups:
            total += 1
            tracks += len(rows)
            choices = "".join(f'<button type="button" class="cand" data-d="{d}">{d.translate(BN)}</button>'
                              for d in cands)
            ids = " ".join(html.escape(r["id"]) for r in rows)
            many = f" · same vehicle, {len(rows)} tracks" if len(rows) > 1 else ""
            pics = "".join(f'<div class="pics">{pictures(items.get(r["id"]))}</div>' for r in rows)
            row = rows[0]
            cards.append(f"""<section class="card" data-ids="{ids}">
<h2>#{total} <span>{row['width']:.0f} px wide · {html.escape(row.get('vehicle') or '')}{many}</span></h2>
{pics}
<p class="q">Which number is on this plate?</p>
<div class="causes">{choices}<button type="button" class="cant" data-s="unreadable">Can't read it for sure</button></div>
<input class="other" inputmode="numeric" placeholder="None of these: type the six digits">
</section>""")
        name = {"test": "Test road", "val": "Validation road"}.get(new["split"], new["split"])
        sections.append(f'<h3 class="sec">{name}: {len(cards)} plates</h3>' + "\n".join(cards))
        print(f"  {name}: {sum(len(r) for r, _ in groups)} tracks -> {len(cards)} vehicles", file=sys.stderr)
        splits.append(new["split"])
    out = a.out or ROOT / "Dataset02" / "ocr_audit" / f"check_{'_'.join(splits)}.html"
    page = (CHECK_PAGE.replace("__TITLE__", f"Check {total} plate numbers")
            .replace("__KEY__", f"check-{'-'.join(splits)}").replace("__FILE__", f"check_{'_'.join(splits)}_answers.json")
            .replace("__CARDS__", "\n".join(sections)))
    return out, page, total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sh = sub.add_parser("shared", help="plates both models get wrong, with a cause per plate")
    sh.add_argument("old")
    sh.add_argument("new")
    sh.add_argument("--strategy", default="best", choices=E.STRATEGIES)
    sh.add_argument("--out", type=Path)
    ck = sub.add_parser("check", help="blind second look at labels where a model disagrees")
    ck.add_argument("pairs", nargs="+", help="OLD.json,NEW.json per split")
    ck.add_argument("--skip", help="a fixes file (its 'settled' plates) or answers file (its plates) to leave out")
    ck.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    items = L.build_items(L.RESULTS, L.load_split(L.LABELS / "split.json"))
    out, page, n = (shared_page if a.cmd == "shared" else check_page)(a, items)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"{n} plates -> {out}  (holds plate pictures and numbers: local only)")


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
:root{color-scheme:light dark;--bg:#f6f6f3;--card:#fff;--fg:#1c1c1a;--mute:#6b6b66;--line:#ddd;--acc:#2f6fdf;--bad:#c62828}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#21211f;--fg:#ececea;--mute:#a0a09a;--line:#3a3a37;--acc:#7aa7ff;--bad:#ff7a7a}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;
 gap:12px;align-items:center;flex-wrap:wrap;z-index:1}
h1{font-size:17px;margin:0;flex:1}#done{color:var(--mute)}
main{max-width:1100px;margin:auto;padding:16px;display:grid;gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card.set{border-color:var(--acc)}h2{font-size:15px;margin:0 0 8px}h2 span{color:var(--mute);font-weight:400}
.pics{display:flex;gap:8px;overflow-x:auto}figure{margin:0}img{height:110px;border-radius:4px;display:block}
figcaption{font-size:12px;color:var(--mute)}table{margin:8px 0;border-collapse:collapse}
th{text-align:left;font-weight:500;color:var(--mute);padding:2px 14px 2px 0}td{padding:2px 14px 2px 0}
.num{font-size:22px;letter-spacing:2px}.bad{color:var(--bad);text-decoration:underline}
.causes{display:flex;flex-wrap:wrap;gap:6px}
button{font:inherit;border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:16px;padding:5px 12px;cursor:pointer}
button.on{background:var(--acc);border-color:var(--acc);color:#fff}
.note{margin-top:8px;width:100%;box-sizing:border-box;font:inherit;padding:6px 8px;border:1px solid var(--line);
 border-radius:6px;background:transparent;color:var(--fg)}
</style></head><body>
<header><h1>__TITLE__</h1><span id="done"></span><button id="save" type="button">Download answers</button></header>
<main>__CARDS__</main>
<script>
const KEY="__KEY__", st=JSON.parse(localStorage.getItem(KEY)||"{}");
const cards=[...document.querySelectorAll(".card")];
function show(){let n=0;for(const c of cards){const a=st[c.dataset.id]||{};
 c.querySelectorAll("[data-c]").forEach(b=>b.classList.toggle("on",b.dataset.c===a.cause));
 c.classList.toggle("set",!!a.cause);if(a.cause)n++;}
 document.getElementById("done").textContent=n+" of "+cards.length+" marked";}
for(const c of cards){const id=c.dataset.id,note=c.querySelector(".note");note.value=(st[id]||{}).note||"";
 c.querySelectorAll("[data-c]").forEach(b=>b.onclick=()=>{const a=st[id]||(st[id]={});
  a.cause=a.cause===b.dataset.c?undefined:b.dataset.c;localStorage.setItem(KEY,JSON.stringify(st));show();});
 note.oninput=()=>{(st[id]||(st[id]={})).note=note.value;localStorage.setItem(KEY,JSON.stringify(st));};}
document.getElementById("save").onclick=()=>{const b=new Blob([JSON.stringify(st,null,1)],{type:"application/json"});
 const u=URL.createObjectURL(b),l=document.createElement("a");l.href=u;l.download="__FILE__";l.click();URL.revokeObjectURL(u);};
show();
</script></body></html>
"""

CHECK_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__</title>
<style>
:root{color-scheme:light dark;--bg:#f6f6f3;--card:#fff;--fg:#1c1c1a;--mute:#6b6b66;--line:#ddd;--acc:#2f6fdf}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#21211f;--fg:#ececea;--mute:#a0a09a;--line:#3a3a37;--acc:#7aa7ff}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;
 gap:12px;align-items:center;flex-wrap:wrap;z-index:1}
h1{font-size:17px;margin:0;flex:1}#done{color:var(--mute)}
main{max-width:1100px;margin:auto;padding:16px;display:grid;gap:14px}
.intro{color:var(--mute);margin:0}.sec{margin:14px 0 0;font-size:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card.set{border-color:var(--acc)}h2{font-size:15px;margin:0 0 8px}h2 span{color:var(--mute);font-weight:400}
.pics{display:flex;gap:8px;overflow-x:auto}figure{margin:0}img{height:110px;border-radius:4px;display:block}
figcaption{font-size:12px;color:var(--mute)}.q{margin:8px 0 6px}
.causes{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
button{font:inherit;border:1px solid var(--line);background:transparent;color:var(--fg);border-radius:18px;padding:5px 14px;cursor:pointer}
.cand{font-size:22px;letter-spacing:2px;padding:4px 16px}
button.on{background:var(--acc);border-color:var(--acc);color:#fff}
.other{margin-top:8px;width:100%;max-width:320px;box-sizing:border-box;font:inherit;font-size:18px;padding:6px 8px;
 border:1px solid var(--line);border-radius:6px;background:transparent;color:var(--fg)}
.other.on{border-color:var(--acc)}
</style></head><body>
<header><h1>__TITLE__</h1><span id="done"></span><button id="save" type="button">Download answers</button></header>
<main><p class="intro">Look at the pictures and tap the number that is on the plate. The choices are your earlier
reading and the models' readings, in a fixed random order, so you can't tell which is which. If none is right, type
the number. If you can't be sure of every digit, tap "Can't read it for sure".</p>
__CARDS__</main>
<script>
const KEY="__KEY__", st=JSON.parse(localStorage.getItem(KEY)||"{}");
const cards=[...document.querySelectorAll(".card")];
const ids=c=>(c.dataset.ids||c.dataset.id).split(" "), ans=c=>{for(const i of ids(c))if(st[i])return st[i];};
const ascii=s=>s.replace(/[০-৯]/g,c=>"০১২৩৪৫৬৭৮৯".indexOf(c)).replace(/[^0-9]/g,"");
function show(){let n=0;for(const c of cards){const a=ans(c);
 c.querySelectorAll(".cand").forEach(b=>b.classList.toggle("on",!!a&&a.digits===b.dataset.d&&!a.typed));
 c.querySelector(".cant").classList.toggle("on",!!a&&a.status==="unreadable");
 c.querySelector(".other").classList.toggle("on",!!a&&!!a.typed);
 c.classList.toggle("set",!!a);if(a)n++;}
 document.getElementById("done").textContent=n+" of "+cards.length+" answered";}
function save(){localStorage.setItem(KEY,JSON.stringify(st));show();}
for(const c of cards){const other=c.querySelector(".other"),put=v=>ids(c).forEach(i=>v?st[i]={...v}:delete st[i]);
 const a0=ans(c);if(a0&&a0.typed)other.value=a0.digits;
 const set=v=>{const a=ans(c);put(a&&JSON.stringify(a)===JSON.stringify(v)?null:v);other.value="";save();};
 c.querySelectorAll(".cand").forEach(b=>b.onclick=()=>set({digits:b.dataset.d}));
 c.querySelector(".cant").onclick=()=>set({status:"unreadable"});
 other.oninput=()=>{const d=ascii(other.value),a=ans(c);if(d.length===6)put({digits:d,typed:true});
  else if(a&&a.typed)put(null);save();};}
document.getElementById("save").onclick=()=>{const b=new Blob([JSON.stringify(st,null,1)],{type:"application/json"});
 const u=URL.createObjectURL(b),l=document.createElement("a");l.href=u;l.download="__FILE__";l.click();URL.revokeObjectURL(u);};
show();
</script></body></html>
"""

if __name__ == "__main__":
    main()
