"""How often is the cross-camera matching right? Two independent checks (docs/CORRIDOR.md, "Accuracy").

1. Plates as ground truth (automatic). The matcher is run WITHOUT plate evidence; afterwards, every vehicle whose
   plate OCR v4 read confidently at two cameras is a known answer: the same SIX DIGITS at both = the same vehicle.
   The digits, because OCR v4 confuses the Bangla series letter and the city word between cameras (CHA/GA, GHA/BA,
   CHATTOGRAM/DHAKA on one vehicle), while wrong digits rarely agree all six. Precision is given three ways: digits
   equal; digits equal or one apart (a likely misread); and the strict full text.
       precision  of the links whose two ends both have a confident plate: share with the same plate
       recall     of the same-plate pairs (truth): share the matcher linked
   Bias to keep in mind: a confident plate needs a close, sharp rear view, so these are the easier vehicles.

2. By eye (the team). A page with a random sample of the matcher's links: both cameras' pictures, times and speeds;
   the person answers same / different / can't tell. Precision with a Wilson 95% interval from the answers.
"""

import html
import json
import math
import random
from pathlib import Path

from .match import digits_apart, plate_digits, plate_of

MIN_CONF = 0.8


def wilson(k, n, z=1.96):
    """(low, high) 95% interval of a proportion k/n."""
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - r) / d, 3), round((c + r) / d, 3))


def plate_check(cameras, links, order=("kuril", "shewra", "kurmitola"), t_range=None):
    """cameras: {cam: [paths with plate]}, links from match.link(use_plates=False). Returns the scores. t_range: only
    known pairs whose first sighting ends inside it count (the test half of a 2-fold split)."""
    out = {}
    linked = {(l["from"], l["a"], l["to"], l["b"]) for l in links}
    for ca, cb in [(order[0], order[1]), (order[1], order[2]), (order[0], order[2])]:
        A = [(i, plate_digits(p, MIN_CONF)) for i, p in enumerate(cameras.get(ca, []))]
        B = [(j, plate_digits(p, MIN_CONF)) for j, p in enumerate(cameras.get(cb, []))]
        A = [(i, t) for i, t in A if t]
        B = [(j, t) for j, t in B if t]
        by_text = {}
        for j, t in B:
            by_text.setdefault(t, []).append(j)
        truth = set()
        for i, t in A:
            a = cameras[ca][i]
            if t_range and not (t_range[0] <= a["t1"] < t_range[1]):
                continue
            for j in by_text.get(t, []):
                b = cameras[cb][j]
                if 0 < b["t0"] - a["t1"] < 900:          # a plausible trip, not a second visit an hour later
                    truth.add((i, j))
        # the matcher's links between plate-read vehicles. For the outer pair that is the end-to-end identity the
        # page shows: the chain through the middle camera plus the links that skipped it (vehicles it missed)
        lk = [(l["a"], l["b"]) for l in links if l["from"] == ca and l["to"] == cb]
        direct = len(lk)
        if (ca, cb) == (order[0], order[2]):
            nxt = {}
            for l in links:
                if l["from"] == order[1] and l["to"] == order[2]:
                    nxt[l["a"]] = l["b"]
            lk += [(l["a"], nxt[l["b"]]) for l in links if l["from"] == order[0] and l["to"] == order[1] and l["b"] in nxt]
            for i, j in lk[direct:]:
                linked.add((ca, i, cb, j))
        platedA = {i for i, _ in A}
        platedB = {j for j, _ in B}
        judged = [(i, j) for i, j in lk if i in platedA and j in platedB]
        dg = lambda i, j: digits_apart(plate_digits(cameras[ca][i], MIN_CONF), plate_digits(cameras[cb][j], MIN_CONF))
        good = [(i, j) for i, j in judged if dg(i, j) == 0]
        near = [(i, j) for i, j in judged if dg(i, j) == 1]          # one digit apart: most likely a misread
        strict = [(i, j) for i, j in judged if plate_of(cameras[ca][i], MIN_CONF) == plate_of(cameras[cb][j], MIN_CONF)]
        found = [x for x in truth if (ca, x[0], cb, x[1]) in linked]
        out[f"{ca}->{cb}"] = {
            "plated_vehicles": [len(A), len(B)], "truth_pairs": len(truth), "links_judged": len(judged),
            "precision": round(len(good) / len(judged), 3) if judged else None,
            "precision_95": wilson(len(good), len(judged)),
            "recall": round(len(found) / len(truth), 3) if truth else None,
            "recall_95": wilson(len(found), len(truth)),
            "precision_incl_one_digit_misreads": round((len(good) + len(near)) / len(judged), 3) if judged else None,
            "one_digit_apart": len(near),
            "precision_strict_full_text": round(len(strict) / len(judged), 3) if judged else None,
            "links_direct": direct, "links_via_middle": len(lk) - direct,
        }
    return out


def check_page(view_dir, vehicles, n=50, seed=11):
    """Writes <view>/check.html: n random matched vehicles (two or three cameras) for the team to judge by eye."""
    view_dir = Path(view_dir)
    multi = [v for v in vehicles if len(v["seen"]) >= 2 and len(v.get("thumbs", {})) >= 2]
    rng = random.Random(seed)
    sample = rng.sample(multi, min(n, len(multi)))
    rows = []
    for k, v in enumerate(sample, 1):
        cams = [c for c in ("kuril", "shewra", "kurmitola") if c in v["thumbs"]]
        imgs = "".join(f'<figure><img src="{html.escape(v["thumbs"][c])}" alt="{c} camera"><figcaption>{c.title()}'
                       f'</figcaption></figure>' for c in cams)
        jr = "; ".join(f'{k2.replace("->", " → ").title()}: {j["travel_s"]} s, {j["kmh"]} km/h'
                       for k2, j in v.get("journey", {}).items())
        rows.append(f'''<section class="item" data-id="{v["id"]}">
  <h2>{k}. DV-{v["id"]:06d} · {html.escape(v["cls"])}{(" · " + html.escape(v["colour"])) if v.get("colour") else ""}</h2>
  <div class="imgs">{imgs}</div>
  <p class="meta">{html.escape(jr)}</p>
  <div class="ans" role="radiogroup" aria-label="Same vehicle?">
    <label><input type="radio" name="q{v["id"]}" value="same"> Same vehicle</label>
    <label><input type="radio" name="q{v["id"]}" value="different"> Different vehicles</label>
    <label><input type="radio" name="q{v["id"]}" value="unsure"> Can't tell</label>
  </div>
</section>''')
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Corridor re-ID check</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font:15px/1.4 system-ui,sans-serif;margin:0;background:#f4f6f8;color:#16202b}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:16px;align-items:center;z-index:2}}
main{{max-width:980px;margin:0 auto;padding:12px}}
.item{{background:#fff;border:1px solid #dde3ea;border-radius:10px;padding:12px;margin:12px 0}}
.item h2{{font-size:16px;margin:0 0 8px}}
.imgs{{display:flex;gap:10px}} figure{{margin:0;flex:1}} img{{width:100%;height:200px;object-fit:contain;background:#000;border-radius:6px}}
figcaption{{text-align:center;font-size:12px;color:#5d6b7a}} .meta{{color:#5d6b7a;font-size:13px}}
.ans{{display:flex;gap:18px}} button{{font:inherit;padding:6px 12px;border-radius:8px;border:1px solid #3e8cff;background:#3e8cff;color:#fff;cursor:pointer}}
</style></head><body>
<header><b>Is it the same vehicle?</b><span id="count"></span><button id="save">Download answers</button></header>
<main>
<p>Each block is one vehicle as the matcher linked it across the cameras (pictures from each camera that saw it). Look
at the pictures and answer. "Can't tell" is a fine answer: it is left out of the score. Answers stay in this browser
until you download them; send the file to the team (tools/corridor.py eval --answers FILE).</p>
{"".join(rows)}
</main>
<script>
const KEY = "corridor-check-answers";
const ans = JSON.parse(localStorage.getItem(KEY) || "{{}}");
function count() {{ const v = Object.values(ans); document.getElementById("count").textContent =
  `${{v.length}} / {len(sample)} answered · same ${{v.filter(x => x === "same").length}} · different ${{v.filter(x => x === "different").length}}`; }}
document.querySelectorAll(".item").forEach((it) => {{
  const id = it.dataset.id;
  it.querySelectorAll("input").forEach((r) => {{
    if (ans[id] === r.value) r.checked = true;
    r.addEventListener("change", () => {{ ans[id] = r.value; localStorage.setItem(KEY, JSON.stringify(ans)); count(); }});
  }});
}});
document.getElementById("save").onclick = () => {{
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(ans, null, 1)], {{ type: "application/json" }}));
  a.download = "corridor_check_answers.json"; a.click();
}};
count();
</script></body></html>'''
    (view_dir / "check.html").write_text(page)
    return len(sample)


def score_answers(answers):
    v = list(answers.values())
    same, diff = v.count("same"), v.count("different")
    n = same + diff
    return {"answered": len(v), "same": same, "different": diff, "unsure": v.count("unsure"),
            "precision": round(same / n, 3) if n else None, "precision_95": wilson(same, n)}
