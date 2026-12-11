#!/usr/bin/env python3
"""ReID lab for the corridor (docs/REID_DHAKA.md): measure the appearance part of cross-camera matching alone, and
try changes to it before they go into the matcher.

    # 1. which crops belong to which vehicle path (uses the GPU results; partial packs allowed)
    .venv/bin/python tools/reid_lab.py crops [--top 3]
    # 2. per-crop vectors from one model (any venv with torch; DINOv2 / CLIP need timm: ~/.venvs/reid-lab)
    ~/.venvs/reid-lab/bin/python -I tools/reid_lab.py embed --model dinov2_s [--device cpu] [--threads 4]
    # 3. the benchmark: every method, retrieval scores and the matcher's link precision / recall
    .venv/bin/python tools/reid_lab.py bench [--links]
    # 4. a by-eye labelling page for the vehicles plates cannot check (CNG, motorbike, bus, truck, ...)
    .venv/bin/python tools/reid_lab.py label-page [--n 80]

Everything is written under dataset11december/corridor/reid_lab/ (git-ignored: crops and plates are sensitive).
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LAB = ROOT / "dataset11december" / "corridor" / "reid_lab"
RESULTS = ROOT / "dataset11december" / "corridor" / "results"
PAIRS = [("kuril", "shewra"), ("shewra", "kurmitola"), ("kuril", "kurmitola")]

# models for `embed`: timm names (weights from the Hugging Face hub, safetensors) and input size
MODELS = {
    "dinov2_s": ("vit_small_patch14_dinov2.lvd142m", 224),
    "dinov2_b": ("vit_base_patch14_dinov2.lvd142m", 224),
    "clip_b16": ("vit_base_patch16_clip_224.openai", 224),
    "team": (None, 320),                     # surveillance/reid_backbone.py, models/reid/
    # fast-reid model zoo (Apache-2.0), BoT R50-IBN-a trained on VERI-Wild (30,671 identities, Chinese city CCTV):
    # https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/veriwild_bot_R50-ibn.pth -> reid_lab/dl_fastreid/
    "fastreid_veriwild": ("dl_fastreid/veriwild_bot_R50-ibn.pth", 256),
    "fastreid_veriwild_avg": ("dl_fastreid/veriwild_bot_R50-ibn.pth", 256),
}


def cmd_convert_fastreid(a):
    """reid_lab/candidates/reid_veriwild_bot_r50ibn_256.pth: the fast-reid VERI-Wild checkpoint in the team's format,
    so `surveillance.reid_backbone.load` (and corridor/embedding.py's `weights=`) accept it. 256 px input."""
    import torch
    from surveillance import reid_backbone as RB
    m, _, _ = _load_model("fastreid_veriwild", "cpu")
    out = LAB / "candidates" / "reid_veriwild_bot_r50ibn_256.pth"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": RB.BACKBONE, "state_dict": m.state_dict(), "size": 256,
                "scenes": "none held out: VERI-Wild (fast-reid model zoo, BoT R50-IBN-a, GeM p=3)", "train_ids": []}, out)
    chk = RB.load(out)
    print(f"-> {out} ({out.stat().st_size / 1e6:.0f} MB), reloads strictly: {chk.meta}")


def cmd_crops(a):
    """reid_lab/crops.json: [{"key": [stem, tid], "cam", "files": [...], "quality": [...]}] for every path."""
    from surveillance.corridor import reid_lab as L
    cams = L.load_cameras(partial=True, refresh=a.refresh)
    out = []
    idx_cache = {}
    for cam, ps in cams.items():
        for p in ps:
            stem = p["stem"]
            if stem not in idx_cache:
                by = defaultdict(list)
                f = RESULTS / stem / "corridor" / "crops" / "index.jsonl"
                for line in open(f):
                    r = json.loads(line)
                    by[r["tid"]].append(r)
                idx_cache[stem] = by
            rows = [r for t in p.get("tids", [p["tid"]]) for r in idx_cache[stem].get(int(t), [])]
            rows.sort(key=lambda r: -r["score"])
            rows = rows[:a.top]
            out.append({"key": [stem, int(p["tid"])], "cam": cam, "cls": p["cls"],
                        "files": [f"{stem}/corridor/crops/{r['file']}" for r in rows],
                        "score": [r["score"] for r in rows], "sharp": [r.get("sharp", 0) for r in rows],
                        "box": [r["box"] for r in rows]})
    LAB.mkdir(parents=True, exist_ok=True)
    (LAB / "crops.json").write_text(json.dumps(out))
    n = sum(len(o["files"]) for o in out)
    print(f"{len(out)} paths, {n} crops -> {LAB / 'crops.json'}")


def _load_model(name, device):
    import torch
    timm_name, size = MODELS[name]
    if name.startswith("fastreid"):
        # the same ResNet50-IBN-a layout as the team network: rename fast-reid's keys onto reid_backbone.ReIDNet
        from surveillance import reid_backbone as RB
        ck = torch.load(LAB / timm_name, map_location="cpu", weights_only=True)["model"]
        sd = {}
        for k, v in ck.items():
            if k.startswith("backbone."):
                k2 = k[len("backbone."):]
                for a_, b_ in (("conv1.", "body.0."), ("bn1.", "body.1."), ("layer1.", "body.4."), ("layer2.", "body.5."),
                               ("layer3.", "body.6."), ("layer4.", "body.7.")):
                    if k2.startswith(a_):
                        sd[b_ + k2[len(a_):]] = v
                        break
            elif k.startswith("heads.bottleneck.0."):
                sd["neck." + k[len("heads.bottleneck.0."):]] = v
        # pooling has no weights in the checkpoint: GeM p=3 (fast-reid's vehicle configs) or plain average (p=1)
        sd["pool.p"] = torch.tensor([1.0 if name.endswith("_avg") else 3.0])
        m = RB.ReIDNet()
        m.load_state_dict(sd, strict=True)
        m = m.to(device).eval()
        return m, lambda imgs: torch.from_numpy(RB.prepare(imgs, size)), True
    if name == "team":
        from surveillance import reid_backbone as RB
        from surveillance.embed import weights_path
        m = RB.load(weights_path()).to(device).eval()
        return m, lambda imgs: torch.from_numpy(RB.prepare(imgs)), True
    import timm
    kw = {"img_size": size} if "dinov2" in timm_name else {}           # timm's DINOv2 defaults to 518 px
    m = timm.create_model(timm_name, pretrained=True, num_classes=0, **kw).to(device).eval()
    cfg = timm.data.resolve_data_config({}, model=m)
    import numpy as np
    import cv2
    mean = np.array(cfg["mean"], np.float32)
    std = np.array(cfg["std"], np.float32)

    def prep(imgs):
        # the whole vehicle, squashed to a square (as the team model is trained), RGB, model's own normalisation
        x = [cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)
             for i in imgs]
        x = (np.stack(x).astype(np.float32) / 255.0 - mean) / std
        return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())
    return m, prep, True


def cmd_embed(a):
    """reid_lab/feats_<model>.npz: per-crop unit vectors (flip-averaged), with the path index of each crop."""
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)          # tiny activations (denormal floats) can slow a CPU several-fold
    os.environ.setdefault("HF_HOME", str(LAB / "hf"))       # downloads in their own folder
    items = json.loads((LAB / "crops.json").read_text())
    if a.only:
        keep = {tuple(k) for k in json.loads(Path(a.only).read_text())}
        items = [it for it in items if tuple(it["key"]) in keep]
    model, prep, flip = _load_model(a.model, a.device)
    files, owner = [], []
    for i, it in enumerate(items):
        for f in it["files"][:a.top]:
            files.append(f)
            owner.append(i)
    feats = []
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, len(files), a.batch):
            imgs = [cv2.imread(str(RESULTS / f)) for f in files[s:s + a.batch]]
            x = prep(imgs).to(a.device)
            f = model(x)
            if flip:
                f = f + model(torch.flip(x, dims=[3]))
            feats.append(F.normalize(f.float(), dim=1).cpu().numpy())
            if (s // a.batch) % 20 == 0:
                done = s + len(imgs)
                el = time.time() - t0
                print(f"[{a.model}] {done}/{len(files)} crops, {el:.0f} s, ETA {el / done * (len(files) - done):.0f} s",
                      flush=True)
    X = np.concatenate(feats).astype(np.float16)
    keys = np.array([f"{it['key'][0]}|{it['key'][1]}" for it in items])
    np.savez_compressed(LAB / f"feats_{a.model}{a.suffix}.npz", feats=X, owner=np.array(owner, np.int32), keys=keys,
                        files=np.array(files))
    print(f"{a.model}: {len(files)} crops of {len(items)} paths in {time.time() - t0:.0f} s -> feats_{a.model}{a.suffix}.npz")


def load_feats(model):
    """{(stem, tid): (k, d) per-crop unit vectors} from feats_<model>.npz and any feats_<model>+<suffix>.npz."""
    import numpy as np
    res = {}
    for fn in [LAB / f"feats_{model}.npz"] + sorted(LAB.glob(f"feats_{model}+*.npz")):
        if not fn.exists():
            continue
        z = np.load(fn)
        out = defaultdict(list)
        for f, o in zip(z["feats"], z["owner"]):
            out[o].append(f.astype(np.float32))
        keys = z["keys"]
        res.update({(keys[o].split("|")[0], int(keys[o].split("|")[1])): np.stack(v) for o, v in out.items()})
    return res


def cmd_bench(a):
    import numpy as np
    from surveillance.corridor import reid_lab as L
    cams = L.load_cameras(partial=True, refresh=a.refresh)
    T = L.truth_pairs(cams)
    Q = L.queries(cams, T)
    print({c: len(v) for c, v in cams.items()}, f"{len(Q)} plate-known pairs:",
          {f"{x}->{y}": sum(1 for q in Q if (q['ca'], q['cb']) == (x, y)) for x, y in PAIRS})
    V = L.vectors(cams)
    base = L.cos_sims(V, PAIRS)
    methods = {"team (as built)": base}
    C = L.center_per_recording(cams, V)
    methods["team + centre"] = L.cos_sims(C, PAIRS)
    methods["team + centre + PCA256 w.5"] = L.cos_sims(L.pca_whiten(C, 256, 0.5), PAIRS)
    methods["team + k-reciprocal"] = L.k_reciprocal(V, PAIRS)
    methods["team + centre + k-recip x-cam"] = L.k_reciprocal(C, PAIRS, cross_only=True)
    for m in a.models:
        if not (LAB / f"feats_{m}.npz").exists():
            print(f"(no feats_{m}.npz: skipped)")
            continue
        F = load_feats(m)
        # the team model re-embedded here must not overwrite the methods above, which use the pipeline's own vectors
        # for EVERY vehicle: a subset run's masked galleries are smaller, so its ranks are not comparable
        tag = "team (re-embedded)" if m == "team" else m
        cover = {c: np.array([L.key(p) in F for p in ps]) for c, ps in cams.items() if ps}
        if sum(int((~v).sum()) for v in cover.values()):
            tag += " [SUBSET gallery: not comparable]"
        present = {c: np.array([L.key(p) in F for p in ps]) for c, ps in cams.items() if ps}
        missing = sum(int((~v).sum()) for v in present.values())
        mean_vec = {k: v.mean(0) for k, v in F.items()}
        Vm = L.vectors(cams, mean_vec)
        # centre on the vehicles that have features only (a subset run leaves the rest out of every gallery)
        Cm = {}
        for cam, X in Vm.items():
            X = X.copy()
            stems = np.array([p["stem"] for p in cams[cam]])
            for s in set(stems):
                sel = (stems == s) & present[cam]
                if sel.any():
                    X[sel] -= X[sel].mean(0)
            Cm[cam] = L._unit(X) * present[cam][:, None]

        def masked(S):
            out = {}
            for (ca, cb), M in S.items():
                M = M.copy()
                M[~present[ca], :] = -9.0
                M[:, ~present[cb]] = -9.0
                out[(ca, cb)] = M
            return out
        methods[f"{tag}"] = masked(L.cos_sims(Vm, PAIRS))
        methods[f"{tag} + centre"] = masked(L.cos_sims(Cm, PAIRS))
        # set-to-set: each crop's best match in the other set, averaged both ways (centred crops)
        keys = {c: [L.key(p) for p in ps] for c, ps in cams.items() if ps}
        mu = {}
        for cam, ps in cams.items():
            for p in ps:
                if L.key(p) in F:
                    mu.setdefault((cam, p["stem"]), []).append(F[L.key(p)])
        mu = {k: np.concatenate(v).mean(0) for k, v in mu.items()}
        Sset = {}
        for ca, cb in PAIRS:
            if ca not in keys or cb not in keys:
                continue
            M = np.full((len(keys[ca]), len(keys[cb])), -9.0, np.float32)
            ia = [i for i, k in enumerate(keys[ca]) if k in F]
            jb = [j for j, k in enumerate(keys[cb]) if k in F]
            cen = lambda cam, p: L._unit(F[L.key(p)] - mu[(cam, p["stem"])])
            Aset = [cen(ca, cams[ca][i]) for i in ia]
            Bset = [cen(cb, cams[cb][j]) for j in jb]
            for x, i in enumerate(ia):
                for y, j in enumerate(jb):
                    G = Aset[x] @ Bset[y].T
                    M[i, j] = 0.5 * (G.max(1).mean() + G.max(0).mean())
            Sset[(ca, cb)] = M
        methods[f"{tag} + centre, set-to-set"] = Sset
        if m != "team":
            methods[f"fuse team+{tag} (centred)"] = masked(L.fuse(methods["team + centre"], methods[f"{tag} + centre"]))
        if missing:
            print(f"{tag}: {missing} paths without features: left out of every gallery for its methods")
    rep = {}
    for name, S in methods.items():
        r = L.report(Q, S, base)
        rep[name] = r
        print(L.table(name, r))
    human = {}
    if a.answers:
        # the labelling page's answers: {"<cam>|<stem>|<tid>" (later camera): "<cam>|<stem>|<tid>" | "none" | "unsure"}
        pos = {(c, p["stem"], int(p["tid"])): (c, i) for c, ps in cams.items() for i, p in enumerate(ps)}
        ans = json.loads(Path(a.answers).read_text())
        HT = []
        for q, v in ans.items():
            cq = q.split("|")
            if v in ("none", "unsure"):
                continue
            cv = v.split("|")
            kq, kv = (cq[0], cq[1], int(cq[2])), (cv[0], cv[1], int(cv[2]))
            if kq in pos and kv in pos:
                HT.append((pos[kv][0], pos[kv][1], pos[kq][0], pos[kq][1]))
        vals = list(ans.values())
        human["answers"] = {"matched": len(HT), "none": vals.count("none"), "unsure": vals.count("unsure")}
        print("human labels:", human["answers"],
              "(the candidates shown came from the centred and whitened team rankings: a match outside both top-3s is never asked)")
        HQ = L.queries(cams, HT)
        for name, S in methods.items():
            r = L.report(HQ, S, methods["team (as built)"])
            human[name] = r
            print(L.table("HUMAN " + name, r))
    out = {"human_labels": human, "queries": len(Q), "per_pair": {f"{x}->{y}": sum(1 for q in Q if (q['ca'], q['cb']) == (x, y)) for x, y in PAIRS},
           "classes": sorted({(q["cls_a"], q["cls_b"]) for q in Q}), "retrieval": rep}
    if a.links:
        out["links"] = {}
        for name in a.link_methods or ["team (as built)", "team + centre"]:
            for cap in (4.0, 8.0):
                r = L.link_eval(cams, methods[name], cap)
                out["links"][f"{name} | cap {cap:g}"] = r.get("pooled")
                print(f"LINKS {name:32} cap {cap:g}: " + "; ".join(
                    f"{p}: P {v['precision']} {v['precision_95']} (n {v['links_judged']}) R {v['recall']} (n {v['truth_pairs']})"
                    for p, v in (r.get("pooled") or {}).items() if v["links_judged"]))
    (LAB / "bench.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"-> {LAB / 'bench.json'}")


def cmd_label_page(a):
    """reid_lab/label.html: vehicles of the classes plates cannot check. For each one at the later camera, its 6
    most alike gated candidates at the earlier camera (alternately from the centred and the whitened ranking),
    shuffled; the person clicks the match or
    'none of these'. Answers stay in the browser until downloaded (no server)."""
    import html
    import random
    import shutil
    import numpy as np
    from surveillance.corridor import reid_lab as L
    cams = L.load_cameras(partial=True)
    V = L.center_per_recording(cams, L.vectors(cams))
    S = L.cos_sims(V, PAIRS)
    S2 = L.cos_sims(L.pca_whiten(V, 1024, 1.0), PAIRS)       # a second ranking, so the labels favour neither
    rng = random.Random(7)
    img_dir = LAB / "label_img"
    img_dir.mkdir(parents=True, exist_ok=True)
    crops = {tuple(it["key"]): it["files"] for it in json.loads((LAB / "crops.json").read_text())}

    def pic(p):
        fs = crops.get(L.key(p)) or []
        if not fs:
            return None
        dst = img_dir / f"{p['stem']}_{p['tid']}.jpg"
        if not dst.exists():
            shutil.copy(RESULTS / fs[0], dst)
        return f"label_img/{dst.name}"
    want = {"CNG", "Easybike", "Leguna", "Motorbike", "Bicycle", "Rickshaw", "Van", "Bus", "Truck"}
    items = []
    for ca, cb in PAIRS[:2]:
        if not cams.get(ca) or not cams.get(cb):
            continue
        from surveillance.corridor.trajectories import group_of
        by_g = defaultdict(list)
        for j, b in enumerate(cams[cb]):
            if b["cls"] in want:
                by_g[group_of(b["cls"])].append(j)
        for v in by_g.values():
            rng.shuffle(v)
        B = []                                   # round-robin over class groups: every kind gets questions
        while any(by_g.values()):
            for g in sorted(by_g):
                if by_g[g]:
                    B.append(by_g[g].pop())
        for j in B:
            b = cams[cb][j]
            g = [i for i, x in enumerate(cams[ca]) if L.gate_ok(x, b)]
            if not g:
                continue
            top = []
            for i in [x for pair in zip(sorted(g, key=lambda i: -S[(ca, cb)][i, j]),
                                        sorted(g, key=lambda i: -S2[(ca, cb)][i, j])) for x in pair]:
                if i not in top:
                    top.append(i)
                if len(top) == 6:
                    break
            rng.shuffle(top)
            qb = pic(b)
            cand = [(i, pic(cams[ca][i])) for i in top]
            if not qb or any(c is None for _, c in cand):
                continue
            items.append((ca, cb, j, b, cand))
            if len([x for x in items if x[0] == ca]) >= a.n // 2:
                break
    rows = []
    for k, (ca, cb, j, b, cand) in enumerate(items, 1):
        qid = f"{cb}|{b['stem']}|{b['tid']}"
        cs = "".join(f'<label class="c"><input type="radio" name="q{k}" value="{ca}|{cams[ca][i]["stem"]}|{cams[ca][i]["tid"]}">'
                     f'<img src="{html.escape(src)}" alt="candidate"><span>{html.escape(cams[ca][i]["cls"])} · '
                     f'{b["t0"] - cams[ca][i]["t1"]:.0f} s earlier</span></label>' for i, src in cand)
        rows.append(f'<section class="it" data-q="{html.escape(qid)}"><h2>{k}. {html.escape(b["cls"])} at {cb.title()}'
                    f'</h2><div class="row"><figure class="q"><img src="{html.escape(pic(b))}" alt="query"><figcaption>'
                    f'{cb.title()}</figcaption></figure><div class="cands">{cs}<label class="c none"><input type="radio" '
                    f'name="q{k}" value="none">None of these</label><label class="c none"><input type="radio" name="q{k}" '
                    f'value="unsure">Can\'t tell</label></div></div></section>')
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Which one is it? (ReID labels)</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
body{{font:15px/1.4 system-ui,sans-serif;margin:0;background:#f4f6f8;color:#16202b}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:16px;align-items:center;z-index:2}}
main{{max-width:1200px;margin:0 auto;padding:12px}} .it{{background:#fff;border:1px solid #dde3ea;border-radius:10px;padding:12px;margin:12px 0}}
h2{{font-size:16px;margin:0 0 8px}} .row{{display:flex;gap:16px}} figure{{margin:0}} .q img{{width:220px;height:220px;object-fit:contain;background:#000;border-radius:6px}}
.cands{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;flex:1}} .c{{display:flex;flex-direction:column;gap:4px;border:2px solid transparent;border-radius:8px;padding:4px;cursor:pointer;font-size:12px}}
.c img{{width:100%;height:150px;object-fit:contain;background:#000;border-radius:6px}} .c:has(input:checked){{border-color:#3e8cff;background:#eef5ff}}
.none{{justify-content:center;align-items:center;font-size:14px;border:1px dashed #aab}} button{{font:inherit;padding:6px 12px;border-radius:8px;border:1px solid #3e8cff;background:#3e8cff;color:#fff;cursor:pointer}}
</style></head><body><header><b>Which earlier picture is the same vehicle?</b><span id="n"></span><button id="save">Download answers</button></header><main>
<p>Left: a vehicle at the later camera. Right: the vehicles at the earlier camera that could be it (right type, plausible travel time), in random order.
Click the same vehicle, "None of these" if it is not there, or "Can't tell". Answers stay in this browser until you download them;
send the file to the team (scored by tools/reid_lab.py).</p>{"".join(rows)}</main><script>
const KEY="reid-label-answers"; const ans=JSON.parse(localStorage.getItem(KEY)||"{{}}");
const upd=()=>document.getElementById("n").textContent=`${{Object.keys(ans).length}} / {len(items)} answered`;
document.querySelectorAll(".it").forEach(it=>{{const q=it.dataset.q; it.querySelectorAll("input").forEach(r=>{{ if(ans[q]===r.value) r.checked=true;
 r.addEventListener("change",()=>{{ans[q]=r.value; localStorage.setItem(KEY,JSON.stringify(ans)); upd();}});}});}});
document.getElementById("save").onclick=()=>{{const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([JSON.stringify(ans,null,1)],{{type:"application/json"}})); a.download="reid_label_answers.json"; a.click();}};
upd();</script></body></html>'''
    (LAB / "label.html").write_text(page)
    print(f"{len(items)} questions -> {LAB / 'label.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("crops")
    s.add_argument("--top", type=int, default=3)
    s.add_argument("--refresh", action="store_true", help="rebuild reid_lab/cameras.pkl from the results")
    s.set_defaults(fn=cmd_crops)
    s = sub.add_parser("embed")
    s.add_argument("--model", choices=sorted(MODELS), required=True)
    s.add_argument("--device", default="cpu")
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--top", type=int, default=3)
    s.add_argument("--only", help="JSON list of [stem, tid] keys to embed (default: all)")
    s.add_argument("--suffix", default="", help="'+name': write feats_<model>+name.npz, merged with the others on load")
    s.set_defaults(fn=cmd_embed)
    s = sub.add_parser("convert-fastreid")
    s.set_defaults(fn=cmd_convert_fastreid)
    s = sub.add_parser("bench")
    s.add_argument("--models", nargs="*", default=["dinov2_s", "clip_b16", "team"])
    s.add_argument("--links", action="store_true", help="also the matcher's link precision / recall (slower)")
    s.add_argument("--link-methods", nargs="*")
    s.add_argument("--answers", help="the labelling page's downloaded answers (reid_label_answers.json)")
    s.add_argument("--refresh", action="store_true")
    s.set_defaults(fn=cmd_bench)
    s = sub.add_parser("label-page")
    s.add_argument("--n", type=int, default=80)
    s.set_defaults(fn=cmd_label_page)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
