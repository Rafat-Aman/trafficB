#!/usr/bin/env python3
"""Which ReID vectors make the best cross-camera matches, measured inside the full matcher (docs/REID_DHAKA.md).

For each method the paths' `vec` is replaced, post-processed as `tools/corridor.py build` does (per-recording centring
+ whitening to 256 dimensions at half strength), and matched with costs fitted on plate pairs:

    plates   2-fold: costs fitted on one half of the timeline's plate pairs, links scored on the other half, pooled
    labels   the team's answers from reid_lab/label.html (buses, CNGs, motorbikes, trucks), costs fitted on all plate
             pairs: per labelled vehicle, did the matcher link it to the vehicle the person picked?

Methods: team (the pipeline's reid.npz), fastreid_veriwild (reid_lab/feats_fastreid_veriwild.npz: run
`tools/reid_lab.py embed --model fastreid_veriwild --top 6` on EVERY path first), and the two fused (the two
post-processed vectors concatenated: cosine = mean of the two cosines). A method is only compared on the same paths:
if any path lacks a vector of a method, the script stops instead of comparing different galleries.

    .venv/bin/python tools/reid_compare.py [--answers dataset11december/corridor/reid_lab/label_answers.json]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import corridor as C                                          # noqa: E402  (tools/corridor.py)
from surveillance.corridor import evaluate as EV, match as MT, reid_post as RP   # noqa: E402

LAB = C.DEFAULT_DATA / "corridor" / "reid_lab"
PAIRS = ("kuril->shewra", "shewra->kurmitola", "kuril->kurmitola")
POST = dict(whiten=True, dim=256, shrink=0.5)                 # = tools/corridor.py _reid_post


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def lab_vectors(model):
    """{(stem, tid): mean of the per-crop unit vectors}."""
    out = {}
    z = np.load(LAB / f"feats_{model}.npz")
    keys = z["keys"]
    acc = {}
    for f, o in zip(z["feats"], z["owner"]):
        acc.setdefault(int(o), []).append(f.astype(np.float32))
    for o, fs in acc.items():
        stem, tid = keys[o].split("|")
        out[(stem, int(tid))] = unit(np.mean(fs, 0))
    return out


def with_vectors(base, vecs, name):
    cams = copy.deepcopy(base)
    missing = 0
    for ps in cams.values():
        for p in ps:
            if p.get("vec") is None:
                continue
            v = vecs.get((p["stem"], int(p["tid"])))
            if v is None:
                missing += 1
            p["vec"] = v
    if missing:
        raise SystemExit(f"{name}: {missing} paths have no vector: embed every path first (no subset comparisons)")
    return cams


def fused(a, b):
    cams = copy.deepcopy(a)
    for cam, ps in cams.items():
        for i, p in enumerate(ps):
            if p.get("vec") is not None:
                p["vec"] = unit(np.concatenate([p["vec"], b[cam][i]["vec"]]))
    return cams


def two_fold(cams):
    allp = MT.plate_pairs(cams)
    times = sorted(p[0]["t1"] for p in allp if p[2])
    cut = times[len(times) // 2]
    tot = {k: [0, 0, 0, 0] for k in PAIRS}                    # right, judged, found, truth
    for fit_rng, test_rng in (((-1, cut), (cut, 1e9)), ((cut, 1e9), (-1, cut))):
        params = MT.fit_costs(MT.plate_pairs(cams, t_range=fit_rng), min_pos=10)
        links = MT.link(cams, use_plates=False, params=params, log=lambda *x: None)
        test = [l for l in links if test_rng[0] <= cams[l["from"]][l["a"]]["t1"] < test_rng[1]]
        for pair, x in EV.plate_check(cams, test, t_range=test_rng).items():
            t = tot[pair]
            if x["links_judged"]:
                t[0] += round(x["precision"] * x["links_judged"]); t[1] += x["links_judged"]
            if x["truth_pairs"]:
                t[2] += round(x["recall"] * x["truth_pairs"]); t[3] += x["truth_pairs"]
    return {k: {"precision": round(r / max(1, j), 3), "precision_95": EV.wilson(r, j), "judged": j,
                "recall": round(f / max(1, n), 3), "recall_95": EV.wilson(f, n), "truth": n} for k, (r, j, f, n) in tot.items()}


def labels(cams, base, answers):
    idx = {(c, p["stem"], int(p["tid"])): i for c, ps in base.items() for i, p in enumerate(ps)}
    params = MT.fit_costs(MT.plate_pairs(cams))
    links = MT.link(cams, use_plates=False, params=params, log=lambda *x: None)
    by_to = {(l["to"], l["b"]): (l["from"], l["a"]) for l in links}
    right = wrong = none_linked = n_none = 0
    missed = 0
    per_cls = {}
    for q, v in answers.items():
        cq, sq, tq = q.split("|")
        kq = (cq, sq, int(tq))
        if kq not in idx or v == "unsure":
            continue
        got = by_to.get((cq, idx[kq]))
        if v == "none":
            n_none += 1
            none_linked += got is not None
            continue
        cv, sv, tv = v.split("|")
        kv = (cv, sv, int(tv))
        if kv not in idx:
            continue
        cls = base[cq][idx[kq]].get("cls", "?")
        r = per_cls.setdefault(cls, [0, 0, 0])
        if got is None:
            missed += 1; r[2] += 1
        elif got == (cv, idx[kv]):
            right += 1; r[0] += 1
        else:
            wrong += 1; r[1] += 1
    return {"right": right, "wrong": wrong, "no_link": missed, "precision_95": EV.wilson(right, right + wrong),
            "per_class_right_wrong_nolink": per_cls, "none_answers": n_none, "none_answers_linked": none_linked}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", default=str(LAB / "label_answers.json"))
    ap.add_argument("--out", default=str(LAB / "compare.json"))
    a = ap.parse_args()
    args = argparse.Namespace(packs=[str(C.DEFAULT_DATA / "corridor" / "results")], data=str(C.DEFAULT_DATA),
                              calib_file=str(C.SITE_CALIB),
                              scene=str(C.DEFAULT_DATA / "corridor" / "scene" / "osm_scene.json"), partial=False)
    _, _, _, _, base = C._load_paths(args)
    answers = json.loads(Path(a.answers).read_text()) if Path(a.answers).exists() else {}
    team = copy.deepcopy(base)
    vw = with_vectors(base, lab_vectors("fastreid_veriwild"), "fastreid_veriwild")
    RP.postprocess(team, **POST)
    RP.postprocess(vw, **POST)
    methods = {"team": team, "fastreid_veriwild": vw, "fused team+veriwild": fused(team, vw)}
    res = {}
    for name, cams in methods.items():
        res[name] = {"plates_2fold": two_fold(cams), "labels": labels(cams, base, answers) if answers else None}
        print(f"\n{name}")
        for pair, x in res[name]["plates_2fold"].items():
            print(f"  PLATES {pair:18s} P {x['precision']:.3f} {x['precision_95']} (n {x['judged']})  "
                  f"R {x['recall']:.3f} {x['recall_95']} (n {x['truth']})")
        if res[name]["labels"]:
            L = res[name]["labels"]
            print(f"  LABELS right {L['right']} wrong {L['wrong']} no link {L['no_link']}  P95 {L['precision_95']}  "
                  f"'none' answers linked {L['none_answers_linked']}/{L['none_answers']}  {L['per_class_right_wrong_nolink']}")
    Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
