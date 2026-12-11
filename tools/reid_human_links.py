"""Matcher links vs the team's labels (non-car classes) and vs plates, for: centred (current) and centred + whitened.
Costs fitted on all plate pairs (as `build` does). Labels: {"cam|stem|tid" (later): "cam|stem|tid" (earlier) | none | unsure}."""
import argparse, copy, json, sys
sys.path.insert(0, ".")
sys.path.insert(0, "tools")
import corridor as C
from surveillance.corridor import evaluate as EV, match as MT, reid_post as RP

ans = json.load(open(sys.argv[1]))
a = argparse.Namespace(packs=[str(C.DEFAULT_DATA / "corridor" / "results")], data=str(C.DEFAULT_DATA),
                       calib_file=str(C.SITE_CALIB), scene=str(C.DEFAULT_DATA / "corridor" / "scene" / "osm_scene.json"),
                       partial=False)
recs, cal, scene, packs, base = C._load_paths(a)
idx = {(c, p["stem"], int(p["tid"])): i for c, ps in base.items() for i, p in enumerate(ps)}
truth, nones = [], []
for q, v in ans.items():
    cq, sq, tq = q.split("|")
    kq = (cq, sq, int(tq))
    if kq not in idx:
        continue
    if v == "none":
        nones.append(kq)
    elif v != "unsure":
        cv, sv, tv = v.split("|")
        kv = (cv, sv, int(tv))
        if kv in idx:
            truth.append((kv, kq))
print(f"labels usable: {len(truth)} matches, {len(nones)} 'none'")

configs = {"centred (current)": dict(whiten=False),
           "centred + whitened 256 w.5": dict(whiten=True, dim=256, shrink=0.5),
           "centred + whitened 1024": dict(whiten=True, dim=1024, shrink=1.0)}
for name, kw in configs.items():
    cams = copy.deepcopy(base)
    RP.postprocess(cams, **kw)
    params = MT.fit_costs(MT.plate_pairs(cams))
    links = MT.link(cams, use_plates=False, params=params, log=lambda *x: None)
    by_to = {(l["to"], l["b"]): (l["from"], l["a"]) for l in links}
    right = wrong = missed = 0
    cls = {}
    for kv, kq in truth:
        got = by_to.get((kq[0], idx[kq]))
        c = base[kq[0]][idx[kq]].get("cls", "?")
        r = cls.setdefault(c, [0, 0, 0])
        if got is None:
            missed += 1; r[2] += 1
        elif got == (kv[0], idx[kv]):
            right += 1; r[0] += 1
        else:
            wrong += 1; r[1] += 1
    linked_none = sum(1 for kq in nones if (kq[0], idx[kq]) in by_to)
    plates = EV.plate_check(cams, links)
    print(f"\n{name}: costs reid_mid {params and params.get('reid_mid')} reid_scale {params and params.get('reid_scale')}")
    print(f"  LABELS  right {right}  wrong {wrong}  no link {missed}   precision {right / max(1, right + wrong):.3f} "
          f"{EV.wilson(right, right + wrong)}  found {right / max(1, len(truth)):.3f}   ('none' answers that got a link: {linked_none}/{len(nones)})")
    print("  by class (right, wrong, no link):", cls)
    for pair, x in plates.items():
        print(f"  PLATES  {pair:18s} P {x['precision']} {x['precision_95']}  R {x['recall']}  (judged {x['links_judged']})")
