#!/usr/bin/env python3
"""Appearance limits of trajectories.py (duplicate ids, fragment joins) for a second ReID network.

Cosines are not on the same scale across networks, so a limit set by hand for the team's network (0.40 / 0.45) is
carried over by quantile: the share of CLEARLY DIFFERENT vehicles below the limit stays the same. Clearly different =
two tracks of one recording that overlap in time by at least a second and are more than 15 m apart along the road
the whole time. Also reports, for the geometric candidates of each step (before any appearance test), the share each
network would refuse, so a new limit can be checked against the old behaviour.

Needs every recording's reid_team.npz (the team's vectors, kept when re-embedding) and reid.npz (the new network):

    .venv/bin/python tools/reid_limits.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import corridor as C                                    # noqa: E402
from surveillance.corridor import site, trajectories as TR   # noqa: E402

TEAM_LIMITS = {"dup": 0.40, "join": 0.45}


def paths_with(pk, cr, cam_s, frame_t, reid, info):
    return TR.build(pk, cr, cam_s, cr["x_mid"], frame_t, reid, info, log=lambda *x: None)


def pairs(paths):
    """(negatives, duplicate candidates, join candidates) as lists of (i, j) index pairs."""
    neg, dup, join = [], [], []
    for i, a in enumerate(paths):
        ta = np.asarray(a["t"])
        for j in range(i + 1, len(paths)):
            b = paths[j]
            if TR.group_of(a["cls"]) != TR.group_of(b["cls"]):
                continue
            lo, hi = max(a["t0"], b["t0"]), min(a["t1"], b["t1"])
            tb = np.asarray(b["t"])
            if hi - lo >= TR.DUP_MIN_OVERLAP_S:
                m = (tb >= lo) & (tb <= hi)
                if m.sum() >= 2:
                    gap_s = np.abs(np.interp(tb[m], ta, a["s"]) - np.asarray(b["s"])[m])
                    gap_d = np.abs(np.interp(tb[m], ta, a["d"]) - np.asarray(b["d"])[m])
                    pos_m, lat_m = TR.DUP_TWO_WHEEL if (a["cls"] in TR.TWO_WHEEL or b["cls"] in TR.TWO_WHEEL) \
                        else (TR.DUP_POS_M, TR.DUP_LAT_M)
                    if gap_s.mean() <= pos_m and gap_d.mean() <= lat_m:
                        dup.append((i, j))
                    if hi - lo >= 1.0 and gap_s.min() > 15.0:
                        neg.append((i, j))
            for x, y in ((a, b), (b, a)):           # join: y starts where x would be, shortly after x ends
                gap = y["t0"] - x["t1"]
                if not (-0.2 <= gap <= TR.JOIN_GAP_S):
                    continue
                va = x["v"][-1]
                ds = abs(y["s"][0] - (x["s"][-1] + va * max(gap, 0.0)))
                dd = abs(y["d"][0] - x["d"][-1])
                if ds <= TR.JOIN_POS_M + 0.25 * abs(va) * max(gap, 0.5) and dd <= TR.JOIN_LAT_M:
                    join.append((i, j))
    return neg, dup, join


def main():
    import argparse
    a = argparse.Namespace(data=str(C.DEFAULT_DATA), calib_file=str(C.SITE_CALIB),
                           scene=str(C.DEFAULT_DATA / "corridor" / "scene" / "osm_scene.json"),
                           packs=[str(C.DEFAULT_DATA / "corridor" / "results")], partial=False)
    recs = site.load(a.data)
    cal = json.loads(Path(a.calib_file).read_text())
    res = {"team": {"neg": [], "dup": [], "join": []}, "new": {"neg": [], "dup": [], "join": []}}
    model = None
    for cam, lst in recs.items():
        for r in lst:
            pk = Path(a.packs[0]) / r.stem
            d = pk / "corridor"
            if not (d / "reid_team.npz").exists() or not (d / "reid.npz").exists() or r.stem not in cal["recordings"]:
                print(f"{r.stem}: skipped (needs reid_team.npz and reid.npz)")
                continue
            team, new = dict(np.load(d / "reid_team.npz")), dict(np.load(d / "reid.npz"))
            model = str(new.get("model", "?"))
            info = json.loads((d / "track_info.json").read_text())
            cr = cal["recordings"][r.stem]
            P_t = paths_with(pk, cr, cal["cameras"][cam]["s"], r.frame_t, team, info)
            P_n = paths_with(pk, cr, cal["cameras"][cam]["s"], r.frame_t, new, info)
            assert [p["tid"] for p in P_t] == [p["tid"] for p in P_n]
            neg, dup, join = pairs(P_t)
            for name, P in (("team", P_t), ("new", P_n)):
                for kind, lst2 in (("neg", neg), ("dup", dup), ("join", join)):
                    for i, j in lst2:
                        c = TR._cos(P[i].get("vec"), P[j].get("vec"))
                        if c is not None:
                            res[name][kind].append(c)
            print(f"{r.stem}: {len(neg)} clearly different pairs, {len(dup)} duplicate candidates, {len(join)} join candidates")
    out = {"model": model}
    for kind, lim in (("dup", TEAM_LIMITS["dup"]), ("join", TEAM_LIMITS["join"])):
        nt, nn = np.array(res["team"]["neg"]), np.array(res["new"]["neg"])
        q = float((nt < lim).mean())
        new_lim = float(np.quantile(nn, q))
        cand_t, cand_n = np.array(res["team"][kind]), np.array(res["new"][kind])
        out[kind] = {"team_limit": lim, "share_of_different_below": round(q, 4), "new_limit": round(new_lim, 3),
                     "candidates": len(cand_t),
                     "refused_team": round(float((cand_t < lim).mean()), 4) if len(cand_t) else None,
                     "refused_new": round(float((cand_n < new_lim).mean()), 4) if len(cand_n) else None,
                     "different_median_team": round(float(np.median(nt)), 3),
                     "different_median_new": round(float(np.median(nn)), 3),
                     "candidates_median_team": round(float(np.median(cand_t)), 3) if len(cand_t) else None,
                     "candidates_median_new": round(float(np.median(cand_n)), 3) if len(cand_n) else None}
    print(json.dumps(out, indent=1))
    (C.DEFAULT_DATA / "corridor" / "reid_lab" / "limits.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
