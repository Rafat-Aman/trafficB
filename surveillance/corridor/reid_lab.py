"""ReID lab: how well does appearance alone find the same vehicle at the next camera, and what makes it better?

The corridor matcher (match.py) mixes travel time, appearance, colour, width and class. This module isolates the
appearance part so a change to it (a post-processing step, another network, a fine-tuned one) can be measured on
its own before it goes into the matcher, and then measured again inside the matcher.

Ground truth: plates. A vehicle whose plate OCR v4 read confidently (>= 0.8) at two cameras with the SAME SIX
DIGITS, a plausible trip apart (0 < gap < 900 s), is a known pair - the same rule as evaluate.plate_check. The
digits, not the full text, because OCR v4 confuses the Bangla series letter and the city word between cameras.

Retrieval protocol (one query per known pair): the query is the vehicle at the LATER camera; the gallery is every
vehicle at the earlier camera that
    gated      passes the matcher's own gates against the query (same class group, earlier, implied average
               speed 2-86 km/h) - the realistic question: among the vehicles that COULD be this one, is the
               right one the most alike?
    time-only  left the earlier camera 0-900 s before the query entered the later one, any class - harder, closer
               to the usual retrieval benchmarks
Scores: rank-1 (the right vehicle is the most alike) and mAP (one right answer per query, so AP = 1 / its rank).
Bootstrap 95% intervals over queries; methods are compared PAIRED on the same queries (the difference's interval
and the count of queries each one wins).

Biases to keep in mind (also in docs/REID_DHAKA.md): a confident plate needs a close, sharp view, so these are the
easier vehicles and mostly cars; CNGs, motorbikes, rickshaws and buses are under-represented or absent.
"""

import importlib.util
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import match as MT
from .evaluate import MIN_CONF
from .trajectories import CLASS_GROUPS, group_of

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "dataset11december" / "corridor" / "reid_lab"
ORDER = ("kuril", "shewra", "kurmitola")
GROUP_NAME = {i: "/".join(sorted(g)) for i, g in enumerate(CLASS_GROUPS)}


# ---------------------------------------------------------------------------------------------------------------
# data

def load_cameras(partial=True, cache=True, refresh=False):
    """{cam: [path, ...]} exactly as `tools/corridor.py build/eval` sees them (fragments joined, plates attached),
    cached in reid_lab/cameras.pkl. partial=True also uses recordings whose harvest is still running."""
    LAB.mkdir(parents=True, exist_ok=True)
    pk = LAB / "cameras.pkl"
    if cache and pk.exists() and not refresh:
        return pickle.loads(pk.read_bytes())
    spec = importlib.util.spec_from_file_location("corridor_cli", ROOT / "tools" / "corridor.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    import argparse
    a = argparse.Namespace(data=str(cli.DEFAULT_DATA), calib_file=str(cli.SITE_CALIB),
                           scene=str(cli.DEFAULT_DATA / "corridor" / "scene" / "osm_scene.json"),
                           packs=[str(cli.DEFAULT_DATA / "corridor" / "results")], partial=partial)
    _, _, _, packs, cameras = cli._load_paths(a)
    # only recordings with ReID vectors (embed finished)
    for cam in cameras:
        cameras[cam] = [p for p in cameras[cam] if p.get("vec") is not None]
    if cache:
        pk.write_bytes(pickle.dumps(cameras))
    return cameras


def key(p):
    return (p["stem"], int(p["tid"]))


def truth_pairs(cameras, pairs=None):
    """[(ca, ia, cb, ib)] known same-vehicle pairs by six plate digits (see module docstring)."""
    pairs = pairs or [(ORDER[0], ORDER[1]), (ORDER[1], ORDER[2]), (ORDER[0], ORDER[2])]
    out = []
    for ca, cb in pairs:
        A = [(i, MT.plate_digits(p, MIN_CONF)) for i, p in enumerate(cameras.get(ca, []))]
        by = defaultdict(list)
        for j, p in enumerate(cameras.get(cb, [])):
            t = MT.plate_digits(p, MIN_CONF)
            if t:
                by[t].append(j)
        for i, t in A:
            if not t:
                continue
            a = cameras[ca][i]
            for j in by.get(t, []):
                b = cameras[cb][j]
                if 0 < b["t0"] - a["t1"] < 900:
                    out.append((ca, i, cb, j))
    return out


def gate_ok(a, b):
    """The matcher's hard gates (match.pair_cost) without any appearance or plate term."""
    if group_of(a["cls"]) != group_of(b["cls"]) or not a.get("moving", True) or not b.get("moving", True):
        return False
    T = b["t0"] - a["t1"]
    D = b["s"][0] - a["s"][-1]
    if T <= 0.2 or D <= 0:
        return False
    return MT.V_MIN <= D / T <= MT.V_MAX


def queries(cameras, truth):
    """Per known pair: the query and its two galleries (indices into the earlier camera's list)."""
    out = []
    for ca, i, cb, j in truth:
        b = cameras[cb][j]
        A = cameras[ca]
        gated = [k for k, a in enumerate(A) if gate_ok(a, b)]
        tonly = [k for k, a in enumerate(A) if 0 < b["t0"] - a["t1"] < 900]
        out.append({"ca": ca, "cb": cb, "i": i, "j": j, "group": group_of(b["cls"]), "cls_b": b["cls"],
                    "cls_a": A[i]["cls"], "gated": gated, "time_only": tonly, "truth_in_gate": i in gated,
                    "t": float(b["t0"])})
    return out


# ---------------------------------------------------------------------------------------------------------------
# similarity methods: each returns {(ca, cb): S} with S[i, j] = similarity of camera ca's path i and cb's path j

def _unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def vectors(cameras, src=None):
    """{cam: (n, d) float32} from the paths' `vec` or from src {key: vec} (missing -> zeros)."""
    V = {}
    for cam, ps in cameras.items():
        if not ps:
            continue
        if src is None:
            V[cam] = np.stack([np.asarray(p["vec"], np.float32) for p in ps])
        else:
            d = len(next(iter(src.values())))
            V[cam] = np.stack([np.asarray(src.get(key(p), np.zeros(d)), np.float32) for p in ps])
        V[cam] = _unit(V[cam])
    return V


def center_per_recording(cameras, V):
    """Subtract each recording's mean vector and re-normalise: a camera's light, angle and background push all of
    its vectors the same way; removing the shared part leaves what differs between vehicles. Unsupervised."""
    out = {}
    for cam, X in V.items():
        X = X.copy()
        stems = np.array([p["stem"] for p in cameras[cam]])
        for s in set(stems):
            m = stems == s
            X[m] -= X[m].mean(0)
        out[cam] = _unit(X)
    return out


def pca_whiten(V, dim=256, shrink=0.5):
    """PCA fitted on all cameras' vectors pooled (no labels), whitened with shrinkage (eigenvalue^-shrink/2)."""
    X = np.concatenate(list(V.values()))
    mu = X.mean(0)
    U, S, Wt = np.linalg.svd(X - mu, full_matrices=False)
    dim = min(dim, Wt.shape[0])
    P = Wt[:dim].T / (S[:dim] ** shrink + 1e-6)
    return {c: _unit((x - mu) @ P) for c, x in V.items()}


def cos_sims(V, pairs):
    return {(ca, cb): V[ca] @ V[cb].T for ca, cb in pairs if ca in V and cb in V}


def k_reciprocal(V, pairs, k1=20, k2=6, lam=0.3, cross_only=False):
    """k-reciprocal re-ranking (Zhong et al., CVPR 2017; used by the AI City 2020/2021 winners) on the pooled
    vehicles of the two cameras. cross_only: a vehicle's neighbours are looked for at the OTHER camera only (its
    own camera holds different vehicles at the same moment, which pull the neighbourhood the wrong way)."""
    out = {}
    for ca, cb in pairs:
        if ca not in V or cb not in V:
            continue
        X = np.concatenate([V[ca], V[cb]])
        cam = np.r_[np.zeros(len(V[ca]), int), np.ones(len(V[cb]), int)]
        D = _rerank(X, cam if cross_only else None, k1, k2, lam)
        na = len(V[ca])
        out[(ca, cb)] = 1.0 - D[:na, na:]
    return out


def _rerank(X, cam, k1, k2, lam):
    N = len(X)
    orig = np.clip(2.0 - 2.0 * (X @ X.T), 0, None)
    orig = orig / (orig.max(0, keepdims=True) + 1e-12)
    rank_d = orig.copy()
    if cam is not None:                     # same-camera vehicles never count as neighbours (except itself)
        same = cam[:, None] == cam[None, :]
        rank_d[same] = 10.0
        np.fill_diagonal(rank_d, 0.0)
    initial_rank = np.argsort(rank_d, axis=1)
    Vm = np.zeros((N, N), np.float32)
    for i in range(N):
        fwd = initial_rank[i, :k1 + 1]
        bwd = initial_rank[fwd, :k1 + 1]
        recip = fwd[np.where(bwd == i)[0]]
        exp = recip
        for c in recip:
            cf = initial_rank[c, :int(round(k1 / 2)) + 1]
            cb = initial_rank[cf, :int(round(k1 / 2)) + 1]
            cr = cf[np.where(cb == c)[0]]
            if len(np.intersect1d(cr, recip)) > 2 / 3 * len(cr):
                exp = np.append(exp, cr)
        exp = np.unique(exp)
        w = np.exp(-orig[i, exp])
        Vm[i, exp] = w / w.sum()
    if k2 != 1:
        Vq = np.zeros_like(Vm)
        for i in range(N):
            Vq[i] = Vm[initial_rank[i, :k2]].mean(0)
        Vm = Vq
    inv = [np.where(Vm[:, i] != 0)[0] for i in range(N)]
    jac = np.zeros((N, N), np.float32)
    for i in range(N):
        tmin = np.zeros(N, np.float32)
        nz = np.where(Vm[i] != 0)[0]
        for j in nz:
            tmin[inv[j]] += np.minimum(Vm[i, j], Vm[inv[j], j])
        jac[i] = 1 - tmin / (2 - tmin)
    return jac * (1 - lam) + orig * lam


def fuse(*sims, weights=None):
    """Score-level fusion: weighted sum of similarity matrices after per-matrix z-scoring (scales differ)."""
    weights = weights or [1.0] * len(sims)
    out = {}
    for k in sims[0]:
        acc = 0
        for w, s in zip(weights, sims):
            m = s[k]
            ok = m > -8.0                       # -9 marks a vehicle without features (left out)
            acc = acc + w * (m - m[ok].mean()) / (m[ok].std() + 1e-9)
        out[k] = acc / sum(weights)
    return out


# ---------------------------------------------------------------------------------------------------------------
# scoring

def ranks(Q, S, gallery="gated"):
    """Rank of the true vehicle (1 = most alike) per query, None if it is not in the gallery."""
    r = []
    for q in Q:
        g = q[gallery]
        if q["i"] not in g or (q["ca"], q["cb"]) not in S:
            r.append(None)
            continue
        s = S[(q["ca"], q["cb"])][g, q["j"]]
        si = s[g.index(q["i"])]
        r.append(1 + int((s > si).sum()) + 0 * int(((s == si).sum() - 1)))
    return r


def summarize(r, nboot=2000, seed=0):
    x = np.array([v for v in r if v is not None], float)
    if len(x) == 0:
        return {"n": 0}
    r1, ap = (x == 1).astype(float), 1.0 / x
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (nboot, len(x)))
    ci = lambda v: [round(float(np.percentile(v[idx].mean(1), 2.5)), 3), round(float(np.percentile(v[idx].mean(1), 97.5)), 3)]
    return {"n": len(x), "rank1": round(float(r1.mean()), 3), "rank1_95": ci(r1), "mAP": round(float(ap.mean()), 3),
            "mAP_95": ci(ap), "rank5": round(float((x <= 5).mean()), 3), "median_rank": float(np.median(x))}


def paired(r_new, r_old, nboot=2000, seed=0):
    """New minus old on the same queries: mAP difference with a bootstrap 95% interval, rank-1 wins / losses."""
    both = [(a, b) for a, b in zip(r_new, r_old) if a is not None and b is not None]
    if not both:
        return {}
    a = np.array([1 / x for x, _ in both])
    b = np.array([1 / y for _, y in both])
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (nboot, len(d)))
    m = d[idx].mean(1)
    wins = sum(1 for x, y in both if x == 1 and y != 1)
    losses = sum(1 for x, y in both if x != 1 and y == 1)
    return {"d_mAP": round(float(d.mean()), 3), "d_mAP_95": [round(float(np.percentile(m, 2.5)), 3),
                                                             round(float(np.percentile(m, 97.5)), 3)],
            "rank1_wins": wins, "rank1_losses": losses,
            "sign_test_p": round(_sign_p(wins, losses), 3)}


def _sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def report(Q, S, base=None, by_group=True):
    out = {}
    for gal in ("gated", "time_only"):
        r = ranks(Q, S, gal)
        row = {"all": summarize(r)}
        for pair in sorted({(q["ca"], q["cb"]) for q in Q}):
            row[f"{pair[0]}->{pair[1]}"] = summarize([x for x, q in zip(r, Q) if (q["ca"], q["cb"]) == pair])
        if by_group:
            for g in sorted({q["group"] for q in Q}):
                row[GROUP_NAME.get(g, str(g))] = summarize([x for x, q in zip(r, Q) if q["group"] == g])
        if base is not None:
            row["vs_base"] = paired(r, ranks(Q, base, gal))
        out[gal] = row
    return out


# ---------------------------------------------------------------------------------------------------------------
# inside the matcher: link precision / recall against the plates with a given similarity

def with_similarity(cameras, S, penalty_cap=4.0):
    """A pair_cost that takes the appearance cosine from S instead of the paths' vectors (monkey-patched into
    match.py for the duration of a `link`)."""
    pos = {}
    for cam, ps in cameras.items():
        for i, p in enumerate(ps):
            pos[id(p)] = (cam, i)
    orig = MT.pair_cost

    def pc(a, b, use_plates=True, params=None):
        a2, b2 = dict(a), dict(b)
        a2.pop("vec", None)
        b2.pop("vec", None)
        c, terms = orig(a2, b2, use_plates, params)
        if c is None:
            return c, terms
        (ca, i), (cb, j) = pos[id(a)], pos[id(b)]
        M = S.get((ca, cb))
        if M is None:
            return c, terms
        P = params or MT.DEFAULTS
        cos = float(M[i, j])
        t = -float(np.clip((cos - P["reid_mid"]) / P["reid_scale"], -penalty_cap, 6.0))
        terms["reid"], terms["cos"] = t, round(cos, 3)
        return c + t, terms
    return orig, pc


def fit_reid(cameras, S, pairs):
    """match.fit_costs's travel-time fit plus its logistic reid fit on the similarity S (not the paths' vectors)."""
    P = MT.fit_costs(pairs, min_pos=10)
    if P is None:
        return None
    pos = {}
    for cam, ps in cameras.items():
        for i, p in enumerate(ps):
            pos[id(p)] = (cam, i)
    xs, ys = [], []
    for a, b, same in pairs:
        (ca, i), (cb, j) = pos[id(a)], pos[id(b)]
        M = S.get((ca, cb))
        if M is None:
            continue
        xs.append(float(M[i, j]))
        ys.append(1.0 if same else 0.0)
    c, y = np.array(xs), np.array(ys)
    sw = np.where(y == 1, 0.5 / max(1, y.sum()), 0.5 / max(1, (1 - y).sum()))
    X = np.c_[c, np.ones_like(c)]
    beta = np.array([10.0, -6.0])
    for _ in range(100):
        pr = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        g = X.T @ (sw * (pr - y))
        H = (X * (sw * pr * (1 - pr))[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-7:
            break
    w, b0 = float(beta[0]), float(beta[1])
    if w > 1e-6:
        P["reid_mid"] = float(-b0 / w)
        P["reid_scale"] = float(np.clip(1.0 / w, 0.005, 10.0))
    return P


def link_eval(cameras, S, penalty_cap=4.0):
    """evaluate.plate_check with the matcher run WITHOUT plates, 2-fold by timeline halves exactly as
    `tools/corridor.py eval`, the appearance cosine taken from S. Returns {fold: scores}."""
    from .evaluate import plate_check
    orig, pc = with_similarity(cameras, S, penalty_cap)
    MT.pair_cost = pc
    try:
        allp = MT.plate_pairs(cameras)
        times = sorted(p[0]["t1"] for p in allp if p[2])
        res = {}
        if len(times) < 20:
            return res
        cut = times[len(times) // 2]
        for name, fit_rng, test_rng in (("fold1", (-1, cut), (cut, 1e9)), ("fold2", (cut, 1e9), (-1, cut))):
            params = fit_reid(cameras, S, MT.plate_pairs(cameras, t_range=fit_rng))
            links = MT.link(cameras, use_plates=False, params=params, log=lambda *x: None)
            test = [l for l in links if test_rng[0] <= cameras[l["from"]][l["a"]]["t1"] < test_rng[1]]
            res[name] = plate_check(cameras, test, t_range=test_rng)
        # pooled over the two folds
        pooled = {}
        for fold in res.values():
            for pair, s in fold.items():
                acc = pooled.setdefault(pair, {"judged": 0, "good": 0, "truth": 0, "found": 0})
                if s["links_judged"]:
                    acc["judged"] += s["links_judged"]
                    acc["good"] += round(s["precision"] * s["links_judged"])
                if s["truth_pairs"]:
                    acc["truth"] += s["truth_pairs"]
                    acc["found"] += round(s["recall"] * s["truth_pairs"])
        from .evaluate import wilson
        res["pooled"] = {p: {"precision": round(v["good"] / v["judged"], 3) if v["judged"] else None,
                             "precision_95": wilson(v["good"], v["judged"]), "links_judged": v["judged"],
                             "recall": round(v["found"] / v["truth"], 3) if v["truth"] else None,
                             "recall_95": wilson(v["found"], v["truth"]), "truth_pairs": v["truth"]}
                         for p, v in pooled.items()}
        return res
    finally:
        MT.pair_cost = orig


def table(name, rep):
    """One compact line per gallery: n, rank-1 [CI], mAP [CI], and the paired difference to the base method."""
    lines = []
    for gal, row in rep.items():
        a = row["all"]
        if not a.get("n"):
            continue
        s = (f"{name:28} {gal:9} n={a['n']:3d} rank1 {a['rank1']:.3f} [{a['rank1_95'][0]:.2f},{a['rank1_95'][1]:.2f}]"
             f" mAP {a['mAP']:.3f} [{a['mAP_95'][0]:.2f},{a['mAP_95'][1]:.2f}]")
        vb = row.get("vs_base")
        if vb:
            s += (f"  vs base dmAP {vb['d_mAP']:+.3f} [{vb['d_mAP_95'][0]:+.3f},{vb['d_mAP_95'][1]:+.3f}]"
                  f" r1 +{vb['rank1_wins']}/-{vb['rank1_losses']} p={vb['sign_test_p']}")
        lines.append(s)
    return "\n".join(lines)
