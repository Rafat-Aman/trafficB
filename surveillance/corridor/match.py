"""The same vehicle at Kuril, Shewra and Kurmitola: cross-camera matching on the corridor.

Inputs are the joined vehicle paths of every camera (surveillance/corridor/trajectories.py): metres along the road,
the shared clock, speed, class, colour, the team's ReID vector, and the plate when OCR v4 read one.

For each camera pair in travel order (Kuril -> Shewra, Shewra -> Kurmitola) every vehicle a that LEFT the first
view is compared with every vehicle b that ENTERED the second:
    gates (hard)  same class group (a Car may be read as an MPV, never as a Bus); b appears after a left; the implied
                  average speed over the gap, distance / time, lies between V_MIN and V_MAX
    travel time   log(implied speed / expected speed), expected = mean of a's exit speed and b's entry speed; wide
                  for buses (they stop at the bus stops between the cameras), narrow for the rest
    appearance    the team's ReID cosine (ResNet50-IBN-a, trained for vehicle re-identification), colour name,
                  width on the road
    plate         OPTIONAL. Two confident identical reads -> the pair is forced; two confident different reads
                  (2+ characters apart) -> the pair is forbidden. Off when evaluating against the plates.
Costs add up (log-likelihood style: 0 is neutral, negative is evidence for), and one assignment per camera pair is
solved exactly (Jonker-Volgenant, `lap`) with a "no match" price: a vehicle may leave the road (the Kuril flyover
ramps, side streets), join it, or be missed by a camera, so not everyone must be matched.
A vehicle seen at Kuril and Kurmitola but missed at Shewra (or Shewra was not recording) is linked directly by a
third, stricter pass over the leftovers.

What the matcher does NOT use: where in the road a vehicle drives. Bangladeshi traffic changes lanes freely between
cameras, so the lane is no evidence (the project's rule about inferring anything from lane behaviour).
"""

import math
import re
from collections import Counter

import lap
import numpy as np

from .trajectories import group_of

V_MIN, V_MAX = 0.6, 24.0          # m/s (2 - 86 km/h): the average over a gap of a few hundred metres
SIG_LOGV = {"bus": 0.9, "default": 0.45}
NO_MATCH = 4.0                    # the price of leaving a vehicle unmatched (cost units, see pair_cost)
NO_MATCH_SKIP = 2.0               # stricter for the Kuril -> Kurmitola leftovers
REID_MID, REID_SCALE = 0.55, 0.08  # cosine where the evidence is neutral, and how fast it grows


# The costs below start as reasoned defaults; `fit_costs` replaces the appearance and travel-time parameters with ones
# measured on plate-confirmed pairs (same confident plate at two cameras) against plate-different pairs. PARAMS is
# the live set; `link(..., params=...)` uses a given one.
DEFAULTS = {"reid_mid": REID_MID, "reid_scale": REID_SCALE, "sig_logv": SIG_LOGV["default"], "sig_logv_bus": SIG_LOGV["bus"],
            "slow_factor": 0.6, "logv_center": 0.0, "fitted": False}


def plate_digits(p, min_conf=0.7):
    """The plate's six digits ("12-3456" -> "123456"), or None. The digits are what OCR v4 reads reliably; the Bangla
    series letter and the city word are often confused (CHA/GA, GHA/BA, CHATTOGRAM/DHAKA seen on the same vehicle at
    two cameras), so the digits, not the whole text, are the plate's identity here."""
    t = plate_of(p, min_conf)
    if not t:
        return None
    m = re.search(r"(\d{2})\D?(\d{4})\D*$", t)
    return m.group(1) + m.group(2) if m else None


def digits_apart(a, b):
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def plate_of(p, min_conf=0.7):
    pl = p.get("plate")
    if not pl or not pl.get("text") or pl.get("confidence", 0) < min_conf:
        return None
    return pl["text"].replace(" ", "")


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def pair_cost(a, b, use_plates=True, params=None):
    """Cost of 'a (earlier camera) is b (later camera)', or None when a gate fails. Also returns the terms."""
    P = params or DEFAULTS
    if group_of(a["cls"]) != group_of(b["cls"]) or not a.get("moving", True) or not b.get("moving", True):
        return None, None
    T = b["t0"] - a["t1"]
    D = b["s"][0] - a["s"][-1]
    if T <= 0.2 or D <= 0:
        return None, None
    V = D / T
    if not (V_MIN <= V <= V_MAX):
        return None, None
    terms = {}
    va, vb = max(0.5, a["v"][-1]), max(0.5, b["v"][0])
    v_exp = 0.5 * (va + vb)
    sig = P["sig_logv_bus"] if a["cls"] == "Bus" else P["sig_logv"]
    lv = math.log(V / v_exp) - P.get("logv_center", 0.0)
    if lv < 0:                            # slower than expected: a stop or a queue is common, faster is not
        lv *= P["slow_factor"]
    terms["time"] = 0.5 * (lv / sig) ** 2
    ca = a.get("vec")
    cb = b.get("vec")
    if ca is not None and cb is not None:
        cos = float(np.dot(ca, cb) / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-9))
        # capped at 8 (twice NO_MATCH): a clearly different look can veto a link that only the clock supports
        terms["reid"] = -float(np.clip((cos - P["reid_mid"]) / P["reid_scale"], -P.get("reid_veto", 8.0), 6.0))
        terms["cos"] = round(cos, 3)
    if a.get("colour") and b.get("colour") and "mixed" not in (a["colour"], b["colour"]):
        terms["colour"] = -0.7 if a["colour"] == b["colour"] else 0.7
    wa, wb = a.get("width_m"), b.get("width_m")
    if wa and wb:
        r = abs(math.log(wa / wb))
        terms["width"] = min(2.0, (r / 0.25) ** 2 * 0.5)
    terms["cls"] = -0.3 if a["cls"] == b["cls"] else 0.3
    if use_plates:
        pa, pb = plate_digits(a), plate_digits(b)
        if pa and pb:
            if pa == pb:
                terms["plate"] = -50.0
            elif digits_apart(pa, pb) >= 3:          # one or two digits apart could still be a misread
                return None, {"plate_conflict": (pa, pb)}
    cost = sum(v for k, v in terms.items() if k != "cos")
    terms["implied_kmh"] = round(3.6 * V, 1)
    terms["travel_s"] = round(T, 2)
    return cost, terms


def plate_pairs(cameras, order=("kuril", "shewra", "kurmitola"), min_conf=0.8, t_range=None):
    """Known answers from the plates: (a, b, same) for consecutive cameras, a and b a plausible trip apart (inside
    the speed gates), both plates confident; same = the same six digits, different = 3+ digits apart (one or two
    apart could be a misread of the same plate: left out). t_range limits a's exit time (for a 2-fold split)."""
    out = []
    for ca, cb in zip(order, order[1:]):
        B = [(b, plate_digits(b, min_conf)) for b in cameras.get(cb, [])]
        B = [(b, t) for b, t in B if t]
        for a in cameras.get(ca, []):
            ta = plate_digits(a, min_conf)
            if not ta or (t_range and not (t_range[0] <= a["t1"] < t_range[1])):
                continue
            for b, tb in B:
                T, D = b["t0"] - a["t1"], b["s"][0] - a["s"][-1]
                if T <= 0.2 or D <= 0 or not (V_MIN <= D / T <= V_MAX) or group_of(a["cls"]) != group_of(b["cls"]):
                    continue
                if ta == tb:
                    out.append((a, b, True))
                elif digits_apart(ta, tb) >= 3:
                    out.append((a, b, False))
    return out


def fit_costs(pairs, min_pos=25):
    """Appearance and travel-time parameters measured on known pairs. reid_mid = the cosine where a pair is as likely
    the same vehicle as not (equal densities of the two cosine distributions, logistic fit); reid_scale = how fast
    that evidence grows (the logistic slope, in cost units: one unit = e-fold odds). sig_logv = spread of
    log(implied / expected speed) among true pairs (buses separately). Returns None with too few positives."""
    pos = [(a, b) for a, b, same in pairs if same]
    neg = [(a, b) for a, b, same in pairs if not same]
    if len(pos) < min_pos or len(neg) < min_pos:
        return None
    def cosv(a, b):
        if a.get("vec") is None or b.get("vec") is None:
            return None
        return float(np.dot(a["vec"], b["vec"]) / (np.linalg.norm(a["vec"]) * np.linalg.norm(b["vec"]) + 1e-9))
    xs = [(cosv(a, b), 1) for a, b in pos] + [(cosv(a, b), 0) for a, b in neg]
    xs = [(c, y) for c, y in xs if c is not None]
    c = np.array([x[0] for x in xs])
    y = np.array([x[1] for x in xs], float)
    # logistic regression y ~ sigmoid(w (c - m)), class-balanced, by Newton steps on (w, b)
    wpos = 0.5 / max(1, y.sum())
    wneg = 0.5 / max(1, (1 - y).sum())
    sw = np.where(y == 1, wpos, wneg)
    X = np.c_[c, np.ones_like(c)]
    beta = np.array([10.0, -6.0])
    for _ in range(50):
        z = np.clip(X @ beta, -30, 30)
        pr = 1 / (1 + np.exp(-z))
        g = X.T @ (sw * (pr - y))
        Hm = (X * (sw * pr * (1 - pr))[:, None]).T @ X + 1e-6 * np.eye(2)
        step = np.linalg.solve(Hm, g)
        beta -= step
        if np.abs(step).max() < 1e-6:
            break
    w, b0 = float(beta[0]), float(beta[1])
    mid = -b0 / w if w > 1e-6 else REID_MID
    def logv(a, b, cls_bus):
        T, D = b["t0"] - a["t1"], b["s"][0] - a["s"][-1]
        v_exp = 0.5 * (max(0.5, a["v"][-1]) + max(0.5, b["v"][0]))
        return math.log((D / T) / v_exp)
    lv = [logv(a, b, False) for a, b in pos if a["cls"] != "Bus"]
    lvb = [logv(a, b, True) for a, b in pos if a["cls"] == "Bus"]
    robust = lambda v: float(1.4826 * np.median(np.abs(np.asarray(v) - np.median(v)))) if len(v) >= 8 else None
    out = dict(DEFAULTS)
    out.update(reid_mid=round(float(np.clip(mid, 0.2, 0.9)), 4), reid_scale=round(float(np.clip(1.0 / max(w, 1e-6), 0.02, 0.3)), 4),
               fitted=True, n_pos=len(pos), n_neg=len(neg),
               cos_pos_median=round(float(np.median([x for x, yy in xs if yy == 1])), 3) if any(yy == 1 for _, yy in xs) else None,
               cos_neg_median=round(float(np.median([x for x, yy in xs if yy == 0])), 3) if any(yy == 0 for _, yy in xs) else None)
    s1, s2 = robust(lv), robust(lvb)
    if s1:
        out["sig_logv"] = round(float(np.clip(s1, 0.15, 1.0)), 3)
        out["logv_median"] = round(float(np.median(lv)), 3)
        out["logv_center"] = out["logv_median"]       # true pairs travel faster between the cameras than at them
    if s2:
        out["sig_logv_bus"] = round(float(np.clip(s2, 0.3, 1.5)), 3)
    return out


def assign(A, B, no_match=NO_MATCH, use_plates=True, params=None):
    """One-to-one matches between the vehicles that left camera A and those that entered B.
    Returns [(i, j, cost, terms)]."""
    if not A or not B:
        return []
    big = 1e6
    C = np.full((len(A), len(B)), big)
    T = {}
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            c, terms = pair_cost(a, b, use_plates, params)
            if c is not None:
                C[i, j] = c
                T[(i, j)] = terms
    if not T:
        return []
    _, x, _ = lap.lapjv(C, extend_cost=True, cost_limit=no_match)
    return [(i, int(j), float(C[i, j]), T[(i, int(j))]) for i, j in enumerate(x) if j >= 0 and C[i, j] < big]


def link(cameras, order=("kuril", "shewra", "kurmitola"), use_plates=True, log=print, params=None):
    """cameras: {camera id: [path, ...]}. Gives every path a global id `gid` (shared by the sightings of one
    vehicle) and returns the list of links [{from, to, a, b, cost, terms}]."""
    links = []
    nxt = {}                                # (cam, index) -> (cam, index)
    for ca, cb in zip(order, order[1:]):
        for i, j, c, terms in assign(cameras.get(ca, []), cameras.get(cb, []), use_plates=use_plates, params=params):
            nxt[(ca, i)] = (cb, j)
            links.append({"from": ca, "to": cb, "a": i, "b": j, "cost": round(c, 3), "terms": terms})
    # leftovers: left the first camera unmatched and entered the third unmatched
    if len(order) >= 3:
        ca, cc = order[0], order[2]
        has_prev = {v for v in nxt.values()}
        left = [i for i in range(len(cameras.get(ca, []))) if (ca, i) not in nxt]
        enter = [j for j in range(len(cameras.get(cc, []))) if (cc, j) not in has_prev]
        A = [cameras[ca][i] for i in left]
        Cc = [cameras[cc][j] for j in enter]
        for i, j, c, terms in assign(A, Cc, no_match=NO_MATCH_SKIP, use_plates=use_plates, params=params):
            nxt[(ca, left[i])] = (cc, enter[j])
            links.append({"from": ca, "to": cc, "a": left[i], "b": enter[j], "cost": round(c, 3), "terms": terms,
                          "skipped": order[1]})
    gid = 0
    prev_of = {v: k for k, v in nxt.items()}
    for cam in order:
        for i, p in enumerate(cameras.get(cam, [])):
            if (cam, i) in prev_of:
                continue
            gid += 1
            node = (cam, i)
            while True:
                cameras[node[0]][node[1]]["gid"] = gid
                if node not in nxt:
                    break
                node = nxt[node]
    n_multi = Counter(Counter(p["gid"] for c in order for p in cameras.get(c, [])).values())
    log(f"[match] {len(links)} links; vehicles seen by 1/2/3 cameras: {n_multi.get(1, 0)}/{n_multi.get(2, 0)}/"
        f"{n_multi.get(3, 0)}")
    return links
