"""What is each lane for? Turns detected markings plus observed traffic into per-lane rules and a plain summary.

Stage `run(cache_dir, opts)`; runs after `roadmarks` and before `rules`. Writes, under <cache>/roadrules/:
  roadrules.json  {"version": 1, "views": [{"id", "lanes": [{"id", "allowed", "source", "confidence", "evidence",
                  "summary"}], "notes": [...]}], "notes": [...], "vlm": {...}}
                  `source` is the evidence the answer rests on: "arrows" | "vlm" | "traffic" | "default".
  lanes.json      per view, the lanes in the SAME shape as roadmarks.json's `lanes` but with the refined `allowed`
                  (turns.detect prefers this file over roadmarks.json). `allowed` is filled only from markings
                  ("arrows", "vlm"): a guess from traffic is kept as `allowed_guess` and `allowed` stays [] ("unknown,
                  enforce nothing"), because what drivers DO is not what is ALLOWED.

LANE COMPLETION (default; opts["complete"]="0" keeps B's own lanes). B's detector gives paint, not lanes, and its lanes
are incomplete where a queue never clears. complete_view() keeps only trustworthy lines (long, straight, on real
background, in one lane fan), fits the fan (vanishing point + lane width, the width checked against the cars' own width),
extends it over the footprint traffic uses with VIRTUAL boundaries (VB1.., listed under `virtual_lines` in lanes.json,
never paint), and tiles gap-free lanes. Markings are assigned to lanes by containment. A short view inherits the lanes of
the nearest trustworthy view through the registration of the two background pictures, or gets no lanes and a note.

EVIDENCE, in this order of trust (a later source never overrides an earlier one):
  1. arrow markings inside the lane (shape-classified by the roadmarks stage);
  2. a vision-language model's reading of each marking crop and of the whole background picture, when it is reachable;
  3. traffic statistics from turns.analyse(): per lane the share of vehicles going straight / changing lane / turning
     and the direction of travel. They flag contradictions ("arrow says straight, 30 % of vehicles turn left here") and
     give a low-confidence guess only for a lane with no marking.

THE VLM CLIENT talks to an OpenAI-compatible chat endpoint (base URL env QWEN_BASE_URL, key env DASHSCOPE_API_KEY,
model opts["vlm_model"], default qwen3-vl-plus) with the standard library only. It forces a constrained answer and
treats anything else as `cannot_tell`. A missing variable, an HTTP error or the account refusal
(AccessDenied.Unpurchased) turns the client off for the rest of the run and is written once into `notes`; the stage
completes from evidence 1 and 3. This file never reads .env; whoever runs the stage exports the variables.
"""

import base64
import json
import math
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from . import turns

VERSION = 1

DEFAULT_MODEL = "qwen3-vl-plus"
VLM_TIMEOUT_S = 60          # one answer is a few tokens; a call that takes longer is a dead endpoint
VLM_MAX_TOKENS = 24         # the constrained answers are one or two words
ANSWERS = ("straight", "left", "right", "straight_left", "straight_right", "left_right", "u_turn", "not_a_marking",
           "cannot_tell")
ARROW_ALLOWED = {"straight": ["straight"], "left": ["left"], "right": ["right"], "u_turn": ["u_turn"],
                 "straight_left": ["straight", "left"], "straight_right": ["straight", "right"],
                 "left_right": ["left", "right"]}
CROP_QUESTION = ("This is a crop of paint on a road seen from behind a vehicle. Which marking is it? Answer with "
                 "exactly one of: straight, left, right, straight_left, straight_right, left_right, u_turn, "
                 "text:<the words, lower case>, not_a_marking, cannot_tell. 'straight' is an arrow pointing the way "
                 "the vehicles drive. Answer with that one token and nothing else.")
LANE_QUESTION = ("The road picture has lanes labelled with ids like LN1. For EACH labelled lane answer on its own "
                 "line as '<id>: <answer>' where <answer> is exactly one of: straight, left, right, straight_left, "
                 "straight_right, left_right, u_turn, cannot_tell. It is the movement the paint on that lane allows. "
                 "If the lane has no arrow, answer cannot_tell. Nothing else.")
UNPURCHASED = "AccessDenied.Unpurchased"

# ---- traffic statistics
MIN_LANE_VEHICLES = 6       # fewer vehicles than this in a lane say nothing about its use
CONTRADICTION_SHARE = 0.05  # this share of a lane's vehicles doing what its marking forbids is worth a note (a
#                             marking is the rule: even a few violators of it are a finding)
CONTRADICTION_MIN = 2       # ... if at least this many did it
GUESS_STRAIGHT = 0.8        # a lane with no marking where this share goes straight is probably straight-only
GUESS_TURN = 0.2            # ... and where this share turns one way it probably allows that turn
GUESS_MAX_CONF = 0.45       # a traffic guess never rises above this: it describes behaviour, not the rule
LANE_STAY_S = 1.0           # a vehicle counts for the lane it spent most time in, if it was there at least this long


# =============================================================================================== VLM client

def _http_post(url, headers, body, timeout):
    """POST json; returns (status, text). Everything the network can do is turned into a status (0 = no answer) so
    the caller has one path; tests replace this function."""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read().decode("utf-8", "replace")
        except Exception:
            return e.code, ""
    except Exception as e:                         # DNS, refused, timeout, TLS: none of them is an answer
        return 0, f"{type(e).__name__}: {e}"


def _token(text, allow_text):
    """The normalised answer token of a reply's first line, or None when it is not exactly one allowed answer."""
    if not isinstance(text, str) or not text.strip():
        return None
    first = text.strip().splitlines()[0].strip().strip("'\"`* .")
    low = first.lower()
    if low.startswith("text:"):
        words = re.sub(r"[^\w .'-]", "", low[5:]).strip()[:40]
        return f"text:{words}" if allow_text and words else None
    tok = low.replace("-", "_").replace(" ", "_")
    return tok if tok in ANSWERS else None


def constrain(text, allow_text=True):
    """The one allowed token in a model reply, else 'cannot_tell'. Accepts surrounding quotes, case, trailing
    punctuation and a 'text:<words>' answer; refuses everything else, including a sentence that merely contains an
    allowed word (the model must obey the format, otherwise nothing is learned)."""
    return _token(text, allow_text) or "cannot_tell"


class VlmClient:
    """Constrained question answering over an image. `available` is False from the start (missing configuration) or
    after the first failure; `status` says why, once, in words for the notes."""

    def __init__(self, opts=None, env=None):
        opts = opts or {}
        env = os.environ if env is None else env
        self.model = opts.get("vlm_model") or DEFAULT_MODEL
        self.base = (env.get("QWEN_BASE_URL") or "").rstrip("/")
        self.key = env.get("DASHSCOPE_API_KEY") or ""
        self.disabled = opts.get("vlm") in ("0", "off", "false")
        self.calls = 0
        self.status = None
        if self.disabled:
            self.status = "vlm switched off by option"
        elif not self.base or not self.key:
            missing = [n for n, v in (("QWEN_BASE_URL", self.base), ("DASHSCOPE_API_KEY", self.key)) if not v]
            self.status = f"vlm unavailable: {', '.join(missing)} not set"

    @property
    def available(self):
        return self.status is None

    def _fail(self, why):
        if self.status is None:
            self.status = f"vlm unavailable: {why}"

    def ask(self, image_bgr, question, allow_text=True, raw=False):
        """Answer for one image: a constrained token (or, with raw=True, the model's raw reply, for the multi-line
        lane question). 'cannot_tell' whenever the client is off or the reply is not in the format."""
        if not self.available:
            return "" if raw else "cannot_tell"
        import cv2
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return "" if raw else "cannot_tell"
        url = self.base + "/chat/completions"
        body = json.dumps({"model": self.model, "temperature": 0, "max_tokens": VLM_MAX_TOKENS * (8 if raw else 1),
                           "messages": [{"role": "user", "content": [
                               {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                                                   base64.b64encode(buf.tobytes()).decode()}},
                               {"type": "text", "text": question}]}]}).encode()
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        self.calls += 1
        status, text = _http_post(url, headers, body, VLM_TIMEOUT_S)
        if status != 200:
            if UNPURCHASED in text:
                self._fail(f"the account refuses model calls ({UNPURCHASED})")
            elif status == 0:
                self._fail(f"no answer from the endpoint ({text[:120]})")
            else:
                self._fail(f"HTTP {status} from the endpoint ({text[:120].strip()})")
            return "" if raw else "cannot_tell"
        try:
            reply = json.loads(text)["choices"][0]["message"]["content"]
            if isinstance(reply, list):
                reply = " ".join(p.get("text", "") for p in reply if isinstance(p, dict))
        except (ValueError, KeyError, IndexError, TypeError):
            self._fail("the reply was not a chat completion")
            return "" if raw else "cannot_tell"
        return reply if raw else constrain(reply, allow_text)


def parse_lane_answers(reply, lane_ids):
    """{lane_id: answer} from the multi-line reply '<id>: <answer>'; any line not in the format, an unknown id or
    an answer outside the set is dropped (those lanes stay cannot_tell)."""
    out = {}
    for line in (reply or "").splitlines():
        m = re.match(r"^\s*[*\-]?\s*(\w+)\s*:\s*(.+?)\s*$", line)
        if m and m.group(1) in lane_ids:
            ans = _token(m.group(2), allow_text=False)
            if ans:
                out[m.group(1)] = ans
    return out


# =============================================================================================== evidence

def _point_in_poly(p, poly):
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


def lane_markings(view, lane):
    """The marking dicts that belong to a lane: the ones it lists as evidence plus any whose centre lies inside it."""
    poly = np.asarray(lane["polygon"], float).reshape(-1, 2)
    listed = set(lane.get("evidence") or [])
    out = []
    for m in view.get("markings", []):
        c = None
        if m.get("polygon"):
            c = np.asarray(m["polygon"], float).mean(0)
        elif m.get("bbox"):
            b = m["bbox"]
            c = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
        if m["id"] in listed or (c is not None and _point_in_poly(c, poly)):
            out.append(m)
    return out


def arrow_reading(marks):
    """(allowed list, confidence, supporting marking ids, dissent note or None) from shape-classified arrows. The
    arrow class with the largest summed confidence wins; the confidence is that class's share of the total times its
    best confidence, lifted a little when two or more arrows agree."""
    votes = {}
    for m in marks:
        if m.get("kind") == "arrow" and m.get("arrow") in ARROW_ALLOWED:
            votes.setdefault(m["arrow"], []).append(m)
    if not votes:
        return None
    total = sum(float(m.get("confidence", 0.5)) for v in votes.values() for m in v)
    best = max(votes, key=lambda a: sum(float(m.get("confidence", 0.5)) for m in votes[a]))
    sup = votes[best]
    share = sum(float(m.get("confidence", 0.5)) for m in sup) / max(total, 1e-9)
    conf = min(0.99, share * max(float(m.get("confidence", 0.5)) for m in sup) + (0.05 if len(sup) > 1 else 0.0))
    dissent = None
    if len(votes) > 1:
        dissent = "arrows disagree in this lane: " + ", ".join(f"{k} x{len(v)}" for k, v in sorted(votes.items()))
    return {"arrow": best, "allowed": list(ARROW_ALLOWED[best]), "confidence": round(conf, 3),
            "markings": [m["id"] for m in sup], "dissent": dissent}


def _crop_image(cache_dir, view, m):
    """The marking's crop picture (roadmarks writes one per marking); None if it is not on disk."""
    import cv2
    if not m.get("crop"):
        return None
    p = Path(cache_dir) / m["crop"]
    return cv2.imread(str(p)) if p.exists() else None


def vlm_marking_readings(client, cache_dir, view, lane, marks):
    """{marking id: answer} for the lane's markings, asked one crop at a time (stops when the client goes off)."""
    out = {}
    for m in marks:
        if not client.available:
            break
        img = _crop_image(cache_dir, view, m)
        if img is not None:
            out[m["id"]] = client.ask(img, CROP_QUESTION)
    return out


def labelled_view_picture(cache_dir, views_doc, view_id, lanes):
    """The view's background picture with lane outlines and ids drawn, for the whole-picture question; None when
    there is no picture."""
    import cv2
    v = next((x for x in (views_doc or {}).get("views", []) if x.get("id") == view_id), None)
    if not v or not v.get("image"):
        return None
    img = cv2.imread(str(Path(cache_dir) / v["image"]))
    if img is None:
        return None
    sc = float(v.get("scale") or 1.0)
    for k, ln in enumerate(lanes):
        pts = (np.asarray(ln["polygon"], float) * sc).astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 255, 255), 2)
        c = pts.mean(0).astype(int)
        cv2.putText(img, ln["id"], (int(np.clip(c[0], 10, img.shape[1] - 80)), int(np.clip(c[1], 30, img.shape[0] - 10))),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    return img


# =============================================================================================== traffic

def lane_traffic(analysis):
    """Per (view, lane id): counts of vehicles by what they did starting from that lane, and the direction of
    travel. A vehicle is assigned to the lane it spent most time in (at least LANE_STAY_S); a lane change or turn
    is counted for the lane its sweep started in."""
    stats = {}

    def slot(v, lane):
        return stats.setdefault((v, lane), {"vehicles": 0, "straight": 0, "lane_change_left": 0, "lane_change_right": 0,
                                            "turn_left": 0, "turn_right": 0, "u_turn": 0})

    for mv in analysis["movements"]:
        if mv["movement"] == "unknown":
            continue
        dwell = {}
        for r in mv.get("lanes", []):
            if r["lane"].startswith("off_"):
                continue
            dwell[r["lane"]] = dwell.get(r["lane"], 0.0) + (r["t1"] - r["t0"])
        if mv["sweeps"]:
            for sw in mv["sweeps"]:
                if sw["origin_lane"]:
                    s = slot(mv["view"], sw["origin_lane"])
                    s["vehicles"] += 1
                    s[sw["kind"]] += 1
            continue
        if dwell:
            lane, t = max(dwell.items(), key=lambda kv: kv[1])
            if t >= LANE_STAY_S and mv["movement"] in ("straight", "u_turn"):
                s = slot(mv["view"], lane)
                s["vehicles"] += 1
                s[mv["movement"]] += 1
    return stats


def direction_of_travel(model):
    """'away from the camera' / 'towards the camera' / 'across the picture' from the model's forward vector
    (derived from the dominant flow of the tracks)."""
    if model is None or not model.ok:
        return None
    fy = float(model.forward[1])
    if fy < -0.5:
        return "away from the camera (up the picture)"
    if fy > 0.5:
        return "towards the camera (down the picture)"
    return "across the picture"


def traffic_guess(s):
    """(allowed, confidence) a lane's traffic suggests, or None. Behaviour is not the rule: confidence is capped."""
    n = s["vehicles"]
    if n < MIN_LANE_VEHICLES:
        return None
    turn_l = (s["turn_left"] + 0.0) / n
    turn_r = (s["turn_right"] + 0.0) / n
    straight = (s["straight"] + s["lane_change_left"] + s["lane_change_right"]) / n
    allowed = []
    if straight >= GUESS_STRAIGHT:
        allowed.append("straight")
    if turn_l >= GUESS_TURN:
        allowed.append("left")
    if turn_r >= GUESS_TURN:
        allowed.append("right")
    if not allowed:
        return None
    conf = min(GUESS_MAX_CONF, 0.15 + 0.3 * min(1.0, n / 30.0))
    return allowed, round(conf, 3)


# =============================================================================================== summary

def _words(allowed):
    names = {"straight": "straight ahead", "left": "turn left", "right": "turn right", "u_turn": "U-turn"}
    parts = [names.get(a, a) for a in allowed]
    if not parts:
        return "no known restriction"
    if len(parts) == 1:
        return parts[0] + (" only" if allowed == ["straight"] else "")
    return ", ".join(parts[:-1]) + " or " + parts[-1]


def summarise(lane, rule, stats, direction):
    """One sentence a traffic officer can read."""
    src = rule["source"]
    if src == "arrows":
        s = f"{lane['id']}: {_words(rule['allowed'])} (painted arrow)."
    elif src == "vlm":
        s = f"{lane['id']}: {_words(rule['allowed'])} (marking read by a vision model; confirm on site)."
    elif src == "traffic":
        s = f"{lane['id']}: no marking found; traffic suggests {_words(rule['allowed_guess'])} (a guess, not enforced)."
    else:
        s = f"{lane['id']}: no marking found and not enough traffic to say; nothing is enforced here."
    if direction:
        s += f" Traffic moves {direction}."
    if stats and stats["vehicles"] >= 1:
        n = stats["vehicles"]
        bits = []
        for key, word in (("turn_left", "turned left"), ("turn_right", "turned right"), ("u_turn", "made a U-turn"),
                          ("lane_change_left", "changed lane to the left"), ("lane_change_right", "changed lane to the right")):
            if stats[key]:
                bits.append(f"{stats[key]} {word}")
        if bits:
            s += f" Of {n} vehicles seen, " + ", ".join(bits) + "."
    c = rule["evidence"].get("contradiction")
    if c:
        s += " " + c["text"]
    return s


def contradiction(rule_allowed, stats):
    """A note when many vehicles do what the marking forbids, else None."""
    if not rule_allowed or not stats or stats["vehicles"] < MIN_LANE_VEHICLES:
        return None
    n = stats["vehicles"]
    items = []
    for key, need in (("turn_left", "left"), ("turn_right", "right"), ("u_turn", "u_turn")):
        k = stats[key]
        if k >= CONTRADICTION_MIN and k / n >= CONTRADICTION_SHARE and need not in rule_allowed:
            items.append((key, k))
    if not items:
        return None
    key, k = max(items, key=lambda kv: kv[1])
    word = {"turn_left": "turn left", "turn_right": "turn right", "u_turn": "make a U-turn"}[key]
    text = f"The marking says {_words(rule_allowed)}, but {k} of {n} vehicles ({100 * k / n:.0f} %) {word} here."
    return {"movement": key, "count": k, "of": n, "share": round(k / n, 3), "text": text}


# =============================================================================================== stage

def build_rules(view, lanes, client, cache_dir, views_doc, stats, model, notes):
    """The per-lane rule records of one view (see the module docstring for the order of trust)."""
    out = []
    whole = {}
    if client.available:
        pic = labelled_view_picture(cache_dir, views_doc, view["id"], lanes)
        if pic is not None:
            whole = parse_lane_answers(client.ask(pic, LANE_QUESTION, raw=True), {ln["id"] for ln in lanes})
    for ln in lanes:
        marks = lane_markings(view, ln)
        ev = {"markings": [m["id"] for m in marks]}
        rule = {"id": ln["id"], "allowed": [], "source": "default", "confidence": 0.0, "evidence": ev,
                "allowed_guess": None}
        ar = arrow_reading(marks)
        crops = vlm_marking_readings(client, cache_dir, view, ln, marks) if client.available else {}
        if crops:
            ev["vlm_crops"] = crops
        if ln["id"] in whole:
            ev["vlm_picture"] = whole[ln["id"]]
        vlm_from_crops = {a for a in crops.values() if a in ARROW_ALLOWED}
        if ar:
            rule.update(allowed=ar["allowed"], source="arrows", confidence=ar["confidence"])
            ev["arrow"] = {"class": ar["arrow"], "markings": ar["markings"]}
            if ar["dissent"]:
                notes.append(f"{ln['id']}: {ar['dissent']}; kept the most confident reading.")
            for src_name, ans in (("crop", sorted(vlm_from_crops)), ("picture", [whole.get(ln["id"])] if whole.get(ln["id"]) in ARROW_ALLOWED else [])):
                if ans and ar["arrow"] not in ans:
                    notes.append(f"{ln['id']}: the vision model's {src_name} reading ({', '.join(ans)}) differs from the "
                                 f"arrow shape ({ar['arrow']}); kept the arrow shape.")
                    ev.setdefault("conflicts", []).append({src_name: ans, "arrow": ar["arrow"]})
        elif ln.get("allowed") and ln.get("source") in ("arrows", "vlm"):
            # the roadmarks stage already read a marking for this lane (its markings are not listed to us)
            rule.update(allowed=list(ln["allowed"]), source=ln["source"], confidence=0.6)
            ev["from_roadmarks"] = True
        elif vlm_from_crops:
            ans = max(vlm_from_crops, key=lambda a: sum(1 for x in crops.values() if x == a))
            agree = whole.get(ln["id"]) == ans
            rule.update(allowed=list(ARROW_ALLOWED[ans]), source="vlm", confidence=0.7 if agree else 0.55)
        elif whole.get(ln["id"]) in ARROW_ALLOWED:
            rule.update(allowed=list(ARROW_ALLOWED[whole[ln["id"]]]), source="vlm", confidence=0.4)
        else:
            st0 = stats.get((view["id"], ln["id"]))
            guess = traffic_guess(st0) if st0 else None
            if guess:
                rule.update(source="traffic", confidence=guess[1], allowed_guess=guess[0])
                ev["traffic_guess"] = guess[0]
        st = stats.get((view["id"], ln["id"]))
        if st:
            ev["traffic"] = dict(st)
        c = contradiction(rule["allowed"], st) if rule["source"] in ("arrows", "vlm") else None
        if c:
            ev["contradiction"] = c
            notes.append(f"{ln['id']}: {c['text']}")
        rule["summary"] = summarise(ln, rule, st, direction_of_travel(model))
        out.append(rule)
    return out


# =============================================================================================== lane completion
# B's detector gives paint, not lanes: where the queue never clears the left half is a ghost and has no lines. The
# lanes are therefore REBUILT here from the trustworthy lines only. Lane lines of one road converge on one vanishing
# point (VP); with u = (x - x_vp) / (y - y_vp) every line is u = const and lanes of equal width are equally spaced in u,
# so a lane fan is (VP, u of each boundary). Boundaries with no paint are VIRTUAL.

LINE_MIN_FRAC = 0.20        # a trustworthy line spans this fraction of the short picture side (false pieces are shorter)
STRAIGHT_RMS_FRAC = 0.006   # ... is straight: rms distance from its best straight line, as a fraction of that side
STRAIGHT_MAX_FRAC = 0.015   # ... and never strays further than this (a kerb zig-zag does)
COVER_MIN_REL = 0.15        # ... lies where the background is real: median coverage vs the picture's 90th percentile
COVER_MIN_ABS = 2
RADIAL_TOL_RAD = 0.03       # a line is in the fan when its direction is within this of the direction to the VP
MIN_FAN_SPREAD = 0.03       # lines closer to parallel than this give no vanishing point: parallel lanes, VP far away
FAR_VP = 60                 # ... placed this many picture sizes away
EXTEND_MASS = 0.08          # a lane is added beyond the outermost boundary while this share of traffic is in it
MAX_SIDE_LANES = 6          # and never more than this many lanes per side
PERIODIC_GAIN = 0.25        # traffic may change the width of the added lanes only if it centres this much better
PERIODIC_MIN = 0.15         # ... and is itself clearly periodic (queued mixed traffic often is not: ~0 in b_long)
WIDTH_RANGE = 0.20          # ... and only within +-20 % of the real lane
LANE_OVER_CAR = 1.9         # lane width / car width (3.5 m / 1.8 m): the scale of the lattice, read off the cars themselves
PRIOR_TOL = 0.35            # lines closer than (1 - this) x that to each other are not two lane boundaries
MIN_ARROW_CONF = 0.4        # a marking read below this is not allowed to set a lane's purpose
MIN_VIEW_S = 60.0           # views shorter than this are not trusted on their own (B's advice)
REG_MIN_INLIERS = 30        # background registration: inliers
REG_MIN_RATIO = 0.30        # ... share of matches that are inliers
REG_MAX_RESID_PX = 2.5      # ... median residual at the pictures' own scale
REG_SCALE = (0.8, 1.25)     # ... zoom between the views
REG_MAX_ROT_DEG = 8.0       # ... rotation between the views
MARGIN = 0.05               # lane polygons reach this fraction of the picture beyond its top and bottom


def _line_stats(l, short, cov, scale, cov_ref):
    P = np.asarray(l["points"], float).reshape(-1, 2)
    c = P.mean(0)
    vt = np.linalg.svd(P - c, full_matrices=False)[2]
    d, n = vt[0], vt[1]
    if d[1] < 0 or (abs(d[1]) < 1e-9 and d[0] < 0):
        d = -d
    res = np.abs((P - c) @ n)
    cv = None
    if cov is not None:
        ix = np.clip((P[::3, 0] * scale).astype(int), 0, cov.shape[1] - 1)
        iy = np.clip((P[::3, 1] * scale).astype(int), 0, cov.shape[0] - 1)
        cv = float(np.median(cov[iy, ix]))
    why = None
    length = float(np.ptp(P @ d))
    rms, mx = float(np.sqrt((res ** 2).mean())), float(res.max())
    if length < LINE_MIN_FRAC * short:
        why = f"short ({length:.0f} px)"
    elif rms > STRAIGHT_RMS_FRAC * short or mx > STRAIGHT_MAX_FRAC * short:
        why = f"not straight (rms {rms:.0f}, max {mx:.0f} px)"
    elif cv is not None and cv < max(COVER_MIN_ABS, COVER_MIN_REL * cov_ref):
        why = f"low coverage ({cv:.0f})"
    types = [sg.get("type") for sg in l.get("segments", [])]
    return {"id": l["id"], "c": c, "d": d, "P": P, "length": length, "rms": rms, "why": why,
            "type": "dashed" if "dashed" in types else "solid"}


def trusted_lines(lines, size, cov, scale, img=None):
    """([trustworthy line stats], {id: why ignored}) from B's real lines of one view. With the view's background picture `img` a
    line must also pass linepaint.is_paint (ridge brighter than the asphalt on both sides, white/yellow, not zig-zag: the test
    roadmarks.py applies when it builds lines and rules.py uses when it vets lines for crossings), so a shadow edge in an older
    roadmarks.json cannot become a lane boundary. A line the paint test cannot judge is not dropped for that."""
    short = float(min(size))
    ref = float(np.percentile(cov[cov > 0], 90)) if cov is not None and (cov > 0).any() else 0.0
    ok, ignored = [], {}
    for l in lines:
        if len(l.get("points", [])) < 3:
            ignored[l["id"]] = "too few points"
            continue
        st = _line_stats(l, short, cov, scale, ref)
        if not st["why"] and img is not None:
            from . import linepaint
            paint, reason, _ = linepaint.is_paint(img, np.asarray(l["points"], float) * scale, float(l.get("width_px") or 0.0) * scale)
            if paint is False:
                st["why"] = reason
        if st["why"]:
            ignored[l["id"]] = st["why"]
        else:
            ok.append(st)
    return ok, ignored


def _dev(st, vp):
    v = np.asarray(vp, float) - st["c"]
    return abs(float(st["d"][0] * v[1] - st["d"][1] * v[0])) / (np.linalg.norm(v) + 1e-9)


def fit_fan(lines, size):
    """(vp, [line stats in the fan]) from trustworthy lines: the vanishing point most lines agree on. Near-parallel
    lines give a far VP (parallel lanes). None with fewer than two lines in agreement."""
    if len(lines) < 2:
        return None
    ang = [math.atan2(st["d"][1], st["d"][0]) for st in lines]
    best = None
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a = lines[i], lines[j]
            sp = abs(math.sin(ang[i] - ang[j]))
            if sp < MIN_FAN_SPREAD:
                continue
            A = np.array([a[0]["d"], -a[1]["d"]]).T
            t = np.linalg.solve(A, a[1]["c"] - a[0]["c"])
            vp = a[0]["c"] + t[0] * a[0]["d"]
            sup = [st for st in lines if _dev(st, vp) <= RADIAL_TOL_RAD]
            score = sum(st["length"] for st in sup)
            if len(sup) >= 2 and (best is None or score > best[0]):
                best = (score, vp, sup)
    if best is None:
        par = [st for st in lines if all(abs(math.sin(math.atan2(st["d"][1], st["d"][0]) - math.atan2(o["d"][1], o["d"][0])))
                                         < MIN_FAN_SPREAD for o in lines)]
        if len(par) < 2:
            return None
        d = np.mean([st["d"] for st in par], axis=0)
        d /= np.linalg.norm(d)
        return np.mean([st["c"] for st in par], axis=0) - d * FAR_VP * max(size), par
    M, b = np.zeros((2, 2)), np.zeros(2)
    for st in best[2]:
        P = np.eye(2) - np.outer(st["d"], st["d"])
        M += st["length"] * P
        b += st["length"] * P @ st["c"]
    return np.linalg.solve(M, b), best[2]


def _u(P, vp):
    P = np.asarray(P, float).reshape(-1, 2)
    return (P[:, 0] - vp[0]) / np.where(np.abs(P[:, 1] - vp[1]) < 1e-6, 1e-6, P[:, 1] - vp[1])


def _centred(u, phi, du):
    """Mean of cos shaped to be +1 at a lane centre and -1 on a boundary, boundaries at phi + k du."""
    return float(np.mean(-np.cos(2 * np.pi * (u - phi) / du))) if len(u) else 0.0


def _boundary_line(vp, u, size, bid, conf, real=None, support=None):
    y0, y1 = -MARGIN * size[1], (1 + MARGIN) * size[1]
    pts = [[round(float(vp[0] + u * (y - vp[1])), 1), round(float(y), 1)] for y in (y0, y1)]
    return {"id": bid, "points": pts, "kind": "real" if real else "virtual", "confidence": round(float(conf), 2),
            "real_line": real, "support": list(support or []), "u": round(float(u), 5)}


def _lane_prior(cars, vp, H):
    """Lane width in u units from the cars' own width: the median box width over depth, times LANE_OVER_CAR. None
    without enough cars. Lets a false line from a vehicle edge (half a lane from a real one) be told from paint."""
    cars = np.asarray(cars, float).reshape(-1, 3)
    m = (cars[:, 1] > 0.15 * H) & (cars[:, 1] < 0.9 * H) & (cars[:, 1] - vp[1] > 1)
    if m.sum() < 50:
        return None
    return float(np.median(cars[m, 2] / (cars[m, 1] - vp[1])) * LANE_OVER_CAR)


def complete_view(view_lines, size, cov, scale, xy, cars=None, img=None):
    """Lane completion for one trusted view. xy = (N,2) traffic contact points in reference pixels. Returns a dict
    with lanes (gap-free, shared boundaries), the virtual lines, what was ignored, and a plain account; or
    {"fail": reason} when the trustworthy paint does not fix a fan."""
    ok, ignored = trusted_lines(view_lines, size, cov, scale, img)
    fan = fit_fan(ok, size)
    if fan is None:
        return {"fail": f"fewer than two trustworthy lane lines agree on one lane fan "
                        f"({len(ok)} trustworthy of {len(view_lines)})", "ignored": ignored}
    vp, used = fan
    for st in ok:
        if st not in used:
            ignored[st["id"]] = "not in the lane fan"
    ured = sorted(((float(np.median(_u(st["P"], vp))), st) for st in used), key=lambda t: t[0])
    merged = []
    for u, st in ured:                                           # two lines on top of each other are one boundary
        if merged and u - merged[-1][0] < 0.15 * max(abs(ured[-1][0] - ured[0][0]), 1e-6) / max(len(ured) - 1, 1):
            ignored[st["id"]] = f"duplicates {merged[-1][1]['id']}"
            continue
        merged.append((u, st))
    H = size[1]
    prior = _lane_prior(cars, vp, H) if cars is not None else None
    while prior and len(merged) >= 2:                            # a line half a lane from another is not paint
        gaps_ = [merged[i + 1][0] - merged[i][0] for i in range(len(merged) - 1)]
        k = int(np.argmin(gaps_))
        if gaps_[k] >= (1 - PRIOR_TOL) * prior:
            break
        weak = min((merged[k], merged[k + 1]), key=lambda t: t[1]["length"])
        ignored[weak[1]["id"]] = f"breaks the lane lattice (gap {gaps_[k]:.2f} vs {prior:.2f} from the cars' width)"
        merged.remove(weak)
    if len(merged) < 2:
        return {"fail": "the trustworthy lines are all one boundary", "ignored": ignored}
    xy = np.asarray(xy, float).reshape(-1, 2)
    xy = xy[(xy[:, 1] > 0.08 * H) & (xy[:, 1] < 0.98 * H)] if len(xy) else xy
    ut = _u(xy, vp) if len(xy) else np.zeros(0)
    gaps = [merged[i + 1][0] - merged[i][0] for i in range(len(merged) - 1)]
    du = prior or min(gaps)
    counts = [max(1, int(round(g / du))) for g in gaps]
    du = float(np.mean([g / m for g, m in zip(gaps, counts)]))
    # without a prior a single gap could be two narrow lanes: only traffic may say so
    if not prior and len(gaps) == 1 and len(ut) > 200:
        inside = ut[(ut > merged[0][0]) & (ut < merged[1][0])]
        c1, c2 = _centred(inside, merged[0][0], gaps[0]), _centred(inside, merged[0][0], gaps[0] / 2)
        if len(inside) > 100 and c2 > c1 + 2 * PERIODIC_GAIN:
            counts, du = [2], gaps[0] / 2
    cn = _centred(ut[(ut >= merged[0][0] - 3 * du) & (ut <= merged[-1][0] + 3 * du)], merged[0][0], du) if len(ut) else 0.0
    ext_du, adopted = du, False
    if len(ut) > 200:
        left = ut[ut < merged[0][0]]
        if len(left) > 200:
            grid = du * np.arange(1 - WIDTH_RANGE, 1 + WIDTH_RANGE + 1e-9, 0.01)
            sc = [_centred(left, merged[0][0], g) for g in grid]
            k = int(np.argmax(sc))
            if sc[k] - _centred(left, merged[0][0], du) >= PERIODIC_GAIN and sc[k] >= PERIODIC_MIN:
                ext_du, adopted = float(grid[k]), True
    bnds = []                                                    # [u, real stats or None]
    for i, (u, st) in enumerate(merged):
        bnds.append([u, st])
        if i < len(counts):
            for k in range(1, counts[i]):
                bnds.append([u + k * gaps[i] / counts[i], None])
    n = len(ut)
    for side in (-1, 1):
        edge = merged[0][0] if side < 0 else merged[-1][0]
        for _ in range(MAX_SIDE_LANES):
            lo, hi = (edge - ext_du, edge) if side < 0 else (edge, edge + ext_du)
            if n == 0 or np.count_nonzero((ut >= lo) & (ut < hi)) < EXTEND_MASS * n:
                break
            edge = lo if side < 0 else hi
            bnds.append([edge, None])
    bnds.sort(key=lambda b: b[0])
    # short real pieces that agree with a boundary are supporting evidence, never a boundary themselves
    supports = {}
    for lid, why in list(ignored.items()):
        l = next((x for x in view_lines if x["id"] == lid), None)
        if l is None or len(l.get("points", [])) < 3 or why == "too few points":
            continue
        P = np.asarray(l["points"], float)
        uu = float(np.median(_u(P, vp)))
        for b in bnds:
            if abs(uu - b[0]) <= 0.2 * du:
                supports.setdefault(id(b), []).append(lid)
    real_u = [b[0] for b in bnds if b[1] is not None]
    boundaries, vcount = [], 0
    for b in bnds:
        if b[1] is not None:
            boundaries.append(_boundary_line(vp, b[0], size, b[1]["id"], 0.95, real=b[1]["id"]))
            continue
        vcount += 1
        dist = max(1, int(round(min(abs(b[0] - r) for r in real_u) / du)))
        conf = min(0.9, (0.5 + 0.4 * min(1.0, max(0.0, cn))) * 0.88 ** (dist - 1) + (0.1 if supports.get(id(b)) else 0.0))
        boundaries.append(_boundary_line(vp, b[0], size, f"VB{vcount}", conf, support=supports.get(id(b))))
    lanes = []
    nl = len(boundaries) - 1
    y0, y1 = -MARGIN * H, (1 + MARGIN) * H
    for i in range(nl):
        L, R = boundaries[i], boundaries[i + 1]
        poly = [[L["points"][0][0], round(y0, 1)], [R["points"][0][0], round(y0, 1)],
                [R["points"][1][0], round(y1, 1)], [L["points"][1][0], round(y1, 1)]]
        lanes.append({"id": f"LN{nl - i}", "left": L["id"], "right": R["id"], "polygon": poly, "allowed": [],
                      "evidence": [], "source": "default"})
    virtual = [b for b in boundaries if b["kind"] == "virtual"]
    realb = [b["real_line"] for b in boundaries if b["kind"] == "real"]
    kinds = {st["id"]: st["type"] for st in used}
    paint = ", ".join(f"{r} ({kinds.get(r, 'line')})" for r in realb)
    return {"vp": [round(float(vp[0]), 1), round(float(vp[1]), 1)], "lane_du": round(du, 5), "lanes": lanes,
            "virtual_lines": virtual, "real_lines": realb, "ignored": ignored,
            "traffic": {"samples": int(n), "centre_concentration": round(cn, 3), "width_adopted": adopted,
                        "lane_prior_du": None if prior is None else round(prior, 4),
                        "extension_du": round(ext_du, 5)},
            "basis": {"real": f"Paint used: {paint}; "
                              f"{len(ignored)} of {len(view_lines)} detected lines were ignored (short, jagged, in the "
                              f"ghost area or off the fan).",
                      "virtual": (f"{len(virtual)} boundaries have no paint and are virtual "
                                  f"({', '.join(v['id'] for v in virtual)}): placed one lane width apart on the fan and "
                                  f"kept while {int(EXTEND_MASS * 100)} % of traffic lies beyond; they define lanes for V13 "
                                  f"only, never paint." if virtual else "No virtual boundaries were needed."),
                      "inherited": "Nothing inherited: lanes were fitted on this view's own paint."}}


def register_views(src_img, src_cov, src_scale, dst_img, dst_cov, dst_scale):
    """Affine (2x3, full-resolution pixels of the source view -> those of the destination view) from the two
    background pictures, or {"fail": reason}. ORB features on the static scene only (coverage), RANSAC similarity,
    checked on inliers, their share, the residual, the zoom and the rotation. Never returns a doubtful transform."""
    import cv2

    def feats(img, cov):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ref = float(np.percentile(cov[cov > 0], 90)) if (cov > 0).any() else 1.0
        m = ((cov >= max(1.0, 0.25 * ref)) * 255).astype(np.uint8)
        m = cv2.erode(m, np.ones((9, 9), np.uint8))
        return cv2.ORB_create(3000).detectAndCompute(g, m)
    k1, d1 = feats(src_img, cv2.resize(src_cov, (src_img.shape[1], src_img.shape[0]), interpolation=cv2.INTER_NEAREST))
    k2, d2 = feats(dst_img, cv2.resize(dst_cov, (dst_img.shape[1], dst_img.shape[0]), interpolation=cv2.INTER_NEAREST))
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return {"fail": "too few static features in the background pictures"}
    good = []
    for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2):
        if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
            good.append(m[0])
    if len(good) < REG_MIN_INLIERS:
        return {"fail": f"only {len(good)} feature matches"}
    a = np.float32([k1[m.queryIdx].pt for m in good])
    b = np.float32([k2[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None:
        return {"fail": "RANSAC found no transform"}
    inl = inl.ravel().astype(bool)
    n_in, ratio = int(inl.sum()), float(inl.mean())
    resid = float(np.median(np.linalg.norm(a[inl] @ M[:, :2].T + M[:, 2] - b[inl], axis=1))) if n_in else 99.0
    zoom, rot = float(math.hypot(M[0, 0], M[1, 0])), math.degrees(math.atan2(M[1, 0], M[0, 0]))
    info = {"inliers": n_in, "ratio": round(ratio, 2), "residual_px": round(resid, 2), "zoom": round(zoom, 3),
            "rotation_deg": round(rot, 2)}
    if n_in < REG_MIN_INLIERS or ratio < REG_MIN_RATIO or resid > REG_MAX_RESID_PX or \
            not REG_SCALE[0] <= zoom <= REG_SCALE[1] or abs(rot) > REG_MAX_ROT_DEG:
        return {"fail": "registration not solid", **info}
    A = np.hstack([M[:, :2] * (src_scale / dst_scale), (M[:, 2] / dst_scale)[:, None]])
    return {"A": A, **info}


def _apply(A, pts):
    return [[round(float(x), 1), round(float(y), 1)] for x, y in
            (np.asarray(pts, float).reshape(-1, 2) @ A[:, :2].T + A[:, 2])]


def inherit_view(done, A, src_id):
    """The completed lanes of a trusted view moved into another view's reference pixels through the 2x3 affine A."""
    out = {k: v for k, v in done.items() if k not in ("lanes", "virtual_lines", "vp", "trusted", "duration_s", "status",
                                                      "note")}
    out["lanes"] = [{**ln, "polygon": _apply(A, ln["polygon"]), "inherited_from_view": src_id} for ln in done["lanes"]]
    out["virtual_lines"] = [{**v, "points": _apply(A, v["points"])} for v in done["virtual_lines"]]
    out["vp"] = _apply(A, [done["vp"]])[0]
    return out


def _view_span(v, meta):
    fps = float(meta.get("fps") or 30.0)
    t0, t1 = v.get("t0"), v.get("t1")
    if t0 is None or t1 is None:
        t0, t1 = v.get("f0", 0) / fps, v.get("f1", 0) / fps
    return float(t0), float(t1)


def complete_all(cache_dir, rm, views_doc, meta, traces, opts):
    """{view id: result} for every view of roadmarks.json. A result has status 'fitted' (own paint), 'inherited'
    (from the nearest trustworthy view, registered through the background pictures) or 'none' (with a note: nothing
    is guessed). A view is trusted when it lasts min_view_s; on a clip shorter than that, when it is at least half of it."""
    import cv2
    cache_dir = Path(cache_dir)
    min_s = float(opts.get("min_view_s") or MIN_VIEW_S)
    vinfo = {v["id"]: v for v in views_doc.get("views", [])}
    size = (meta["width"], meta["height"])
    spans = {v["id"]: _view_span(vinfo.get(v["id"], {}), meta) for v in rm.get("views", [])}
    total = max((meta.get("f1", 0) - meta.get("f0", 0)) / float(meta.get("fps") or 30.0), 1e-6)
    res = {}

    def load(vid):
        vi = vinfo.get(vid, {})
        pi, pc = cache_dir / vi.get("image", "-"), cache_dir / vi.get("coverage", "-")
        img = cv2.imread(str(pi)) if pi.is_file() else None
        cov = cv2.imread(str(pc), cv2.IMREAD_UNCHANGED) if pc.is_file() else None
        return img, cov, float(vi.get("scale") or 1.0)
    for view in rm.get("views", []):
        vid = view["id"]
        dur = spans[vid][1] - spans[vid][0]
        trusted = dur >= min_s or (total < min_s and dur >= 0.5 * total)
        res[vid] = {"trusted": trusted, "duration_s": round(dur, 1)}
        if not trusted:
            continue
        img_v, cov, sc = load(vid)
        xy = np.concatenate([np.stack([t["x"], t["y"]], 1) for t in traces if t["view"] == vid and len(t["t"]) >= 5]
                            or [np.zeros((0, 2))])
        cars = np.concatenate([np.stack([t["x"], t["y"], t["w"]], 1)[(t["box"][:, 0] > 60) & (t["box"][:, 2] < size[0] - 60)
                                                                   & (t["box"][:, 3] < size[1] - 60)]
                               for t in traces if t["view"] == vid and t["cls"] in ("Car", "MPV") and len(t["t"]) >= 5]
                              or [np.zeros((0, 3))])
        done = complete_view(view.get("lines", []), size, cov, sc, xy, cars, img_v)
        res[vid].update(done)
        res[vid]["status"] = "none" if "fail" in done else "fitted"
        if "fail" in done:
            res[vid]["trusted"] = False
            res[vid]["note"] = f"view {vid}: no lanes from its own paint ({done['fail']})."
    for view in rm.get("views", []):
        vid = view["id"]
        if res[vid].get("trusted"):
            continue                                              # fitted on its own paint
        donors = [k for k, r in res.items() if r.get("status") == "fitted"]
        if not donors:
            res[vid].update(status="none", note=f"view {vid} ({res[vid]['duration_s']} s) is too short to trust and "
                                                 f"no trustworthy view exists to inherit from: it gets no lanes.")
            continue
        gap = lambda k: max(spans[k][0] - spans[vid][1], spans[vid][0] - spans[k][1], 0.0)      # noqa: E731
        src = min(donors, key=gap)
        a_img, a_cov, a_sc = load(src)
        b_img, b_cov, b_sc = load(vid)
        if a_img is None or b_img is None or a_cov is None or b_cov is None:
            reg = {"fail": "background pictures are not available"}
        else:
            reg = register_views(a_img, a_cov, a_sc, b_img, b_cov, b_sc)
        if "fail" in reg:
            res[vid].update(status="none", registration=reg, note=f"view {vid} ({res[vid]['duration_s']} s) is too short "
                            f"to trust and could not be registered to view {src} ({reg['fail']}): it gets no lanes.")
            continue
        inh = inherit_view(res[src], reg["A"], src)
        inh["basis"] = dict(inh["basis"], inherited=f"Lanes inherited from view {src} through background registration "
                            f"({reg['inliers']} inliers, {reg['ratio']:.0%}, residual {reg['residual_px']} px at picture scale).")
        res[vid].update(inh)
        res[vid].update(status="inherited", registration={k: v for k, v in reg.items() if k != "A"}, source_view=src,
                        registration_A=reg["A"])
    return res


def _on_border(m, size, margin=20):
    """A marking cut by the picture edge cannot be classified (half an arrow reads as anything)."""
    b = m.get("bbox")
    return bool(b) and (b[0] <= margin or b[1] <= margin or b[2] >= size[0] - margin or b[3] >= size[1] - margin)


def _arrow_polys(view, rule):
    ids = set(rule["evidence"].get("arrow", {}).get("markings", []))
    return [m["polygon"] for m in view.get("markings", []) if m["id"] in ids and m.get("polygon")]


ARROW_COVER_MIN_REL = 0.4   # an arrow must lie on road that was really seen bare: on the full video 2 the real arrows
                            # measured 0.67-0.89 of the picture's 90th-percentile coverage, ghosts of queued vehicles 0.13-0.16
ARROW_PARALLEL_DEG = 15.0   # an arrow-shaped marking lying this close to the lane direction is a straight-ahead arrow
ARROW_SHAPE_MIN = (0.5, 1.3, 1.5)   # head_score, head_ratio, length/width an 'unknown' must reach to be re-read


def _vet_markings(view, vp, views_doc, cache_dir, notes):
    """Two corrections to the shape-classified markings, both found on the full video 2 (2026-11-17):
    - a ghost of queued vehicles in the background picture can pass as an arrow: an arrow whose patch of road was
      rarely seen bare (coverage) is kept in the list but no longer counts as an arrow;
    - the shape test measures an arrow's direction against the traffic driving over it, and in a lane where vehicles
      cut across, that reference is skewed (the real arrow of lane 2 came out 48 degrees off and 'unknown'). The lane
      direction of the fitted lane fan (toward the vanishing point) does not depend on drivers: an arrow-shaped
      'unknown' lying along it is read as a straight arrow."""
    import cv2
    cov, scale, ref = None, 1.0, 0.0
    vi = next((v for v in (views_doc or {}).get("views", []) if v.get("id") == view.get("id")), None)
    if vi and vi.get("coverage"):
        c = cv2.imread(str(Path(cache_dir) / vi["coverage"]), cv2.IMREAD_UNCHANGED)
        if c is not None:
            cov, scale = c.astype(np.float32), float(vi.get("scale", 1.0))
            ref = float(np.percentile(cov, 90))
    out = []
    for m in view.get("markings", []):
        m = dict(m)
        b, det = m.get("bbox"), dict(m.get("details") or {})
        if cov is not None and ref > 0 and b and m.get("kind") in ("arrow", "unknown"):
            x1, y1, x2, y2 = (int(round(v * scale)) for v in b)
            patch = cov[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
            rel = float(np.median(patch)) / ref if patch.size else 0.0
            det["coverage_rel"] = round(rel, 2)
            m["details"] = det
            if m["kind"] == "arrow" and rel < ARROW_COVER_MIN_REL:
                notes.append(f"marking {m['id']} is not used: it was read as a {m.get('arrow')} arrow, but that patch of road "
                             f"was rarely seen bare (coverage {rel:.2f} of normal), so it is probably a ghost of queued vehicles")
                m.update(kind="unknown", arrow=None, vetted="ghost")
            elif (m["kind"] == "unknown" and vp and rel >= ARROW_COVER_MIN_REL and m.get("polygon")
                  and float(det.get("head_score", 0)) >= ARROW_SHAPE_MIN[0]
                  and float(det.get("head_ratio", 0)) >= ARROW_SHAPE_MIN[1]
                  and float(det.get("length", 0)) >= ARROW_SHAPE_MIN[2] * float(det.get("width", 1e9))):
                (cx, cy), (w, h), a = cv2.minAreaRect(np.float32(m["polygon"]))
                a = np.radians(a if w >= h else a + 90.0)
                axis = np.array([np.cos(a), np.sin(a)])
                lane = np.float64(vp) - (cx, cy)
                lane /= np.linalg.norm(lane) + 1e-9
                off = float(np.degrees(np.arccos(min(1.0, abs(float(axis @ lane))))))
                det["lane_axis_deg"] = round(off, 1)
                if off <= ARROW_PARALLEL_DEG:
                    notes.append(f"marking {m['id']} re-read as a straight arrow: arrow-shaped and {off:.0f} degrees off the lane "
                                 f"direction (the traffic-based reading was {det.get('head_deg')} degrees, skewed by vehicles cutting across)")
                    m.update(kind="arrow", arrow="straight", source="shape+lane", vetted="lane direction",
                             confidence=round(max(MIN_ARROW_CONF, min(0.7, float(det.get("head_score", 0)))), 2))
        out.append(m)
    return out


def run(cache_dir, opts):
    """Stage entry. opts["complete"]="0" keeps B's own lanes (used by tests and by hand-traced fixtures); by default the
    lanes are rebuilt from the trustworthy lines (see complete_view) and inherited into short views."""
    cache_dir = Path(cache_dir)
    opts = dict(opts or {})
    out_dir = cache_dir / "roadrules"
    out_dir.mkdir(parents=True, exist_ok=True)
    rm_path = Path(opts["roadmarks"]) if opts.get("roadmarks") else cache_dir / "roadmarks" / "roadmarks.json"
    notes = []
    if not rm_path.exists():
        doc = {"version": VERSION, "views": [], "notes": [f"no {rm_path.name}: the roadmarks stage has not run"]}
        (out_dir / "roadrules.json").write_text(json.dumps(doc, indent=1) + "\n")
        (out_dir / "lanes.json").write_text(json.dumps({"version": VERSION, "views": []}) + "\n")
        return {"views": 0, "lanes": 0, "note": doc["notes"][0]}
    rm = json.loads(rm_path.read_text())
    views_path = Path(opts["views"]) if opts.get("views") else cache_dir / "background" / "views.json"
    views_doc = json.loads(views_path.read_text()) if views_path.exists() else {}
    client = VlmClient(opts)
    complete = opts.get("complete", "1") != "0"
    done, views_in, rm_size = {}, [], (0, 0)
    if complete:
        from .cache import load_meta
        meta = load_meta(cache_dir)
        rm_size = (meta["width"], meta["height"])
        traces = turns.build_traces(cache_dir, turns.load_motion(cache_dir, opts), meta, opts)
        done = complete_all(cache_dir, rm, views_doc, meta, traces, opts)
        for view in rm.get("views", []):
            views_in.append({**view, "lanes": done[view["id"]].get("lanes", [])})
            if done[view["id"]].get("note"):
                notes.append(done[view["id"]]["note"])
    else:
        views_in = rm.get("views", [])
    stats, models = {}, {}
    try:
        # traffic evidence must not depend on `allowed`: geometry only, written without any purpose
        geo = out_dir / "_geometry.json"
        geo.write_text(json.dumps({"version": VERSION, "views": [{"id": v["id"], "lanes": v["lanes"]} for v in views_in]}))
        t_opts = dict(opts)
        t_opts["lanes"] = str(geo) if complete else str(out_dir / "_absent_lanes.json")
        t_opts["roadmarks"] = str(rm_path)
        an = turns.analyse(cache_dir, t_opts)
        stats, models = lane_traffic(an), an["models"]
        geo.unlink()
    except Exception as e:                    # no tracks, no lanes: the markings alone still answer
        notes.append(f"traffic statistics unavailable ({type(e).__name__}: {e})")
    rules_by_view, out_views, lane_views = {}, {}, {}
    order = sorted(views_in, key=lambda v: done.get(v["id"], {}).get("status") == "inherited")     # donors first
    for view in order:
        vid, lanes = view["id"], view["lanes"]
        view_notes, r = [], done.get(view["id"], {})
        src = r.get("source_view")
        if r.get("status") == "inherited" and src in rules_by_view:
            rules = []
            for ln in lanes:
                base = next((x for x in rules_by_view[src] if x["id"] == ln["id"]), None)
                rule = {"id": ln["id"], "allowed": [], "source": "default", "confidence": 0.0, "evidence": {},
                        "allowed_guess": None} if base is None else json.loads(json.dumps(base))
                rule["evidence"]["inherited_from_view"] = src
                rule["summary"] = summarise(ln, rule, stats.get((vid, ln["id"])), direction_of_travel(models.get(vid)))
                rules.append(rule)
        else:
            clean = dict(view)
            if complete:
                clean["markings"] = _vet_markings(view, r.get("vp"), views_doc, cache_dir, view_notes)
            clean["markings"] = [m for m in clean.get("markings", []) if m.get("kind") != "arrow" or
                                 (float(m.get("confidence", 0)) >= MIN_ARROW_CONF and not _on_border(m, rm_size))] \
                if complete else view.get("markings", [])
            rules = build_rules(clean, lanes, client, cache_dir, views_doc, stats, models.get(vid), view_notes)
        rules_by_view[vid] = rules
        by_id = {x["id"]: x for x in rules}
        refined = []
        for ln in lanes:
            x = by_id[ln["id"]]
            nl = dict(ln)
            nl["allowed"] = list(x["allowed"]) if x["source"] in ("arrows", "vlm") else []
            nl["source"], nl["confidence"] = x["source"], x["confidence"]
            if x.get("allowed_guess"):
                nl["allowed_guess"] = x["allowed_guess"]
            if complete:
                polys = _arrow_polys(view, x) if r.get("status") != "inherited" else \
                    [_apply(r["registration_A"], p) for p in _arrow_polys(next(v for v in views_in if v["id"] == src), x)] \
                    if r.get("registration_A") is not None else []
                nl["arrow_polygons"] = polys
                nl["evidence"] = x["evidence"].get("arrow", {}).get("markings", []) if r.get("status") != "inherited" else []
            refined.append(nl)
        entry = {"id": vid, "lanes": [{k: v for k, v in x.items() if k != "allowed_guess" or v} for x in rules],
                 "notes": view_notes}
        lv = {"id": vid, "lanes": refined}
        if complete:
            entry.update(status=r.get("status", "none"), duration_s=r.get("duration_s"),
                         lane_basis=r.get("basis") or {"real": "No lanes: " + (r.get("note") or "no fit."), "virtual": "None.",
                                                       "inherited": "None."},
                         fit={k: r[k] for k in ("vp", "lane_du", "traffic", "registration", "source_view") if k in r})
            lv.update(status=r.get("status", "none"), virtual_lines=r.get("virtual_lines", []),
                      real_lines=r.get("real_lines", []), ignored_lines=r.get("ignored", {}), vp=r.get("vp"))
        out_views[vid], lane_views[vid] = entry, lv
    if client.status:
        notes.append(client.status + "; lane rules rest on markings and traffic only")
    ids = [v["id"] for v in rm.get("views", [])]
    doc = {"version": VERSION, "views": [out_views[i] for i in ids], "notes": notes,
           "vlm": {"model": client.model, "available": client.available, "calls": client.calls, "status": client.status}}
    (out_dir / "roadrules.json").write_text(json.dumps(doc, indent=1, default=turns._json_default) + "\n")
    (out_dir / "lanes.json").write_text(json.dumps({"version": VERSION, "views": [lane_views[i] for i in ids]}, indent=1,
                                                   default=turns._json_default) + "\n")
    vs = doc["views"]
    return {"views": len(vs), "lanes": sum(len(v["lanes"]) for v in vs),
            "status": {v["id"]: v.get("status", "kept") for v in vs},
            "virtual_lines": sum(len(lane_views[i].get("virtual_lines", [])) for i in ids),
            "sources": {k: sum(1 for v in vs for x in v["lanes"] if x["source"] == k) for k in ("arrows", "vlm", "traffic", "default")},
            "vlm_available": client.available, "notes": len(notes) + sum(len(v["notes"]) for v in vs)}
