"""V6 "No helmet" on the field-test cache: a harvest consumer that keeps good crops of every motorbike, and a post stage
that classifies them and decides per motorbike. Rider AND pillion must wear a helmet.

WHY TWO PARTS. The classifier (models/helmet_cls.pt, see models/README.md) needs a FULL-RESOLUTION crop of the motorbike
with its riders, and only the harvest pass has full-resolution frames. So HelmetHarvester (in the harvest or replay pass)
saves up to MAX_CROPS JPEG crops per motorbike track, and run() (a stage, GPU or CPU) classifies them later; thresholds
can be changed and the stage re-run in seconds without touching the 8K video again.

    python tools/field_test.py replay --out CACHE --video V --only-consumers helmet      # makes helmet/crops/ + crops.json
    python tools/field_test.py stage helmet --out CACHE [--opt n_label=80 --opt directions=toward,away]

CROP GEOMETRY is the live site's (violations/helmet.py rider_box, since 2026-12-13): the motorbike box together with the
people a person detector finds sitting on it, grown like the classifier's training crops; with no rider found, the box
grown by 0.45 of its height at the top and 0.08 of its width at the sides (the old crop, which cut the heads off bikes
seen from above and behind). The harvest saves the larger CONTEXT crop (violations/helmet.context_box) and the stage finds
the riders in it, so the stage can still be re-run without the video. A crops.json without "geometry": "context" (made
before 2026-12-13) holds the old fixed crops; they are classified as they are. The same exclusions apply: a bike with another bike / bicycle / rickshaw / van beside or right above it (their heads fall into the
crop), and (added here) a box cut by the frame edge, a box under MIN_SAVE_PX tall.

WHICH CROPS. Per track at most one sighting per EVAL_SEC is looked at; the track keeps up to MAX_CROPS of them spread over its
whole life (time buckets that double in width when the slots are full, the best-scoring sighting wins a bucket) where the
score rewards size (capped: the classifier sees 224 px anyway), sharpness and detector confidence. One bad moment (blur,
a bike in front) then cannot decide a motorbike, which is the live rule's lesson ("decide over the whole track").

DECISION per motorbike track (run()):
    excluded (counted, not listed): class vote under MIN_PURITY Motorbike (live: 0.8), fewer than MIN_TRACK_FRAMES frames.
    cannot_tell, with a reason code and plain-text reason:
        not_moving      parked or stopped (live: min 5 km/h): someone sitting on a parked bike is not riding. Not classified.
        direction       moving away from the camera or across it: the driver is hidden by the pillion and a black helmet
                        looks like hair (live rule measured: none of 28 from-behind reports was a confirmed bare head).
                        "toward" and "away" are judged (away only since 2026-12-13, with the rider crop) unless opts
                        directions= says otherwise. The crops ARE classified and the
                        vote the bike would have got is kept in `vote_if_judged`, so the pod run shows what judging
                        from behind would do.
        no_crops / too_few / too_small / unsure / mixed   see decide().
    bare_headed     >= MIN_BARE_VOTES crops with P(bare) >= BARE_P and those are >= MIN_BARE_RATIO of the confident crops.
    helmeted        >= MIN_HELMET_VOTES crops with P(bare) <= HELMET_P and more of them than bare ones.
Only crops at least MIN_JUDGE_PX tall are classified (live: min_box_px 100). The VOTE NUMBERS are the live rule's, chosen
for precision (its notes: the looser 3 sightings and 1/2 over-reported): 4 bare sightings and 3/4 of the confident ones. A
track here has at most 8 crops, so a report needs at least 4 of them bare and no more than one helmet among 5 confident ones.
opts min_votes=3 min_ratio=0.5 loosens it. Not tuned on this footage.
Confidence = mean P of the deciding crops x their share of the confident crops: a ranking aid, NOT a calibrated probability.

OUTPUTS under <cache>/helmet/: crops/<tid>_<f>.jpg, crops.json (consumer), helmet.json (every judged-or-listed motorbike with
its status, reason, per-crop probabilities), events.json ({"version": 1, "events": [...]} with code "V6", same dict format as
rules/events.json; rules.py merges it, so this stage runs before "rules"), label_pool/ (up to n_label crops, one per moving
motorbike, varied in size, for the team to label: 0000.jpg ..., labels.txt like training/helmet_labels.txt, pool.json).
An existing labels.txt that already holds labels is never overwritten (the pool is then left alone).
"""

import json
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from violations.helmet import HEAD_LEVEL, NoHelmet, context_box, rider_box

from .cache import iter_frames

# ---- geometry and thresholds shared with the live rule (violations/helmet.py): the classifier was trained on these ----
GEO = NoHelmet.DEFAULTS
EXPAND_TOP, EXPAND_SIDE = GEO["expand_top"], GEO["expand_side"]      # grow the box so riders' heads are inside
BARE_P, HELMET_P = GEO["bare_prob"], GEO["helmet_prob"]              # P(bare) >= BARE_P: bare; <= HELMET_P: helmet
MIN_JUDGE_PX = GEO["min_box_px"]                                     # smaller boxes: heads too small to judge
MIN_PURITY = GEO["min_purity"]                                       # share of the track's frames classed Motorbike
BIKE = "Motorbike"
# ---- crop collection (consumer) ----
MAX_CROPS = 8             # crops kept per track
EVAL_SEC = 0.25           # look at a track at most this often (same as the live rule)
GAP0_SEC = 0.5            # initial width of a time bucket; doubles when more than MAX_CROPS buckets are filled
MIN_SAVE_PX = 60          # below this box height nothing is saved (a head is a few pixels); stage judges MIN_JUDGE_PX
EDGE_PX = 3               # box this close to the frame edge = cut by it
HEAD_CLIP_FRAC = 0.5      # more than this share of the added headroom outside the frame also counts as cut
SIZE_CAP_PX = 400         # box height beyond which size adds nothing: the classifier shrinks the crop to 224 px
SHARP_REF = 50.0          # Laplacian variance (at <= 224 px) at which the sharpness term is half: only ranks one bike's crops
SHARP_PX = 224            # sharpness is measured on the crop shrunk to this height (like the classifier's input)
CONF_FULL = 0.6           # detector confidence at which the confidence factor stops growing
MAX_SIDE = 800            # saved crops are shrunk (INTER_AREA) to this long side: 8K crops of near bikes are huge
JPEG_QUALITY = 92
LOST_SEC = 3.0            # a track unseen this long is closed (its crops written, memory freed)
SWEEP_SEC = 1.0
# ---- decision (stage) ----
MIN_TRACK_FRAMES = 5      # tracks seen on fewer frames are noise
MIN_CROPS = 3             # judged crops needed before any verdict
MIN_BARE_VOTES, MIN_BARE_RATIO = 4, 0.75     # the live rule's numbers (looser 3 / 0.5 over-reported there); precision
                                             # first: a wrong fine is worse than a missed one (lead decision 2026-11-17)
MIN_HELMET_VOTES = 2
MOVE_MIN = 0.5            # a bike that moved less than this x its own height (first to last fifth of its track) is parked
DEFAULT_DIRECTIONS = ("toward", "away")
N_LABEL = 80              # label pool size per video
PATH_MAX_POINTS = 40
BATCH = 32
LABEL_HEADER = "# idx label   H = all riders wear helmets, N = someone bare-headed, X = cannot tell (skipped)"
TITLE = "No helmet"
CODE = "V6"
SUBDIR = "helmet"


GEOMETRY = "context"      # crops.json marker: the saved crops are context_box crops (riders found by the stage)

# ============================================================ geometry and scoring

def head_crop_box(box, W, H):
    """(x0, y0, x1, y1) integer crop of the frame for a motorbike box: the live rule's slicing, character for character."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    top = y1 - EXPAND_TOP * bh
    return (max(0, int(x1 - EXPAND_SIDE * bw)), max(0, int(top)), min(W, int(x2 + EXPAND_SIDE * bw)), min(H, int(y2)))


def cut_by_edge(box, W, H):
    """True if the box touches the frame edge, or the headroom added above it is mostly outside the frame."""
    x1, y1, x2, y2 = box
    bh = y2 - y1
    if x1 <= EDGE_PX or y1 <= EDGE_PX or x2 >= W - EDGE_PX or y2 >= H - EDGE_PX:
        return True
    return max(0.0, -(y1 - EXPAND_TOP * bh)) > HEAD_CLIP_FRAC * EXPAND_TOP * bh


def crowded(box, tid, objs):
    """True if another head-level vehicle sits beside or right above this one (the live rule's test, unchanged): its
    riders' heads would be in our crop and the classifier cannot tell whose they are."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    top = y1 - EXPAND_TOP * bh
    for o in objs:
        if o.tid == tid or o.cls not in HEAD_LEVEL:
            continue
        ox1, oy1, ox2, oy2 = o.box
        if min(x2, ox2) - max(x1, ox1) > 0.3 * min(bw, ox2 - ox1) and oy2 > top and oy1 < y1 + 0.5 * bh:
            return True
    return False


def sharpness(crop):
    """Variance of the Laplacian of the grey crop, shrunk to at most SHARP_PX tall first so a near (large) and a far crop
    are measured at the scale the classifier sees. Only used to rank one bike's sightings against each other."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h > SHARP_PX:
        gray = cv2.resize(gray, (max(1, round(w * SHARP_PX / h)), SHARP_PX), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def crop_score(box_h, sharp, conf):
    """Bigger, sharper, surer sightings score higher (size is capped, see SIZE_CAP_PX)."""
    return min(box_h, SIZE_CAP_PX) * (0.5 + sharp / (sharp + SHARP_REF)) * min(max(conf, 0.05), CONF_FULL) / CONF_FULL


class Slots:
    """Up to `k` items spread over a track's life. Time is cut into buckets of width `gap`; a bucket keeps its best-scoring
    item; when more than k buckets are filled the width doubles and neighbouring buckets merge (best wins). So the kept
    items cover the whole life of a 2 s track and a 20 min track alike, with no need to know the length in advance."""

    def __init__(self, k=MAX_CROPS, gap=GAP0_SEC):
        self.k, self.gap, self.items = k, gap, {}

    def offer(self, t, score, make):
        """Keep the item if it beats its bucket's holder. `make()` builds it (JPEG encoding: only when it is kept)."""
        b = int(t // self.gap)
        cur = self.items.get(b)
        if cur is not None and cur["score"] >= score:
            return False
        item = make()
        item["t"], item["score"] = round(float(t), 3), round(float(score), 2)
        self.items[b] = item
        while len(self.items) > self.k:
            self.gap *= 2
            merged = {}
            for it in self.items.values():
                nb = int(it["t"] // self.gap)
                if nb not in merged or merged[nb]["score"] < it["score"]:
                    merged[nb] = it
            self.items = merged
        return True


# ============================================================ consumer

class _Track:
    __slots__ = ("tid", "first_f", "last_f", "first_t", "last_t", "last_eval", "seen", "skipped", "slots")

    def __init__(self, tid, f, t):
        self.tid, self.first_f, self.last_f, self.first_t, self.last_t = tid, f, f, t, t
        self.last_eval, self.seen, self.skipped, self.slots = -1e9, 0, Counter(), Slots()


class HelmetHarvester:
    """Harvest consumer (protocol: harvest.py). Cheap per frame: a few boxes' worth of crop slicing and one small Laplacian
    per bike every EVAL_SEC. Crops are JPEG-encoded only when kept and written when the track ends (or at finish())."""

    name = "helmet"

    def start(self, meta, out_dir):
        self.dir = Path(out_dir) / SUBDIR
        self.crops_dir = self.dir / "crops"
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        for old in self.crops_dir.glob("*.jpg"):      # a re-run (replay) replaces the crops, it never adds to old ones
            old.unlink()
        (self.dir / "crops.json").unlink(missing_ok=True)
        self.meta = {k: meta[k] for k in ("fps", "step", "width", "height") if k in meta}
        self.live, self.records, self._swept = {}, {}, -1e9

    def on_frame(self, frame, f, t, objs):
        H, W = frame.shape[:2]
        for o in objs:
            if o.cls != BIKE:
                continue
            tr = self.live.get(o.tid)
            if tr is None:
                tr = self.live[o.tid] = _Track(o.tid, f, t)
            tr.last_f, tr.last_t = f, t
            if t - tr.last_eval < EVAL_SEC:
                continue
            tr.last_eval = t
            self._sighting(tr, frame, f, t, o, objs, W, H)
        if t - self._swept >= SWEEP_SEC:
            self._swept = t
            for tid in [k for k, tr in self.live.items() if t - tr.last_t > LOST_SEC]:
                self._close(tid)

    def _sighting(self, tr, frame, f, t, o, objs, W, H):
        tr.seen += 1
        x1, y1, x2, y2 = o.box
        bh = y2 - y1
        if bh < MIN_SAVE_PX:
            tr.skipped["tiny"] += 1
        elif cut_by_edge(o.box, W, H):
            tr.skipped["edge"] += 1
        elif crowded(o.box, o.tid, objs):
            tr.skipped["overlap"] += 1
        else:
            cx0, cy0, cx1, cy1 = context_box(o.box, W, H)
            crop = frame[cy0:cy1, cx0:cx1]
            if crop.size == 0:
                tr.skipped["empty"] += 1
                return
            sharp = sharpness(crop)
            tr.slots.offer(t, crop_score(bh, sharp, o.conf),
                           lambda: self._make(crop, f, o, (cx0, cy0, cx1, cy1), bh, sharp))

    @staticmethod
    def _make(crop, f, o, cbox, bh, sharp):
        crop = np.ascontiguousarray(crop)
        scale = min(1.0, MAX_SIDE / max(crop.shape[:2]))
        if scale < 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise RuntimeError("cv2.imencode failed on a motorbike crop")
        return {"f": int(f), "box": [round(float(v), 1) for v in o.box], "crop_box": [int(v) for v in cbox],
                "height": round(float(bh), 1), "conf": round(float(o.conf), 3), "sharp": round(sharp, 1),
                "scale": round(scale, 4), "jpeg": buf.tobytes()}

    def _close(self, tid):
        tr = self.live.pop(tid)
        rec = self.records.setdefault(tid, {"first_f": tr.first_f, "last_f": tr.last_f, "n_seen": 0, "skipped": {},
                                            "crops": []})
        rec["first_f"], rec["last_f"] = min(rec["first_f"], tr.first_f), max(rec["last_f"], tr.last_f)
        rec["n_seen"] += tr.seen
        for k, n in tr.skipped.items():
            rec["skipped"][k] = rec["skipped"].get(k, 0) + n
        for it in sorted(tr.slots.items.values(), key=lambda i: i["t"]):
            name = f"{SUBDIR}/crops/{tid}_{it['f']}.jpg"
            (self.dir.parent / name).write_bytes(it.pop("jpeg"))
            rec["crops"].append({"file": name, **it})
        rec["crops"].sort(key=lambda c: c["t"])

    def finish(self):
        for tid in list(self.live):
            self._close(tid)
        doc = {"version": 1, "geometry": GEOMETRY, **self.meta, "max_crops": MAX_CROPS, "min_save_px": MIN_SAVE_PX, "eval_sec": EVAL_SEC,
               "tracks": {str(k): v for k, v in sorted(self.records.items())}}
        tmp = self.dir / "crops.json.tmp"
        tmp.write_text(json.dumps(doc, indent=1) + "\n")
        tmp.replace(self.dir / "crops.json")


# ============================================================ track facts

def track_facts(samples):
    """What the cache says about one track. samples: [(f, t, cls, (x1, y1, x2, y2))] in frame order.
    -> {n_frames, purity, mean_h, displacement (in box heights, first to last fifth), moving, direction}.
    direction: "toward" (moving down the picture: toward a camera on a footbridge looking down the road), "away", "across"
    (mostly sideways) or "static"."""
    n = len(samples)
    purity = sum(1 for s in samples if s[2] == BIKE) / n if n else 0.0
    feet = np.array([((s[3][0] + s[3][2]) / 2, s[3][3]) for s in samples], float).reshape(-1, 2)
    mean_h = float(np.mean([s[3][3] - s[3][1] for s in samples])) if n else 0.0
    k = max(1, n // 5)
    d = feet[-k:].mean(0) - feet[:k].mean(0) if n else np.zeros(2)
    disp = float(np.hypot(*d)) / mean_h if mean_h > 0 else 0.0
    moving = disp >= MOVE_MIN
    direction = "static" if not moving else ("across" if abs(d[0]) > abs(d[1]) else "toward" if d[1] > 0 else "away")
    return {"n_frames": n, "purity": round(purity, 3), "mean_h": round(mean_h, 1), "displacement": round(disp, 2),
            "moving": moving, "direction": direction}


def explain_skips(rec):
    """Plain text for why a track has few or no crops: what the harvest consumer skipped."""
    names = {"tiny": f"under {MIN_SAVE_PX} px tall", "edge": "cut by the frame edge",
             "overlap": "another vehicle beside or above it", "empty": "empty crop"}
    parts = [f"{n} {names.get(k, k)}" for k, n in sorted(rec.get("skipped", {}).items(), key=lambda kv: -kv[1]) if n]
    return f"{rec.get('n_seen', 0)} sightings" + (": " + ", ".join(parts) if parts else "")


# ============================================================ decision

def decide(crops, rec=None, min_px=MIN_JUDGE_PX, min_crops=MIN_CROPS, min_votes=MIN_BARE_VOTES, min_ratio=MIN_BARE_RATIO):
    """Verdict for one motorbike from its crops: [{"height": box height px, "p": P(bare) or None if not classified}].
    Returns {"status": "bare_headed"|"helmeted"|"cannot_tell", "code", "reason", "confidence", "votes": {...},
    "bare": [crop...] (the deciding crops, strongest first)}. `rec` (the crops.json record) only feeds the text."""
    n = len(crops)
    judged = [c for c in crops if c.get("p") is not None and c["height"] >= min_px]
    votes = {"bare": 0, "helmet": 0, "unsure": 0, "judged": len(judged), "crops": n}

    def out(status, code, reason, conf=0.0, strong=()):
        return {"status": status, "code": code, "reason": reason, "confidence": round(float(conf), 3), "votes": votes,
                "bare": list(strong)}

    if n == 0:
        return out("cannot_tell", "no_crops", "no usable crop (" + explain_skips(rec or {}) + ")")
    if len(judged) < min_crops:
        biggest = max(c["height"] for c in crops)
        if not judged and biggest < min_px:
            return out("cannot_tell", "too_small", f"all {n} crops are under {min_px} px tall (largest {biggest:.0f} px): "
                       "heads too small to judge")
        return out("cannot_tell", "too_few", f"only {len(judged)} of {n} crops are at least {min_px} px tall, "
                   f"{min_crops} needed (" + explain_skips(rec or {}) + ")")
    bare = sorted((c for c in judged if c["p"] >= BARE_P), key=lambda c: (-c["p"], -c["height"]))
    helmet = [c for c in judged if c["p"] <= HELMET_P]
    votes.update(bare=len(bare), helmet=len(helmet), unsure=len(judged) - len(bare) - len(helmet))
    b, h = len(bare), len(helmet)
    if b >= min_votes and b >= min_ratio * (b + h):
        conf = float(np.mean([c["p"] for c in bare])) * b / (b + h)
        return out("bare_headed", "bare", f"{b} of {len(judged)} crops show a bare head (P >= {BARE_P}), "
                   f"{h} show helmets", conf, bare)
    if h >= MIN_HELMET_VOTES and h > b:
        conf = float(np.mean([1 - c["p"] for c in helmet])) * h / (b + h)
        return out("helmeted", "helmet", f"{h} of {len(judged)} crops show helmets (P <= {HELMET_P}), {b} a bare head", conf)
    if b + h < 2:
        return out("cannot_tell", "unsure", f"the classifier is unsure on {votes['unsure']} of {len(judged)} crops "
                   f"(P between {HELMET_P} and {BARE_P})")
    return out("cannot_tell", "mixed", f"the crops disagree: {b} bare, {h} helmet, {votes['unsure']} unsure "
               f"(need {min_votes} bare for a report or {MIN_HELMET_VOTES} helmets and more than bare)")


# ============================================================ classifier

def load_classifier(path=None):
    """HelmetDetector (surveillance/detector.py: crop -> P(someone bare-headed)) on the GPU if there is one. The .pt is
    preferred over the CoreML package, which only runs on a Mac."""
    from surveillance.detector import MODELS_DIR, HelmetDetector, find_helmet_model
    if path:
        model = Path(path)
    else:
        model = MODELS_DIR / "helmet_cls.pt"
        if not model.exists():
            model = find_helmet_model()
    if model is None or not Path(model).exists():
        raise FileNotFoundError("helmet classifier not found: models/helmet_cls.pt (or opts model=PATH)")
    return HelmetDetector(model)


def classify(det, crops, batch=BATCH):
    """P(bare) for each BGR crop. A HelmetDetector is run in batches (same per-image preprocessing as one call at a time,
    including the square letterbox: see surveillance.detector.square);
    any other callable crop -> P is called once per crop."""
    if getattr(det, "model", None) is None or not hasattr(det, "bare"):
        return [float(det(c)) for c in crops]
    from surveillance.detector import square
    out = []
    for i in range(0, len(crops), batch):
        for r in det.model.predict([square(c) for c in crops[i:i + batch]], imgsz=det.imgsz, verbose=False, **det.kw):
            out.append(float(r.probs.data[det.bare]))
    return out


# ============================================================ stage

def _num(opts, key, default, cast=float):
    try:
        return cast(opts[key]) if opts.get(key) not in (None, "") else default
    except ValueError:
        raise ValueError(f"opts {key}={opts[key]!r} is not a {cast.__name__}")


def _read_samples(cache_dir, wanted):
    """{tid: [(f, t, cls, box)]} for the wanted ids only: one streaming pass over tracks.jsonl."""
    out = defaultdict(list)
    for f, t, objs in iter_frames(cache_dir):
        for o in objs:
            if o.tid in wanted:
                out[o.tid].append((f, t, o.cls, o.box))
    return out


def _load_cam(cache_dir):
    """background's Motion (frame -> view + reference-pixel transform), or None when that stage has not run."""
    try:
        from .background import load_motion
        return load_motion(cache_dir)
    except Exception:
        return None


def _event_path(samples, cam, f_ev):
    """Bottom-centre path of the bike (reference pixels of its view when the camera motion is known), <= 40 points."""
    pts = []
    for f, _, _, box in samples:
        foot = ((box[0] + box[2]) / 2, box[3])
        if cam is not None:
            v, xy = cam.to_ref(f, foot)
            if xy is None:
                continue
            foot = xy
        pts.append([round(float(foot[0]), 1), round(float(foot[1]), 1)])
    if len(pts) > PATH_MAX_POINTS:
        pts = [pts[i] for i in np.linspace(0, len(pts) - 1, PATH_MAX_POINTS).astype(int)]
    return pts


def _remove_outputs(out):
    for name in ("helmet.json", "events.json"):
        (out / name).unlink(missing_ok=True)


def _labels_in_use(path):
    """Number of real labels (H/N/X) in an existing labels.txt: 0 when absent or still all '?'."""
    if not path.is_file():
        return 0
    n = 0
    for line in path.read_text().splitlines():
        parts = line.split()
        if line.strip() and not line.startswith("#") and len(parts) >= 2 and parts[1] in ("H", "N", "X"):
            n += 1
    return n


def choose_pool(cands, n):
    """cands: [(tid, crop, ...)] one per motorbike with crop["height"]. Up to n of them, evenly spaced over the sorted
    sizes (so the pool spans small to large instead of being all near, big bikes), then shuffled with a fixed seed so
    the numbering carries no size information into the labelling."""
    cands = sorted(cands, key=lambda c: (c[1]["height"], c[0]))
    if len(cands) > n:
        idx = sorted({int(round(i)) for i in np.linspace(0, len(cands) - 1, n)})
        cands = [cands[i] for i in idx]
    random.Random(0).shuffle(cands)
    return cands


def write_pool(out, cands, n_label, log=print):
    """label_pool/NNNN.jpg + labels.txt + pool.json. cands: [(tid, crop, info)]. Returns the number of pool images, or
    None if labels.txt already holds labels (then nothing is touched)."""
    pool = out / "label_pool"
    labels = pool / "labels.txt"
    if _labels_in_use(labels):
        log(f"helmet: {labels} already holds labels; label pool left as it is")
        return None
    pool.mkdir(parents=True, exist_ok=True)
    for old in list(pool.glob("*.jpg")) + [pool / "pool.json", labels]:
        old.unlink(missing_ok=True)
    chosen = choose_pool(cands, n_label)
    mapping = {}
    for i, (tid, crop, info) in enumerate(chosen):
        shutil.copyfile(out.parent / crop["file"], pool / f"{i:04d}.jpg")
        mapping[str(i)] = {"tid": tid, "f": crop["f"], "t": crop["t"], "crop": crop["file"], "height": crop["height"],
                           **info}
    labels.write_text(LABEL_HEADER + "\n" + "".join(f"{i} ?\n" for i in range(len(chosen))))
    (pool / "pool.json").write_text(json.dumps({"version": 1, "n": len(chosen), "pool": mapping}, indent=1) + "\n")
    return len(chosen)


def cut_rider_crop(c, img, persons):
    """The classifier crop out of a saved context crop. c: its crops.json entry (box and crop_box in frame pixels, scale
    of the saved JPEG); persons: [(x1, y1, x2, y2, conf)] in the JPEG's pixels. -> (crop, riders found)."""
    s = float(c.get("scale") or 1.0)
    ox, oy, ex, ey = c["crop_box"]
    fp = [((a / s) + ox, (b / s) + oy, (cc / s) + ox, (d / s) + oy, q) for a, b, cc, d, q in persons]
    (rx0, ry0, rx1, ry1), n = rider_box(c["box"], fp, ex, ey, EXPAND_TOP, EXPAND_SIDE)
    h, w = img.shape[:2]
    x0, y0 = max(0, int((max(rx0, ox) - ox) * s)), max(0, int((max(ry0, oy) - oy) * s))
    x1, y1 = min(w, int(round((rx1 - ox) * s))), min(h, int(round((ry1 - oy) * s)))
    crop = img[y0:y1, x0:x1]
    return (crop if crop.size else img), n


def run(cache_dir, opts, classifier=None, log=print, persons=None):
    """Post stage. opts: model= (classifier path), n_label= (label pool size, default 80), directions= (comma list of
    toward,away,across: which way a bike must move to be judged, default toward), min_votes=, min_ratio= (the vote),
    min_px=, min_crops=, batch=. `classifier`: a callable crop -> P(bare) replacing the real model (tests); `persons`: a
    callable [img] -> [[(x1, y1, x2, y2, conf)]] replacing the person model (tests; default: the classifier's own)."""
    t_start = time.time()
    cache_dir = Path(cache_dir)
    out = cache_dir / SUBDIR
    index_path = out / "crops.json"
    if not index_path.is_file():
        _remove_outputs(out)
        return {"version": 1, "skipped": f"{index_path} missing: run the helmet consumer first "
                f"(tools/field_test.py replay --out CACHE --video V --only-consumers helmet)"}
    index = json.loads(index_path.read_text())
    records = {int(k): v for k, v in index["tracks"].items()}
    directions = tuple(s.strip() for s in (opts.get("directions") or ",".join(DEFAULT_DIRECTIONS)).split(",") if s.strip())
    bad = set(directions) - {"toward", "away", "across"}
    if bad:
        raise ValueError(f"opts directions: unknown {sorted(bad)}; use toward, away, across")
    params = {"min_px": _num(opts, "min_px", MIN_JUDGE_PX), "min_crops": _num(opts, "min_crops", MIN_CROPS, int),
              "min_votes": _num(opts, "min_votes", MIN_BARE_VOTES, int), "min_ratio": _num(opts, "min_ratio", MIN_BARE_RATIO),
              "bare_p": BARE_P, "helmet_p": HELMET_P, "directions": list(directions)}
    n_label = _num(opts, "n_label", N_LABEL, int)
    batch = _num(opts, "batch", BATCH, int)

    samples = _read_samples(cache_dir, set(records))
    cam = _load_cam(cache_dir)
    excluded, facts, todo = Counter(), {}, []
    for tid, rec in records.items():
        s = samples.get(tid, [])
        fa = track_facts(s) if s else None
        if fa is None or fa["n_frames"] < MIN_TRACK_FRAMES:
            excluded["too_short"] += 1
        elif fa["purity"] < MIN_PURITY:
            excluded["not_motorbike"] += 1
        else:
            facts[tid] = fa
            if fa["moving"]:
                todo += [(tid, i) for i, c in enumerate(rec["crops"]) if c["height"] >= params["min_px"]]

    det = classifier if classifier is not None else (load_classifier(opts.get("model")) if todo else None)
    context = index.get("geometry") == GEOMETRY
    find = persons if persons is not None else (getattr(det, "persons_batch", None) if getattr(det, "persons", None)
                                                else None)
    if not context:
        crop_mode = "fixed (crops.json made before the rider crop)"
    elif find is None:
        crop_mode = "fixed (no person model)"
    else:
        crop_mode = "riders"
    probs, riders = {}, {}
    for lo in range(0, len(todo), batch * 8):       # read the JPEGs a few batches at a time: bounded memory
        part, imgs = [], []
        for tid, i in todo[lo:lo + batch * 8]:
            img = cv2.imread(str(cache_dir / records[tid]["crops"][i]["file"]))
            if img is not None:
                part.append((tid, i)), imgs.append(img)
        if context and imgs:
            found = find(imgs) if find is not None else [[] for _ in imgs]
            for k, (key, img, ps) in enumerate(zip(part, imgs, found)):
                imgs[k], riders[key] = cut_rider_crop(records[key[0]]["crops"][key[1]], img, ps)
        for key, p in zip(part, classify(det, imgs, batch) if imgs else []):
            probs[key] = round(float(p), 4)
    log(f"helmet: {len(records)} motorbike tracks ({len(facts)} kept), {len(probs)} crops classified, crop: {crop_mode}")

    tracks, events, pool_cands = {}, [], []
    for tid, fa in sorted(facts.items()):
        rec = records[tid]
        crops = [{"file": c["file"], "f": c["f"], "t": c["t"], "height": c["height"], "box": c["box"], "score": c["score"],
                  "p": probs.get((tid, i)), "riders": riders.get((tid, i))} for i, c in enumerate(rec["crops"])]
        d = decide(crops, rec, params["min_px"], params["min_crops"], params["min_votes"], params["min_ratio"])
        entry = {"tid": tid, "cls": BIKE, "status": d["status"], "code": d["code"], "reason": d["reason"],
                 "confidence": d["confidence"], "direction": fa["direction"], "moving": fa["moving"],
                 "purity": fa["purity"], "n_frames": fa["n_frames"], "mean_height": fa["mean_h"], "votes": d["votes"],
                 "crops": [{k: c[k] for k in ("file", "f", "t", "height", "p", "riders")} for c in crops], "best_crop": None}
        if d["bare"]:
            entry["best_crop"] = d["bare"][0]["file"]
        if not fa["moving"]:
            entry.update(status="cannot_tell", code="not_moving", confidence=0.0, reason=(
                f"not moving (moved {fa['displacement']} bike heights, under {MOVE_MIN}): parked or stopped, "
                "someone sitting on a parked bike is not riding"))
        elif fa["direction"] not in directions:
            entry["vote_if_judged"] = {"status": d["status"], "code": d["code"], "votes": d["votes"],
                                       "confidence": d["confidence"]}
            where = {"away": "away from the camera", "across": "across the view", "static": "not at all"}[fa["direction"]]
            entry.update(status="cannot_tell", code="direction", confidence=0.0, reason=(
                f"moving {where}: only bikes moving {'/'.join(directions)} the camera are judged (seen from behind the driver "
                f"is hidden by the pillion and a black helmet looks like hair); vote if judged: {d['reason']}"))
        tracks[str(tid)] = entry
        if entry["status"] == "bare_headed":
            events.append(_make_event(entry, d, rec, samples[tid], cam, params))
        if fa["moving"] and any(c["p"] is not None for c in crops):
            judged = [c for c in crops if c["p"] is not None]
            best = max(judged, key=lambda c: (c["score"], c["height"]))
            pool_cands.append((tid, best, {"p_bare": best["p"], "stage_status": entry["status"], "direction": fa["direction"]}))
    events.sort(key=lambda e: (e["t"], e["tid"]))

    n_pool = write_pool(out, pool_cands, n_label, log)
    counts = Counter(e["status"] for e in tracks.values())
    reasons = Counter(e["code"] for e in tracks.values() if e["status"] == "cannot_tell")
    summary = {"version": 1, "tracks": len(tracks), "bare_headed": counts["bare_headed"], "helmeted": counts["helmeted"],
               "cannot_tell": counts["cannot_tell"], "cannot_tell_reasons": dict(reasons), "excluded": dict(excluded),
               "events": len(events), "classified_crops": len(probs), "label_pool": n_pool,
               "label_pool_candidates": len(pool_cands),
               "model": str(getattr(getattr(det, "model", None), "ckpt_path", None) or "") or None,
               "device": str((getattr(det, "kw", None) or {}).get("device", "cpu")) if det is not None else None,
               "directions_judged": list(directions), "crop": crop_mode, "seconds": round(time.time() - t_start, 1)}
    (out / "helmet.json").write_text(json.dumps({"version": 1, "params": params, "summary": summary, "tracks": tracks},
                                                indent=1) + "\n")
    (out / "events.json").write_text(json.dumps({"version": 1, "events": events}, indent=1) + "\n")
    log(f"helmet: {summary['bare_headed']} bare-headed, {summary['helmeted']} helmeted, {summary['cannot_tell']} cannot tell "
        f"{dict(reasons)}; label pool {n_pool}")
    return summary


def _make_event(entry, d, rec, samples, cam, params):
    """A V6 event dict in the format of rules/events.json."""
    best = d["bare"][0]
    f = int(best["f"])
    view = int(cam.view_of(f)) if cam is not None else 0
    n = d["votes"]
    return {"code": CODE, "title": TITLE, "confidence": entry["confidence"], "tid": entry["tid"], "cls": BIKE, "f": f,
            "t": round(float(best["t"]), 3), "view": view, "bbox": [round(float(v), 1) for v in best["box"]],
            "path": _event_path(samples, cam, f),
            "details": {"bare_head_sightings": n["bare"], "helmet_sightings": n["helmet"], "unsure_sightings": n["unsure"],
                        "max_probability": round(float(best["p"]), 3), "direction": entry["direction"],
                        "n_crops": n["crops"], "best_crop": best["file"], "reason": entry["reason"],
                        "crops": [{k: c[k] for k in ("file", "f", "t", "height", "p")} for c in entry["crops"]],
                        "thresholds": {"bare_p": params["bare_p"], "helmet_p": params["helmet_p"],
                                       "min_votes": params["min_votes"], "min_ratio": params["min_ratio"]}}}
