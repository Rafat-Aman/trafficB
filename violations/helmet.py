"""V6: motorbike rider or pillion without a helmet (both must wear one under the Road Transport Act 2018).

A classifier (models/helmet_cls.*) looks at a full-resolution crop of each moving motorbike - riders included -
a few times per second and gives the probability that someone on it is bare-headed. See models/README.md for its
training data and measured accuracy.

The decision is made once per motorbike, when it leaves the view, over all its sightings: at least 4 confident
bare-head sightings that are at least 3/4 of all confident sightings. Deciding early (at the first few frames)
let blur and occlusion through; deciding over the whole track did not, on the footage it was tuned on. The
evidence image is the frame with the strongest bare-head sighting.

Ported from Shihab's Kakoli check, 2026-10-28 (every motorbike track of Part-1 and three Part-2 stretches; tracks the
rule reported were labelled by eye from their crops: helmet / bare-headed / cannot tell): the earlier settings (3
sightings, half of them, helmet below P 0.3, both directions) reported 85 motorbikes in Part-1 (18 min), of which
48 clearly wore helmets and 1 was clearly bare-headed, and 7 in the Part-2 stretches (4 helmeted, 2 bare-headed
pillions). Motorbikes going AWAY from the camera are seen from behind: the driver is hidden by the pillion and a
black helmet looks like black hair, and none of their reports was a confirmed bare head (13 helmeted, 15 unclear).
So the rule judges only motorbikes coming toward the camera (`directions`) and asks for 4 sightings, 3/4 of
them bare, with P <= 0.5 counting as helmet: Part-1 16 reports (7 helmeted, 1 bare-headed, 8 unclear), Part-2
stretches 3 (both bare-headed pillions, 1 helmeted rider whose crop held the bare head of the next bike's rider).
Cost: bare-headed riders going away are no longer caught. The settings were chosen on these same tracks, so expect
a little worse elsewhere. Motorbikes in a kerb strip outside the road zone itself (V3 measures those, see
zones.KERB_AREAS) are not judged: they crawl through pavement crowds there and bare-headed pedestrians fill the
crop (5 of 8 cases on the full Part-2 before this check). A fine-tuned classifier with this camera's helmeted crops
and the Indonesian bare heads learned "this camera = helmet" and caught nothing; the local VLM answered "helmet"
for every crop, bare-headed ones included: neither is used.

2026-12-13: the classifier is now the EdgeVision-trained one (models/README.md), the crop is the bike + its riders found
by a person detector (rider_box below; the fixed 0.45 headroom cut heads off bikes seen from above and behind), and
motorbikes going away are judged again: with both changes the two bare heads on a bike going away were visible to the
classifier. Every V6 case still goes to an officer.
"""

import cv2

from .base import BaseViolation

# Vehicles whose riders / passengers sit at head height next to a motorbike: their heads end up in its crop.
HEAD_LEVEL = ("Motorbike", "Bicycle", "Rickshaw", "Van")

# ---- crop geometry (2026-12-13) ----
# The vehicle model's motorbike box sometimes holds the riders' heads and sometimes stops at their shoulders (seen from
# above and behind it often does), so no fixed headroom works: 0.45 x the box height cut both bare heads off a bike on
# 20261127_163642 (track 1164) and the classifier, shown two shirts, said "helmet". Instead a COCO person detector
# (models/person_det.pt, YOLOv8n) looks at a tall CONTEXT crop around the bike, the people sitting on it are found
# (rider_box), and the crop is the bike + its riders grown like the classifier's EdgeVision training crops (bike-with-
# rider box + 0.08 of its height above, 0.04 of its width at each side). With no person found (or no person model) the
# old fixed box is used (expand_top / expand_side).
CONTEXT_TOP, CONTEXT_SIDE = 1.2, 0.3      # the region searched for riders, in bike-box heights / widths
RIDER_PAD_TOP, RIDER_PAD_SIDE = 0.08, 0.04
RIDER_MIN_CONF = 0.25


def context_box(box, W, H):
    """(x0, y0, x1, y1) integer region around a motorbike box in which its riders are looked for."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (max(0, int(x1 - CONTEXT_SIDE * bw)), max(0, int(y1 - CONTEXT_TOP * bh)),
            min(W, int(x2 + CONTEXT_SIDE * bw)), min(H, int(y2)))


def is_rider(box, person):
    """True if a person box (x1, y1, x2, y2[, conf]) is someone sitting on this motorbike: mostly inside its width, the
    body reaching down to the bike (a pillion hidden behind the driver shows only head and shoulders, so just reaching
    its top is enough), the head above the bike's middle and not far above it (someone standing behind)."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px1, py1, px2, py2 = person[:4]
    pw = px2 - px1
    if pw <= 0 or min(px2, x2) - max(px1, x1) < 0.5 * pw:
        return False
    if not x1 - 0.1 * bw <= (px1 + px2) / 2 <= x2 + 0.1 * bw:
        return False
    return py2 >= y1 - 0.05 * bh and y1 - 1.3 * bh <= py1 <= y1 + 0.5 * bh


def rider_box(box, persons, W, H, expand_top=0.45, expand_side=0.08):
    """Classifier crop for a motorbike box given person boxes in the same coordinates: the bike + the people on it, grown
    like the training crops. -> ((x0, y0, x1, y1) integers, number of riders found). No rider found: the fixed box
    (box grown expand_top x height above and expand_side x width at the sides)."""
    x1, y1, x2, y2 = box
    riders = [p for p in persons if (len(p) < 5 or p[4] >= RIDER_MIN_CONF) and is_rider(box, p)]
    if not riders:
        bw, bh = x2 - x1, y2 - y1
        return (max(0, int(x1 - expand_side * bw)), max(0, int(y1 - expand_top * bh)),
                min(W, int(x2 + expand_side * bw)), min(H, int(y2))), 0
    ux1, uy1 = min([x1] + [p[0] for p in riders]), min([y1] + [p[1] for p in riders])
    ux2 = max([x2] + [p[2] for p in riders])
    uw, uh = ux2 - ux1, y2 - uy1
    return (max(0, int(ux1 - RIDER_PAD_SIDE * uw)), max(0, int(uy1 - RIDER_PAD_TOP * uh)),
            min(W, int(ux2 + RIDER_PAD_SIDE * uw)), min(H, int(y2))), len(riders)


class NoHelmet(BaseViolation):
    code = "V6"
    title = "Motorbike rider without helmet"
    DEFAULTS = {
        "classes": ["Motorbike"],
        "min_purity": 0.8,           # the vehicle model must be sure it is a motorbike (not a bicycle / cycle-van)
        "interval_sec": 0.25,        # classify each motorbike at most this often
        "min_box_px": 100,           # motorbike box height (full-res pixels); smaller = heads too small to judge
        "min_kph": 5.0,              # only moving motorbikes: someone sitting on a parked bike is not riding
        "expand_top": 0.45,          # fallback crop when no rider is found (see rider_box): the box often ends at the
                                     # riders' shoulders, so it is extended
        "expand_side": 0.08,
        "bare_prob": 0.6,            # a sighting counts as "bare head" at or above this probability (0.8 before the
                                     # 2026-12-13 EdgeVision model, which scores real bare heads 0.76-0.93)...
        "helmet_prob": 0.5,          # ...and as "helmets on" at or below this; in between it is ignored (was 0.3)
        "min_votes": 4,              # bare-head sightings needed over the track (was 3)
        "min_ratio": 0.75,           # bare-head sightings / all confident sightings over the track (was 0.5)
        # only motorbikes moving this way are judged ("toward_camera" / "away_from_camera"). Toward only until
        # 2026-12-13 (from behind, the old model took black hair for helmets and the reverse); the EdgeVision model with
        # the rider crop sees both bare heads from behind (20261127_163642 track 1164), and V6 always goes to an officer
        "directions": ["toward_camera", "away_from_camera"],
    }
    HEADINGS = {"toward_camera": 1, "away_from_camera": -1}

    def __init__(self, settings=None, camera=None, detector=None):
        """`detector(crop_bgr) -> probability (0-1) that someone on the motorbike has no helmet`."""
        super().__init__(settings, camera)
        self.detector = detector
        self.headings = {self.HEADINGS[d] for d in self.cfg["directions"]}
        self.tracks = {}  # tid -> {"bare", "helmet", "last", "best_p", "best_obs", "best_frame"}

    def update(self, obs, ctx):
        if self.detector is None or obs.cls not in self.cfg["classes"] or obs.road is None:
            return None
        if obs.purity < self.cfg["min_purity"] or obs.heading not in self.headings:  # heading 0 = not known yet
            return None
        if not obs.road.contains(obs.point):  # in a kerb strip beside the road: pavement crowds fill the crop
            return None
        st = self.tracks.setdefault(obs.tid, {"bare": 0, "helmet": 0, "last": -1e9, "best_p": 0.0,
                                              "best_obs": None, "best_frame": None})
        if obs.time_s - st["last"] < self.cfg["interval_sec"]:
            return None
        x1, y1, x2, y2 = obs.bbox
        bw, bh = x2 - x1, y2 - y1
        if bh < self.cfg["min_box_px"] or obs.kph is None or obs.kph < self.cfg["min_kph"]:
            return None
        # In a column of bikes (or beside a rickshaw / van) other people's heads sit right above this bike: skip.
        top = y1 - self.cfg["expand_top"] * bh
        for o in ctx.scene.observations:
            if o.tid == obs.tid or o.cls not in HEAD_LEVEL:
                continue
            ox1, oy1, ox2, oy2 = o.bbox
            if min(x2, ox2) - max(x1, ox1) > 0.3 * min(bw, ox2 - ox1) and oy2 > top and oy1 < y1 + 0.5 * bh:
                return None
        H, W = ctx.frame.shape[:2]
        persons = []
        find = getattr(self.detector, "persons", None)
        if find is not None:       # find the people sitting on the bike (see rider_box): their heads may be above the box
            cx0, cy0, cx1, cy1 = context_box(obs.bbox, W, H)
            if cx1 > cx0 and cy1 > cy0:
                persons = [(a + cx0, b + cy0, c + cx0, d + cy0, s) for a, b, c, d, s in find(ctx.frame[cy0:cy1, cx0:cx1])]
        (rx0, ry0, rx1, ry1), _ = rider_box(obs.bbox, persons, W, H, self.cfg["expand_top"], self.cfg["expand_side"])
        crop = ctx.frame[ry0:ry1, rx0:rx1]
        if crop.size == 0:
            return None
        st["last"] = obs.time_s
        p = float(self.detector(crop))
        if p >= self.cfg["bare_prob"]:
            st["bare"] += 1
            if p > st["best_p"]:  # keep the clearest evidence frame (JPEG, only for the best sighting)
                st["best_p"], st["best_obs"] = p, obs
                st["best_frame"] = cv2.imencode(".jpg", ctx.frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        elif p <= self.cfg["helmet_prob"]:
            st["helmet"] += 1
        return None

    def lost(self, tid):
        st = self.tracks.pop(tid, None)
        if not st or st["best_obs"] is None:
            return None
        bare, helmet = st["bare"], st["helmet"]
        if bare >= self.cfg["min_votes"] and bare / (bare + helmet) >= self.cfg["min_ratio"]:
            return self.event(st["best_obs"], {"bare_head_sightings": bare, "helmet_sightings": helmet,
                                               "max_probability": round(st["best_p"], 2)}, frame=st["best_frame"])
        return None

    def forget(self, tid):
        self.tracks.pop(tid, None)
