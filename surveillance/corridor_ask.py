"""Corridor mode of the Ask page: questions about the 11 Dec 2026 corridor videos (Kuril -> Shewra -> Kurmitola),
answered from facts stored once, so no question reads the videos (docs/QUERY.md, "Corridor mode").

The team's decision (2026-12-13): **Qwen plans, code counts.**
  1. plan:    Qwen reads the question and fills a small JSON plan (what to compute, which filters). Every field is
              checked against the vocabulary, the cameras and the recorded time span, and must be grounded in the
              question (a plate, a vehicle number, a time or a speed the question does not contain is dropped and
              shown as dropped). Without Qwen (no key, an error, or switched off) surveillance/query.py's rule
              parser fills the same plan.
  2. compute: code runs the plan over ask/facts.json (surveillance/corridor/ask_facts.py: every vehicle, its
              sightings, plates, speeds, journeys, traffic per minute, the bus-stand check). Every number shown as
              computed comes from here, exact for what the system measured.
  3. look:    only for "why" and "what does it look like" questions: Qwen gets at most 8 stored pictures (a picture
              every 5 s of each recording, the bus-stand evidence, vehicle crops) with the computed facts, and must
              cite the pictures its answer rests on. An answer citing nothing it was shown is not shown as a finding.
Qwen never sees the videos, and no number it writes is presented as measured.

Vehicle descriptions (body type, markings, load...) are written once by Qwen from each vehicle's crops
(describe_all, run on the server: tools/corridor_ask.py describe) and searched as text afterwards.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import qwen_chat as Q

DHAKA = timezone(timedelta(hours=6))
CLASSES = ["Bicycle", "Bus", "Bhotbhoti", "Car", "CNG", "Easybike", "Leguna", "Motorbike", "MPV", "Pickup",
           "PowerTiller", "Rickshaw", "Van", "Truck", "Wheelbarrow"]
COLOURS = ["white", "black", "grey", "silver", "red", "orange", "yellow", "green", "blue", "brown", "purple"]
TASKS = ("count", "list", "vehicle", "journey", "traffic", "busstop", "why", "look")
SORTS = ("time", "fastest", "slowest", "longest", "shortest")
GROUPS = ("class", "camera", "colour", "minute")
BUSSTOP_KINDS = ("violations", "bus_outside_bay", "standing_in_bay", "bus_in_bay", "all")
DEFAULT_LIMIT, MAX_LIMIT = 12, 50
MAX_PICTURES = 8
STANDING_S = 3.0                       # a sighting that stood still this long counts as stopped there
ALIASES = {
    "kuril": ["kuril", "bishwa road", "bishwaroad", "biswa road", "kuril flyover", "camera 1", "first camera"],
    "shewra": ["shewra", "sewra", "army golf club", "camera 2", "second camera", "middle camera"],
    "kurmitola": ["kurmitola", "kurmitola hospital", "cantonment", "cantt", "railway station", "camera 3",
                  "third camera", "last camera"],
}
PLURAL = {"Bus": "buses", "CNG": "CNGs", "MPV": "MPVs", "Easybike": "easy-bikes", "PowerTiller": "power tillers",
          "Bhotbhoti": "bhotbhotis", "Leguna": "legunas"}
CAVEAT_COLOUR = "colours are estimated from the pictures and can be off (grey, silver and white are easy to confuse)"
CAVEAT_PLATE = ("plates are machine-read (OCR): the six digits are usually right, the Bangla series letter and the "
                "city word less often")
CAVEAT_REID = ("one vehicle number across cameras comes from re-identification: about 4 links in 5 are right "
               "between neighbouring cameras and 3 in 4 from Kuril to Kurmitola (checked against plates)")
CAVEAT_TRIP = "trip speeds are averages over the stretch between two footbridges, not spot speeds"
CAVEAT_BUSSTOP = ("positions come from one calibrated phone camera; why a bus stopped outside the bay is not measured, "
                  "only where it stood; vehicles hidden behind a bus are missed")


# ---------------------------------------------------------------- the stored facts

def dirs(data_dir):
    """(view folder, folder for files made on the server) under a site's data folder."""
    d = Path(data_dir) / "corridor"
    return d / "view", d / "ask"


class Corridor:
    def __init__(self, view_dir: Path, facts_file: Path, desc_files: list):
        self.view = Path(view_dir)
        F = json.loads(facts_file.read_text())
        self.F = F
        self.start = datetime.fromisoformat(F["timeline_start"])
        if self.start.tzinfo is None:
            self.start = self.start.replace(tzinfo=DHAKA)
        self.duration = float(F.get("duration") or 0)
        self.cams = {c["id"]: c for c in F["cameras"]}
        self.order = [c["id"] for c in F["cameras"]]
        self.vehicles = F["vehicles"]
        self.by_id = {v["id"]: v for v in self.vehicles}
        self.minutes = F.get("minutes") or {}
        self.frames = F.get("frames") or {}
        bs = F.get("busstop") or {}
        self.stands = bs.get("stands") or []
        self.events = bs.get("events") or []
        self.event_by_id = {e["id"]: e for e in self.events}
        self.descriptions = {}
        self.desc_meta = {}
        for p in reversed(desc_files):           # the first file wins
            try:
                d = json.loads(Path(p).read_text())
            except (OSError, ValueError):
                continue
            self.descriptions.update({int(k): v for k, v in (d.get("vehicles") or {}).items()})
            self.desc_meta = {k: d.get(k) for k in ("model", "updated", "usage")}
        self.desc_tokens = {vid: _tokens(_desc_text(d)) for vid, d in self.descriptions.items()}

    # time
    def clock(self, t, seconds=True) -> str:
        s = (self.start + timedelta(seconds=float(t))).astimezone(DHAKA)
        return s.strftime("%H:%M:%S" if seconds else "%H:%M")

    def t_of(self, text):
        """'12:40', '12:40:30', '12.40', '12:40 pm' -> timeline seconds on the recording day, or None."""
        m = re.match(r"^\s*(\d{1,2})[:.](\d{2})(?:[:.](\d{2}))?\s*([ap]\.?m\.?)?\s*$", str(text or ""), re.I)
        if not m:
            return None
        h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        mer = (m.group(4) or "").lower()
        if mer.startswith("p") and h < 12:
            h += 12
        if mer.startswith("a") and h == 12:
            h = 0
        if not mer and h < 12 and h <= 6:          # "1:30" in an afternoon recording means 13:30
            h += 12
        if h > 23 or mi > 59 or s > 59:
            return None
        day = self.start.astimezone(DHAKA)
        when = day.replace(hour=h, minute=mi, second=s, microsecond=0)
        return (when - self.start).total_seconds()

    def spans(self, cam):
        return [(r["t0"], r["t1"]) for r in self.cams[cam]["recordings"]]

    def covered(self, cam, a, b) -> float:
        return sum(max(0.0, min(b, y) - max(a, x)) for x, y in self.spans(cam))

    def name(self, cam) -> str:
        return (self.cams.get(cam) or {}).get("name") or cam

    def status(self) -> dict:
        F = self.F
        return {"available": True, "title": F.get("title"), "road": F.get("road"),
                "start": self.clock(0), "end": self.clock(self.duration), "date": self.start.strftime("%d %b %Y"),
                "cameras": [{"id": c, "name": self.name(c), "recordings": [
                    {"from": self.clock(a), "to": self.clock(b)} for a, b in self.spans(c)]} for c in self.order],
                "counts": F.get("counts"), "descriptions": len(self.descriptions),
                "busstop": (F.get("busstop") or {}).get("summary") or {},
                "qwen": Q.configured(), "model": Q.model_name() if Q.configured() else "",
                "examples": examples(self),
                "vocab": {"tasks": list(TASKS), "classes": CLASSES, "colours": COLOURS, "sorts": list(SORTS),
                          "busstop_kinds": list(BUSSTOP_KINDS)}}


def n0(x) -> str:
    """A whole number for text, rounded half up as the page's Math.round does: Python's own rounding (what :.0f
    does) sends 8.5 to 8, and the page would show 9 beside it."""
    return str(math.floor(float(x) + 0.5))


_CACHE = {"key": None, "c": None}
_LOCK = threading.Lock()


def load(view_dir, extra_dir=None):
    """The corridor facts (cached; reloaded when a file changes), or None when the facts were never built."""
    view_dir = Path(view_dir)
    f = view_dir / "ask" / "facts.json"
    descs = [p for p in ((Path(extra_dir) / "descriptions.json") if extra_dir else None,
                         view_dir / "ask" / "descriptions.json") if p is not None and p.is_file()]
    try:
        key = (str(f), f.stat().st_mtime if f.is_file() else 0, tuple((str(p), p.stat().st_mtime) for p in descs))
    except OSError:
        return None
    with _LOCK:
        if _CACHE["key"] != key:
            _CACHE["c"] = Corridor(view_dir, f, descs) if f.is_file() else None
            _CACHE["key"] = key
        return _CACHE["c"]


def examples(c) -> list:
    """Questions the stored facts can answer, shown on the page in the order a demo goes."""
    return [
        "How many buses passed Kuril between 12:30 and 12:40?",
        "Which vehicles went over 60 km/h between Kuril and Shewra?",
        "How long does it take from Kuril to Kurmitola?",
        "Where was car 22-5589 seen?",
        "Which buses stopped in the second lane at Kurmitola?",
        "Which vehicles were parked in the bus bay for more than 2 minutes?",
        "Why did traffic slow down at Kurmitola around 12:40?",
        "What does vehicle 2149 look like?",
        "Find a bus with writing on its side",
        "When was Shewra busiest?",
    ]


# ---------------------------------------------------------------- descriptions (text search over looks)

SYNONYMS = {
    "writing": ["writing", "written", "text", "letter", "lettering", "word", "name", "logo", "script", "bangla",
                "bengali", "english", "sign", "company"],
    "logo": ["logo", "emblem", "brand", "company", "name"],
    "load": ["load", "loaded", "carrying", "carry", "cargo", "goods", "sack", "bag", "luggage", "box", "crate"],
    "roof": ["roof", "rack", "rooftop", "top"],
    "passenger": ["passenger", "rider", "pillion", "people", "person", "two", "three"],
    "advert": ["advert", "advertising", "advertisement", "ad", "wrap", "poster", "banner"],
    "damage": ["damage", "damaged", "dent", "dented", "broken", "scratch", "rust"],
    "stripe": ["stripe", "striped", "band", "line"],
    "double": ["double", "decker", "double-decker"],
}


def _stem(w: str) -> str:
    w = w.lower()
    for suf in ("ings", "ing", "ers", "er", "es", "s", "ed"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _tokens(text: str) -> set:
    return {_stem(w) for w in re.findall(r"[a-zA-Z][a-zA-Z-]+", text or "")}


def _desc_text(d: dict) -> str:
    return " ".join(str(d.get(k) or "") for k in ("type", "colours", "markings", "load", "notable", "summary"))


def appearance_score(c, vid: int, words: list) -> int:
    """How well a vehicle's stored description matches the words: a phrase counts 3 when all its words are there,
    a single word counts 1 for each different word of its kind found (text, logo, lettering: 3), at most 3."""
    toks = c.desc_tokens.get(vid)
    if not toks:
        return 0
    score = 0
    for w in words:
        alts = {_stem(w)} | {_stem(x) for k, xs in SYNONYMS.items() if _stem(w) in {_stem(k), *map(_stem, xs)} for x in xs}
        parts = [p for p in re.findall(r"[a-zA-Z][a-zA-Z-]+", w)]
        if len(parts) > 1:                                    # a phrase: every word must be there
            if all(_stem(p) in toks for p in parts):
                score += 3
        else:
            score += min(3, len(alts & toks))
    return score


# what a description's "type" may call a vehicle of each detector class; anything else disagrees with the class
TYPE_WORDS = {
    "Bus": {"bus", "minibus", "coach", "double-decker"},
    "Car": {"car", "sedan", "hatchback", "suv", "wagon", "jeep", "taxi", "coupe"},
    "CNG": {"cng", "auto-rickshaw", "autorickshaw", "three-wheeler", "tuk-tuk"},
    "Motorbike": {"motorbike", "motorcycle", "scooter"},
    "Bicycle": {"bicycle", "cycle"},
    "MPV": {"mpv", "minivan", "microbus", "minibus", "suv"},
    "Pickup": {"pickup", "pick-up"},
    "Truck": {"truck", "lorry", "van"},
}


def type_disagrees(c, vid: int, classes) -> str:
    """Qwen's word for the vehicle when it fits none of the asked classes (the detector's class may be wrong), else ''.
    No judgement when no class was asked, a class has no word list, or there is no description."""
    kind = str((c.descriptions.get(vid) or {}).get("type") or "").strip().lower()
    if not kind or not classes or any(k not in TYPE_WORDS for k in classes):
        return ""
    words = set(re.findall(r"[a-z][a-z-]*", kind))
    words |= {part for w in words if "-" in w for part in w.split("-") if part}
    return "" if any(words & TYPE_WORDS[k] for k in classes) else kind


def kind_label(kind: str) -> str:
    return re.sub(r"\b(suv|cng|mpv)\b", lambda m: m.group(1).upper(), kind)


# ---------------------------------------------------------------- stage 1: the plan

PLAN_SYSTEM = """You turn a question about traffic videos into a JSON plan for a program. You do not answer the question.

The data: New Airport Road, Dhaka, the south-west-bound carriageway, filmed on 11 December 2026 from three footbridges, \
in the order vehicles pass them: Kuril (camera id "kuril"), Shewra ("shewra"), Kurmitola ("kurmitola"). Recorded between \
{start} and {end} Dhaka time. For every vehicle the program knows: class, colour (estimated), number plate (when read), \
when and how fast each camera saw it, whether it stood still there, and its trip times between the cameras. The \
Kurmitola camera sees a bus stand with a bus bay beside the kerb; the program recorded buses that stopped outside the \
bay (in a running lane), other vehicles standing in the bay, and buses that stopped in the bay.

Reply with ONE JSON object and nothing else, using only these keys (leave out what the question does not say):
  "task": "count" (how many), "list" (show / find / which vehicles), "vehicle" (one vehicle's story, by plate or number), \
"journey" (travel times or speeds between cameras), "traffic" (flow over time: busy, slow, per minute), "busstop" \
(the Kurmitola bus stand), "why" (a cause or an explanation: why, what caused, what happened), "look" (what a \
vehicle or a scene looks like: markings, load, passengers, colours in detail)
  "cameras": camera ids the question names
  "all_cameras": true when a vehicle must have been seen by every camera named (by all three when none is named)
  "from_camera", "to_camera": camera ids of a trip between two cameras
  "classes": from [Bicycle, Bus, Bhotbhoti, Car, CNG, Easybike, Leguna, Motorbike, MPV, Pickup, PowerTiller, \
Rickshaw, Van, Truck, Wheelbarrow] (CNG = auto-rickshaw; Leguna = human hauler; MPV = microbus, minivan, SUV, jeep)
  "colours": from [white, black, grey, silver, red, orange, yellow, green, blue, brown, purple]
  "plate": the plate text or digits exactly as the question writes them
  "vehicle_id": the vehicle number the question gives ("vehicle 2", "#2", "DV-000002" -> 2)
  "t_from", "t_to": Dhaka clock "HH:MM" or "HH:MM:SS" on that day ("around 12:40" -> 12:38 to 12:42; "at 12:40" -> \
12:40 to 12:41)
  "min_kmh", "max_kmh": speed bounds the question states
  "speed_of": "trip" for an average speed between cameras, else "camera"
  "standing": true when the question asks for stopped, waiting or parked vehicles
  "min_seconds": how long they must have stood or stopped, in seconds, when the question says ("for more than 30 \
seconds" -> 30, "over 2 minutes" -> 120)
  "busstop_kind": "violations", "bus_outside_bay", "standing_in_bay", "bus_in_bay" or "all"
  "seen_by": 1, 2 or 3 cameras
  "appearance": words about looks that class and colour cannot express, e.g. ["writing", "roof rack"]
  "sort": "time", "fastest", "slowest", "longest" or "shortest"
  "limit": how many results the question asks for
  "group": "class", "camera", "colour" or "minute"
Never invent a plate, a time, a camera, a speed or a vehicle number the question does not contain.

Examples:
how many buses passed Kuril between 12:30 and 12:40? -> {{"task":"count","classes":["Bus"],"cameras":["kuril"],"t_from":"12:30","t_to":"12:40"}}
which vehicles went over 60 km/h between Kuril and Shewra? -> {{"task":"list","from_camera":"kuril","to_camera":"shewra","min_kmh":60,"speed_of":"trip","sort":"fastest"}}
where was car 22-5589 seen? -> {{"task":"vehicle","classes":["Car"],"plate":"22-5589"}}
why did traffic slow down at Kurmitola around 12:40? -> {{"task":"why","cameras":["kurmitola"],"t_from":"12:38","t_to":"12:42"}}
which buses did not stop in the bus bay? -> {{"task":"busstop","busstop_kind":"bus_outside_bay","classes":["Bus"]}}
which buses stopped in the second lane at Kurmitola? -> {{"task":"busstop","busstop_kind":"bus_outside_bay","classes":["Bus"],"cameras":["kurmitola"]}}
which vehicles were parked in the bus bay for more than 2 minutes? -> {{"task":"busstop","busstop_kind":"standing_in_bay","min_seconds":120}}
what is the average speed at Kuril? -> {{"task":"traffic","cameras":["kuril"]}}
show white cars seen by all three cameras -> {{"task":"list","classes":["Car"],"colours":["white"],"all_cameras":true}}
what does vehicle 2149 look like? -> {{"task":"look","vehicle_id":2149}}"""


def _digits(s) -> str:
    return "".join(ch for ch in str(s or "") if ch.isdigit())


def _number_in(question: str, n) -> bool:
    """n is written in the question as a number of its own: not inside a time such as 12:40 or a longer number."""
    try:
        x = float(n)
    except (TypeError, ValueError):
        return False
    forms = [str(int(x))] if x.is_integer() else [f"{x:g}"]
    return any(re.search(rf"(?<![\d:.])0*{re.escape(f)}(?!\d|[:.]\d)", question) for f in forms)


def _plate_in(question: str, pd: str) -> bool:
    """The plate's digits are in one run of digits, spaces and dashes of the question (so not across a time)."""
    return any(pd in _digits(tok) for tok in re.findall(r"\d[\d -]*", question))


def _cam_mentions(c, text: str) -> list:
    t = " " + re.sub(r"[^a-z0-9 ]+", " ", text.lower()) + " "
    out = []
    for cid in c.order:
        names = ALIASES.get(cid, []) + [c.name(cid).lower()]
        if any(f" {n} " in t for n in names):
            out.append(cid)
    return out


def validate(obj, c, question: str, grounded: bool = True) -> tuple:
    """(plan, dropped): every field of a model's (or an edited) plan checked against the data and, when grounded,
    against the question too: a camera, plate, vehicle number, time or speed the question does not contain is
    dropped. A plan the operator edited on the page is not grounded (they typed those values themselves)."""
    plan, dropped = {}, []
    if not isinstance(obj, dict):
        return {"task": "list"}, ["the plan was not a JSON object"]
    q = question.lower()
    named = _cam_mentions(c, question)

    def cam_id(x):
        x = str(x or "").strip().lower()
        if x in c.cams:
            return x
        for cid in c.order:
            if x in ALIASES.get(cid, []) or x == c.name(cid).lower():
                return cid
        return None

    task = str(obj.get("task") or "").lower()
    plan["task"] = task if task in TASKS else "list"
    if task and task not in TASKS:
        dropped.append(f"task '{task}' is not one the page knows; listing instead")
    cams = []
    for x in obj.get("cameras") or []:
        cid = cam_id(x)
        if cid is None:
            dropped.append(f"camera '{x}' does not exist")
        elif grounded and cid not in named:
            dropped.append(f"camera '{c.name(cid)}' is not named in the question")
        elif cid not in cams:
            cams.append(cid)
    if cams:
        plan["cameras"] = cams
    if obj.get("all_cameras") is True:
        plan["all_cameras"] = True
    for k in ("from_camera", "to_camera"):
        if obj.get(k):
            cid = cam_id(obj[k])
            if cid is None or (grounded and cid not in named):
                dropped.append(f"{k.replace('_', ' ')} '{obj[k]}' is not a camera named in the question")
            else:
                plan[k] = cid
    if "from_camera" in plan and "to_camera" in plan:
        a, b = c.order.index(plan["from_camera"]), c.order.index(plan["to_camera"])
        if a == b:
            dropped.append("a trip needs two different cameras")
            plan.pop("to_camera")
        elif a > b:                        # vehicles here only travel Kuril -> Shewra -> Kurmitola
            plan["from_camera"], plan["to_camera"] = plan["to_camera"], plan["from_camera"]
            plan["reversed"] = True
    elif "from_camera" in plan or "to_camera" in plan:
        one = plan.pop("from_camera", None) or plan.pop("to_camera")
        plan.setdefault("cameras", [])
        if one not in plan["cameras"]:
            plan["cameras"].append(one)
    lower = {x.lower(): x for x in CLASSES}
    cls = [lower[str(x).lower()] for x in obj.get("classes") or [] if str(x).lower() in lower]
    bad = [str(x) for x in obj.get("classes") or [] if str(x).lower() not in lower]
    if cls:
        plan["classes"] = sorted(set(cls), key=cls.index)
    if bad:
        dropped.append("vehicle classes not in the detector's list: " + ", ".join(bad))
    col = [str(x).lower() for x in obj.get("colours") or [] if str(x).lower() in COLOURS]
    if col:
        plan["colours"] = sorted(set(col), key=col.index)
    if obj.get("plate"):
        pd = _digits(obj["plate"])
        if len(pd) >= 3 and (not grounded or _plate_in(question, pd)):
            plan["plate"] = str(obj["plate"]).strip()[:24]
        else:
            dropped.append(f"plate '{obj['plate']}' does not appear in the question")
    if obj.get("vehicle_id") not in (None, ""):
        try:
            vid = int(re.sub(r"\D", "", str(obj["vehicle_id"])) or "x")
        except ValueError:
            vid = None
        said = vid is not None and (not grounded or _number_in(question, vid))
        if said and vid in c.by_id:
            plan["vehicle_id"] = vid
        elif said:
            plan["vehicle_id"] = vid               # kept so the answer can say there is no such vehicle
        else:
            dropped.append(f"vehicle number '{obj['vehicle_id']}' is not in the question")
    a, b = c.t_of(obj.get("t_from")), c.t_of(obj.get("t_to"))
    has_time = bool(re.search(r"\d{1,2}\s*[:.]\s*\d{2}|\b\d{1,2}\s*(?:am|pm)\b|minute|hour|noon", q))
    if (a is not None or b is not None) and grounded and not has_time:
        dropped.append("a time the question does not state")
    elif a is not None or b is not None:
        if a is None:
            a = b - 120
        if b is None or b <= a:
            b = a + 60
        lo, hi = 0.0, c.duration
        if b <= lo or a >= hi:
            plan["t_outside"] = True
            plan["t_from"], plan["t_to"] = round(a, 1), round(b, 1)
        else:
            plan["t_from"], plan["t_to"] = round(max(a, lo), 1), round(min(b, hi + 1), 1)
    for k in ("min_kmh", "max_kmh"):
        v = obj.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 200:
            if not grounded or _number_in(question, v):
                plan[k] = float(v)
            else:
                dropped.append(f"speed {v} km/h is not in the question")
    if obj.get("speed_of") in ("trip", "camera"):
        plan["speed_of"] = obj["speed_of"]
    if obj.get("standing") is True:
        plan["standing"] = True
    ms = obj.get("min_seconds")
    if isinstance(ms, (int, float)) and not isinstance(ms, bool) and 0 < ms <= 3600:
        if not grounded or _number_in(question, ms) or (ms % 60 == 0 and _number_in(question, ms // 60)):
            plan["min_seconds"] = float(ms)
            if plan["task"] != "busstop":
                plan["standing"] = True
        else:
            dropped.append(f"a stop of {ms:g} s is not in the question")
    if obj.get("busstop_kind") in BUSSTOP_KINDS:
        plan["busstop_kind"] = obj["busstop_kind"]
        if plan["busstop_kind"] == "standing_in_bay" and "Bus" in (plan.get("classes") or []):
            plan["classes"] = [x for x in plan["classes"] if x != "Bus"]      # "the bus bay" names a place
            if not plan["classes"]:
                plan.pop("classes")
    if obj.get("seen_by") in (1, 2, 3):
        plan["seen_by"] = obj["seen_by"]
    app = [str(x).strip().lower()[:40] for x in obj.get("appearance") or [] if str(x).strip()][:6]
    if app:
        plan["appearance"] = app
    if obj.get("sort") in SORTS:
        plan["sort"] = obj["sort"]
    if isinstance(obj.get("limit"), int) and not isinstance(obj.get("limit"), bool):
        plan["limit"] = max(1, min(MAX_LIMIT, obj["limit"]))
    if obj.get("group") in GROUPS:
        plan["group"] = obj["group"]
    return plan, dropped


def rule_plan(question: str, c) -> tuple:
    """The plan from the rule parser of the uploaded-video search (surveillance/query.py) plus a few corridor words.
    Used when Qwen is off or fails."""
    from zoneinfo import ZoneInfo
    from . import query as QM
    cams = [{"id": i + 1, "name": c.name(cid), "location": f"{c.name(cid)} footbridge"} for i, cid in enumerate(c.order)]
    now = (c.start + timedelta(seconds=c.duration)).astimezone(ZoneInfo("Asia/Dhaka"))
    q = question.lower()
    place = re.sub(r"\bbus\s+(bay|stop|stand|stoppage|lane)s?\b", r"\1", question, flags=re.I)
    p = QM.parse_rules(place, cams, now)
    named = _cam_mentions(c, question)
    obj = {"classes": p.get("classes") or [], "colours": [x for x in p.get("colours") or [] if x in COLOURS],
           "cameras": named}
    if p.get("plate"):
        obj["plate"] = p["plate"]
    if p.get("global_id"):
        obj["vehicle_id"] = p["global_id"]
    m = re.search(r"\b(?:vehicle|#|dv-?)\s*0*(\d{1,5})\b", q)
    if m and "vehicle_id" not in obj:
        obj["vehicle_id"] = int(m.group(1))
    if p.get("t0") is not None:
        obj["t_from"] = c.clock(p["t0"] - c.start.timestamp())
        obj["t_to"] = c.clock(p["t1"] - c.start.timestamp())
    if p.get("min_kph") is not None:
        obj["min_kmh"] = p["min_kph"]
    if p.get("max_kph") is not None:
        obj["max_kmh"] = p["max_kph"]
    trip = re.search(r"\b(?:from|between)\s+(\w[\w ]*?)\s+(?:to|and)\s+(\w[\w ]*?)(?:\?|$|\s(?:in|at|on|during|over|under|faster|slower)\b)", q)
    if trip and len(named) >= 2:
        obj["from_camera"], obj["to_camera"] = named[0], named[1]
        obj["cameras"] = []
        if obj.get("min_kmh") or obj.get("max_kmh") or re.search(r"speed|fast|slow|km", q):
            obj["speed_of"] = "trip"
    if re.search(r"\ball (?:three|3) cameras|\bevery camera|\ball cameras", q):
        obj["all_cameras"] = True
    if re.search(r"\bstopp?ed\b|\bwaiting\b|\bparked\b|\bstanding\b|\bstood\b", q):
        obj["standing"] = True
    dur = re.search(r"\b(?:more than|over|at least|longer than|for)\s+(\d+(?:\.\d+)?)\s*(s|secs?|seconds?|mins?|minutes?)\b", q)
    if dur:
        obj["min_seconds"] = float(dur.group(1)) * (60 if dur.group(2).startswith("m") else 1)
    if re.search(r"fastest|quickest", q):
        obj["sort"] = "fastest"
    elif re.search(r"slowest", q):
        obj["sort"] = "slowest"
    words = re.findall(r"\bwith (?:a |an |the )?([a-z][a-z ]{2,30}?)(?: on| in|\?|$)", q)
    looks = [w for w in words if not re.search(r"plate|number|speed|km", w)]
    if p["intent"] == "causal" or re.search(r"\bwhy\b|what happened|what caused", q):
        task = "why"
    elif re.search(r"bus (?:stop|stand|bay)|\bbay\b|bus stoppage", q) or (
            "bus" in q and re.search(r"\b(?:second|2nd|third|3rd) lane\b|running lane", q)):
        task = "busstop"
        outside = r"not (?:stop )?in|outside|didn.?t|did not|(?:second|2nd|third|3rd) lane|running lane"
        obj["busstop_kind"] = ("standing_in_bay" if re.search(r"parked|block|standing|stood|other vehicles|in the (?:bus )?bay", q)
                               and not re.search(r"\bbuses\b.*\bnot\b|did not stop|outside|" + outside, q) else
                               "bus_outside_bay" if re.search(outside, q) else "violations")
    elif re.search(r"look like|describe|what does .* look|markings|carrying|wearing", q) or looks:
        task = "look" if not re.search(r"^\s*(?:find|show|list|which)", q) else "list"
        if looks:
            obj["appearance"] = looks
    elif re.search(r"how long|travel time|trip|journey|take from|takes from", q) or (
            obj.get("from_camera") and re.search(r"average speed|mean speed|median speed|typical speed|how fast", q)):
        task = "journey"
    elif re.search(r"average speed|mean speed|median speed|typical speed|how fast (?:is|was|does|do)", q):
        task = "traffic"
    elif re.search(r"busiest|traffic|per minute|congest|jam|flow", q):
        task = "traffic"
    elif obj.get("plate") or obj.get("vehicle_id"):
        task = "vehicle"
    elif p.get("agg") == "count":
        task = "count"
    else:
        task = "list"
    obj["task"] = task
    plan, dropped = validate(obj, c, question)
    return plan, dropped, p.get("notes") or []


def qwen_plan(question: str, c) -> tuple:
    """(plan or None, dropped, call info)"""
    system = PLAN_SYSTEM.format(start=c.clock(0, False), end=c.clock(c.duration, False))
    r = Q.chat([{"role": "system", "content": system}, {"role": "user", "content": question}],
               max_tokens=300, temperature=0.0, timeout=30)
    info = {k: r[k] for k in ("model", "seconds", "tokens_in", "tokens_out", "error")}
    if r["error"]:
        return None, [], info
    obj = Q.json_object(r["text"])
    if obj is None:
        info["error"] = "Qwen's plan was not JSON"
        return None, [], info
    info["raw"] = obj
    plan, dropped = validate(obj, c, question)
    return plan, dropped, info


# ---------------------------------------------------------------- stage 2: compute

def trip(c, v, a, b):
    """{travel_s, dist_m, kmh} of a vehicle from camera a to camera b, or None."""
    j = v.get("journey") or {}
    if f"{a}->{b}" in j:
        return j[f"{a}->{b}"]
    path = c.order[c.order.index(a): c.order.index(b) + 1]
    legs = [j.get(f"{x}->{y}") for x, y in zip(path, path[1:])]
    if len(path) > 2 and all(legs):
        travel = sum(x["travel_s"] for x in legs)
        dist = sum(x["dist_m"] for x in legs)
        return {"travel_s": round(travel, 1), "dist_m": round(dist, 1), "kmh": round(dist / max(travel, 0.1) * 3.6, 1)}
    return None


def match(c, plan) -> list:
    """Vehicles that satisfy the plan's filters -> [{"v", "s": the sighting that matched, "trip": ...}]."""
    cams = plan.get("cameras") or []
    a_cam, b_cam = plan.get("from_camera"), plan.get("to_camera")
    t0, t1 = plan.get("t_from"), plan.get("t_to")
    pd = _digits(plan.get("plate"))
    out = []
    for v in c.vehicles:
        if plan.get("vehicle_id") is not None and v["id"] != plan["vehicle_id"]:
            continue
        if pd:
            reads = {_digits(v.get("plate"))} | {_digits(s.get("plate")) for s in v["sightings"]}
            if not any(pd in r for r in reads if r):
                continue
        if plan.get("classes") and v["cls"] not in plan["classes"]:
            continue
        if plan.get("colours") and v["colour"] not in plan["colours"]:
            continue
        if plan.get("seen_by") and len(v["seen"]) != plan["seen_by"]:
            continue
        if plan.get("all_cameras"):
            need = cams or c.order
            if not all(x in v["seen"] for x in need):
                continue
        tr = None
        if a_cam and b_cam:
            tr = trip(c, v, a_cam, b_cam)
            if tr is None:
                continue
        where = cams or ([a_cam] if a_cam else [])
        sights = [s for s in v["sightings"] if not where or s["cam"] in where]
        if not sights:
            continue
        if t0 is not None:
            sights = [s for s in sights if t0 <= s["t0"] < t1]
            if not sights:
                continue
        if plan.get("standing"):
            need = max(STANDING_S, plan.get("min_seconds") or 0)
            sights = [s for s in sights if s.get("stand_s", 0) >= need]
            if not sights:
                continue
        lo, hi = plan.get("min_kmh"), plan.get("max_kmh")
        if lo is not None or hi is not None:
            if plan.get("speed_of") == "trip" or tr is not None:
                tr = tr or _best_trip(c, v)
                if tr is None or (lo is not None and tr["kmh"] < lo) or (hi is not None and tr["kmh"] > hi):
                    continue
            else:
                sights = [s for s in sights if s.get("kmh") is not None and (lo is None or s["kmh"] >= lo)
                          and (hi is None or s["kmh"] <= hi)]
                if not sights:
                    continue
        score, other = None, ""
        if plan.get("appearance"):
            score = appearance_score(c, v["id"], plan["appearance"])
            if c.descriptions and score <= 0:
                continue
            other = type_disagrees(c, v["id"], plan.get("classes"))
        out.append({"v": v, "s": sights[0], "trip": tr, "score": score, "other": other})
    return out


def _best_trip(c, v):
    """The longest trip a vehicle made (for a speed question that names no cameras)."""
    for a, b in ((c.order[0], c.order[-1]), (c.order[0], c.order[1]), (c.order[1], c.order[2])):
        tr = trip(c, v, a, b)
        if tr:
            return tr
    return None


def sort_key(plan) -> str:
    return plan.get("sort") or ("score" if plan.get("appearance") else "fastest" if plan.get("min_kmh") is not None
                                else "slowest" if plan.get("max_kmh") is not None else "time")


def sort_rows(rows, plan):
    key = sort_key(plan)
    def trip_kmh(r):
        return (r["trip"] or {}).get("kmh") if r["trip"] else r["s"].get("kmh")
    if key == "fastest":
        rows.sort(key=lambda r: -(trip_kmh(r) or -1))
    elif key == "slowest":
        rows.sort(key=lambda r: (trip_kmh(r) if trip_kmh(r) is not None else 1e9))
    elif key == "longest":
        rows.sort(key=lambda r: -((r["trip"] or {}).get("travel_s") or r["s"].get("stand_s") or 0))
    elif key == "shortest":
        rows.sort(key=lambda r: ((r["trip"] or {}).get("travel_s") or 1e9))
    elif key == "score":                    # a description that calls it another kind of vehicle goes last
        rows.sort(key=lambda r: (bool(r.get("other")), -(r["score"] or 0), r["s"]["t0"]))
    else:
        rows.sort(key=lambda r: r["s"]["t0"])
    return rows


def plural(cls_list, n=2) -> str:
    if not cls_list:
        return "vehicle" if n == 1 else "vehicles"
    words = [(c if n == 1 else PLURAL.get(c, c.lower() + "s" if c not in ("CNG", "MPV") else c + "s"))
             for c in cls_list]
    words = [w if w[:3].isupper() else w.lower() for w in words]
    return " or ".join(words)


def where_text(c, plan) -> str:
    if plan.get("from_camera") and plan.get("to_camera"):
        return f" between {c.name(plan['from_camera'])} and {c.name(plan['to_camera'])}"
    cams = plan.get("cameras") or []
    if cams:
        j = " and " if plan.get("all_cameras") else " or "
        return " at " + j.join(c.name(x) for x in cams)
    if plan.get("all_cameras"):
        return " at all three cameras"
    return ""


def when_text(c, plan) -> str:
    if plan.get("t_from") is None:
        return ""
    return f" between {c.clock(plan['t_from'], False)} and {c.clock(plan['t_to'], False)}"


def coverage_notes(c, plan) -> list:
    """What the cameras did not record inside the asked time, so a small count is not read as little traffic."""
    if plan.get("t_from") is None:
        return []
    a, b = plan["t_from"], plan["t_to"]
    cams = plan.get("cameras") or [x for x in (plan.get("from_camera"), plan.get("to_camera")) if x] or c.order
    notes = []
    for cam in cams:
        got = c.covered(cam, a, b)
        if got < (b - a) - 1:
            spans = ", ".join(f"{c.clock(x, False)}-{c.clock(y, False)}" for x, y in c.spans(cam))
            notes.append(f"{c.name(cam)} recorded {got / 60:.1f} of these {(b - a) / 60:.1f} minutes (its recordings: {spans})")
    return notes


def vehicle_card(c, v, trip_info=None, matched=None) -> dict:
    d = c.descriptions.get(v["id"]) or {}
    return {"id": v["id"], "label": f"DV-{v['id']:06d}", "cls": v["cls"], "colour": v["colour"],
            "plate": v.get("plate") or "", "seen": v["seen"],
            "sightings": [{"cam": s["cam"], "camera": c.name(s["cam"]), "time": c.clock(s["t0"]), "t": s["t0"],
                           "kmh": s.get("kmh"), "stand_s": s.get("stand_s"), "lane": s.get("lane") or "",
                           "plate": s.get("plate") or "", "crop": s.get("crop") or ""} for s in v["sightings"]],
            "journey": {k: j for k, j in (v.get("journey") or {}).items()},
            "trip": trip_info, "description": d.get("summary") or "",
            "matched_at": matched["cam"] if matched else None,
            "link": f"/corridor?select={v['id']}&t={n0(max(0, (matched or v['sightings'][0])['t0'] - 2))}"}


def _event_brief(c, eid) -> dict:
    e = c.event_by_id.get(eid)
    if e is None:
        return {"id": eid}
    return {"id": eid, "cls": e["cls"], "colour": e.get("colour") or "", "time": c.clock(e["t0"]),
            "until": c.clock(e["t1"]), "seconds": e["seconds"]}


def event_card(c, e) -> dict:
    out = {k: e.get(k) for k in ("id", "kind", "cls", "colour", "seconds", "parked", "lane_name", "text", "picture",
                                 "vehicle_id", "crops")}
    out["bay_held_by"] = [_event_brief(c, x) for x in e.get("bay_held_by") or []]
    out["buses_outside_meanwhile"] = [_event_brief(c, x) for x in e.get("buses_outside_meanwhile") or []]
    out.update(time=c.clock(e["t0"]), until=c.clock(e["t1"]), violation=e["kind"] in ("bus_outside_bay", "standing_in_bay"),
               link=f"/corridor?t={n0(max(0, e['t0'] - 2))}&focus={e['camera']}" + (f"&select={e['vehicle_id']}" if e.get("vehicle_id") else ""))
    return out


def stats(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    q = lambda p: xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]
    return {"n": len(xs), "median": round(statistics.median(xs), 1), "p15": round(q(0.15), 1), "p85": round(q(0.85), 1),
            "min": round(xs[0], 1), "max": round(xs[-1], 1)}


def do_count(c, plan):
    rows = match(c, plan)
    n = len(rows)
    by_class = Counter(r["v"]["cls"] for r in rows)
    by_cam = Counter(r["s"]["cam"] for r in rows) if len(plan.get("cameras") or []) > 1 and not plan.get("all_cameras") else Counter()
    col = f"{'/'.join(plan['colours'])} " if plan.get("colours") else ""
    what = f"{col}{plural(plan.get('classes'), n)}"
    if plan.get("from_camera"):
        verb = f"made the trip from {c.name(plan['from_camera'])} to {c.name(plan['to_camera'])}"
    elif plan.get("cameras"):
        j = " and " if plan.get("all_cameras") else " or "
        verb = ("passed " if n != 1 else "passed ") + j.join(c.name(x) for x in plan["cameras"])
    else:
        verb = "were seen by all three cameras" if plan.get("all_cameras") else "were seen by the cameras"
    if plan.get("min_kmh") is not None or plan.get("max_kmh") is not None:
        lo, hi = plan.get("min_kmh"), plan.get("max_kmh")
        verb += " at " + (f"over {n0(lo)}" if lo is not None else "") + (" and " if lo is not None and hi is not None else "") \
            + (f"under {n0(hi)}" if hi is not None else "") + " km/h" + (" on average" if plan.get("speed_of") == "trip" or plan.get("from_camera") else "")
    text = f"{n} {what} {verb}{when_text(c, plan)}."
    if plan.get("standing"):
        text = text[:-1] + f", standing still at least {n0(max(STANDING_S, plan.get('min_seconds') or 0))} s in a camera's view."
    breakdown = {"by_class": dict(by_class.most_common())}
    if by_cam:
        breakdown["by_camera"] = {c.name(k): v for k, v in by_cam.items()}
    cards = [vehicle_card(c, r["v"], r["trip"], r["s"]) for r in sort_rows(rows, plan)[: plan.get("limit") or DEFAULT_LIMIT]]
    return {"mode": "computed", "value": n, "text": text, "breakdown": breakdown}, cards


def do_list(c, plan):
    rows = sort_rows(match(c, plan), plan)
    n, lim = len(rows), plan.get("limit") or DEFAULT_LIMIT
    col = f"{'/'.join(plan['colours'])} " if plan.get("colours") else ""
    what = f"{col}{plural(plan.get('classes'), n)}"
    cond = []
    if plan.get("min_kmh") is not None:
        cond.append(f"over {n0(plan['min_kmh'])} km/h")
    if plan.get("max_kmh") is not None:
        cond.append(f"under {n0(plan['max_kmh'])} km/h")
    if plan.get("standing"):
        cond.append(f"that stood still {n0(max(STANDING_S, plan.get('min_seconds') or 0))} s or more")
    if plan.get("appearance") and c.descriptions:
        cond.append("whose stored description mentions " + " or ".join(f"'{w}'" for w in plan["appearance"]))
    limit = 6 if plan.get("appearance") and not plan.get("limit") else lim
    shown, key = min(n, limit), sort_key(plan)
    if key == "score":
        tail = "the best match is shown" if shown == 1 else f"the {shown} best matches are shown"
    elif key in ("fastest", "slowest", "longest", "shortest"):
        tail = f"the {key} is shown" if shown == 1 else f"the {shown} {key} are shown"
    else:
        tail = "the first in time is shown" if shown == 1 else f"the first {shown} in time are shown"
    text = (f"{n} {what}{' ' + ' '.join(cond) if cond else ''}{where_text(c, plan)}{when_text(c, plan)}"
            + (f"; {tail}." if n > shown else "; all shown." if n else "."))
    if plan.get("speed_of") == "trip" or plan.get("from_camera"):
        text += " Speeds are averages over the trip between the cameras."
    others = Counter(r["other"] for r in rows if r.get("other"))
    if others:
        listed = ", ".join(f"{kind_label(k)} {k_n}" for k, k_n in others.most_common(3))
        text += (f" Qwen's description calls {sum(others.values())} of them something else ({listed}"
                 f"{', ...' if len(others) > 3 else ''}), so those come last.")
    if plan.get("appearance") and not c.descriptions:
        text = ("Vehicle descriptions have not been made yet, so " + " or ".join(f"'{w}'" for w in plan["appearance"])
                + " cannot be searched; the vehicles below match the rest of the question. " + text)
    cards = [vehicle_card(c, r["v"], r["trip"], r["s"]) for r in rows[:limit]]
    return {"mode": "computed", "value": n, "text": text}, cards


def do_vehicle(c, plan):
    rows = sort_rows(match(c, plan), plan)
    if plan.get("vehicle_id") is not None and plan["vehicle_id"] not in c.by_id:
        return {"mode": "insufficient", "text": f"There is no vehicle DV-{plan['vehicle_id']:06d} in this corridor "
                f"(numbers run from 1 to {max(c.by_id)})."}, []
    if not rows:
        what = f"plate {plan['plate']}" if plan.get("plate") else "that description"
        return {"mode": "computed", "value": 0, "text": f"No vehicle with {what} was read by the cameras. Plates are "
                "read only when close and sharp enough, so a vehicle can have passed unread."}, []
    if len(rows) > 1:
        text = f"{len(rows)} vehicles match: " + "; ".join(story(c, r["v"], short=True) for r in rows[:4]) + \
               ("" if len(rows) <= 4 else f"; and {len(rows) - 4} more.")
    else:
        text = story(c, rows[0]["v"])
    return {"mode": "computed", "value": len(rows), "text": text}, [vehicle_card(c, r["v"], r["trip"], r["s"]) for r in rows[:DEFAULT_LIMIT]]


def story(c, v, short=False) -> str:
    who = f"{v['colour'] + ' ' if v['colour'] else ''}{v['cls'].lower() if v['cls'] not in ('CNG', 'MPV') else v['cls']}"
    plate = f" {v['plate']}" if v.get("plate") else ""
    parts = []
    for s in v["sightings"]:
        bits = [f"{c.name(s['cam'])} at {c.clock(s['t0'])}"]
        if s.get("kmh") is not None:
            bits.append(f"{n0(s['kmh'])} km/h")
        if s.get("lane"):
            bits.append(f"lane {s['lane']}")
        if s.get("stand_s", 0) >= STANDING_S:
            bits.append(f"stood {n0(s['stand_s'])} s")
        parts.append(bits[0] + (f" ({', '.join(bits[1:])})" if len(bits) > 1 else ""))
    if short:
        return f"{who}{plate} (DV-{v['id']:06d}): " + ", ".join(parts)
    legs = [f"{c.name(k.split('->')[0])} to {c.name(k.split('->')[1])} in {n0(j['travel_s'])} s ({n0(j['kmh'])} km/h average)"
            for k, j in (v.get("journey") or {}).items()]
    missed = [c.name(x) for x in c.order if x not in v["seen"]]
    text = f"The {who}{plate} (DV-{v['id']:06d}) was seen at " + "; ".join(parts) + "."
    if legs:
        text += " Trips: " + "; ".join(legs) + "."
    if missed:
        text += f" Not matched at {', '.join(missed)} (missed, hidden, recording off, or it left the road)."
    return text


def do_journey(c, plan):
    a = plan.get("from_camera") or c.order[0]
    b = plan.get("to_camera") or c.order[-1]
    p2 = dict(plan, from_camera=a, to_camera=b)
    p2.pop("cameras", None)
    rows = match(c, p2)
    times = stats([r["trip"]["travel_s"] for r in rows])
    speeds = stats([r["trip"]["kmh"] for r in rows])
    if not rows:
        return {"mode": "computed", "value": 0, "text": f"No vehicle matching the question was followed from {c.name(a)} to {c.name(b)}."}, [], None
    by_cls = defaultdict(list)
    for r in rows:
        by_cls[r["v"]["cls"]].append(r["trip"])
    table = [{"class": k, "n": len(v), "travel_s": round(statistics.median(x["travel_s"] for x in v), 1),
              "kmh": round(statistics.median(x["kmh"] for x in v), 1)} for k, v in by_cls.items() if len(v) >= 3]
    table.sort(key=lambda r: -r["n"])
    dist = statistics.median(r["trip"]["dist_m"] for r in rows)
    col = f"{'/'.join(plan['colours'])} " if plan.get("colours") else ""
    text = (f"{times['n']} {col}{plural(plan.get('classes'), 2)} were followed from {c.name(a)} to {c.name(b)} "
            f"(about {n0(dist)} m between where the two cameras saw them){when_text(c, p2)}: the trip took a median "
            f"{n0(times['median'])} s (70% between {n0(times['p15'])} and {n0(times['p85'])} s), an average speed of "
            f"{n0(speeds['median'])} km/h ({n0(speeds['p15'])}-{n0(speeds['p85'])}).")
    if table and not plan.get("classes"):
        text += " By class: " + ", ".join(f"{r['class']} {n0(r['kmh'])} km/h ({r['n']})" for r in table[:5]) + "."
    if plan.get("reversed"):
        text = "Vehicles on this carriageway travel Kuril → Shewra → Kurmitola, so the trip is shown in that direction. " + text
    srt = plan.get("sort") or "fastest"
    cards = [vehicle_card(c, r["v"], r["trip"], r["s"]) for r in sort_rows(rows, dict(plan, sort=srt))[: plan.get("limit") or 6]]
    return {"mode": "computed", "value": times["n"], "text": text, "stats": {"travel_s": times, "kmh": speeds},
            "table": table}, cards, {"sort": srt}


def traffic_rows(c, cam, a=None, b=None):
    rows = []
    for r in c.minutes.get(cam, []):
        t = r.get("t0", r["m"] * 60)
        if a is not None and (t + 60 <= a or t >= b):
            continue
        if r["covered_s"] < 30:
            continue
        rows.append({"cam": cam, "camera": c.name(cam), "minute": c.clock(t, False), "t": t, "n": r["n"],
                     "per_min": round(r["n"] * 60 / max(r["covered_s"], 1), 0), "kmh": r["kmh"],
                     "standing": r["standing"], "covered_s": r["covered_s"], "by_class": r["by_class"]})
    return rows


def typical_kmh(c, cam):
    ks = [r["kmh"] for r in c.minutes.get(cam, []) if r["kmh"] is not None and r["covered_s"] >= 30]
    return round(statistics.median(ks), 1) if ks else None


def do_traffic(c, plan):
    cams = plan.get("cameras") or c.order
    a, b = plan.get("t_from"), plan.get("t_to")
    table, lines = [], []
    for cam in cams:
        rows = traffic_rows(c, cam, a, b)
        table += rows
        if not rows:
            lines.append(f"{c.name(cam)} did not record{when_text(c, plan) or ' then'}.")
            continue
        busy = max(rows, key=lambda r: r["per_min"])
        slow = min((r for r in rows if r["kmh"] is not None), key=lambda r: r["kmh"], default=None)
        sp = stats([s["kmh"] for v in c.vehicles for s in v["sightings"] if s["cam"] == cam and s.get("kmh") is not None
                    and (a is None or a <= s["t0"] < b) and (not plan.get("classes") or v["cls"] in plan["classes"])])
        s = f"{c.name(cam)}: "
        if sp:
            s += (f"median speed {n0(sp['median'])} km/h over {sp['n']:,} {plural(plan.get('classes'), sp['n'])} "
                  f"(70% between {n0(sp['p15'])} and {n0(sp['p85'])}); ")
        s += f"busiest minute {busy['minute']} ({n0(busy['per_min'])} vehicles a minute)"
        if slow:
            s += f", slowest minute {slow['minute']} (median {n0(slow['kmh'])} km/h)"
        lines.append(s + ".")
    text = (" ".join(lines) + " Speeds are each vehicle's average across the camera's view; a minute is shown only "
            "if the camera recorded at least half of it.")
    return {"mode": "computed", "text": text, "table": table}, []


def do_busstop(c, plan):
    if not c.events and not c.stands:
        return {"mode": "insufficient", "text": "The bus-stand check has not been run on this corridor."}, [], []
    kind = plan.get("busstop_kind") or "violations"
    kinds = {"violations": ("bus_outside_bay", "standing_in_bay"), "all": ("bus_outside_bay", "standing_in_bay", "bus_in_bay")}.get(kind, (kind,))
    evs = [e for e in c.events if e["kind"] in kinds]
    if plan.get("classes"):
        evs = [e for e in evs if e["cls"] in plan["classes"]]
    if plan.get("t_from") is not None:
        evs = [e for e in evs if e["t0"] < plan["t_to"] and e["t1"] > plan["t_from"]]
    if plan.get("min_seconds"):
        evs = [e for e in evs if e["seconds"] >= plan["min_seconds"]]
    st = c.stands[0] if c.stands else {}
    rec = ", ".join(f"{c.clock(r['t0'], False)}-{c.clock(r['t1'], False)}" for r in st.get("recordings", []))
    parts = []
    for k in kinds:
        ek = [e for e in evs if e["kind"] == k]
        if not ek and len(kinds) > 1:
            continue
        nveh = len({(e["stem"], e["tid"]) for e in ek})
        secs = [e["seconds"] for e in ek]
        rng = ("" if not secs else f", {n0(secs[0])} s" if len(secs) == 1 or round(min(secs)) == round(max(secs))
               else f", {n0(min(secs))} to {n0(max(secs))} s each")
        if k == "bus_outside_bay":
            parts.append(f"{nveh} bus{'es' if nveh != 1 else ''} stopped in a running lane instead of the bus bay "
                         f"({len(ek)} stop{'s' if len(ek) != 1 else ''}{rng})")
        elif k == "standing_in_bay":
            parked = len({(e["stem"], e["tid"]) for e in ek if e.get("parked")})
            by = Counter(cls for (_, _), cls in {(e["stem"], e["tid"]): e["cls"] for e in ek}.items())
            kinds_txt = f": {', '.join(f'{v} {plural([k2], v)}' for k2, v in by.most_common())}" if by else ""
            parts.append(f"{nveh} other vehicle{'s' if nveh != 1 else ''} stood in the bus bay for "
                         f"{n0(max(10, plan.get('min_seconds') or 0))} s or more"
                         f"{rng.replace(' each', '')}"
                         f"{f', {parked} of them over a minute' if (plan.get('min_seconds') or 0) < 60 else ''}{kinds_txt}")
        else:
            parts.append(f"{nveh} bus{'es' if nveh != 1 else ''} stopped in the bus bay{rng}")
    if not parts:
        parts.append("no stop matched")
    longer = f", stops of {n0(plan['min_seconds'])} s or more" if plan.get("min_seconds") else ""
    text = (f"At the Kurmitola bus stand{when_text(c, plan)}{longer} (the camera recorded {rec}): " + "; ".join(parts) + ".")
    if kind in ("violations", "bus_outside_bay") and any(e.get("bay_held_by") for e in evs if e["kind"] == "bus_outside_bay"):
        stops = [e for e in evs if e["kind"] == "bus_outside_bay"]
        held = sum(1 for e in stops if e.get("bay_held_by"))
        text += (" During that stop the bay was occupied by other vehicles." if len(stops) == 1 else
                 f" During all {held} bus stops the bay was occupied by other vehicles." if held == len(stops) else
                 f" During {held} of these {len(stops)} bus stops the bay was occupied by other vehicles.")
    order = (lambda e: -e["seconds"]) if kind == "standing_in_bay" else (lambda e: (-(e["kind"] == "bus_outside_bay"), e["t0"]))
    cards = [event_card(c, e) for e in sorted(evs, key=order)[: plan.get("limit") or 20]]
    return {"mode": "computed", "value": len(evs), "text": text,
            "rule": _stand_rule(st)}, [], cards


def _stand_rule(st) -> dict:
    if not st:
        return {}
    width = abs(float(st["bay_line_d"]) - float(st["kerb_d"]))
    a, b = st.get("along") or (0, 0)
    return {"bay": f"the strip between the kerb and the painted dashed line ({width:.1f} m wide)",
            "stretch": f"{n0(a)} to {n0(b)} m past the footbridge",
            "standing": "standing means moving under 1 m/s; a bus stop counts from 5 s, another vehicle in the bay "
                        "from 10 s, and over a minute counts as parked"}


# ---------------------------------------------------------------- stage 3: look (Qwen with a few pictures)

LOOK_SYSTEM = """You look at a few pictures from three footbridge traffic cameras on New Airport Road, Dhaka \
(11 December 2026) to answer an operator's question. You are also given facts the tracking system measured: they \
are exact for what it measured. Each picture has an id like P1. Use only the facts and what you can see. If the \
pictures do not show the answer, say so and set "sufficient" to false. Never guess a number plate, a time or a count \
you cannot see. Cite the ids of the pictures your answer rests on.
Reply with one JSON object only: {"answer": "2 to 5 plain sentences", "sufficient": true or false, "confidence": \
0 to 1, "cites": ["P1", ...], "limits": "one sentence on what the pictures cannot show"}"""


def _read(c, rel):
    p = (c.view / rel).resolve()
    try:
        p.relative_to(c.view.resolve())
    except ValueError:
        return None
    try:
        return p.read_bytes() if p.is_file() else None
    except OSError:
        return None


def ask_qwen_look(c, question, facts_lines, pictures):
    """pictures: [{"id", "rel", "label"}] -> the look answer dict (validated)."""
    content = [Q.text_part(f"Question: {question}\n\nMeasured facts:\n" + "\n".join(f"- {x}" for x in facts_lines)
                           + "\n\nPictures:")]
    given = []
    for p in pictures[:MAX_PICTURES]:
        data = _read(c, p["rel"])
        if not data:
            continue
        content.append(Q.text_part(f"{p['id']}: {p['label']}"))
        content.append(Q.image_part(data))
        given.append(p)
    if not given:
        return {"mode": "insufficient", "text": "No stored picture was available to look at.", "pictures": []}
    r = Q.chat([{"role": "system", "content": LOOK_SYSTEM}, {"role": "user", "content": content}],
               max_tokens=450, temperature=0.1, timeout=75)
    out = {"pictures": [{"id": p["id"], "url": p["rel"], "label": p["label"]} for p in given],
           "model": r["model"], "seconds": r["seconds"], "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"]}
    if r["error"]:
        out.update(mode="unavailable", text=f"The AI could not look at the pictures: {r['error']}.")
        return out
    obj = Q.json_object(r["text"]) or {}
    ids = {p["id"] for p in given}
    cites = [x for x in (obj.get("cites") or []) if isinstance(x, str) and x in ids]
    conf = obj.get("confidence")
    conf = float(conf) if isinstance(conf, (int, float)) and not isinstance(conf, bool) and math.isfinite(conf) else None
    text = str(obj.get("answer") or "").strip()
    out.update(cites=cites, confidence=conf, limits=str(obj.get("limits") or "").strip())
    if not text:
        out.update(mode="insufficient", text="The AI's reply could not be read.")
    elif obj.get("sufficient") is False:
        out.update(mode="insufficient", text=text)
    elif not cites:
        out.update(mode="insufficient", text="The AI answered but cited none of the pictures it was shown, so it is not "
                                             "shown as a finding. It said: " + text)
    else:
        out.update(mode="ai", text=text)
    return out


def frames_between(c, cam, a, b, n):
    """Up to n stored pictures of camera cam inside [a, b], spread evenly: [(stem, t)]."""
    have = []
    for r in c.cams[cam]["recordings"]:
        for t in (c.frames.get(r["stem"]) or {}).get("t", []):
            if a <= t <= b:
                have.append((r["stem"], t))
    if len(have) <= n:
        return have
    idx = [round(i * (len(have) - 1) / (n - 1)) for i in range(n)] if n > 1 else [len(have) // 2]
    return [have[i] for i in sorted(set(idx))]


def do_why(c, plan, question, use_qwen):
    cams = plan.get("cameras") or []
    a, b = plan.get("t_from"), plan.get("t_to")
    facts, notes = [], []
    if not cams:                       # the camera and minute where speed dropped the most below typical
        best = None
        for cam in c.order:
            typ = typical_kmh(c, cam)
            for r in traffic_rows(c, cam, a, b):
                if r["kmh"] and typ and r["n"] >= 20 and (best is None or r["kmh"] / typ < best[0]):
                    best = (r["kmh"] / typ, cam, r["t"])
        if best is None:
            return {"mode": "insufficient", "text": "No camera recorded enough traffic in that time to look for a cause."}, [], None, []
        cams = [best[1]]
        if a is None:
            a, b = best[2] - 60, best[2] + 120
        notes.append(f"no camera named: looked at {c.name(cams[0])}, where speed dropped the most")
    cam = cams[0]
    if a is None:
        rows = traffic_rows(c, cam)
        r = min((x for x in rows if x["kmh"] is not None), key=lambda x: x["kmh"], default=None)
        if r is None:
            return {"mode": "insufficient", "text": f"{c.name(cam)} has no traffic measurements."}, [], None, []
        a, b = r["t"] - 60, r["t"] + 120
        notes.append(f"no time given: looked at {c.name(cam)}'s slowest minute, {r['minute']}")
    if c.covered(cam, a, b) <= 0:
        spans = ", ".join(f"{c.clock(x, False)}-{c.clock(y, False)}" for x, y in c.spans(cam))
        return {"mode": "insufficient", "text": f"{c.name(cam)} did not record between {c.clock(a, False)} and "
                f"{c.clock(b, False)} (its recordings: {spans}), so there is nothing to look at."}, [], None, []
    typ = typical_kmh(c, cam)
    rows = traffic_rows(c, cam, a - 180, b + 120)
    for r in rows:
        facts.append(f"{c.name(cam)} {r['minute']}: {r['n']} vehicles came into view, median speed "
                     f"{n0(r['kmh'])} km/h, {r['standing']} stood still 3 s or more" if r["kmh"] is not None
                     else f"{c.name(cam)} {r['minute']}: {r['n']} vehicles")
    if typ:
        facts.append(f"typical median speed at {c.name(cam)} over the whole recording: {n0(typ)} km/h")
    evs = [e for e in c.events if e["camera"] == cam and e["t0"] < b and e["t1"] > a]
    for e in evs[:12]:
        facts.append(e["text"])
    stood = [(r["v"], r["s"]) for r in match(c, {"cameras": [cam], "t_from": a, "t_to": b, "standing": True})]
    if stood:
        by = Counter(v["cls"] for v, _ in stood)
        facts.append(f"vehicles that stood still at least 3 s in {c.name(cam)}'s view then: "
                     + ", ".join(f"{n} {k}" for k, n in by.most_common()))
    in_win = [r for r in rows if a <= r["t"] < b and r["kmh"] is not None]
    measured = ""
    if in_win:
        lo = min(in_win, key=lambda r: r["kmh"])
        measured = (f"Measured at {c.name(cam)} between {c.clock(a, False)} and {c.clock(b, False)}: the median speed fell to "
                    f"{n0(lo['kmh'])} km/h at {lo['minute']} (typical {n0(typ)} km/h) with {lo['n']} vehicles in that minute.")
    vio = [e for e in evs if e["kind"] in ("bus_outside_bay", "standing_in_bay")]
    if vio:
        nb = len({(e["stem"], e["tid"]) for e in vio if e["kind"] == "bus_outside_bay"})
        nv = len({(e["stem"], e["tid"]) for e in vio if e["kind"] == "standing_in_bay"})
        measured += (f" At the bus stand in that time {nb} bus{'es' if nb != 1 else ''} stopped in a running lane "
                     f"instead of the bus bay, and {nv} other vehicle{'s' if nv != 1 else ''} stood in the bay.")
    # pictures: the bus-stand evidence first (it shows where vehicles stood), then frames spread over the time
    pics = []
    for e in sorted([e for e in evs if e.get("picture")], key=lambda e: (e["kind"] != "bus_outside_bay", -len(e.get("bay_held_by") or [])))[:3]:
        pics.append({"rel": e["picture"], "label": f"{c.name(cam)} {c.clock((e['t0'] + e['t1']) / 2)}, bus-stand check: {e['text']} "
                     "(red box = bus outside the bay, orange = other vehicles in the bay, green = bus in the bay, "
                     "shaded strip = the bus bay)"})
    for stem, t in frames_between(c, cam, a, b, MAX_PICTURES - len(pics) - 1):
        pics.append({"rel": f"ask/frames/{stem}/{int(t):05d}.jpg", "label": f"{c.name(cam)} camera at {c.clock(t)}"})
    fast = max((r for r in traffic_rows(c, cam) if r["kmh"] is not None and not (a - 120 <= r["t"] <= b + 120)),
               key=lambda r: r["kmh"], default=None)
    if fast:
        fr = frames_between(c, cam, fast["t"], fast["t"] + 59, 1)
        if fr:
            pics.append({"rel": f"ask/frames/{fr[0][0]}/{int(fr[0][1]):05d}.jpg",
                         "label": f"for comparison: {c.name(cam)} at {c.clock(fr[0][1])}, when traffic moved at {n0(fast['kmh'])} km/h"})
    for i, p in enumerate(pics, 1):
        p["id"] = f"P{i}"
    computed = {"mode": "computed", "text": measured or "The cameras measured no slowdown in that time.",
                "notes": notes, "table": [r for r in rows]}
    cards = [event_card(c, e) for e in evs if e["kind"] in ("bus_outside_bay", "standing_in_bay")][:10]
    if not use_qwen:
        return computed, cards, None, facts
    look = ask_qwen_look(c, question, facts, pics)
    return computed, cards, look, facts


def verify_looks(c, question, plan, cards):
    """The text search over stored descriptions found these; Qwen checks them against their pictures."""
    pics, facts = [], []
    for v in cards:
        d = c.descriptions.get(v["id"]) or {}
        facts.append(f"{v['label']}: {v['cls']}, stored description: {d.get('summary') or 'none'}")
        crops = [s for s in v["sightings"] if s.get("crop")][:2]
        for s in crops:
            pics.append({"rel": s["crop"], "label": f"vehicle {v['label']} at {s['camera']}, {s['time']}"})
    for i, p in enumerate(pics, 1):
        p["id"] = f"P{i}"
    q = (f"{question}\nThe text search over the stored descriptions picked the vehicles below for: "
         f"{', '.join(plan['appearance'])}. Say which of them really show it in their pictures (name them as DV-<number>).")
    return ask_qwen_look(c, q, facts, pics)


def do_look(c, plan, question, use_qwen):
    rows = sort_rows(match(c, plan), dict(plan, sort=plan.get("sort") or ("score" if plan.get("appearance") else "time")))
    if plan.get("vehicle_id") is not None and plan["vehicle_id"] not in c.by_id:
        return {"mode": "insufficient", "text": f"There is no vehicle DV-{plan['vehicle_id']:06d} in this corridor."}, [], None
    rows = rows[:4]
    if not rows:
        return {"mode": "computed", "value": 0, "text": "No vehicle matches the question, so there is nothing to look at."}, [], None
    pics, facts = [], []
    for r in rows:
        v = r["v"]
        d = c.descriptions.get(v["id"]) or {}
        facts.append(f"DV-{v['id']:06d}: {v['cls']} (detector), colour estimate {v['colour'] or 'unknown'}, seen at "
                     + ", ".join(f"{c.name(s['cam'])} {c.clock(s['t0'])}" for s in v["sightings"])
                     + (f"; stored description: {d.get('summary')}" if d.get("summary") else ""))
        for s in sorted(v["sightings"], key=lambda s: -len(s.get("crop") or ""))[:2]:
            if s.get("crop"):
                pics.append({"rel": s["crop"], "label": f"vehicle DV-{v['id']:06d} at {c.name(s['cam'])}, {c.clock(s['t0'])}"})
    for i, p in enumerate(pics, 1):
        p["id"] = f"P{i}"
    cards = [vehicle_card(c, r["v"], r["trip"], r["s"]) for r in rows]
    computed = {"mode": "computed", "value": len(rows),
                "text": f"Found {len(rows)} vehicle{'s' if len(rows) != 1 else ''} to look at: "
                        + "; ".join(f"DV-{r['v']['id']:06d} ({(r['v']['colour'] + ' ') if r['v']['colour'] else ''}{r['v']['cls']})" for r in rows) + "."}
    if not use_qwen:
        return computed, cards, None
    return computed, cards, ask_qwen_look(c, question, facts, pics)


# ---------------------------------------------------------------- the whole question

def chips(c, plan) -> list:
    out = [["task", plan.get("task")]]
    for k, label in (("classes", "vehicle"), ("colours", "colour")):
        if plan.get(k):
            out.append([label, " / ".join(plan[k])])
    if plan.get("cameras"):
        out.append(["camera", (" and " if plan.get("all_cameras") else " or ").join(c.name(x) for x in plan["cameras"])])
    elif plan.get("all_cameras"):
        out.append(["camera", "all three"])
    if plan.get("from_camera"):
        out.append(["trip", f"{c.name(plan['from_camera'])} → {c.name(plan['to_camera'])}"])
    if plan.get("t_from") is not None:
        out.append(["when", f"{c.clock(plan['t_from'], False)}-{c.clock(plan['t_to'], False)}, {c.start.strftime('%d %b')}"])
    if plan.get("plate"):
        out.append(["plate", plan["plate"]])
    if plan.get("vehicle_id") is not None:
        out.append(["vehicle", f"DV-{plan['vehicle_id']:06d}"])
    if plan.get("min_kmh") is not None:
        out.append(["speed", f"≥ {n0(plan['min_kmh'])} km/h" + (" (trip)" if plan.get("speed_of") == "trip" else "")])
    if plan.get("max_kmh") is not None:
        out.append(["speed", f"≤ {n0(plan['max_kmh'])} km/h" + (" (trip)" if plan.get("speed_of") == "trip" else "")])
    if plan.get("standing"):
        out.append(["behaviour", "stood still"])
    if plan.get("min_seconds"):
        out.append(["stood", f"≥ {n0(plan['min_seconds'])} s"])
    if plan.get("busstop_kind"):
        out.append(["bus stand", plan["busstop_kind"].replace("_", " ")])
    if plan.get("seen_by"):
        out.append(["seen by", f"{plan['seen_by']} camera{'s' if plan['seen_by'] > 1 else ''}"])
    if plan.get("appearance"):
        out.append(["looks", ", ".join(plan["appearance"])])
    if plan.get("sort"):
        out.append(["order", plan["sort"]])
    return out


def plan_times(c, plan):
    """The plan's time range as Dhaka clock text, for the page's plan editor (the plan itself holds seconds)."""
    if plan.get("t_from") is None:
        return None
    return {"from": c.clock(plan["t_from"]), "to": c.clock(plan["t_to"])}


def answer(c, question: str, use_qwen: bool = True, plan_override=None) -> dict:
    """Plan, compute and (for why / look questions) look. Never raises for a question it cannot answer."""
    t_start = time.time()
    question = str(question or "").strip()[:500]
    calls, dropped, notes = [], [], []
    qwen_on = use_qwen and Q.configured()
    if plan_override is not None:
        plan, dropped = validate(plan_override, c, question, grounded=False)
        source = "edited"
    else:
        plan = None
        if qwen_on:
            plan, dropped, info = qwen_plan(question, c)
            calls.append(dict(info, step="plan"))
            if plan is None:
                notes.append(f"Qwen could not read the question ({info.get('error')}); the rule parser read it instead")
        if plan is None:
            plan, dropped, rnotes = rule_plan(question, c)
            notes += [n for n in rnotes if "today" not in n and "noon" not in n]
            source = "rules"
        else:
            source = "qwen"
    task = plan.get("task") or "list"
    if plan.get("t_outside"):
        ans = {"mode": "insufficient", "text": f"Nothing was recorded then: the corridor videos cover {c.clock(0, False)} to "
               f"{c.clock(c.duration, False)} Dhaka time on {c.start.strftime('%d %b %Y')}. A count of zero would be a guess, "
               "so none is given."}
        return {"question": question, "mode": "corridor", "plan": plan, "plan_source": source, "dropped": dropped,
                "times": plan_times(c, plan),
                "understood": chips(c, plan), "notes": notes, "answer": ans, "look": None, "vehicles": [], "events": [],
                "extra": {}, "caveats": [], "calls": calls, "seconds": round(time.time() - t_start, 2),
                "tokens": sum((x.get("tokens_in") or 0) + (x.get("tokens_out") or 0) for x in calls)}
    cards, events, look, extra = [], [], None, {}
    caveats = []
    if task == "count":
        ans, cards = do_count(c, plan)
    elif task == "vehicle":
        ans, cards = do_vehicle(c, plan)
    elif task == "journey":
        ans, cards, extra = do_journey(c, plan)
        caveats.append(CAVEAT_TRIP)
    elif task == "traffic":
        ans, cards = do_traffic(c, plan)
    elif task == "busstop":
        ans, cards, events = do_busstop(c, plan)
        caveats.append(CAVEAT_BUSSTOP)
    elif task == "why":
        ans, events, look, _ = do_why(c, plan, question, qwen_on)
    elif task == "look":
        ans, cards, look = do_look(c, plan, question, qwen_on)
    else:
        ans, cards = do_list(c, plan)
    if task in ("list", "count") and plan.get("appearance") and c.descriptions and cards and qwen_on:
        look = verify_looks(c, question, plan, cards[:4])
    if look is not None:
        calls.append({"step": "look", **{k: look.get(k) for k in ("model", "seconds", "tokens_in", "tokens_out")}})
    elif task in ("why", "look") and not qwen_on:
        look = {"mode": "unavailable", "text": "Qwen is not set up on this server, so no picture was looked at."
                if not Q.configured() else "Qwen was switched off for this question, so no picture was looked at."}
    if look is not None and look.get("mode") == "ai":
        caveats.append("Qwen's reading of the pictures is an interpretation, not a measurement; the measured facts are "
                       "the computed answer above it")
    if plan.get("colours"):
        caveats.append(CAVEAT_COLOUR)
    if plan.get("plate") or any(x.get("plate") for x in cards[:3]):
        caveats.append(CAVEAT_PLATE)
    if any(len(x.get("seen") or []) > 1 for x in cards) or plan.get("from_camera") or plan.get("all_cameras"):
        caveats.append(CAVEAT_REID)
    if plan.get("appearance") and not c.descriptions:
        caveats.append("vehicle descriptions have not been made yet, so looks could not be searched")
    notes += coverage_notes(c, plan)
    return {"question": question, "mode": "corridor", "plan": plan, "plan_source": source, "dropped": dropped,
            "times": plan_times(c, plan),
            "understood": chips(c, plan), "notes": notes, "answer": ans, "look": look,
            "vehicles": cards, "events": events, "extra": extra or {}, "caveats": caveats,
            "calls": calls, "seconds": round(time.time() - t_start, 2),
            "tokens": sum((x.get("tokens_in") or 0) + (x.get("tokens_out") or 0) for x in calls)}


# ---------------------------------------------------------------- descriptions, made once on the server

DESCRIBE_PROMPT = """You describe vehicles for a search index. Each vehicle below has one or two small pictures cut \
from footbridge traffic cameras in Dhaka (seen from above and behind). For each vehicle write briefly what is visible:
  type: body type in plain words (sedan car, hatchback, SUV, microbus, pickup truck, covered van, city bus, minibus, \
double-decker bus, CNG auto-rickshaw, leguna, motorbike, bicycle, rickshaw, truck...)
  colours: the main colours (e.g. "green body, yellow stripe")
  markings: visible writing, logos or company names on the body ("" if none is readable); never copy a number plate
  load: what it carries on the roof or in the back ("" if nothing)
  riders: for a two-wheeler, how many people are on it, else null
  notable: anything else that would help find it again (roof rack, advertising wrap, damage, open door...) or ""
  summary: at most 15 words
Keep every other field under 12 words.
Each vehicle is labelled V1, V2, ... before its pictures, with the detector's class, which is a hint and can be \
wrong. If one vehicle's pictures seem to show different vehicles, describe the first picture.
Reply with one JSON object only, one entry per vehicle in the order given, "id" being its label and "detector" the \
class given with it: {"vehicles": [{"id": "V1", "detector": "Bus", "type": "", "colours": "", "markings": "", \
"load": "", "riders": null, "notable": "", "summary": ""}]}"""


def _crops_for(c, v, n=2):
    """The vehicle's best pictures: one per camera, the largest files first (sharper, closer)."""
    out = []
    for s in v["sightings"]:
        rel = s.get("crop")
        if not rel:
            continue
        p = c.view / rel
        try:
            size = p.stat().st_size
        except OSError:
            continue
        out.append((size, rel, s["cam"]))
    out.sort(reverse=True)
    return [(rel, cam) for _, rel, cam in out[:n]]


def describe_batch(c, vs) -> tuple:
    """-> ({vehicle id: description}, call info). Vehicles are labelled V1, V2, ... in the request and Qwen must
    echo each label with the detector class sent with it: an entry whose label or class does not match what was
    sent under that label is dropped (Qwen has numbered vehicles by position instead of by the id it was given)."""
    content = [Q.text_part(DESCRIBE_PROMPT)]
    sent = []
    for v in vs:
        crops = [(rel, cam, _read(c, rel)) for rel, cam in _crops_for(c, v)]
        crops = [x for x in crops if x[2]]
        if not crops:
            continue
        content.append(Q.text_part(f"V{len(sent) + 1} (detector: {v['cls']}):"))
        for _, _, data in crops:
            content.append(Q.image_part(data))
        sent.append((v, [rel for rel, _, _ in crops]))
    no_picture = len(vs) - len(sent)            # nothing to show Qwen: such a vehicle cannot be described
    if not sent:
        return {}, {"error": "", "no_picture": no_picture, "tokens_in": 0, "tokens_out": 0}
    # ~115 tokens a vehicle on average; a reply cut off at the limit is not JSON and loses the whole batch
    r = Q.chat([{"role": "user", "content": content}], max_tokens=220 * len(sent) + 120, temperature=0.1, timeout=150)
    if r["error"]:
        return {}, dict(r, no_picture=no_picture)
    obj = Q.json_object(r["text"]) or {}
    got, mismatched = {}, 0
    for item in obj.get("vehicles") or []:
        if not isinstance(item, dict):
            continue
        m = re.fullmatch(r"\s*V(\d+)\s*", str(item.get("id") or ""))
        i = int(m.group(1)) - 1 if m else -1
        if not 0 <= i < len(sent) or str(item.get("detector") or "").strip().lower() != sent[i][0]["cls"].lower():
            mismatched += 1
            continue
        v, rels = sent[i]
        clean = {k: str(item.get(k) or "").strip()[:160] for k in ("type", "colours", "markings", "load", "notable", "summary")}
        clean["riders"] = item.get("riders") if isinstance(item.get("riders"), int) and not isinstance(item.get("riders"), bool) else None
        clean.update(crops=rels, model=r["model"])
        got[v["id"]] = clean
    r = dict(r, mismatched=mismatched, short=len(sent) - len(got) - mismatched, no_picture=no_picture)
    return got, r


def describe_all(view_dir, extra_dir, limit=0, batch=6, workers=3, redo=False, log=print) -> dict:
    """Describe every vehicle once (resumable: what is in descriptions.json is skipped unless redo)."""
    c = load(view_dir, None)
    if c is None:
        raise SystemExit(f"no facts in {Path(view_dir) / 'ask' / 'facts.json'}: run tools/corridor_ask.py index first")
    if not Q.configured():
        raise SystemExit("Qwen is not set up here: " + ", ".join(Q.missing()) + " not set")
    extra_dir = Path(extra_dir)
    extra_dir.mkdir(parents=True, exist_ok=True)
    out_file = extra_dir / "descriptions.json"
    try:
        doc = json.loads(out_file.read_text())
    except (OSError, ValueError):
        doc = {"vehicles": {}, "usage": {"calls": 0, "tokens_in": 0, "tokens_out": 0, "failed_calls": 0}}
    done = doc.setdefault("vehicles", {})
    usage = doc.setdefault("usage", {"calls": 0, "tokens_in": 0, "tokens_out": 0, "failed_calls": 0})
    usage.setdefault("mismatched", 0)
    usage.setdefault("not_in_reply", 0)
    todo = [v for v in c.vehicles if redo or str(v["id"]) not in done]
    if limit:
        todo = todo[:limit]
    batches = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    lock = threading.Lock()
    seen = {"no_picture": 0}
    t0 = time.time()
    log(f"[describe] {len(todo)} vehicles in {len(batches)} calls, {workers} at a time, model {Q.model_name()}")

    def run(vs):
        got, r = describe_batch(c, vs)
        with lock:
            seen["no_picture"] += int(r.get("no_picture") or 0)
            if r.get("no_picture") == len(vs):
                return 0                            # no vehicle had a picture, so nothing was asked
            usage["calls"] += 1
            usage["tokens_in"] += int(r.get("tokens_in") or 0)
            usage["tokens_out"] += int(r.get("tokens_out") or 0)
            usage["mismatched"] += int(r.get("mismatched") or 0)
            if not r.get("error") and r.get("short"):
                usage["not_in_reply"] += int(r["short"])
                log(f"[describe] {r['short']} vehicle(s) missing from a reply (cut off or skipped); run again to retry them")
            if r.get("error"):
                usage["failed_calls"] += 1
                log(f"[describe] a call failed: {r['error']}")
            for vid, d in got.items():
                done[str(vid)] = d
            doc.update(model=Q.model_name(), updated=datetime.now(DHAKA).isoformat(timespec="seconds"))
            tmp = out_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc, ensure_ascii=False))
            tmp.replace(out_file)
            if usage["calls"] % 20 == 0:
                log(f"[describe] {len(done)} described, {usage['calls']} calls, {n0(time.time() - t0)} s")
        return len(got)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        n = sum(ex.map(run, batches))
    return {"described_now": n, "described_total": len(done), "vehicles": len(c.vehicles),
            "no_picture": seen["no_picture"], "usage": usage, "seconds": round(time.time() - t0, 1),
            "file": str(out_file)}
