"""Human labels for the field test's number plates: which plates are shown, in what order, and where answers go.

One item is one tracked vehicle: the best real frame of its plate (`plates/best/<tid>_raw.png`), with the stacked and
sharpened versions as aids. A person types or confirms the plate (district, Metro, class letter, six digits), or says
it cannot be read or is not a plate. Answers are appended to a JSON-lines file; the newest answer for an item counts.

Videos are split by ROAD, never by frame, so a model is always scored on roads it never trained on. The split is
chosen once from the number of plates a person could label (`choose_split`), written to `split.json`, and never
changed once labelling has started. Test and validation plates are labelled BLIND (the team model's reading is not
shown), so their truth does not inherit the model's mistakes; training plates show the model's reading to confirm or
correct, which is much faster.

Nothing here reads a path from a client: images are looked up by item id in an index built from `plates.json`.
"""
import hashlib
import json
import os
import random
import re
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "Dataset02" / "results"
LABELS = ROOT / "Dataset02" / "labels"
DHAKA = timezone(timedelta(hours=6))

DEFAULT_VIDEOS = ["v1", "v2", "20261106_103754", "20261106_111532"]   # v1_partial_*, v2_session2 repeat v1 and v2
VIDEO_FILES = {"v1": "20261116_141252.mp4", "v2": "20261116_143408.mp4"}  # the others are <name>.mp4
MIN_WIDTH = 60          # px: a track whose best plate is narrower has no frame a person could read it from
MAX_WIDTH = 400         # px: wider "plates" in Dataset02 are bus name boards, roofs and windows, not plates
SPLITS = ("test", "val", "train")
BLIND = frozenset({"test", "val"})
WIDTH_BINS = (60, 90, 110, 140, 180)
KINDS = ("raw", "fused", "final")
STATUSES = ("ok", "unreadable", "not_plate")
METRO = ("yes", "no", "?")

# The team model's class names (models/bd_plate_ocr_v4_best.pt), each with how it is written on a plate.
DISTRICTS = {
    "Dhaka": "ঢাকা", "Chattogram": "চট্টগ্রাম", "Bagerhat": "বাগেরহাট", "Bandarban": "বান্দরবান",
    "Barguna": "বরগুনা", "Barishal": "বরিশাল", "Bhola": "ভোলা", "Bogura": "বগুড়া",
    "Brahmanbaria": "ব্রাহ্মণবাড়িয়া", "Chandpur": "চাঁদপুর", "Chapainawabganj": "চাঁপাইনবাবগঞ্জ",
    "Chuadanga": "চুয়াডাঙ্গা", "Cox's Bazar": "কক্সবাজার", "Cumilla": "কুমিল্লা", "Dinajpur": "দিনাজপুর",
    "Faridpur": "ফরিদপুর", "Feni": "ফেনী", "Gaibandha": "গাইবান্ধা", "Gazipur": "গাজীপুর",
    "Gopalganj": "গোপালগঞ্জ", "Habiganj": "হবিগঞ্জ", "Jamalpur": "জামালপুর", "Jessore": "যশোর",
    "Jhalokati": "ঝালকাঠি", "Jhenaidah": "ঝিনাইদহ", "Joypurhat": "জয়পুরহাট", "Khagrachhari": "খাগড়াছড়ি",
    "Khulna": "খুলনা", "Kishoreganj": "কিশোরগঞ্জ", "Kurigram": "কুড়িগ্রাম", "Kushtia": "কুষ্টিয়া",
    "Lakshmipur": "লক্ষ্মীপুর", "Lalmonirhat": "লালমনিরহাট", "Madaripur": "মাদারীপুর", "Magura": "মাগুরা",
    "Manikganj": "মানিকগঞ্জ", "Meherpur": "মেহেরপুর", "Moulvibazar": "মৌলভীবাজার", "Munshiganj": "মুন্সিগঞ্জ",
    "Mymensingh": "ময়মনসিংহ", "Naogaon": "নওগাঁ", "Narail": "নড়াইল", "Narayanganj": "নারায়ণগঞ্জ",
    "Narsingdi": "নরসিংদী", "Natore": "নাটোর", "Netrokona": "নেত্রকোণা", "Nilphamari": "নীলফামারী",
    "Noakhali": "নোয়াখালী", "Pabna": "পাবনা", "Panchagarh": "পঞ্চগড়", "Patuakhali": "পটুয়াখালী",
    "Pirojpur": "পিরোজপুর", "Rajbari": "রাজবাড়ী", "Rajshahi": "রাজশাহী", "Rangamati": "রাঙ্গামাটি",
    "Rangpur": "রংপুর", "Satkhira": "সাতক্ষীরা", "Shariatpur": "শরীয়তপুর", "Sherpur": "শেরপুর",
    "Sirajganj": "সিরাজগঞ্জ", "Sunamganj": "সুনামগঞ্জ", "Sylhet": "সিলেট", "Tangail": "টাঙ্গাইল",
    "Thakurgaon": "ঠাকুরগাঁও",
}
# The team model's own names for the look-alike letters. They follow the BLPD dataset v4 was built from, NOT a
# capitals rule: Ta ট, Da ড, DA দ, Tha থ, THA ঠ, DHA ঢ (checked 2026-11-28 on BLPD's letter pictures, v4's reads of
# them, and v4's reads on Dataset02: trucks' ট is "Ta", CNGs' থ is "Tha"). TA ত and Dha ধ are the two left over;
# neither appears on our roads yet. An earlier table (2026-11-27) had Ta/TA and Da/DA the other way round; no label
# used them. The model's plate TEXT upper-cases the letter, so its text cannot tell these pairs apart.
LETTERS = {
    "A": "অ", "I": "ই", "U": "উ", "E": "এ", "Ka": "ক", "Kha": "খ", "Ga": "গ", "Gha": "ঘ", "Cha": "চ", "Chha": "ছ",
    "Ja": "জ", "Jha": "ঝ", "Ta": "ট", "THA": "ঠ", "Da": "ড", "DHA": "ঢ", "TA": "ত", "Tha": "থ", "DA": "দ",
    "Dha": "ধ", "Na": "ন", "Pa": "প", "Pha": "ফ", "Ba": "ব", "Bha": "ভ", "Ma": "ম", "Ya": "য", "Ra": "র", "La": "ল",
    "Sha": "শ", "Sa": "স", "Ha": "হ",
}

_SAFE_VIDEO = re.compile(r"^[A-Za-z0-9_]{1,64}$")
_SAFE_TID = re.compile(r"^[0-9]{1,9}$")
_BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_V4_TEXT = re.compile(r"^(?P<district>.+?)(?P<metro> METRO)?-(?P<letter>\S+) (?P<d1>\d{2})-(?P<d2>\d{4})$")


def now_dhaka():
    return datetime.now(DHAKA).isoformat(timespec="seconds")


@dataclass
class Item:
    iid: str            # "<video>~<tid>"
    video: str
    tid: str
    split: str
    width: float        # px, the plate in the best real frame
    cls: str            # vehicle class
    images: dict        # kind -> absolute Path (raw always present)
    v4_text: object     # the team model's most confident reading, or None
    v4_conf: float
    v4_disagree: bool   # raw / fused / final gave different numbers


# ------------------------------------------------------------------ choosing what to label

def read_plates(results, video):
    return json.loads((Path(results) / video / "plates" / "plates.json").read_text(encoding="utf-8"))


def plate_width(rec):
    return float(rec.get("source_plate_px") or rec.get("best_plate_px") or 0.0)


def labelable(rec, min_width=MIN_WIDTH, max_width=MAX_WIDTH):
    """A plate a person could read from its best frame, on a track that is one vehicle."""
    return (isinstance(rec, dict) and min_width <= plate_width(rec) <= max_width
            and not (rec.get("mixed_vehicles_suspected") or rec.get("id_switch_suspected")))


def direction(records):
    """'incoming' when most tracks show their biggest plate late (the vehicle comes closer), else 'outgoing'."""
    late = early = 0
    for r in records.values():
        if not isinstance(r, dict):
            continue
        frames, best = r.get("frames") or [], r.get("raw_frame")
        if len(frames) < 2 or best is None or frames[1] - frames[0] < 30:
            continue
        p = (best - frames[0]) / (frames[1] - frames[0])
        late += p > 2 / 3
        early += p < 1 / 3
    return "incoming" if late >= early else "outgoing"


def survey(results, videos=DEFAULT_VIDEOS, min_width=MIN_WIDTH, max_width=MAX_WIDTH):
    """{video: {file, direction, plates}} from each video's plates.json."""
    out = {}
    for v in videos:
        if not _SAFE_VIDEO.match(v):
            raise ValueError(f"unexpected results folder name: {v!r}")
        recs = read_plates(results, v)
        out[v] = {"file": VIDEO_FILES.get(v, v + ".mp4"), "direction": direction(recs),
                  "plates": sum(1 for r in recs.values() if labelable(r, min_width, max_width))}
    return out


def choose_split(videos):
    """{video: split}. With at least two roads in each direction: test = the incoming road with the fewest labelable
    plates, val = the outgoing road with the fewest, train = the rest (most data where it helps most; a few hundred
    plates are enough to score). Otherwise the two smallest roads become test and val."""
    by_dir = {}
    for v in sorted(videos, key=lambda v: (videos[v]["plates"], v)):
        by_dir.setdefault(videos[v]["direction"], []).append(v)
    split = {v: "train" for v in videos}
    if len(by_dir.get("incoming", [])) >= 2 and len(by_dir.get("outgoing", [])) >= 2:
        split[by_dir["incoming"][0]] = "test"
        split[by_dir["outgoing"][0]] = "val"
    else:
        order = sorted(videos, key=lambda v: (videos[v]["plates"], v))
        if len(order) < 3:
            raise ValueError("need at least three roads to keep test, validation and training apart")
        split[order[0]], split[order[1]] = "test", "val"
    return split


def save_split(path, videos, split, min_width=MIN_WIDTH, max_width=MAX_WIDTH):
    data = {"created": now_dhaka(), "min_width_px": min_width, "max_width_px": max_width,
            "rule": "split by road; test = smallest incoming road, val = smallest outgoing road, train = the rest "
                    "(by labelable plates: width within the limits, track not mixing two vehicles); never changes "
                    "once labelling has started",
            "videos": {v: {**videos[v], "split": split[v]} for v in videos}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


def load_split(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for v, info in data["videos"].items():
        if not _SAFE_VIDEO.match(v) or info.get("split") not in SPLITS:
            raise ValueError(f"bad split entry for {v!r}")
    return data


def build_items(results, split_info):
    """{iid: Item} for every labelable plate of the split's videos. Image paths must stay inside the video's folder."""
    results = Path(results).resolve()
    min_width = split_info.get("min_width_px", MIN_WIDTH)
    max_width = split_info.get("max_width_px", MAX_WIDTH)
    items = {}
    for video, info in split_info["videos"].items():
        base = (results / video).resolve()
        for tid, rec in read_plates(results, video).items():
            if not _SAFE_TID.match(str(tid)) or not labelable(rec, min_width, max_width):
                continue
            images = {}
            for kind in KINDS:
                rel = (rec.get("images") or {}).get(kind)
                if not rel:
                    continue
                p = (base / rel).resolve()
                if base in p.parents and p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.is_file():
                    images[kind] = p
            if "raw" not in images:
                continue
            reads = {k: ((rec.get("ocr") or {}).get(k) or {}) for k in KINDS}
            texts = {k: r["text"] for k, r in reads.items() if r.get("text")}
            best = max(texts, key=lambda k: reads[k].get("confidence") or 0.0) if texts else None
            numbers = {t.split()[-1] for t in texts.values()}
            iid = f"{video}~{tid}"
            items[iid] = Item(iid, video, str(tid), info["split"], plate_width(rec), str(rec.get("cls") or ""),
                              images, texts.get(best), float(reads[best].get("confidence") or 0.0) if best else 0.0,
                              len(numbers) > 1)
    return items


def width_bin(width):
    return sum(width >= b for b in WIDTH_BINS)


def order(items, split, seed=0):
    """Item ids of one split in labelling order, the same on every run.
    Blind sets: round-robin over plate-width bands, so any number of labels covers every width.
    Training: hard plates first (the model's three readings disagree, it read nothing, or it was unsure, on plates
    of 70 px or more), with every fifth plate taken at random from the rest so easy plates are not left out."""
    rng = random.Random(f"{seed}:{split}")
    ids = sorted((i for i, it in items.items() if it.split == split), key=lambda i: (items[i].video, int(items[i].tid)))
    if split in BLIND:
        bins = {}
        for i in ids:
            bins.setdefault(width_bin(items[i].width), []).append(i)
        for b in bins.values():
            rng.shuffle(b)
        out, lanes = [], [bins[k] for k in sorted(bins)]
        while any(lanes):
            for lane in lanes:
                if lane:
                    out.append(lane.pop())
        return out
    hard = [i for i in ids if items[i].width >= 70 and (items[i].v4_disagree or items[i].v4_text is None
                                                          or items[i].v4_conf < 0.7)]
    hard_set = set(hard)
    rest = [i for i in ids if i not in hard_set]
    rng.shuffle(hard)
    rng.shuffle(rest)
    out = []
    while hard or rest:
        for _ in range(4):
            if hard:
                out.append(hard.pop())
        if rest:
            out.append(rest.pop())
    return out


def next_position(queue, store, after=-1):
    """Position of the first unlabelled item after `after`, wrapping round; None when all are labelled."""
    n = len(queue)
    for k in range(n):
        pos = (after + 1 + k) % n
        if store.get(queue[pos]) is None:
            return pos
    return None


# ------------------------------------------------------------------ the model's suggestion and a person's answer

def suggestion(v4_text):
    """The team model's reading split into form fields, or None. The letter is filled only when the text names one
    class: its text upper-cases letters, so 'THA' could be ঠ (THA) or থ (Tha) and the person must choose."""
    m = _V4_TEXT.match(v4_text or "")
    if not m:
        return None
    district = {k.upper(): k for k in DISTRICTS}.get(m["district"], "?")
    choices = [k for k in LETTERS if k.upper() == m["letter"]]
    return {"district": district, "metro": "yes" if m["metro"] else "no",
            "letter": choices[0] if len(choices) == 1 else "", "letter_choices": choices,
            "digits": m["d1"] + m["d2"]}


def clean_label(body):
    """A person's answer, checked. Raises ValueError with a message the page can show."""
    if not isinstance(body, dict):
        raise ValueError("bad request")
    status = body.get("status")
    if status not in STATUSES:
        raise ValueError("status must be ok, unreadable or not_plate")
    out = {"status": status, "district": None, "metro": None, "letter": None, "digits": None}
    if status != "ok":
        return out
    digits = re.sub(r"[\s\-]", "", str(body.get("digits") or "")).translate(_BANGLA_DIGITS)
    if not re.fullmatch(r"[0-9]{6}", digits):
        raise ValueError("A readable plate needs all six digits. If you are not sure of every digit, "
                         "choose \"Can't read\".")
    district, metro, letter = body.get("district"), body.get("metro"), body.get("letter")
    if district != "?" and district not in DISTRICTS:
        raise ValueError("Choose the district (or \"Can't tell\").")
    if metro not in METRO:
        raise ValueError("Choose Metro or No Metro (or \"Can't tell\").")
    if letter != "?" and letter not in LETTERS:
        raise ValueError("Choose the class letter (or \"Can't tell\").")
    out.update(district=district, metro=metro, letter=letter, digits=digits)
    return out


def plate_text(lab):
    """The answer in the pipeline's text format ('DHAKA METRO-GA 31-3669'), '?' for parts that could not be read."""
    if lab["status"] != "ok":
        return None
    head = ("?" if lab["district"] == "?" else lab["district"].upper()) + {"yes": " METRO", "no": "", "?": " METRO?"}[lab["metro"]]
    return f"{head}-{'?' if lab['letter'] == '?' else lab['letter'].upper()} {lab['digits'][:2]}-{lab['digits'][2:]}"


def record(item, lab, ms=None):
    sug = suggestion(item.v4_text)
    return {"id": item.iid, "video": item.video, "tid": item.tid, "split": item.split,
            "mode": "blind" if item.split in BLIND else "check", **lab, "text": plate_text(lab),
            "width_px": round(item.width, 1), "v4_text": item.v4_text, "v4_conf": round(item.v4_conf, 3),
            "v4_digits_same": (lab["digits"] == sug["digits"]) if (sug and lab["status"] == "ok") else None,
            "ms": ms, "at": now_dhaka()}


def district_options():
    first = ["Dhaka", "Chattogram"]
    rest = sorted(k for k in DISTRICTS if k not in first)
    return [{"value": k, "text": f"{k} · {DISTRICTS[k]}"} for k in first + rest]


def letter_options():
    return [{"value": k, "text": f"{LETTERS[k]}  {k}"} for k in LETTERS]


# ------------------------------------------------------------------ storing answers

class LabelStore:
    """Append-only JSON lines; the newest line for an id is its answer. Each answer is flushed and fsync'ed before
    the page is told it was saved. A line cut short by a crash is skipped (and the file is repaired before the next
    append, so the following answer is not glued onto it)."""

    def __init__(self, path, repair=True):
        """repair=False only reads: for tools that look at the file while the labelling server may be writing it."""
        self.path = Path(path)
        self.lock = threading.Lock()
        self.latest = {}
        self.added = 0
        self.bad_lines = 0
        self.repair = repair
        if self.path.exists():
            self._load()

    def _load(self):
        raw = self.path.read_bytes()
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                self.bad_lines += 1
                continue
            if isinstance(rec, dict) and isinstance(rec.get("id"), str):
                self.latest[rec["id"]] = rec
        if self.repair and raw and not raw.endswith(b"\n"):
            with open(self.path, "ab") as f:
                f.write(b"\n")

    def add(self, rec):
        line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())
            self.latest[rec["id"]] = rec
            self.added += 1

    def get(self, iid):
        return self.latest.get(iid)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def backup(path, keep=30):
    """Copy the labels file to backups/ when it changed since the newest backup; keep the last `keep` copies."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return None
    folder = path.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    old = sorted(folder.glob(f"{path.stem}_*{path.suffix}"))
    if old and _digest(old[-1]) == _digest(path):
        return None
    dst = folder / f"{path.stem}_{datetime.now(DHAKA):%Y%m%d_%H%M%S}{path.suffix}"
    shutil.copy2(path, dst)
    for stale in sorted(folder.glob(f"{path.stem}_*{path.suffix}"))[:-keep]:
        stale.unlink()
    return dst


def summary(items, queues, store):
    """Per split: total, labelled, and how the answers break down."""
    out = {}
    for split, q in queues.items():
        recs = [store.get(i) for i in q if store.get(i)]
        out[split] = {"total": len(q), "done": len(recs),
                      "ok": sum(r["status"] == "ok" for r in recs),
                      "unreadable": sum(r["status"] == "unreadable" for r in recs),
                      "not_plate": sum(r["status"] == "not_plate" for r in recs),
                      "digits_differ_from_v4": sum(r.get("v4_digits_same") is False for r in recs)}
    return out
