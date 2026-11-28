"""Report stage: ONE self-contained page (report/index.html) plus a machine-readable roll-up (report/report.json).

WHY. The four students and their supervisor want to SEE whether plate images got clearer, whether lane lines and arrows
were found and whether each flagged violation is real. The page is built from what is in the cache folder and from
nothing else: every number comes from a file, and a section whose files are missing says "not available" and why. The
stage runs last, on a cache where earlier stages may be missing or may have failed; it never raises because of that.

The page has inline CSS, no external request, no framework (plain JS only sorts/filters tables and event cards). Images
and clips are linked by RELATIVE path inside the cache folder (../plates/best/..., ../render/events/...), so the whole
cache folder can be copied to a laptop and opened. Big pictures get JPEG thumbnails under report/thumbs/ (made once;
a re-run skips thumbnails that are newer than their source). Images load lazily and clips only on demand, so a page
with several hundred plates and a hundred events stays usable.

Files read (all optional): meta.json, tracks.jsonl, stage_<name>.json, harvest_errors.json, replay_errors.json,
background/views.json + motion.jsonl, roadmarks/roadmarks.json + view<k>_overlay.jpg, roadrules/roadrules.json + lanes.json,
rules/events.json + crossings.json, turns/movements.json, plates/plates.json + best/<tid>_{raw,fused,final}.png,
indicators/summary.json + strips, render/index.json + render/events/*.
"""

import html
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

STAGES = ("background", "roadmarks", "roadrules", "plates", "indicators", "helmet", "rules", "render", "report")
CODES = ("V5", "V12", "V13", "V4", "V6")
CODE_TITLES = {"V5": "Crossed solid lane line", "V12": "Changed lane without indicator", "V13": "Prohibited turn",
               "V4": "Wrong-way driving", "V6": "No helmet"}
LOW_CONF = 0.5            # events below this confidence go to "needs a closer look" (the rules' own confidence scale)
SHARPER_RATIO = 1.2       # "final clearly sharper than raw": the plates stage's sharpness, final / raw at least this
EVENT_THUMB_W = 720       # px width of an event still thumbnail
OVERLAY_THUMB_W = 1500    # px width of a road-marking overlay thumbnail
STRIP_THUMB_W = 1100      # px width of an indicator strip thumbnail
PLATE_THUMB_H = 128       # px height of a plate thumbnail (2x the displayed height: sharp on a laptop screen)
MARK_THUMB_H = 80
NOT_AVAILABLE = "not available"


# ============================================================ small helpers

def esc(x):
    return html.escape(str(x), quote=True)


def num(x, default=None):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def fmt(x, nd=2, unit=""):
    v = num(x)
    return NOT_AVAILABLE if v is None else (f"{v:.{nd}f}".rstrip("0").rstrip(".") if nd else f"{v:.0f}") + unit


def clock(t):
    t = num(t)
    if t is None:
        return NOT_AVAILABLE
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


def na(reason):
    return f'<p class="na">{NOT_AVAILABLE}: {esc(reason)}</p>'


class Cache:
    """The cache folder as the report sees it: JSON reads that never raise (the reason a file is missing is kept),
    relative links from report/ to files that really exist, thumbnails."""

    def __init__(self, root):
        self.root = Path(root)
        self.out = self.root / "report"
        self.thumbs = self.out / "thumbs"
        self.out.mkdir(parents=True, exist_ok=True)
        self.thumbs.mkdir(parents=True, exist_ok=True)
        self.missing = {}          # what -> reason
        self.n_thumbs = 0

    def json(self, rel, what=None):
        p = self.root / rel
        what = what or rel
        if not p.is_file():
            self.missing[what] = f"{rel} does not exist"
            return None
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError) as e:
            self.missing[what] = f"{rel} cannot be read ({type(e).__name__}: {e})"
            return None

    def has(self, rel):
        return bool(rel) and (self.root / rel).is_file()

    def link(self, rel):
        """Relative URL from report/index.html to cache file `rel`, or None when the file is not there."""
        return "../" + str(rel).replace("\\", "/") if self.has(rel) else None

    def thumb(self, rel, name, max_w=None, height=None):
        """Relative URL (from report/) of a JPEG thumbnail of cache file `rel`, or None. Skipped when the thumbnail is
        newer than its source."""
        if not self.has(rel):
            return None
        src, dst = self.root / rel, self.thumbs / name
        if not (dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime):
            img = cv2.imread(str(src))
            if img is None:
                return None
            h, w = img.shape[:2]
            s = min(height / h, max_w / w) if (height and max_w) else (height / h) if height else min(1.0, max_w / w)
            img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                             interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            self.n_thumbs += 1
        return "thumbs/" + name


def read_tracks(root):
    """({tid: class}, n_frames_listed) from tracks.jsonl: majority class per track (ties: summed confidence, then name,
    the same rule as cache.track_class). None if the file is not there."""
    p = Path(root) / "tracks.jsonl"
    if not p.is_file():
        return None
    votes, weight, n = defaultdict(Counter), defaultdict(Counter), 0
    with open(p) as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                break
            n += 1
            for o in row.get("objs", []):
                votes[o[0]][o[1]] += 1
                weight[o[0]][o[1]] += o[2]
    labels = {tid: min(v, key=lambda c: (-v[c], -weight[tid][c], c)) for tid, v in votes.items()}
    return labels, n


# ============================================================ words a traffic officer would use

def lane_phrase(allowed):
    names = {"straight": "straight", "left": "left-turn", "right": "right-turn", "u_turn": "U-turn"}
    if not allowed:
        return "a lane with no known purpose"
    if list(allowed) == ["straight"]:
        return "a straight-only lane"
    return "a " + "-or-".join(names.get(a, str(a)) for a in allowed) + " lane"


def describe(ev):
    """One or two plain sentences saying why this event was flagged, from the event's own details."""
    d = ev.get("details") or {}
    code = ev.get("code")
    facing = d.get("facing")
    seen = f" (seen from the {facing})" if facing in ("front", "rear") else ""
    if code == "V5":
        s = f"Crossed the solid line {d.get('line', '?')} towards the {d.get('direction', '?')} of the picture"
        if num(d.get("transit_sec")) is not None:
            s += f", taking {num(d['transit_sec']):.1f} s to get across"
        return s + f"{seen}."
    if code == "V12":
        side = d.get("side") or "the side it moved to"
        s = f"Moved {d.get('direction', '?')} across the dashed line {d.get('line', '?')}{seen} with no {side} indicator seen"
        sig = d.get("signal") or {}
        if sig.get("reason"):
            s += f" ({sig['reason']}"
            if d.get("samples"):
                s += f"; {d['samples']} lamp samples"
            s += ")"
        s += "."
        if d.get("note"):
            s += f" Note: {d['note']}."
        for extra in d.get("also_crossed") or []:
            s += f" It also crossed {extra.get('line', '?')} at {num(extra.get('t'), 0):.1f} s (counted as the same lane change)."
        return s
    if code == "V13":
        mv = {"turn_left": "left turn", "turn_right": "right turn", "u_turn": "U-turn"}.get(d.get("movement"), "turn")
        s = f"Left {d.get('origin_lane', 'its lane')} ({lane_phrase(d.get('allowed'))}"
        if d.get("lane_source"):
            s += f", read from {d['lane_source']}"
        s += f") and made a {mv}"
        if d.get("boundaries_crossed"):
            n = d["boundaries_crossed"]
            s += f", crossing {n} lane line{'s' if n != 1 else ''} to the {d.get('exit_side', '?')}"
        t0, t1 = num(d.get("sweep_t0")), num(d.get("sweep_t1"))
        if t0 is not None and t1 is not None:
            s += f" in {max(t1 - t0, 0):.0f} s"
        if num(d.get("heading_deg")) is not None:
            s += f", heading {num(d['heading_deg']):.0f} degrees off the lane direction"
        s += "."
        if num(d.get("occupied_s")) is not None:
            s += f" It had been in that lane for {num(d['occupied_s']):.1f} s before."
        if d.get("merged_tids"):
            s += " Also tracked as #" + ", #".join(str(t) for t in d["merged_tids"]) + "."
        return s
    if code == "V4":
        s = "Drove against the direction most vehicles go here"
        if d.get("flow"):
            s += f" (traffic in this part of the road moves {d['flow']})"
        bits = []
        if num(d.get("wrong_m")) is not None:
            bits.append(f"about {num(d['wrong_m']):.0f} m")
        if num(d.get("duration_s")) is not None:
            bits.append(f"over {num(d['duration_s']):.0f} s")
        if num(d.get("kph")) is not None:
            bits.append(f"at roughly {num(d['kph']):.0f} km/h")
        if bits:
            s += ", " + " ".join(bits)
        if num(d.get("local_share")) is not None:
            s += f"; {num(d['local_share']) * 100:.0f}% of the vehicles seen there went the other way"
        s += ". The legal direction is learned from the traffic itself (no lane lines or map are used), and metres and km/h are approximate."
        if d.get("scale") == "constant":
            s += " The size scale of this camera view could only be estimated roughly."
        if d.get("merged_tids"):
            s += " Also tracked as #" + ", #".join(str(t) for t in d["merged_tids"]) + "."
        return s
    if code == "V6":
        n, bare = num(d.get("n_crops")), num(d.get("bare_head_sightings"))
        s = "Rider or passenger without a helmet"
        if bare is not None and n:
            s += f": {bare:.0f} of {n:.0f} sightings of this motorbike showed a bare head"
            if num(d.get("helmet_sightings")) is not None:
                s += f", {num(d['helmet_sightings']):.0f} showed a helmet"
        if num(d.get("max_probability")) is not None:
            s += f" (strongest bare-head probability {num(d['max_probability']):.2f})"
        if d.get("direction") in ("toward", "away", "across"):
            s += f"; the motorbike was moving {d['direction']} the camera" if d["direction"] != "across" else "; the motorbike was moving across the picture"
        return s + "."
    return ev.get("title", "")


# ============================================================ stage status

def stage_table(cache):
    rows = []
    for name in STAGES:
        doc = None if name == "report" else cache.json(f"stage_{name}.json", f"stage_{name}")
        if name == "report":
            rows.append((name, "running", "this report", None))
        elif doc is None:
            rows.append((name, "not run", cache.missing.get(f"stage_{name}", "no stage file"), None))
        elif "error" in doc:
            rows.append((name, "failed", str(doc["error"]), doc.get("traceback")))
        elif doc.get("skipped") or doc.get("status") == "skipped":
            rows.append((name, "skipped", str(doc.get("skipped") or doc.get("reason") or ""), None))
        else:
            facts = [f"{k} {v}" for k, v in doc.items() if isinstance(v, (int, float, str)) and not isinstance(v, bool)
                     and len(str(v)) < 40][:5]
            rows.append((name, "ok", "; ".join(facts), None))
    errors = []
    for fname in ("harvest_errors.json", "replay_errors.json"):
        doc = cache.json(fname, fname)
        for e in (doc or {}).get("errors", []):
            errors.append({"file": fname, "consumer": e.get("consumer") or "the pass itself", "where": e.get("where"),
                           "f": e.get("f"), "error": e.get("error")})
    cache.missing.pop("harvest_errors.json", None)      # absent error files are normal, not a gap
    cache.missing.pop("replay_errors.json", None)
    return rows, errors


# ============================================================ sections

def section_overview(cache, data):
    meta = cache.json("meta.json")
    tr = read_tracks(cache.root)
    stages, errors = stage_table(cache)
    data["stages"] = [{"stage": n, "status": s, "note": note} for n, s, note, _ in stages]
    data["pass_errors"] = errors
    out = ['<section id="overview"><h2>Overview</h2>']
    if meta is None:
        out.append(na("meta.json is missing: the harvest pass has not run on this folder"))
    else:
        fps = num(meta.get("fps"))
        dur = num(meta.get("n_frames")) / fps if fps and num(meta.get("n_frames")) else None
        info = [("Video", Path(str(meta.get("video", ""))).name or NOT_AVAILABLE),
                ("Size shown", f"{meta.get('width')} x {meta.get('height')} px"),
                ("Duration", f"{clock(dur)} ({fmt(dur, 1, ' s')})" if dur else NOT_AVAILABLE),
                ("Frames processed", f"{meta.get('n_processed', NOT_AVAILABLE)} (every {meta.get('step', '?')}. frame, "
                                     f"frames {meta.get('f0', '?')} to {meta.get('f1', '?')})"),
                ("Decoder", meta.get("decoder", "not recorded (older cache)")),
                ("Detector", f"{meta.get('model', '?')} at {meta.get('det_imgsz', '?')} px"),
                ("Tracker", f"{meta.get('tracker', '?')}" + (" with ReID" if meta.get("reid") else " without ReID"))]
        data["overview"] = {k: v for k, v in info}
        out.append('<table class="kv">' + "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in info) + "</table>")
    if tr is None:
        out.append(na("tracks.jsonl is missing"))
    else:
        labels, nframes = tr
        by_class = Counter(labels.values())
        data["tracks"] = {"total": len(labels), "by_class": dict(by_class.most_common()), "frames_listed": nframes}
        out.append(f"<h3>Tracks: {len(labels)} vehicles and people tracked</h3><p class='dim'>Counted once per track "
                   f"(its majority class). A track is one tracker id; one real vehicle can be split into several.</p>"
                   "<table class='tbl small'><tr><th>Class</th><th>Tracks</th></tr>"
                   + "".join(f"<tr><td>{esc(c)}</td><td>{n}</td></tr>" for c, n in by_class.most_common()) + "</table>")
    out.append("<h3>Stages</h3><table class='tbl'><tr><th>Stage</th><th>Status</th><th>What it says</th></tr>")
    for name, status, note, tb in stages:
        out.append(f"<tr><td>{esc(name)}</td><td class='st-{esc(status.replace(' ', '-'))}'>{esc(status)}</td><td>{esc(note)}")
        if tb:
            out.append(f"<details><summary>traceback</summary><pre>{esc(tb)}</pre></details>")
        out.append("</td></tr>")
    out.append("</table>")
    if errors:
        out.append("<h3>Plug-ins that failed during the video pass</h3><table class='tbl'><tr><th>Plug-in</th><th>Where</th>"
                   "<th>Frame</th><th>Error</th></tr>" + "".join(
                       f"<tr><td>{esc(e['consumer'])}</td><td>{esc(e['where'])}</td><td>{esc(e['f'])}</td>"
                       f"<td>{esc(e['error'])}</td></tr>" for e in errors) + "</table>")
    out.append("</section>")
    return "".join(out)


def _views_unregistered(cache, meta):
    """(n_views, unregistered frames, frames listed) from background/views.json, falling back to motion.jsonl."""
    doc = cache.json("background/views.json", "background/views.json")
    if doc is None:
        return None
    unreg = doc.get("n_unregistered_frames")
    total = None
    p = cache.root / (doc.get("motion") or "background/motion.jsonl")
    if p.is_file():
        n = bad = 0
        with open(p) as fh:
            for line in fh:
                if line.strip():
                    n += 1
                    bad += '"view":-1' in line.replace(" ", "")
        total = n
        unreg = bad if unreg is None else unreg
    return doc.get("views", []), unreg, total


def section_marks(cache, data):
    out = ['<section id="marks"><h2>Road markings</h2>']
    rm = cache.json("roadmarks/roadmarks.json")
    rr = cache.json("roadrules/roadrules.json")
    lanes_doc = cache.json("roadrules/lanes.json")
    bg = _views_unregistered(cache, None)
    info = {}
    if bg:
        views, unreg, total = bg
        pct = f" ({100 * unreg / total:.1f} %)" if unreg is not None and total else ""
        info = {"views": len(views), "unregistered_frames": unreg, "frames_listed": total}
        out.append(f"<p><b>{len(views)} camera view{'s' if len(views) != 1 else ''}</b> found. "
                   + (f"{unreg} of {total} processed frames{pct} had no registered view (camera moving or not matched): "
                      "no markings are drawn on those frames." if unreg is not None and total else "")
                   + "</p><ul class='dim'>" + "".join(
                       f"<li>view {esc(v.get('id'))}: frames {esc(v.get('f0'))} to {esc(v.get('f1'))}"
                       + (f", {esc(v.get('n_frames'))} frames" if v.get("n_frames") is not None else "")
                       + (f", {esc(v.get('n_samples'))} registered samples" if v.get("n_samples") is not None else "")
                       + "</li>" for v in views) + "</ul>")
    else:
        out.append(na("background/views.json is missing, so the number of views is unknown"))
    data["marks"] = {"background": info, "views": []}
    if rm is None:
        out.append(na("roadmarks/roadmarks.json is missing: the road-marking stage has not run or failed"))
        out.append("</section>")
        return "".join(out)
    lanes_by = {}
    for v in (lanes_doc or {}).get("views", []):
        for ln in v.get("lanes", []):
            lanes_by[(v.get("id"), ln.get("id"))] = ln
    rules_by = {}
    for v in (rr or {}).get("views", []):
        for ln in v.get("lanes", []):
            rules_by[(v.get("id"), ln.get("id"))] = ln
    for v in rm.get("views", []):
        vid = v.get("id")
        lines, marks, lanes = v.get("lines", []), v.get("markings", []), v.get("lanes", [])
        out.append(f"<h3>View {esc(vid)}: {len(lines)} lines, {len(marks)} markings, {len(lanes)} lanes</h3>")
        ov = f"roadmarks/view{vid}_overlay.jpg"
        thumb = cache.thumb(ov, f"overlay_view{vid}.jpg", max_w=OVERLAY_THUMB_W)
        if thumb:
            out.append(f"<figure><a href='{esc(cache.link(ov))}'><img loading='lazy' src='{esc(thumb)}' alt='road markings, view {esc(vid)}'></a>"
                       "<figcaption>Background picture of the view with detected lines (red = solid, green = dashed, grey = unknown), "
                       "markings (boxes with label and confidence) and lanes (tinted, id and what they allow). "
                       "Hatched, darkened areas were never seen free of vehicles.</figcaption></figure>")
        else:
            out.append(na(f"{ov} is missing"))
        vrow = {"id": vid, "lines": [], "markings": [], "lanes": []}
        out.append("<table class='tbl'><tr><th>Line</th><th>Colour</th><th>Segments (type, confidence, points)</th></tr>")
        for ln in lines:
            segs = ln.get("segments") or []
            txt = "; ".join(f"{s.get('type', '?')} {fmt(s.get('confidence'))} (pts {s.get('i0')}-{s.get('i1')})" for s in segs) or "none"
            out.append(f"<tr><td>{esc(ln.get('id'))}</td><td>{esc(ln.get('color', ''))}</td><td>{esc(txt)}</td></tr>")
            vrow["lines"].append({"id": ln.get("id"), "segments": [{"type": s.get("type"), "confidence": s.get("confidence")} for s in segs]})
        out.append("</table>" if lines else "<tr><td colspan=3>no lines found</td></tr></table>")
        out.append("<table class='tbl'><tr><th>Marking</th><th>Kind</th><th>Arrow</th><th>Confidence</th><th>Source</th><th>Crop</th></tr>")
        for m in marks:
            crop = cache.thumb(m.get("crop") or "", f"mark_v{vid}_{m.get('id')}.jpg", height=MARK_THUMB_H, max_w=360) if m.get("crop") else None
            img = f"<img class='mk' loading='lazy' src='{esc(crop)}'>" if crop else "-"
            out.append(f"<tr><td>{esc(m.get('id'))}</td><td>{esc(m.get('kind'))}</td><td>{esc(m.get('arrow') or '-')}</td>"
                       f"<td>{fmt(m.get('confidence'))}</td><td>{esc(m.get('source', '-'))}</td><td>{img}</td></tr>")
            vrow["markings"].append({"id": m.get("id"), "kind": m.get("kind"), "arrow": m.get("arrow"), "confidence": m.get("confidence")})
        out.append("</table>" if marks else "<tr><td colspan=6>no markings found</td></tr></table>")
        out.append("<h4>What each lane is for</h4>")
        if rr is None and lanes_doc is None:
            out.append(na("roadrules/roadrules.json is missing: lane purposes below are the road-marking stage's own reading"))
        out.append("<table class='tbl'><tr><th>Lane</th><th>Allowed movements</th><th>Based on</th><th>In words</th></tr>")
        for ln in lanes:
            ref = lanes_by.get((vid, ln.get("id"))) or ln
            rule = rules_by.get((vid, ln.get("id"))) or {}
            allowed = ref.get("allowed") or []
            out.append(f"<tr><td>{esc(ln.get('id'))}</td><td>{esc(', '.join(allowed) or 'unknown (nothing enforced)')}</td>"
                       f"<td>{esc(ref.get('source', rule.get('source', '-')))}"
                       + (f" ({fmt(rule.get('confidence'))})" if rule.get("confidence") is not None else "")
                       + f"</td><td>{esc(rule.get('summary', 'not available'))}</td></tr>")
            vrow["lanes"].append({"id": ln.get("id"), "allowed": allowed, "summary": rule.get("summary")})
        out.append("</table>" if lanes else "<tr><td colspan=4>no lanes built</td></tr></table>")
        notes = [n for rv in (rr or {}).get("views", []) if rv.get("id") == vid for n in rv.get("notes", [])]
        if notes:
            out.append("<h4>Notes and contradictions found by comparing the paint with the traffic</h4><ul>"
                       + "".join(f"<li>{esc(n)}</li>" for n in notes) + "</ul>")
        vrow["notes"] = notes
        data["marks"]["views"].append(vrow)
    gnotes = (rr or {}).get("notes", [])
    if gnotes:
        out.append("<h4>General notes</h4><ul>" + "".join(f"<li>{esc(n)}</li>" for n in gnotes) + "</ul>")
    data["marks"]["notes"] = gnotes
    out.append("</section>")
    return "".join(out)


def event_media(cache, ev, index):
    """(still rel path, clip rel path) of an event from render/index.json, else by the file naming convention."""
    key = (ev.get("code"), ev.get("tid"), ev.get("f"))
    ent = index.get(key)
    base = f"render/events/{ev.get('code')}_{ev.get('tid')}_f{ev.get('f')}"
    still = (ent or {}).get("still") or (base + ".jpg")
    clip = (ent or {}).get("clip") or (base + ".mp4")
    return (still if cache.has(still) else None), (clip if cache.has(clip) else None)


def plate_pair(cache, plates, tid, h=PLATE_THUMB_H):
    """HTML of raw | final thumbnails of a track for an event card, or ''."""
    rec = (plates or {}).get(str(tid))
    if not rec:
        return ""
    imgs = rec.get("images") or {}
    cells = []
    for k in ("raw", "final"):
        t = cache.thumb(imgs.get(k) or "", f"p_{tid}_{k}.jpg", height=h) if imgs.get(k) else None
        if t:
            cells.append(f"<figure class='pl'><img loading='lazy' src='{esc(t)}'><figcaption>{k}</figcaption></figure>")
    if not cells:
        return ""
    txt = ((rec.get("final") or {}).get("text"))
    lab = ((rec.get("ocr") or rec.get("ocr_old") or {}).get("label") or "")
    label = "old OCR, indicative" if (not lab or lab.startswith("OLD")) else "OCR (team model)"
    return ("<div class='platepair'>" + "".join(cells)
            + (f"<div class='ocr'>{esc(label)}: <b>{esc(txt)}</b></div>" if txt else "") + "</div>")


def section_violations(cache, data, plates):
    out = ['<section id="violations"><h2>Violations</h2>']
    doc = cache.json("rules/events.json")
    cross = cache.json("rules/crossings.json")
    moves = cache.json("turns/movements.json")
    ridx = cache.json("render/index.json", "render/index.json") or {}
    cache.missing.pop("render/index.json", None)
    index = {(e.get("code"), e.get("tid"), e.get("f")): e for e in ridx.get("events", [])}
    vd = data["violations"] = {"events": None, "by_code": {}, "denominators": {}}
    out.append(rule_status_html(cache, vd))
    # --- denominators: what the rule authors recorded
    out.append("<h3>What was looked at (denominators)</h3>")
    den = vd["denominators"]
    if cross is not None:
        cl = cross.get("crossings", [])
        dec = Counter(c.get("decision", "?") for c in cl)
        flagged = {k: v for k, v in dec.items() if k in CODES}
        undetermined = {k: v for k, v in dec.items() if str(k).startswith("undetermined") or k == "unknown_line_type"}
        legal = {k: v for k, v in dec.items() if k not in flagged and k not in undetermined}
        den["crossings"] = {"found": len(cl), "flagged": sum(flagged.values()), "undetermined": sum(undetermined.values()),
                            "legal_or_not_judged": sum(legal.values()), "by_decision": dict(dec)}
        out.append(f"<p><b>{len(cl)}</b> lane-line crossings found: <b>{sum(flagged.values())}</b> flagged "
                   f"({', '.join(f'{k} {v}' for k, v in sorted(flagged.items())) or 'none'}), "
                   f"<b>{sum(undetermined.values())}</b> undetermined (line type unknown, or the indicator could not be judged: "
                   f"no event is raised), <b>{sum(legal.values())}</b> legal or not judged.</p>")
        if dec:
            out.append("<table class='tbl small'><tr><th>Decision</th><th>Crossings</th></tr>" + "".join(
                f"<tr><td>{esc(k)}</td><td>{v}</td></tr>" for k, v in dec.most_common()) + "</table>")
    else:
        out.append(na("rules/crossings.json is missing, so the number of lane-line crossings is unknown"))
    if moves is not None:
        counts = moves.get("counts", {})
        den["movements"] = {"classified": sum(counts.values()) if counts else None, "by_movement": counts,
                            "v13_events": moves.get("events")}
        out.append(f"<p><b>{sum(counts.values())}</b> vehicle movements classified for the prohibited-turn rule: "
                   + ", ".join(f"{esc(k)} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])) + ".</p>")
    else:
        out.append(na("turns/movements.json is missing, so the number of classified movements is unknown"))
    # --- cards
    if doc is None:
        out.append(na("rules/events.json is missing: the rules stage has not run or failed, so no violations are listed"))
        out.append("</section>")
        return "".join(out)
    events = [e for e in doc.get("events", []) if isinstance(e, dict)]
    vd["events"] = len(events)
    out.append(f"<h3>{len(events)} flagged events</h3>"
               "<p class='dim'>Each card shows the evidence still (vehicle box, its path, the line or lane involved), a clip from "
               "3 s before to 3 s after, and the vehicle's plate images. Confidence is the rule's own estimate, not a probability. "
               "Nothing here has been checked against ground truth.</p>")
    out.append("<div class='filters'>Show: " + "".join(
        f"<label><input type='checkbox' class='codebox' value='{c}' checked> {c}</label> " for c in CODES) + "</div>")
    for code in CODES + tuple(sorted({e.get("code") for e in events} - set(CODES), key=str)):
        evs = sorted((e for e in events if e.get("code") == code), key=lambda e: -(num(e.get("confidence"), 0.0)))
        if not evs and code not in CODES:
            continue
        good = [e for e in evs if num(e.get("confidence"), 0.0) >= LOW_CONF]
        low = [e for e in evs if num(e.get("confidence"), 0.0) < LOW_CONF]
        vd["by_code"][code] = {"events": len(evs), "confident": len(good), "needs_a_closer_look": len(low)}
        out.append(f"<div class='codegroup' data-code='{esc(code)}'><h3>{esc(code)} {esc(CODE_TITLES.get(code, ''))}: {len(evs)}</h3>")
        if code == "V4":
            out.append(wrongway_pictures(cache))
        if not evs:
            out.append("<p class='dim'>No events of this kind.</p></div>")
            continue
        out.append("<div class='cards'>" + "".join(event_card(cache, e, index, plates) for e in good) + "</div>")
        if low:
            out.append(f"<details class='lowconf'><summary>Needs a closer look: {len(low)} with confidence below {LOW_CONF}</summary>"
                       "<div class='cards'>" + "".join(event_card(cache, e, index, plates) for e in low) + "</div></details>")
        out.append("</div>")
    vd["list"] = [{"code": e.get("code"), "tid": e.get("tid"), "cls": e.get("cls"), "f": e.get("f"), "t": e.get("t"),
                   "confidence": e.get("confidence"), "description": describe(e),
                   "still": event_media(cache, e, index)[0], "clip": event_media(cache, e, index)[1]} for e in events]
    out.append("</section>")
    return "".join(out)


RULE_NAMES = {"V4": "Wrong-way driving", "V5": "Crossing a solid line", "V12": "Changing lane over a dashed line without an indicator",
              "V13": "Prohibited turn"}


def rule_status_html(cache, vd):
    """Which rules judged which view and which declined, in plain words, from stage_rules.json `rule_status`. A rule that could
    not judge says why (moving camera, no paint lines found, too few vehicles, clip too short...): that is NOT the same as
    "no violations"."""
    st = (cache.json("stage_rules.json", "stage_rules.json") or {})
    cache.missing.pop("stage_rules.json", None)
    status = st.get("rule_status") if isinstance(st, dict) else None
    if not isinstance(status, dict) or not status:
        vd["rule_status"] = None
        return ("<h3>Which rules could judge this video</h3><p class='dim'>Not recorded (stage_rules.json has no rule_status: an "
                "older run). A count of zero below does not tell you whether the rule could look at the road.</p>")
    vd["rule_status"] = status
    rows = []
    for code in ("V4", "V5", "V12", "V13"):
        views = status.get(code) or {}
        for v in sorted(views, key=lambda k: int(k) if str(k).lstrip("-").isdigit() else 0):
            rec = views[v] if isinstance(views[v], dict) else {}
            ran = rec.get("status") == "ran"
            words = ("ran" + (f", {rec.get('events', 0)} flagged" if rec.get("events") is not None else "")) if ran else \
                "did not judge this view: " + str(rec.get("reason") or "no reason recorded")
            rows.append(f"<tr><td>{esc(code)} {esc(RULE_NAMES.get(code, ''))}</td><td>view {esc(v)}</td>"
                        f"<td class='{'st-ok' if ran else 'warn'}'>{esc(words)}</td></tr>")
    n_abst = sum(1 for c in status.values() if isinstance(c, dict) for r in c.values() if isinstance(r, dict) and r.get("status") != "ran")
    head = ("<h3>Which rules could judge this video</h3>"
            + (f"<p class='warn'><b>{n_abst}</b> rule/view combinations did NOT judge (listed below): zero events there means "
               "\"not looked at\", not \"nothing happened\".</p>" if n_abst else
               "<p>Every rule had what it needs in every view.</p>"))
    return head + "<table class='tbl small'><tr><th>Rule</th><th>View</th><th>Result</th></tr>" + "".join(rows) + "</table>"


def wrongway_pictures(cache):
    """The learned traffic-direction picture of each view (rules/wrongway_view<N>.jpg), the audit of the V4 rule: arrows show
    which way most vehicles go in each part of the road, red paths are the vehicles flagged against it."""
    figs = []
    for p in sorted((cache.root / "rules").glob("wrongway_view*.jpg")):
        rel = f"rules/{p.name}"
        t = cache.thumb(rel, f"ww_{p.stem}.jpg", max_w=OVERLAY_THUMB_W)
        if t:
            figs.append(f"<figure><a href='{esc(cache.link(rel))}'><img loading='lazy' src='{esc(t)}' style='max-height:520px;width:auto'></a>"
                        f"<figcaption>{esc(p.stem.replace('wrongway_', ''))}: arrows = direction most vehicles go (learned from the footage), "
                        "x = mixed flow, not judged; red = flagged vehicles.</figcaption></figure>")
    return "<div class='pflex'>" + "".join(figs) + "</div>" if figs else ""


def event_card(cache, ev, index, plates):
    conf = num(ev.get("confidence"), 0.0)
    still, clip = event_media(cache, ev, index)
    key = f"{ev.get('code')}_{ev.get('tid')}_f{ev.get('f')}"
    thumb = cache.thumb(still, f"ev_{key}.jpg", max_w=EVENT_THUMB_W) if still else None
    if clip:
        media = (f"<video controls preload='none' playsinline" + (f" poster='{esc(thumb)}'" if thumb else "")
                 + f"><source src='{esc(cache.link(clip))}' type='video/mp4'></video>"
                 + (f"<a class='alt' href='{esc(cache.link(still))}'>full-size still</a>" if still else ""))
    elif thumb:
        media = f"<a href='{esc(cache.link(still))}'><img loading='lazy' src='{esc(thumb)}'></a>"
    else:
        media = "<p class='na'>no still or clip (the render stage did not make one for this event)</p>"
    return (f"<article class='card' data-code='{esc(ev.get('code'))}' data-conf='{conf:.3f}'>"
            f"<header><span class='badge {esc(ev.get('code'))}'>{esc(ev.get('code'))}</span> "
            f"<b>{esc(ev.get('cls', '?'))} #{esc(ev.get('tid'))}</b> at {esc(clock(ev.get('t')))} "
            f"<span class='dim'>(frame {esc(ev.get('f'))}, view {esc(ev.get('view', '?'))})</span>"
            f"<span class='conf' title='confidence'><i style='width:{max(0, min(1, conf)) * 100:.0f}%'></i></span>"
            f"<span class='confnum'>{conf:.2f}</span></header>"
            f"<div class='media'>{media}</div><p>{esc(describe(ev))}</p>"
            f"{plate_pair(cache, plates, ev.get('tid'))}</article>")


def sharp_gain(rec):
    s = rec.get("sharpness") or {}
    r, f = num(s.get("raw")), num(s.get("final"))
    return f / r if r and f is not None and r > 0 else None


def section_plates(cache, data, plates):
    out = ['<section id="plates"><h2>Plates</h2>']
    if plates is None:
        out.append(na("plates/plates.json is missing: the plates stage has not run or failed"))
        out.append("</section>")
        return "".join(out)
    rows = []
    for tid, rec in plates.items():
        if not isinstance(rec, dict):
            continue
        imgs = rec.get("images") or {}
        stack = rec.get("stack") or {}
        rows.append({"tid": tid, "cls": rec.get("cls"), "width": num(rec.get("source_plate_px")),
                     "stacked": stack.get("frames_stacked"), "n_samples": rec.get("n_samples"),
                     "sharp": rec.get("sharpness") or {}, "gain": sharp_gain(rec), "imgs": imgs,
                     "text": (rec.get("final") or {}).get("text"), "label": (rec.get("ocr_old") or {}).get("label") or "old OCR",
                     "conflict": (rec.get("final") or {}).get("status") == "conflict",
                     "idsw": rec.get("id_switch_suspected"), "rect": (rec.get("rectify") or {}).get("applied"),
                     "deblur": (rec.get("deblur") or {}).get("applied")})
    gains = sorted(r["gain"] for r in rows if r["gain"] is not None)
    clearly = sum(1 for g in gains if g >= SHARPER_RATIO)
    data["plates"] = {"vehicles": len(rows), "with_final_image": sum(1 for r in rows if r["imgs"].get("final")),
                      "sharper_final": clearly, "sharper_ratio": SHARPER_RATIO,
                      "median_gain": gains[len(gains) // 2] if gains else None,
                      "median_source_width": sorted(r["width"] for r in rows if r["width"] is not None)[
                          len([r for r in rows if r["width"] is not None]) // 2] if any(r["width"] is not None for r in rows) else None,
                      "rows": [{"tid": r["tid"], "cls": r["cls"], "source_plate_px": r["width"], "frames_stacked": r["stacked"],
                                "sharpness": r["sharp"], "gain": r["gain"], "old_ocr_text": r["text"]} for r in rows]}
    out.append(f"<p><b>{len(rows)}</b> vehicles have plate samples; for <b>{clearly}</b> of the <b>{len(gains)}</b> with a measurable "
               f"sharpness the final image is clearly sharper than the best single frame (final / raw sharpness at least {SHARPER_RATIO}, "
               "the plates stage's own metric: gradient energy over variance at a fixed plate width).</p>"
               "<p class='dim'><b>raw</b> = the best single recorded frame, untouched. <b>fused</b> = samples registered and stacked on a "
               "finer grid. <b>final</b> = stacked, deblurred and straightened. Text is the plate reader's output (its name is in "
               "the tooltip of each reading): not a verified plate number. <b>conflict</b> = the raw and final images read different "
               "digits (often a track that joined two vehicles). Rows with a reading come first; rows without one are often not "
               "plates at all (sign boards, bus destination boards). Sharpness can rise from noise or halos: look at the pictures.</p>")
    out.append("<div class='filters'><label><input type='checkbox' id='f_sharper'> only final clearly sharper than raw</label> "
               "<label><input type='checkbox' id='f_idsw'> only ID-switch suspected</label> "
               "Sort: <button class='sortb' data-key='width'>source plate width</button> "
               "<button class='sortb' data-key='gain'>sharpness gain</button> <button class='sortb' data-key='tid'>track id</button> "
               "<span id='platecount' class='dim'></span></div>")
    out.append("<table class='tbl' id='platetab'><thead><tr><th>Track</th><th>Plate images, same displayed height: raw | fused | final</th>"
               "<th>Numbers</th></tr></thead><tbody>")
    for r in sorted(rows, key=lambda r: (not r["text"], -(r["width"] or 0))):
        tid = r["tid"]
        cells = []
        for k in ("raw", "fused", "final"):
            rel = r["imgs"].get(k)
            t = cache.thumb(rel or "", f"p_{tid}_{k}.jpg", height=PLATE_THUMB_H) if rel else None
            cells.append("<figure>" + (f"<a href='{esc(cache.link(rel))}'><img loading='lazy' src='{esc(t)}' alt='{k}'></a>"
                                       if t else "<span class='na'>no image</span>") + f"<figcaption>{k}</figcaption></figure>")
        s_ = r["sharp"]
        gain = r["gain"]
        out.append(f"<tr class='prow' data-tid='{esc(tid)}' data-width='{r['width'] if r['width'] is not None else -1}' "
                   f"data-gain='{gain if gain is not None else -1:.4f}' data-sharper='{int(gain is not None and gain >= SHARPER_RATIO)}' "
                   f"data-idsw='{int(bool(r['idsw']))}'><td><b>#{esc(tid)}</b><br>{esc(r['cls'] or '?')}</td>"
                   f"<td><div class='pflex'>{''.join(cells)}</div></td>"
                   f"<td class='nums'>source plate {fmt(r['width'], 0, ' px')} wide<br>{esc(r['stacked'] if r['stacked'] is not None else '?')} "
                   f"of {esc(r['n_samples'] if r['n_samples'] is not None else '?')} frames stacked<br>"
                   f"sharpness raw {fmt(s_.get('raw'), 3)} / fused {fmt(s_.get('fused'), 3)} / final {fmt(s_.get('final'), 3)}"
                   + (f" (x{gain:.2f})" if gain is not None else "") + "<br>"
                   + ("deblurred " if r["deblur"] else "") + ("straightened " if r["rect"] else "")
                   + ("<br><b class='warn'>tracker may have joined two vehicles</b>" if r["idsw"] else "")
                   + (f"<br><span class='ocr' title='{esc(r['label'])}'>{'old OCR, indicative' if str(r['label']).startswith(('OLD', 'old')) else 'OCR (team model)'}: <b>{esc(r['text'])}</b></span>"
                      + (" <b class='warn'>conflict</b>" if r["conflict"] else "") if r["text"] else "<br><span class='dim'>OCR: no reading</span>")
                   + "</td></tr>")
    out.append("</tbody></table></section>")
    return "".join(out)


def section_indicators(cache, data):
    out = ['<section id="indicators"><h2>Turn indicators</h2>']
    doc = cache.json("indicators/summary.json")
    if doc is None:
        out.append(na("indicators/summary.json is missing: the indicators stage has not run or failed"))
        out.append("</section>")
        return "".join(out)
    if doc.get("skipped"):
        out.append(na(str(doc["skipped"])))
        out.append("</section>")
        return "".join(out)
    tracks = doc.get("tracks") or {}
    blink = {t: s for t, s in tracks.items() if s.get("blinking")}
    clear = {t: s for t, s in tracks.items() if s.get("blinking") is False}
    nolamp = {t: s for t, s in tracks.items() if s.get("blinking") is None and "class without indicators" in str(s.get("reason", ""))}
    unk = {t: s for t, s in tracks.items() if s.get("blinking") is None and t not in nolamp}
    data["indicators"] = {"tracks": len(tracks), "blinking": len(blink), "not_blinking": len(clear),
                          "could_not_judge": len(unk), "class_without_indicators": len(nolamp),
                          "facing_prior": doc.get("facing_prior")}
    out.append(f"<p>Of <b>{len(tracks)}</b> tracks: <b>{len(blink) + len(clear)}</b> judged (<b>{len(blink)}</b> blinked, "
               f"<b>{len(clear)}</b> clearly did not), <b>{len(unk)}</b> could not be judged (too far, too small, hidden or too few "
               f"samples), <b>{len(nolamp)}</b> are classes without turn lamps (rickshaw, bicycle and similar). "
               f"Vehicles are seen from the {esc(doc.get('facing_prior', '?'))} in this video. "
               "A blink that is found is reported even when the view is poor; \"not blinking\" is only claimed with a good view.</p>")
    strips = doc.get("strips") or {}
    if blink:
        out.append("<table class='tbl'><tr><th>Track</th><th>Side</th><th>Confidence</th><th>Episodes (s)</th><th>Debug strip</th></tr>")
        for t, s in sorted(blink.items(), key=lambda kv: -(num(kv[1].get("confidence"), 0))):
            rel = s.get("strip") or strips.get(t) or strips.get(str(t))
            th = cache.thumb(rel or "", f"strip_{t}.jpg", max_w=STRIP_THUMB_W) if rel else None
            spans = "; ".join(f"{sp.get('side')} {fmt(sp.get('t0'), 1)}-{fmt(sp.get('t1'), 1)}" for sp in s.get("spans", [])[:6])
            out.append(f"<tr><td>#{esc(t)} {esc(s.get('cls', ''))}</td><td>{esc(s.get('side'))}</td><td>{fmt(s.get('confidence'))}</td>"
                       f"<td>{esc(spans)}</td><td>" + (f"<a href='{esc(cache.link(rel))}'><img loading='lazy' src='{esc(th)}' width='360'></a>"
                                                      if th else "-") + "</td></tr>")
        out.append("</table>")
    extra = [(t, r) for t, r in strips.items() if t not in blink]
    if extra:
        out.append("<h4>Other debug strips</h4><div class='strips'>" + "".join(
            f"<figure><a href='{esc(cache.link(r))}'><img loading='lazy' width='360' src='{esc(cache.thumb(r, f'strip_{t}.jpg', max_w=STRIP_THUMB_W))}'></a>"
            f"<figcaption>track #{esc(t)}: {esc('blinking' if (tracks.get(str(t)) or {}).get('blinking') else 'not blinking' if (tracks.get(str(t)) or {}).get('blinking') is False else 'undetermined')}</figcaption></figure>"
            for t, r in extra if cache.has(r)) + "</div>")
    if doc.get("strip_error"):
        out.append(f"<p class='na'>Strip pictures: {esc(doc['strip_error'])}</p>")
    out.append("</section>")
    return "".join(out)


def section_render(cache, data):
    idx = cache.json("render/index.json", "render/index.json")
    cache.missing.pop("render/index.json", None)
    ann = (idx or {}).get("annotated") or "render/annotated.mp4"
    out = ['<section id="video"><h2>Annotated video</h2>']
    if cache.has(ann):
        data["annotated_video"] = ann
        out.append(f"<video controls preload='none' width='960'><source src='{esc(cache.link(ann))}' type='video/mp4'></video>"
                   "<p class='dim'>Lane lines (red solid, green dashed), markings, vehicle boxes with id and class, turn-indicator badges, "
                   "violations highlighted with their path, and a running count in the header.</p>")
    else:
        out.append(na("render/annotated.mp4 does not exist (the render stage has not run, was limited to events, or failed)"))
    out.append("</section>")
    return "".join(out)


NOT_EVALUATED = [
    "Plate reading accuracy: there are no true plate numbers yet. Text on this page comes from the plate reader named next to it (hover over the text) and was not checked against true numbers; "
    "the new Bangla OCR is not plugged in.",
    "Whether a clearer plate image is really more readable to a person: sharpness is a no-reference number, not a reading test.",
    "Lane line and arrow recall and precision: no hand-labelled lines or arrows exist, so missed or invented lines are not counted.",
    "Solid versus dashed classification accuracy.",
    "Lane purposes: compared with traffic behaviour only (contradiction notes), never with the road authority's intent.",
    "Violation precision and recall: no event has been confirmed or rejected by a person, and violations that were never flagged are not counted.",
    "Turn-indicator detection accuracy: there is no labelled blinking.",
    "Tracker identity switches and split tracks: only the plates stage's rough id-switch check exists.",
    "Camera-motion registration error beyond what is visible in the overlays.",
]


def section_not_evaluated():
    return ("<section id='noeval'><h2>What was NOT evaluated</h2><p>There is no ground truth yet, so none of the following has a measured accuracy:</p><ul>"
            + "".join(f"<li>{esc(t)}</li>" for t in NOT_EVALUATED) + "</ul></section>")


HOW_TO_READ = (
    "<p><b>How to read this page.</b> Everything here was produced automatically from the cache folder next to this page; "
    "every figure comes from a file in it, and where a file is missing the section says <i>not available</i> and why. "
    "Judge with your eyes: open the clips, compare raw and final plate images, look at the overlays. Confidence values are each "
    "rule's own estimate, not probabilities. Coordinates and boxes are in full-resolution picture pixels. "
    "\"Left\" and \"right\" for a vehicle are its own sides unless a text says \"of the picture\".</p>")

CSS = """
:root{--bg:#fafafa;--fg:#1c1c1e;--dim:#6b6b70;--card:#fff;--line:#d8d8de;--accent:#0b63c5;--warn:#b3261e;--ok:#1b7a3a;--soft:#f0f0f4}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#e8e8ea;--dim:#9a9aa2;--card:#1d1d20;--line:#34343a;--accent:#6aa9ff;--warn:#ff8a80;--ok:#6fd08c;--soft:#26262a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1280px;margin:0 auto;padding:16px}h1{font-size:1.5rem;margin:.2em 0}h2{font-size:1.25rem;border-bottom:1px solid var(--line);padding-bottom:.2em;margin-top:2em}
h3{font-size:1.05rem;margin:1.4em 0 .4em}h4{margin:1em 0 .3em}a{color:var(--accent)}nav a{margin-right:1em}nav{position:sticky;top:0;background:var(--bg);padding:.4em 0;border-bottom:1px solid var(--line);z-index:5}
.dim{color:var(--dim)}.na{color:var(--warn);font-style:italic}.warn{color:var(--warn)}
table{border-collapse:collapse;width:100%;margin:.4em 0}.tbl th,.tbl td{border:1px solid var(--line);padding:4px 8px;text-align:left;vertical-align:top}.tbl th{background:var(--soft)}
.tbl.small{width:auto}table.kv th{text-align:left;padding:2px 12px 2px 0;color:var(--dim);font-weight:500}table.kv{width:auto}
.st-ok{color:var(--ok);font-weight:600}.st-failed{color:var(--warn);font-weight:600}.st-skipped,.st-not-run{color:var(--dim)}
pre{white-space:pre-wrap;font-size:12px;background:var(--soft);padding:8px;overflow:auto;max-height:300px}
figure{margin:.5em 0}figure img{max-width:100%;height:auto;border:1px solid var(--line)}figcaption{font-size:13px;color:var(--dim)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}.card header{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.card video,.card .media img{width:100%;height:auto;background:#000;border-radius:4px;display:block}.alt{font-size:13px}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;color:#fff;font-weight:700;font-size:13px}.badge.V5{background:#c2185b}.badge.V12{background:#e65100}.badge.V13{background:#1565c0}.badge.V4{background:#00897b}.badge.V6{background:#6a1b9a}
.conf{display:inline-block;width:60px;height:8px;background:var(--soft);border:1px solid var(--line);border-radius:4px;margin-left:auto}.conf i{display:block;height:100%;background:var(--accent)}.confnum{font-size:13px}
.platepair{display:flex;gap:8px;align-items:flex-end;flex-wrap:wrap}.platepair figure{margin:0}.ocr{font-size:13px;color:var(--dim)}
.filters{margin:.6em 0;display:flex;flex-wrap:wrap;gap:12px;align-items:center}button{font:inherit;padding:2px 10px;cursor:pointer}
.pflex{display:flex;gap:10px;align-items:flex-end;flex-wrap:wrap}.pflex figure{margin:0}.pflex img,.platepair img{height:64px;width:auto;max-width:300px;object-fit:contain;background:var(--soft);border:1px solid var(--line)}img.mk{height:40px;width:auto;max-width:180px;object-fit:contain}#platetab td:first-child{width:70px}.nums{font-size:13px}details.lowconf{margin-top:10px}summary{cursor:pointer}.strips{display:flex;flex-wrap:wrap;gap:10px}
@media (max-width:600px){.cards{grid-template-columns:1fr}main{padding:12px}}
"""

JS = """
(function(){
 function $(s,r){return Array.prototype.slice.call((r||document).querySelectorAll(s));}
 var tb=document.querySelector('#platetab tbody');
 function applyPlates(){if(!tb)return;var a=document.getElementById('f_sharper').checked,b=document.getElementById('f_idsw').checked,n=0;
  $('tr.prow',tb).forEach(function(r){var show=(!a||r.dataset.sharper==='1')&&(!b||r.dataset.idsw==='1');r.style.display=show?'':'none';if(show)n++;});
  var c=document.getElementById('platecount');if(c)c.textContent=n+' shown';}
 if(tb){['f_sharper','f_idsw'].forEach(function(i){document.getElementById(i).addEventListener('change',applyPlates);});
  $('.sortb').forEach(function(btn){btn.addEventListener('click',function(){var k=btn.dataset.key,rows=$('tr.prow',tb);
   rows.sort(function(x,y){return k==='tid'?(+x.dataset.tid)-(+y.dataset.tid):(+y.dataset[k])-(+x.dataset[k]);});
   rows.forEach(function(r){tb.appendChild(r);});});});applyPlates();}
 $('.codebox').forEach(function(cb){cb.addEventListener('change',function(){
  $('.codegroup').forEach(function(g){var box=document.querySelector('.codebox[value="'+g.dataset.code+'"]');g.style.display=(!box||box.checked)?'':'none';});});});
})();
"""


# ============================================================ the stage

def build(root, opts=None):
    """Write report/index.html and report/report.json for the cache at `root`. Returns the roll-up dict."""
    t0 = time.time()
    cache = Cache(root)
    data = {"version": 1, "cache": cache.root.name, "section_errors": {}}
    plates = cache.json("plates/plates.json")
    parts = []

    def safe(name, fn, *a):
        try:
            return fn(*a)
        except Exception as e:             # a broken section must not lose the rest of the page
            data["section_errors"][name] = f"{type(e).__name__}: {e}"
            return f"<section id='{name}'><h2>{esc(name)}</h2>{na(f'could not be built ({type(e).__name__}: {e})')}</section>"

    video = Path(str((cache.json("meta.json") or {}).get("video", ""))).name or cache.root.name
    parts.append(safe("overview", section_overview, cache, data))
    parts.append(safe("video", section_render, cache, data))
    parts.append(safe("marks", section_marks, cache, data))
    parts.append(safe("violations", section_violations, cache, data, plates))
    parts.append(safe("plates", section_plates, cache, data, plates))
    parts.append(safe("indicators", section_indicators, cache, data))
    parts.append(section_not_evaluated())
    data["not_evaluated"] = NOT_EVALUATED
    data["missing"] = dict(cache.missing)
    nav = ("<nav><a href='#overview'>Overview</a><a href='#video'>Video</a><a href='#marks'>Road markings</a>"
           "<a href='#violations'>Violations</a><a href='#plates'>Plates</a><a href='#indicators'>Indicators</a>"
           "<a href='#noeval'>Not evaluated</a></nav>")
    page = ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>Field test report: {esc(video)}</title><style>{CSS}</style></head><body><main>"
            f"<h1>Field test report: {esc(video)}</h1>{HOW_TO_READ}{nav}{''.join(parts)}</main><script>{JS}</script></body></html>")
    (cache.out / "index.html").write_text(page, encoding="utf-8")
    data["seconds"] = round(time.time() - t0, 2)
    data["thumbnails_made"] = cache.n_thumbs
    (cache.out / "report.json").write_text(json.dumps(data, indent=1, default=str) + "\n")
    return data


def run(cache_dir, opts=None):
    """Post stage: build the report; the summary says what was and was not available."""
    data = build(cache_dir, opts)
    out = Path(cache_dir) / "report"
    sections = {"violations": data.get("violations", {}).get("events"), "plates": (data.get("plates") or {}).get("vehicles"),
                "indicators": (data.get("indicators") or {}).get("tracks")}
    return {"index": "report/index.html", "json": "report/report.json", "bytes": (out / "index.html").stat().st_size,
            "events": sections["violations"], "plate_vehicles": sections["plates"], "indicator_tracks": sections["indicators"],
            "thumbnails_made": data["thumbnails_made"], "missing": sorted(data["missing"]),
            "section_errors": data["section_errors"], "seconds": data["seconds"]}
