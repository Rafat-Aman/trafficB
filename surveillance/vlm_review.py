"""Qwen review of flagged events: confirm and cite when sure, otherwise hand the case to the police.

The rule the owner set (docs/fieldtest/GPU_SERVICE.md section 8):
  * Qwen is confident it IS a violation, the plate was read -> the case is confirmed by the system reviewer and
    the citation is issued at once, with a plain-English explanation for the driver;
  * unsure, low confidence, plate not read, or the review itself failed -> the case waits for a police officer;
  * Qwen is confident it is NOT a violation -> still goes to the police, labelled so (advice only: Qwen never
    makes a case disappear);
  * a driver who disputes a citation reaches the police through the existing disputes flow (disputes.py).

What the model sees: the event still, three frames of the clip (before, middle, after), the plate crop when
there is one, and the facts of the case (rule, vehicle class, the detector's details). What it writes: a verdict,
a confidence, a note for the police, and an explanation for the driver. What it never writes: the date, time,
place or plate on the notice. Those come from the record (citation.compose_explanation), and any sentence of the
model's own that carries a digit is dropped, so a guessed time or plate cannot reach a driver. The
explanation may also claim only what the rule's evidence shows (EXPLAIN, guard_explanation): a wrong-way
case never mentions lines, indicators or turns, and a text that does is replaced by a fixed sentence.

Configuration is read from the environment when it is used: DASHSCOPE_API_KEY and QWEN_BASE_URL (an
OpenAI-compatible chat endpoint), QWEN_REVIEW_MODEL, VLM_AUTO_ISSUE_MIN_CONF, VLM_MAX_REVIEWS_PER_JOB,
DEMO_CITATION_RECIPIENT. Without a key or URL no call is made and every case goes to the police with a note.

The result is stored as JSON in violations.vlm (vlm_status 'done', or 'failed' when the review could not be
made). It carries source "qwen_review" so the older case-explanation JSON in the same column is never mistaken
for it.
"""

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request

from . import citation as cit
from . import registry

SOURCE = "qwen_review"
DEFAULT_MODEL = "qwen3-vl-plus"
DEFAULT_MIN_CONF = 0.8
DEFAULT_MAX_REVIEWS = 80
TIMEOUT_S = 60              # one answer is a few hundred tokens; a call that takes longer is a dead endpoint
RETRY_WAIT_S = 1.5          # pause before the one retry after a network error
MAX_SIDE = 1280             # longest side of an image sent to the model, in pixels
MAX_TOKENS = 600
MAX_DETAILS_CHARS = 1200
MAX_NOTE_CHARS = 500
MAX_EXPLANATION_SENTENCES = 4
VERDICTS = ("violation", "not_violation", "unsure")
ROUTES = ("auto_issued", "police", "police_not_violation")
_DEFAULT = object()         # "use the standard shorter-video maker" (tests pass None to skip the video work)

# What each rule means, in the words the model is given. Written to match how the detector decides the case.
RULES = {
    "V4": ("Wrong way: the vehicle is travelling against the majority flow of traffic on its own carriageway, "
           "meaning the direction almost all other vehicles on that side of the road are going. A vehicle on the "
           "other carriageway, or one turning in or out of a side street, is not going the wrong way."),
    "V5": ("Crossing a solid lane line: the vehicle drives over a SOLID (unbroken) painted lane line. Crossing a "
           "dashed line does not count for this rule. Only a solid painted line that you can actually see counts."),
    "V12": ("Changing lane across a dashed line without an indicator: the vehicle moves from one lane into "
            "another over a dashed (broken) painted line without its turn indicator flashing. If you cannot see "
            "whether an indicator is flashing, answer unsure."),
    "V13": ("Prohibited turn: the vehicle makes a turn (left, right or U-turn) that a sign or road marking at "
            "that place forbids. Only a visible sign or marking counts."),
    # Only reached by a helmet test job (gpu_jobs.TEST_RULES). V6 has no EXPLAIN entry on purpose, so a V6 case is
    # never issued automatically: it always goes to police review, with this check's verdict as advice.
    "V6": ("No helmet: someone riding this motorbike, the rider or a pillion passenger, has no helmet on. A cap, "
           "scarf or hood is not a helmet. If you cannot see the riders' heads clearly, answer unsure."),
}


# What a driver's explanation may say for each rule, and what it may never mention. The explanation is printed on
# a legal notice, so it claims only what the rule's own evidence shows: a wrong-way case says nothing of lines,
# indicators or turns, because the case does not show them. `never` is checked against the model's text; a text
# that trips it (or is empty or too long) is replaced by the fixed `template` sentence.
EXPLAIN = {
    "V4": {"may": "travelling against the flow of traffic on its side of the road. Do not mention lines, lane "
                  "markings, indicators, signals, crossings or turns",
           "template": "Your vehicle was travelling against the flow of traffic on its side of the road, "
                       "which is not allowed.",
           "never": r"\b(lanes?|lines?|markings?|paint\w*|indicators?|signal\w*|blink\w*|turn\w*|u-?turn|"
                    r"zebra|cross\w*)\b"},
    "V5": {"may": "crossing a solid painted line. Do not mention indicators, turns, dashed lines or the direction "
                  "of travel",
           "template": "Your vehicle crossed a solid painted line on the road, which is not allowed.",
           "never": r"\b(indicators?|signal\w*|blink\w*|turn\w*|u-?turn|dashed|broken line|wrong way|"
                    r"wrong-way|against the (flow|traffic|direction))\b"},
    "V12": {"may": "changing lane across a dashed line without using an indicator. Do not mention solid lines, "
                   "turns or the direction of travel",
            "template": "Your vehicle changed lane across a dashed line without using its indicator, "
                        "which is not allowed.",
            "never": r"\b(solid|u-?turn|left turn|right turn|turned|turning|wrong way|wrong-way|"
                     r"against the (flow|traffic|direction))\b"},
    "V13": {"may": "making a turn that is not allowed at that place. Do not mention lane changes, dashed or solid "
                   "lines, indicators or the direction of travel",
            "template": "Your vehicle made a turn at a place where that turn is not allowed.",
            "never": r"\b(lanes?|dashed|solid|indicators?|signal\w*|blink\w*|wrong way|wrong-way|"
                     r"against the (flow|traffic|direction))\b"},
}
COMMON_NEVER = (r"\b(speed\w*|kph|km/?h|helmet\w*|park\w*|red light|overtak\w*|licen[cs]e\w*|phone|drunk\w*|"
                r"seat ?belt\w*|fines?|fined|penalt\w*|pay\w*|court)\b")
MAX_EXPLANATION_CHARS = 500


def guard_explanation(code, text):
    """(text for the driver, why it was replaced or ''). Keeps the model's text only when it stays inside what
    the rule's evidence supports; otherwise the fixed one-sentence template for that rule.

    Replaced when: the text is empty, longer than MAX_EXPLANATION_CHARS, or mentions anything the rule does not
    cover (EXPLAIN[code]["never"] and COMMON_NEVER, case-insensitive). A rule with no entry has no safe
    explanation, so the result is '' and the case goes to the police."""
    spec = EXPLAIN.get(code)
    if spec is None:
        return "", f"no explanation can be written for rule {code}"
    text = " ".join(str(text or "").split())
    if not text:
        why = "the reviewer wrote no usable explanation"
    elif len(text) > MAX_EXPLANATION_CHARS:
        why = "the reviewer's explanation was too long"
    else:
        hit = re.search(spec["never"] + "|" + COMMON_NEVER, text, re.I)
        why = f"the reviewer's explanation mentioned '{hit.group(0)}', which {code} does not cover" if hit else ""
    return (spec["template"], why) if why else (text, "")


# ------------------------------------------------------------------ configuration

def model_name():
    return (os.environ.get("QWEN_REVIEW_MODEL") or "").strip() or DEFAULT_MODEL


def _number(name, default, cast):
    try:
        return cast(os.environ.get(name, "").strip())
    except ValueError:
        return default


def min_confidence():
    return _number("VLM_AUTO_ISSUE_MIN_CONF", DEFAULT_MIN_CONF, float)


def max_reviews():
    return _number("VLM_MAX_REVIEWS_PER_JOB", DEFAULT_MAX_REVIEWS, int)


def not_configured():
    """'' when a Qwen call can be made, else a sentence saying what is missing (never the value itself)."""
    missing = [n for n in ("DASHSCOPE_API_KEY", "QWEN_BASE_URL") if not (os.environ.get(n) or "").strip()]
    return ("The AI check is not set up on this site (" + ", ".join(missing) + " not set); "
            "a police officer must review this case.") if missing else ""


# ------------------------------------------------------------------ the model's answer

def _json_object(text):
    """The first JSON object in a reply, or None. Tolerates code fences, <think> blocks and prose around it."""
    t = re.sub(r"<think>.*?</think>", "", str(text or ""), flags=re.S).strip()
    t = re.sub(r"^```[A-Za-z0-9_-]*\s*|\s*```$", "", t).strip()
    decoder, pos = json.JSONDecoder(), t.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(t[pos:])
        except ValueError:
            pos = t.find("{", pos + 1)
            continue
        if isinstance(obj, dict):
            return obj
        pos = t.find("{", pos + 1)
    return None


def _verdict(raw):
    word = re.sub(r"[^a-z]+", "_", str(raw or "").lower()).strip("_")
    if word in ("violation", "violates", "confirmed"):
        return "violation"
    if word in ("not_violation", "no_violation", "not_a_violation", "no_violation_found"):
        return "not_violation"
    return "unsure" if word in ("unsure", "uncertain", "unknown", "cannot_tell", "insufficient") else None


def _confidence(raw):
    """0..1 from a number, a numeric string or a percentage; anything else is 0 (never a guess)."""
    try:
        x = float(str(raw).strip().rstrip("%"))
    except ValueError:
        return 0.0
    if x != x:                      # NaN
        return 0.0
    if x > 1:
        x = x / 100 if x <= 100 else 1.0
    return round(max(0.0, min(1.0, x)), 3)


def plain_sentences(text, limit=MAX_EXPLANATION_SENTENCES):
    """The reviewer's explanation, cleaned for a driver: at most `limit` sentences, and none that carries a digit.

    A digit means a time, date, plate or distance the model made up or copied; the real ones are added from the
    record. The sentences that are left still say what the vehicle did and which rule it broke."""
    flat = " ".join(str(text or "").split())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", flat) if s.strip()]
    return " ".join([s for s in sentences if not re.search(r"\d", s)][:limit])


def parse_reply(text):
    """(verdict, confidence, police_note, driver_explanation, readable) from a model reply.

    An unreadable reply (no JSON object, or no recognisable verdict) gives ("unsure", 0.0, "", "", False). The
    driver explanation is kept only for a violation verdict, and only the sentences plain_sentences allows."""
    obj = _json_object(text)
    verdict = _verdict(obj.get("verdict")) if obj else None
    if verdict is None:
        return "unsure", 0.0, "", "", False
    note = " ".join(str(obj.get("police_note") or "").split())[:MAX_NOTE_CHARS]
    explanation = plain_sentences(obj.get("driver_explanation")) if verdict == "violation" else ""
    return verdict, _confidence(obj.get("confidence")), note, explanation, True


# ------------------------------------------------------------------ the call

def _http_post(url, headers, body, timeout):
    """POST json; returns (status, text). Whatever the network does becomes a status (0 = no answer), so the
    caller has one path. Tests replace this function."""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read().decode("utf-8", "replace")
        except Exception:
            return e.code, ""
    except Exception as e:          # DNS, refused, timeout, TLS: none of them is an answer
        return 0, f"{type(e).__name__}: {e}"


def _scaled_jpeg(img):
    """A BGR image as a base64 JPEG data URL, its long side at most MAX_SIDE; None if it cannot be encoded."""
    import cv2
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        k = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else None


def clip_frames(path, fractions=(0.1, 0.5, 0.9)):
    """Frames from a clip at these fractions of its length (before, middle, after the event). [] if unreadable."""
    import cv2
    out, cap = [], cv2.VideoCapture(str(path))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n < 1:
            return []
        for f in fractions:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(n * f)))
            ok, frame = cap.read()
            if ok and frame is not None:
                out.append(frame)
    finally:
        cap.release()
    return out


def evidence_images(v, data_dir):
    """[(label, data URL)] for a case: the still, three clip frames and the plate crop, whichever exist."""
    import cv2
    found = []
    still = cit.evidence_file(data_dir, v.get("snapshot"))
    img = cv2.imread(str(still)) if still else None
    if img is not None:
        found.append(("the event still chosen by the system", img))
    clip = cit.evidence_file(data_dir, v.get("clip"))
    if clip:
        try:
            frames = clip_frames(clip)
        except Exception:
            frames = []
        for label, frame in zip(("a video frame before the event", "a video frame in the middle of the event",
                                 "a video frame after the event"), frames):
            found.append((label, frame))
    plate = cit.evidence_file(data_dir, v.get("plate_img"))
    img = cv2.imread(str(plate)) if plate else None
    if img is not None:
        found.append(("a close-up of the number plate", img))
    return [(label, url) for label, im in found if (url := _scaled_jpeg(im))]


def _facts(v):
    """The case facts for the prompt. The plate, date, time and place are left out on purpose."""
    details = {k: x for k, x in (v.get("details") or {}).items()
               if isinstance(x, (str, int, float, bool)) or (isinstance(x, list) and len(x) <= 8
                                                            and all(isinstance(i, (str, int, float)) for i in x))}
    return (f"Rule flagged: {v.get('code')}: {RULES.get(v.get('code'), v.get('title') or 'a traffic rule')}\n"
            f"The system's title for it: {v.get('title') or '-'}\n"
            f"Vehicle class: {v.get('cls') or 'unknown'}\n"
            f"Detector details (JSON, may be empty): {json.dumps(details)[:MAX_DETAILS_CHARS]}\n"
            f"The driver explanation may describe ONLY: "
            f"{EXPLAIN.get(v.get('code'), {}).get('may', 'what the rule above says')}.")


PROMPT = """You are a careful traffic-enforcement reviewer in Dhaka, Bangladesh. An automatic system flagged ONE \
vehicle for ONE possible violation. Decide whether the pictures show it.

{facts}

The pictures follow, each introduced by a line saying what it is.

How to judge:
- Look only at the flagged vehicle (the one in the event still, usually marked or centred). Ignore the others.
- Roads in Bangladesh often have little lane discipline. Never infer a lane line, or which way traffic should go, \
from how vehicles happen to behave. Only painted markings, signs and the road's own layout that you can SEE count.
- If the evidence you need is hidden, too small or blurred, answer "unsure". Do not guess.

Answer with ONE JSON object and nothing else (no code fence):
{{"verdict": "violation" or "not_violation" or "unsure", "confidence": a number from 0 to 1 for how sure you are \
of that verdict, "police_note": "one or two sentences for a police officer: what you saw and why you decided so", \
"driver_explanation": "see below"}}

driver_explanation: when the verdict is "violation", 2 to 4 plain English sentences addressed to the owner of the \
vehicle ("Your vehicle ..."). Say only what the vehicle did and which rule it broke, in words anyone understands. \
Do NOT write a date, time, place, plate number, fine or any digit: the system adds those. Otherwise write "".\
"""


def _ask(images, v):
    """(reply text, tokens, error) for one Qwen call, with one retry after a network error."""
    url = os.environ["QWEN_BASE_URL"].strip().rstrip("/") + "/chat/completions"
    content = []
    for i, (label, data_url) in enumerate(images, 1):
        content.append({"type": "text", "text": f"Image {i}: {label}."})
        content.append({"type": "image_url", "image_url": {"url": data_url}})
    content.append({"type": "text", "text": PROMPT.format(facts=_facts(v))})
    body = json.dumps({"model": model_name(), "temperature": 0, "max_tokens": MAX_TOKENS,
                       "messages": [{"role": "user", "content": content}]}).encode()
    headers = {"Authorization": "Bearer " + os.environ["DASHSCOPE_API_KEY"].strip(),
               "Content-Type": "application/json"}
    status, text = _http_post(url, headers, body, TIMEOUT_S)
    if status == 0:
        time.sleep(RETRY_WAIT_S)
        status, text = _http_post(url, headers, body, TIMEOUT_S)
    if status != 200:
        return "", 0, (f"no answer from the AI check service ({text[:120]})" if status == 0
                       else f"the AI check service answered HTTP {status} ({text[:160].strip()})")
    try:
        data = json.loads(text)
        reply = data["choices"][0]["message"]["content"]
        if isinstance(reply, list):
            reply = " ".join(p.get("text", "") for p in reply if isinstance(p, dict))
        use = data.get("usage") or {}
        tokens = int(use.get("total_tokens") or (use.get("prompt_tokens", 0) + use.get("completion_tokens", 0)))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return "", 0, "the AI check service's answer was not a chat completion"
    return reply, tokens, ""


def _blank(model, error="", note=""):
    return {"source": SOURCE, "verdict": "unsure", "confidence": 0.0, "police_note": note,
            "driver_explanation": "", "model": model, "tokens": 0, "latency_s": 0.0, "error": error,
            "reviewed_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def _save(store, vid, review, route=None, reason="", citation_no=""):
    """Write the review (and, once known, where it was routed) into violations.vlm."""
    out = dict(review)
    if route:
        out.update({"route": route, "route_reason": reason, **({"citation_no": citation_no} if citation_no else {})})
    store.set_vlm(vid, "failed" if out.get("error") else "done", out)


def skipped_review(reason):
    """A review that was not made (budget used up): unsure, with the reason where the police will read it."""
    return _blank(model_name(), error=reason, note=reason + " A police officer must review this case.")


def review_case(store, vid, data_dir):
    """Ask Qwen about one case and save the answer. Returns the review dict; never raises.

    {"verdict": "violation"|"not_violation"|"unsure", "confidence": 0..1, "police_note", "driver_explanation",
     "model", "tokens", "latency_s", "error", ...}. On any problem (no key, no evidence, network, unreadable
     reply) the verdict is "unsure", the confidence 0 and `error` says why, so the case goes to the police."""
    model = model_name()
    try:
        v = store.violation(vid)
        if v is None:
            return _blank(model, error="case not found")
        why = not_configured()
        if why:
            review = _blank(model, error=why, note=why)
        else:
            store.set_vlm(vid, "pending")
            images = evidence_images(v, data_dir)
            if not images:
                review = _blank(model, error="no evidence image of this case could be read",
                                note="The AI check could not look at this case: its pictures are missing. "
                                     "A police officer must review it.")
            else:
                t0 = time.time()
                reply, tokens, err = _ask(images, v)
                review = _blank(model, error=err)
                review.update(tokens=tokens, latency_s=round(time.time() - t0, 2), images=len(images))
                if err:
                    review["police_note"] = f"The AI check failed: {err}. A police officer must review this case."
                else:
                    verdict, conf, note, explanation, readable = parse_reply(reply)
                    review.update(verdict=verdict, confidence=conf, police_note=note,
                                  driver_explanation=explanation)
                    if verdict == "violation":
                        review["driver_explanation"], replaced = guard_explanation(v["code"], explanation)
                        if replaced:
                            review["explanation_note"] = replaced + "; the standard sentence was used instead."
                    if not readable:
                        review["error"] = "The AI check's reply could not be read"
                        review["police_note"] = ("The AI check's reply could not be read, so it gave no opinion. "
                                                 "A police officer must review this case.")
        _save(store, vid, review)
        return review
    except Exception as e:
        review = _blank(model, error=f"{type(e).__name__}: {e}"[:300])
        try:
            _save(store, vid, review)
        except Exception:
            pass
        return review


# ------------------------------------------------------------------ routing

def system_reviewer(review=None):
    """The session the system acts as when it confirms and cites a case: a name, no user id."""
    return {"name": f"AI check ({(review or {}).get('model') or model_name()})", "role": "system",
            "address": ""}


def resolve_recipient(store, plate):
    """(driver user id or None, reason). The plate's registered owner if they have an account, else the account
    whose email is DEMO_CITATION_RECIPIENT; None when neither exists (the case is left for the police).
    In demo mode (DEMO_SKIP_PLATE_MATCH=1) the registry is skipped: it is always the test driver."""
    if cit.demo_recipient():
        return cit.demo_recipient_id(store)
    registry.ensure_schema(store)
    owner = registry.by_plate(store, plate)
    if owner:
        user = store.user_by_email(owner.get("email")) if owner.get("email") else None
        if not user and registry.licence_key(owner.get("licence_no")):
            user = store.user_by_licence(registry.licence_key(owner["licence_no"]))
        if user and user.get("active"):
            return user["id"], ""
    demo = (os.environ.get("DEMO_CITATION_RECIPIENT") or "").strip().lower()
    user = store.user_by_email(demo) if demo else None
    if user and user.get("active"):
        return user["id"], ""
    return None, ("No driver account to send the citation to: the plate has no registered owner with an account "
                  "and no demo recipient is set.")


def _why_police(store, v, review, data_dir):
    """'' if the case may be cited without a person, else the sentence the police read."""
    if review.get("error"):
        return review["error"]
    if review.get("verdict") != "violation":
        return "The AI check is not sure this is a violation."
    conf, floor = review.get("confidence") or 0.0, min_confidence()
    if conf < floor:
        return f"The AI check's confidence {conf:.2f} is below the automatic-issue level {floor:.2f}."
    if v["status"] != "pending":
        return f"The case was already decided by a person (it is {v['status']})."
    if not cit.demo_recipient() and (v.get("plate_status") != "read" or not (v.get("plate_text_en") or "").strip()):
        return "The number plate could not be read, so the vehicle cannot be named in a citation."
    if not guard_explanation(v["code"], review.get("driver_explanation"))[0]:
        return f"No safe plain-English explanation can be written for rule {v['code']}."
    blocked = cit.blockers({**v, "status": "confirmed"}, data_dir)
    return " ".join(blocked)


def route_case(store, vid, data_dir, review, delivery=_DEFAULT):
    """Send a reviewed case where it goes. Returns "auto_issued", "police" or "police_not_violation".

    Auto-issue needs: verdict violation, confidence at or above VLM_AUTO_ISSUE_MIN_CONF, plate read, no error,
    a driver explanation, a driver account to receive it, and a case nobody has decided yet. Then the system
    reviewer confirms the case (audited) and the citation is issued with the explanation. Everything else stays
    pending for the police; the route and its reason are saved in violations.vlm. `delivery` makes the driver's
    shorter video (default: the standard maker; None skips it)."""
    try:
        v = store.violation(vid)
        if v is None:
            return "police"
        if review.get("verdict") == "not_violation" and not review.get("error"):
            _save(store, vid, review, "police_not_violation", "AI check: probably not a violation.")
            return "police_not_violation"
        why = _why_police(store, v, review, data_dir)
        recipient = None
        if not why:
            recipient, why = resolve_recipient(store, v.get("plate_text_en"))
        if why:
            _save(store, vid, review, "police", why)
            return "police"
        return _auto_issue(store, v, data_dir, review, recipient, delivery)
    except Exception as e:
        try:
            _save(store, vid, review, "police", f"Automatic issue stopped: {type(e).__name__}: {e}"[:300])
        except Exception:
            pass
        return "police"


def _auto_issue(store, v, data_dir, review, recipient, delivery):
    vid = v["id"]
    user = system_reviewer(review)
    note = f"Confirmed automatically by the AI check (confidence {review['confidence']:.2f}): {review.get('police_note', '')}"
    store.review(vid, "confirmed", note[:600], by=user)
    store.audit(user, "violation.confirmed", "violation", vid, note[:600])
    if delivery is _DEFAULT:
        from .clips import make_delivery_clip as delivery
    try:
        row, _, _ = cit.issue(store, vid, user, data_dir, delivery=delivery, recipient_user_id=recipient,
                              explanation=cit.compose_explanation(
                                  v, guard_explanation(v["code"], review.get("driver_explanation"))[0]))
    except Exception as e:      # the case goes back to the queue rather than sit "confirmed" without a citation
        store.x("UPDATE violations SET status='pending', note='', reviewed_at=NULL, reviewed_by=NULL,"
                " reviewed_by_name='' WHERE id=?", (vid,))
        store.audit(user, "violation.unconfirmed", "violation", vid, f"citation not issued: {e}"[:300])
        _save(store, vid, review, "police", f"The citation could not be issued automatically: {e}"[:300])
        return "police"
    _save(store, vid, review, "auto_issued", "AI check confident; citation issued automatically.", row["citation_no"])
    return "auto_issued"


# ------------------------------------------------------------------ one job's cases

def review_job(store, case_ids, data_dir, progress=None, delivery=_DEFAULT):
    """Review and route every case of an analysis job. Returns counts: auto_issued, police,
    police_not_violation, plus reviewed (cases sent for review), over_budget and skipped (already decided).

    At most VLM_MAX_REVIEWS_PER_JOB cases are sent to Qwen; the rest go to the police unreviewed, with a note.
    `progress`, when given, is called with a short text like "Qwen review 3/12". Never raises on one bad case."""
    counts = {"auto_issued": 0, "police": 0, "police_not_violation": 0, "reviewed": 0, "over_budget": 0,
              "skipped": 0, "total": len(case_ids)}
    budget = max_reviews()
    for i, vid in enumerate(case_ids, 1):
        if progress:
            try:
                progress(f"AI check {i}/{len(case_ids)}")
            except Exception:
                pass
        try:
            v = store.violation(vid)
            if v is None or v["status"] != "pending" or v.get("citation_no"):
                counts["skipped"] += 1
                continue
            if counts["reviewed"] >= budget:
                review = skipped_review(f"This job's limit of {budget} AI checks was used up.")
                _save(store, vid, review)
                counts["over_budget"] += 1
            else:
                review = review_case(store, vid, data_dir)
                counts["reviewed"] += 1
            counts[route_case(store, vid, data_dir, review, delivery)] += 1
        except Exception:
            counts["police"] += 1
    return counts
