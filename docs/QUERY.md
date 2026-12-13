# Natural-language query panel (WP3: R-3, R-4, U8, U9, X7)

Report section 3.1.5 and the abstract promise a query panel. This is it, built the way the 499A slides handle long
video: **retrieve, then reason** (VideoRAG), with analytics **computed once and stored** (Spatialyze).

```
question ─► Stage A  parse (rules; optional LLM, validated) ─► structured query ─► ranked 10 s segments
                                                                    (persistent index, no video read)
         ─► Stage B  router (rules)
                      descriptive ─► answer computed from the index rows (the rows are the evidence)
                      causal      ─► frames of the top few segments pulled from stored video ON DEMAND
                                     ─► reason_fn(question, segments) ─► answer that must cite segments
                      anything weak / missing / uncited ─► "insufficient evidence"
```

The page has two modes. **Corridor videos** (the default when the server has their facts) answers questions about the
11 Dec 2026 corridor recordings: see [Corridor mode](#corridor-mode-the-11-dec-corridor-videos) at the end. **Uploaded
videos** is the search described first, over videos analysed on the site.

## Files
| File | Role |
|---|---|
| `surveillance/segment_index.py` | the index: schema, build (per run, per camera, incremental), status, worker hook |
| `surveillance/query.py` | parser, validator, retrieval, descriptive and causal answers, frame pulling, VLM adapters, X7 metrics |
| `surveillance/api_query.py` | router: `/query`, `/api/query`, segments, frames, index rebuild and status |
| `web/query.html`, `query.js`, `query.css` | the page |
| `tests/test_query.py`, `tests/data/queries.jsonl` | 81 tests; synthetic labelled queries for X7 |
| `surveillance/corridor_ask.py`, `surveillance/qwen_chat.py` | corridor mode: plan, compute, look; the Qwen client |
| `surveillance/corridor/ask_facts.py`, `surveillance/corridor/busstop.py` | the stored corridor facts; the bus-stand check |
| `tools/corridor_ask.py` | `index` (laptop), `describe` (server), `ask` (either) |
| `tests/test_corridor_ask.py` | 29 tests on a synthetic corridor; Qwen replaced by a fake |

## The index
Built only from rows the pipeline already wrote: `tracklets`, `violations`, `event_impact`, `runs`, `cameras`
(and `camera_geo` for compass words). It runs no detector and reads no pixels.

* **Window = 10 s**, aligned to multiples of 10 s on the camera wall clock. It equals the evidence clip (5 s + 5 s), is
  about one vehicle pass at Dhaka speeds, gives a VLM 3 frames per segment that cover it, and costs 360 rows per
  camera-hour. Stored in `seg_meta`; changing it needs a rebuild.
* `seg_windows`: per (camera, run, window) counts per class, crossings toward / away from the camera, mean and min
  speed, stopped vehicles, violation codes, traffic-state numbers around the worst event (queue, speed, ...), impact
  score, source-video offsets (`video_t0`, `video_t1`).
* `seg_vehicle`: per vehicle per window a **motion sentence**, e.g. *"red Bus crossed Mirpur Road heading
  southbound at 29 km/h at 17:00:03; flagged wrong-side driving (V4); vehicle #11, also seen at Karwan Bazar"*,
  plus global id, colour, class, direction, codes, plate, clip and snapshot paths.
  A violation whose tracklet falls in the same window is merged into that vehicle's row; otherwise it is its own
  `event` row (e.g. a V1 case with no tracklet).
* `seg_fts`: FTS5 over the sentences (checked: the SQLite here, 3.37, has it). Without FTS5 the search falls back to
  `LIKE`.
* `seg_runs`: what time spans were analysed, so "no video covers that hour" is not reported as "0 buses".
* `build_for_run` is a full idempotent rebuild of the run. `build_for_camera(cid, since=None)` is incremental by row id
  plus the last 20 minutes of data (so late global-id linking and impact scores arrive); with `since` it recomputes from
  that time. Rebuilding twice leaves the index identical (tested).

What the data can and cannot say, because tracking decides the quality:
* A tracklet is one row per vehicle per camera (the line-crossing moment, mean track speed, direction). There are no
  enter / exit times, so "entries / exits" are crossings toward / away from the camera and "stopped" means mean speed
  under 1 m/s or a stationary rule (V1, V3, V7, with its measured dwell). "Stopped 14 s in the bus-stop zone" appears
  only when a rule measured the dwell.
* Colour is estimated from the stored CIELAB body colour. For two-wheelers it is the rider's. It is a soft ranking
  signal in retrieval and a hard filter only in a descriptive count that names a colour (the answer says so).
* Compass words ("northbound") appear only when the camera has a heading in `camera_geo`; otherwise "toward / away
  from the camera".
* Windows exist only where something was seen; absence of a row means no tracked vehicle, not necessarily no vehicle.

## Stage A: the parser
Rule-based, Dhaka time (`Asia/Dhaka`, the same clock as camera start times). Covered: *yesterday, today, last night,
this morning/afternoon/evening, rush hour, weekday names, "on 25 October", ISO dates, "last 10 minutes", "past 2
hours", "an hour ago", "between 5 and 6 pm", "from 17:15 to 18:45", "9:30 am to 10", "at 5:40"* (a point, plus or
minus 2 minutes); the 16 detector classes with local names (CNG, auto-rickshaw, easy-bike, leguna / human hauler,
bhotbhoti, power tiller, rickshaw, van, ...) and ambiguous words ("bike" searches Motorbike and Bicycle and says so);
9 colours; behaviours mapped to rule codes (wrong way V4, speeding V2, no helmet V6, parked V3, blocking V7, bus lane
V9, lane line V5, banned V8, erratic V10, near-collision V11, bus outside stop V1, "any violation") and to motion terms
(stopped, slow, congestion, speed thresholds, toward / away); camera by number, name or location; plate fragments;
vehicle ids. Ambiguity is never silent: "5 and 6" with no am/pm is guessed (1-6 pm, 7-11 am) and listed in `notes`;
an unknown camera is reported, not ignored.

An optional `llm_fn` may re-read the question. Its JSON is **validated field by field**: classes, colours, codes and
behaviours must be in the vocabulary; a camera id must exist **and** be named in the question; a time window must be
plausible (ordered, at most 31 days, within the last 400 days) **and** the question must contain a time cue; a plate
must appear in the question. It can only fill fields the rules left empty; when it disagrees about camera or time the
rules win; it cannot change the router. Everything it dropped is shown (`llm_rejected`).

The operator sees the parse as chips, can edit every field and re-run (the edit is validated the same way, trusting
camera and time because the operator chose them).

## Stage B: routing and answers
The router is rules, with the reasons returned: any causal cue (*why, what caused, what happened, explain, because,
due to, how come*) makes the question causal, because a count does not answer "why"; otherwise descriptive. The
operator can force either.

* **Descriptive**: SQL over `seg_vehicle` with the structured filter; distinct vehicle passes are counted; the
  supporting rows, a breakdown and caveats are returned. Zero is answered as zero only when an analysed run covers the
  window; otherwise the answer is *insufficient evidence*. Partial coverage is stated.
* **Causal**: retrieval in scene mode ranks windows by proximity to the named time, events, stopped vehicles, slow
  traffic and impact score. Segments scoring under 0.30 are not reasoned over. The best 4 get up to 3 frames each,
  read from the camera's source video at the window offsets (JPEG, 640 px). If the raw video is gone the evidence
  clip or snapshot of an event in that window is used; if there is none the answer says the raw video is not
  available. The reasoner's reply must cite retrieved segment ids; an answer that cites none, a reply saying the
  frames do not show it, a crash, or no reasoner at all, all give *insufficient evidence* (with the retrieved segments
  still shown).

## Adapters to the VLM module
`query.make_reason_fn(backend)` and `query.make_llm_fn(backend)` accept anything with the `vlm.py` method
`ask(system, user_text, images, max_tokens=None, schema=None) -> str` (`OpenAIChat`, `AnthropicChat`; `images` is a
list of `(label, jpeg bytes)`). The reasoner prompt tells the model to use only the frames and the listed facts, to
answer `sufficient=false` rather than guess, and to cite segment ids; the reply schema is
`{answer, sufficient, confidence, citations[int], limits}`. The router takes `backend_fn=lambda: resolve_backend(...)`
and asks for the backend per request. Note for privacy: with a cloud backend the frames (which can show plates) leave
the machine. Prefer the local server; `use_llm` for parsing sends only the question text, and is off by default.

## Wiring (the edits left for the FS-A owner)
```python
# server.py, next to the other routers
from . import api_query
app.include_router(api_query.make_router(store, current_user, require, CONTROLLER, ADMIN, data_dir=DATA,
                                         backend_fn=lambda: vlm_mod.resolve_backend(vlm_settings())))
# index.html, sidebar next to Map
<a href="/query" data-route="query"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>Ask</a>
# worker.py, after end_run(...) of a finished run
segment_index.on_run_finished(self.store, run_id)     # never raises; import: from . import segment_index
```
Nothing indexes existing data until `POST /api/query/index/rebuild` (admin) or `segment_index.build_all(store)` runs once.

## X7: grounding metrics
`query.grounding_metrics(ranked, gold, ks)` returns MRR, Recall@k and Hit@k; `query.evaluate_queries(store, cases)`
runs labelled questions through Stage A (rule parser only). `tests/data/queries.jsonl` holds 13 hand-written
questions whose gold sets are predicates over the generator's **ground truth** (not over what the index inferred), in
`tests/test_query.py::build_world` (3 cameras, 2 h, ~330 passes, planted answers). On it: MRR 1.0, Recall@1 0.64,
Recall@3 0.95, Recall@10 0.99. **This is a synthetic world with clean colours and exact tracks: it shows the pipeline
and the metric code work and says nothing about real questions.** A real number needs real footage with labelled
questions (a query log does not exist yet; every question asked through the page is written to the audit log as
`query.ask` so one can be collected).

## Limits
Synthetic evaluation only; index quality is the tracker's quality; colour is approximate; no stop times unless a rule
measured them; the reasoner sees a few frames, not the video; free-form language outside the vocabulary is matched
only as keywords; Bangla questions are not parsed.

## Corridor mode (the 11 Dec corridor videos)

Why: on 13 Dec the live page could answer nothing. Its index is built from `tracklets`, which had no rows on the
server, and the video reasoner was off (`VLM_BACKEND=off`). The corridor videos (docs/CORRIDOR.md) had been analysed
on the laptop but never reached this page. Team decisions (13 Dec): **Qwen plans, code counts**; Qwen describes every
corridor vehicle once; the page opens on the corridor with a switch to uploaded videos; and the bus-stand check
(docs/CORRIDOR.md) can be asked about here.

```
question ─► plan     Qwen (qwen3-vl-plus) fills a small JSON plan, or the rule parser does when Qwen is off/fails;
                     every field checked against the vocabulary, the cameras, the recorded times AND the question
         ─► compute  code runs the plan over ask/facts.json: counts, lists, one vehicle's story, trips, traffic per
                     minute, the bus-stand stops. Every number shown comes from here
         ─► look     "why" and "what does it look like" questions only: Qwen gets <= 8 stored pictures (keyframes,
                     bus-stand evidence, vehicle crops) with the computed facts, and must cite the pictures it used
```

Qwen never sees the videos. A question takes about 0.1 s without Qwen; with Qwen, planning takes a few seconds and a
look up to a minute.

**What is stored** (`tools/corridor_ask.py index` on the laptop, about 70 s, written to `view/ask/`, 27 MB):
`facts.json` holds every corridor vehicle (2,809) with its sightings: the time, the speed averaged over the camera's
view, how long it stood still, the lane (Shewra only, the one camera with all four lanes' paint measured), its crop
and the plate read. It also holds the trips between cameras, the traffic per camera per clock minute, and the 50
bus-stand stops. `frames/` holds a picture every 5 s of each recording (636 pictures). `busstop/` holds one evidence
picture per stop. On the server: `<data>/corridor/view/ask/` (served by `/api/corridor/<file>`, staff only).
Vehicle descriptions are written by Qwen on the server (`tools/corridor_ask.py describe --data <data>`, resumable)
to `<data>/corridor/ask/descriptions.json`, outside `view/`, so the bucket sync never removes them.

**Grounding.** A camera, plate, vehicle number, time or speed in Qwen's plan that the question does not contain is
dropped and listed as "left out of Qwen's plan". Numbers must stand on their own in the question: the 40 in "12:40"
is not a speed. A time outside 12:25–12:47 on 11 Dec gets "Nothing was recorded then" and no count (a zero would be
a guess). A plan the operator edits on the page skips the question check, but not the data checks. Recording gaps
inside the asked time are always stated.

**Look.** The look answer is shown in a separate box, apart from the computed answer. It counts as a finding only
when it cites at least one picture it was shown. Citations to pictures it was not shown are removed; "not enough to
answer" is shown as such. For "why" questions the pictures are the bus-stand evidence from that time first, then
frames spread over the time asked, then one frame from a free-flowing minute for comparison. Appearance searches
("a bus with writing on its side") match words in the stored descriptions; a vehicle ranks higher the more of the
word's kind its description has (text, logo, lettering). A vehicle whose description calls it another kind of vehicle
than the class asked for (Qwen calls 18 of the 107 "buses with writing" covered vans, pickups and so on: the detector's
class can be wrong) comes last, and the answer says how many. Qwen then checks the top four against their crops.

**HTTP** (`surveillance/api_query.py`): `GET /api/query/corridor` (what is stored, example questions, the
vocabulary, whether Qwen is set up) and `POST /api/query/corridor` `{question, use_qwen?, plan?}`, both staff
only. A question is audited as `query.corridor`. Each person may send at most 40 questions to Qwen in 10 minutes;
after that the rule parser still answers. At most 3 questions are answered at once. Qwen settings are the ones the
citation check already uses: `DASHSCOPE_API_KEY`, `QWEN_BASE_URL` and the optional `QWEN_QUERY_MODEL`
(then `QWEN_REVIEW_MODEL`, then qwen3-vl-plus).

**Cost and time**, measured on the server on 13 Dec (qwen3-vl-plus, Singapore price: 1.468 CNY per million input
tokens, 11.743 CNY per million output tokens):

| step | tokens in / out | time | cost |
|---|---|---|---|
| plan (every question with Qwen on) | about 1,135 / 20–45 | 0.9–1.9 s | about 0.002 CNY |
| look ("why": 8 pictures and the facts) | 4,219 / 270 | 6.8 s | about 0.009 CNY |
| descriptions (once; 6 vehicles a call, 2 crops each) | about 1,170 / 695 a call | about 8 s a call | about 0.01 CNY a call |

So a question costs a fraction of a US cent. Describing the whole corridor took about 590 calls over four runs,
599,378 tokens in and 366,565 out: about 5.2 CNY (under US$1), once. 2,786 of the 2,809 vehicles have a
description. 20 have no saved picture. Alibaba's content filter refuses the pictures of 2 every time (HTTP 400
"inappropriate content"), and Qwen leaves 1 out of its reply every time. `describe` sends only vehicles that have
no description yet. `--batch 1` sends one vehicle a call, so a refused picture loses only its own vehicle.

**Limits.** These are the measurements of one 22-minute recording set: colours are estimates, plates are OCR, and
one vehicle number across cameras is re-identification (about 4 links in 5 right between neighbouring cameras).
Lanes are known only at Shewra. A "why" answer is Qwen's reading of a few pictures, and the page says so.

