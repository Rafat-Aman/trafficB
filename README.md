# Dhaka Traffic Surveillance

NSU CSE499 capstone (Group 05). The system finds traffic violations on Dhaka roads in recorded video (phones, CCTV and
NVR exports) and in live phone cameras. It reads number plates, and puts every case in front of a person before a
citation goes out. A web dashboard covers camera setup, evidence review, citations, disputes, fines and statistics. The
repository also holds the research tools behind the report: a field test on 8K footbridge footage, a three-camera
corridor with cross-camera vehicle re-identification, and an evaluation harness.

The hosted site is **https://trafficbd.me**. Anyone can open it; only signed-in staff see data.

## What's where

| Area | In the app | Code | Read more |
|---|---|---|---|
| Violation rules and evidence | Cameras, Review | `violations/`, `surveillance/pipeline.py` | [Accuracy](#accuracy-how-wrong-tickets-are-avoided) |
| Camera zones, automatic calibration | Cameras → Add camera | `surveillance/autozone.py`, `surveillance/camera_motion.py` | [Set up a camera](#set-up-a-new-camera-once-per-camera-position) |
| Number plates, helmets | Review | `surveillance/anpr.py`, `models/` | [models/README.md](models/README.md), [docs/OCR_V5.md](docs/OCR_V5.md), [docs/LABELLING.md](docs/LABELLING.md) |
| Accounts, sign-in, roles, audit log | Accounts (admin) | `surveillance/auth.py`, `webauth.py`, `access_policy.py`, `google_signin.py` | [Accounts](#accounts-who-can-see-what) |
| Citations, disputes, driver portal | Review, Disputes, `/portal` | `surveillance/citation.py`, `disputes.py` | [Disputes](#disputes) |
| Fines, owner registry, online payment, invoices | Fines & payments (admin), `/portal` | `surveillance/payments.py`, `registry.py`, `invoice.py`, `mailer.py` | [docs/PAYMENTS.md](docs/PAYMENTS.md) |
| GPU analysis service (Runpod) | Dashboard uploads | `surveillance/gpu_jobs.py`, `serverless/` | [GPU service](#gpu-analysis-service), [docs/fieldtest/GPU_SERVICE.md](docs/fieldtest/GPU_SERVICE.md) |
| Case review by a vision-language model | Review → Explain, automatic review | `surveillance/vlm*.py`, `screening.py` | [Vision-language model](#reviewing-cases-with-a-vision-language-model), [docs/VLM.md](docs/VLM.md) |
| Vehicle journeys across cameras | Corridor 3D → Journeys; Cameras → Vehicles across these cameras | `surveillance/reid.py`, `link.py`, `embed.py` | [Same vehicle on another camera](#the-same-vehicle-on-another-camera), [docs/TOPOLOGY.md](docs/TOPOLOGY.md) |
| Passed vehicles (every vehicle, not only violators; the corridor's and field tests' too) | Passed vehicles | `surveillance/passed.py`, `passed_import.py`, `lookalike.py`, `tools/passed_import.py` | [docs/VEHICLES.md](docs/VEHICLES.md) |
| Natural-language questions | Ask the cameras (`/query`) | `surveillance/query.py`, `api_query.py` | [docs/QUERY.md](docs/QUERY.md) |
| Camera map: placement, links between cameras, map settings | Cameras → Map, placement & links (`/map`) | `surveillance/api_map.py`, `geo.py`, `topology.py` | [docs/TOPOLOGY.md](docs/TOPOLOGY.md) |
| Dashboard charts (corridor, enforcement, time, system) | Dashboard | `surveillance/api_dashboard.py`, `web/viz.js`, `web/dashcharts.js` | [Dashboard](#dashboard) |
| 3D city and signal optimiser | 3D city (`/city`) | `surveillance/api_optimize.py`, `surveillance/optimize/` | [docs/OPTIMIZE.md](docs/OPTIMIZE.md) |
| Storage, retention, ingest queue | Storage (`/storage`) | `surveillance/storage_mgr.py`, `ingest.py` | [docs/STORAGE.md](docs/STORAGE.md), [docs/CAPACITY.md](docs/CAPACITY.md) |
| Landing map | Dashboard, top | `web/landing.js` | [Landing map](#landing-map) |
| Corridor 3D (Kuril → Shewra → Kurmitola) | Corridor 3D (`/corridor`) | `surveillance/corridor/`, `tools/corridor.py` | [docs/CORRIDOR.md](docs/CORRIDOR.md), [docs/REID_DHAKA.md](docs/REID_DHAKA.md) |
| 3D vehicle models (review page) | `/static/fleet.html`, not in the menu | `web/vehicle3d.js`, `web/fleet.js` | [Corridor 3D](#corridor-3d-and-dhaka-re-id) |
| Field test on 8K footbridge footage | none (command line, GPU) | `surveillance/fieldtest/`, `tools/field_test.py` | [docs/FIELDTEST.md](docs/FIELDTEST.md) |
| Evaluation for the report | none (command line) | `tools/evaluate.py`, `tools/bench_accuracy.py` | [docs/EVALUATION.md](docs/EVALUATION.md), [REPORT_RESULTS.md](REPORT_RESULTS.md) |
| Hosting and deployment | none | `deploy/` | [Hosting](#hosting-and-deployment), [deploy/README.md](deploy/README.md) |
| Progress against the 499A plan | none | none | [SUPERVISION.md](SUPERVISION.md) |

## Violations

| Code | Violation | Needs |
|---|---|---|
| V1 | Bus stopped anywhere but a bus stop just after an intersection (loading on a straight road) | road zone (+ intersections, bus stops) |
| V2 | Over the speed limit: 60 km/h on city roads, 80 km/h on highways and expressways | road zone with real size |
| V3 | Waiting or parked at a no-parking kerb in peak hours or heavy traffic (ride-share bikes, CNG stands) | no-parking kerb strips |
| V4 | Wrong-side driving | one-way road zone |
| V5 | Crossing a solid lane line | solid lane lines drawn |
| V6 | Motorbike rider or pillion without a helmet | included (`models/helmet_cls.pt`) |
| V7 | Blocking a running lane: any other vehicle standing mid-road while traffic goes round it | road zone |
| V8 | Vehicle banned on this road (rickshaw on a main road, CNG on a flyover, ...) | banned classes per zone |
| V9 | Non-bus vehicle driving along a bus lane (crossing it to turn or reach the kerb is fine) | bus lane drawn (optional hours) |
| V10 | Unsafe or erratic manoeuvre: abrupt swerve at speed. A *candidate* for the vision-language model, never cited on its own | road zone |
| V11 | Near-collision or collision: fast closing plus hard braking, or contact then both vehicles stationary. A *candidate* for the vision-language model, never cited on its own | road zone |
| V12 | Lane change across a dashed line without an indicator | field-test pipeline (painted lines learned from the video) |
| V13 | Prohibited turn: turning out of a lane painted straight-ahead | field-test pipeline |

V12 and V13 run in the field-test pipeline (`surveillance/fieldtest/`), which the GPU service uses. Every case also
gets an attempt at **reading the number plate** (Bangla, BRTA layout); see [Helmets and number
plates](#helmets-v6-and-number-plates).

## Run it on a laptop

```bash
./start.sh                          # first run creates .venv and installs requirements.txt
.venv/bin/python app.py --port 8080 # the same, on another port (--host 0.0.0.0 is the default)
```

Open **http://localhost:8000**. The terminal also prints an address for opening the dashboard from a phone on the same
Wi-Fi. On a laptop every sign-in method is on, and video is analysed on the machine itself.

- **NVIDIA GTX 1650 (and other GTX 16xx cards):** set `DETECTOR_FP32=1`. On these cards the detector's half-precision
  mode returns no detections at all and runs about 4× slower.
- **Analysis on a rented GPU instead:** `ANALYSIS_BACKEND=runpod` with the Runpod settings; see [GPU analysis
  service](#gpu-analysis-service).

## Set up a new camera (once per camera position)

1. **Cameras → Add camera**
   - Choose **Automatic** zones (learned from the traffic, see below) or **Manual** (draw them, step 2).
   - *Recorded video*: give the file path (fastest for large files) or upload it (mp4, mov, mkv, avi, ts, webm, ogv,
     mpg, wmv, 3gp). The recording time is read from the file name (`VID_20260922_173600.mp4`, NVR exports) or the
     metadata; check it against the clock shown in the video.
   - *Phone camera (Wi-Fi)*: Android **IP Webcam** → `http://PHONE-IP:8080/video`, **DroidCam** →
     `http://PHONE-IP:4747/video`, or any `rtsp://` app. Use *Test connection*.
   - *iPhone / Mac camera*: Continuity Camera appears as a camera device; use *Find cameras*.
2. **Zone editor** (opens automatically):
   - **Road zone**: click the 4 corners of a rectangle on each carriageway you can measure, and type its real width and
     length (measure on site, or with Google Maps' *Measure distance*). In the **top-down view check**, lane lines must
     come out straight and parallel; if they don't, move a corner.
   - Set the **allowed direction** (after a first run the editor suggests it from the traffic), the **road type**
     (city / highway / expressway, which sets the speed limit), any lower local limit, and **banned classes**.
   - Add **no-parking kerb** strips (select a road zone → *+ Left edge* / *+ Right edge*; 3 m wide by default).
   - Mark **intersections**, then **bus stops** just after them in the direction of traffic. A bus stop more than
     120 m after an intersection is shown in red and does not count. Tick *officially approved mid-block bus bay* to
     accept one anyway.
   - Mark **signal queue areas**, **legal parking** and **U-turn openings**, and draw **solid lane lines** if they are
     painted.
   - The cyan line in each zone shows where measurement becomes reliable (see [Accuracy](#accuracy-how-wrong-tickets-are-avoided)).
     If less than 20 m of a zone is reliable, extend the zone toward the camera.
   - **Save**. Every save is a new version, so each case records which zones produced it.
3. **Analyse video** / **Start live**. Violations appear on the dashboard as they happen.
4. **Review**: confirm (`C`) or reject (`R`) each case from its snapshot, close-up and 10 s clip. **Notice** prints a
   violation notice for a confirmed case (Print → Save as PDF).

### Automatic zones

With **Automatic**, the camera watches traffic for 1.5-7 minutes (a short recording: all of it), then:

- finds the road direction, each carriageway and its direction of travel, the lanes, kerbs (marked no-parking),
  junctions, U-turn openings, signal queues, and bus stops (only just after a junction);
- calibrates the camera without measuring: the lens from vertical lines (poles, buildings), the height from vehicle
  sizes. Speeds come out within about ±8-9%, so automatic zones flag speeding only above a wider margin (e.g. 67 km/h in
  a 60 zone);
- saves the zones as a new version and starts analysing.

The camera page shows what was found. **Learn again automatically**, or adjust anything in the zone editor (typing a
zone's real width and length turns it into a measured zone with the normal speed margin). Legal facts cannot be seen in
video: banned classes, legal parking bays, approved bus bays and lower local limits must be set by hand.

### When the camera moves

Poles sway, cameras get knocked or re-aimed, and handheld footage drifts. The system keeps the frame the zones were
drawn on and follows the view against it: optical flow on background points every frame, plus a direct feature match
to that frame at least once a second (vehicles masked out). Positions are mapped back onto the zones, so speeds, stops
and directions stay correct.

- **Camera moved: zones re-aligned**: corrected automatically (tested on a handheld clip drifting 190 px).
- **View changed: enforcement paused**: the zones have left the picture or the view cannot be matched. No violation is
  judged until it matches again.
- **View not verified**: the picture could not be matched for a moment (night, rain, glare). The camera was steady
  before, so enforcement continues.

### Recorded video vs live

| | Recorded video | Live camera |
|---|---|---|
| Frames | every frame, none skipped, so the result is complete | always the newest frame, so it stays real time |
| Detector | 960 px (more far and small vehicles) | 640 px |
| Clock | recording start + video time | the machine's clock |
| If the stream drops | n/a | shows *Reconnecting* and reconnects automatically |

All rules work on timestamps, so dropped live frames do not change the results (there is a test for this). If a live
camera runs below 6 FPS, the speed rule pauses and the dashboard says so.

## Accuracy: how wrong tickets are avoided

- **Human review.** Nothing becomes a notice without a person's confirmation; the one exception is the GPU service's
  automatic review, described [below](#reviewing-cases-with-a-vision-language-model). Rejections are counted, so each
  rule's precision shows under Statistics.
- **Measurement reliability gate.** Far from the camera one detector pixel covers more than half a metre of road, so
  box jitter looks like movement. Positions there are not used for speed, direction or stopping.
- **Speed (V2).** Flagged only above the limit + max(3 km/h, 5%) (63 / 84 km/h), sustained for 1 s, *and* with the
  average speed through the zone also over.
- **Stopping (V1 / V3 / V7).** A red-light queue or a jam is never a violation. A stand counts only when at least 3
  cars, buses or CNGs actually **drove past** the stopped vehicle (nobody passes in a jam; motorbikes filtering through
  a queue do not count). For V1 / V7 it must also be at the **head of its queue**, and its position must be measurable.
  Thresholds: bus 10 s (V1), kerb 20 s (V3), running lane 20 s (V7), editable per camera. Intersections and signal
  queue areas are exempt; V3 applies in peak hours and whenever traffic is heavy (15+ vehicles in the zone on average).
  A stopped vehicle that gets a new tracker ID keeps its timer, even if its class flips between look-alikes.
- **Evidence for stops.** A photo 2 s after the vehicle stopped, the scene when it is reported, a close-up, a 10 s clip,
  the plate, and a timeline (stopped → vehicles passed → reported).
- **Wrong side (V4).** At least 8 m of fairly straight travel against the allowed direction; U-turn openings and
  intersections are exempt.
- **Solid lines (V5).** Clearly on one side of the line, then clearly on the other. Straddling is not a crossing.
- **Banned vehicles (V8).** The class must be at least 75% consistent across frames (CNG, Easybike and Leguna look
  alike).

No system is 100% accurate. Speed accuracy depends directly on the zone measurements you enter, and the reliable part
of a zone depends on camera height and resolution. Measured accuracy against ground truth comes from
`tools/bench_accuracy.py` (a simulated camera with known motion) and `tools/evaluate.py` ([docs/EVALUATION.md](docs/EVALUATION.md)).

## Helmets (V6) and number plates

Both run on full-resolution crops, so recorded videos are analysed at full resolution by default (camera setting
*Analysis resolution*). Model sources, licences and evaluations are in [models/README.md](models/README.md).

**Helmets (V6).** A classifier looks at each moving motorbike 4 times a second and decides once per motorbike, when it
leaves the view: 4 confident bare-head sightings, making up at least 3/4 of its confident sightings. Only motorbikes
coming toward the camera on the road zone itself are judged (from behind, the pillion hides the driver). Sightings are
skipped when the bike is parked, too far away (box under 100 px), or right behind another bike. Public helmet data did
not transfer to a Dhaka overpass camera, so the classifier was also trained on 1,232 motorbikes from this camera. On
held-out Dhaka riders it flagged 0 of 155 helmeted riders but caught only 3 of 11 bare-headed ones per frame: **V6 is
precise but misses most cases.** More labelled Dhaka data is the way to raise that ([training/README.md](training/README.md)).

**Number plates.** For every case, the vehicle's best full-resolution crops are read in the background: plate detector
→ Bangla character detector → BRTA layout (city, class letter, 2 + 4 digits) → a vote across frames. A number is shown
only if 3 frames agree on all 6 digits with high confidence on plates at least 110 px wide. On 167 held-out plates this
gave **0 wrong numbers** while reading 60-75%. Otherwise the case says **"Not readable in the video"** and shows the
best plate image. City and class letter are suggestions to check against the image. The plate reader used by the field
test and the GPU service is the team's v4 model; v5 is being trained ([docs/OCR_V5.md](docs/OCR_V5.md)) from plates
labelled on [a private page](docs/LABELLING.md). To read plates at all, a camera should see 1-2 lanes so that plates
are at least 120 px wide.

## Accounts: who can see what

| Role | Sees | Does |
|---|---|---|
| **Driver** | Only violations against vehicles registered to them, on `/portal` | Views the evidence, pays a fine, files a dispute, claims a plate |
| **Police** (role `controller`) | Review queue, disputes, cameras, statistics, vehicle journeys, the 3D pages | Confirms or rejects cases, decides disputes, prints notices |
| **Administrator** | Everything | Cameras, zones, accounts, the vehicle registry, fines and payments, the activity log |

**Every page opens signed out** as an empty shell, and signing in is a popup on any page (`web/authgate.js`); an old
`/login` link opens the popup. A visitor's dashboard shows the public map and, beside and below it, a **blurred
sample of the control room made of invented data** (`web/preview.js`: "DEMO-XX" plates, "Sample camera" names, no
request to the server) under a sign-in card; the sample is `aria-hidden`, `inert` and has no links or buttons. Every `/api/` route except sign-in and a short public list answers 401 to a visitor
([Security](#security)). The driver portal is a **separate page**, not a filtered dashboard, so there is no state in
which the wrong thing can be shown to the wrong person.

### Signing in

`LOGIN_METHODS` turns sign-in methods on and off: any of `password`, `otp`, `google` (unset: all three, as on a
laptop).

- **Staff**: username and password, or Google.
- **Google** (`GOOGLE_CLIENT_ID`): the server checks Google's signed ID token itself and keeps only the account id,
  email and name. The hosted site is **invite-only**: Google is the only method, and `SITE_ADMIN_EMAILS`,
  `SITE_POLICE_EMAILS` and `SITE_DRIVER_EMAILS` (`*` = any Google account) decide who may sign in and with which
  role. These lists live in the server's private settings file, never in the repository. On top of them an
  administrator can **invite** traffic police and drivers by Google address from **Accounts → People** (no username,
  no password); invitations are kept in the database, every change is in the activity log, and the server's lists
  always win: an address they name cannot be invited, changed or removed from the page. Removing an invitation
  disables the account and signs it out.
- **Drivers without Google**: their driving licence number plus a one-time code sent to the mobile registered against
  it. A licence number is printed on a card and handed around, so on its own it must not open anyone's record: the
  code is what authenticates. Both paths are rate limited, and the reply to a code request is word-for-word identical
  whether or not the licence exists (pinned in `tests/test_auth.py`). No SMS gateway is wired up: by default the code
  goes to the server log (`OTP_DELIVERY=log`). `OTP_DELIVERY=echo` also returns it to the page, for demonstrations
  only; it warns about itself every time.

**First run.** A database with no accounts gets an administrator whose random password is printed to the console once
(set `ADMIN_USER` / `ADMIN_PASSWORD` to choose them). Changing the password from the dashboard ends every session on
that account.

**Registering a vehicle to a driver.** A driver sees cases only for plates **verified** as theirs: an administrator
links a plate to a licence under **Accounts → Vehicles** (standing in for a registry import), or a driver claims a plate,
which shows nothing until an administrator verifies it. The owner registry can also list a driver's email against a
plate ([docs/PAYMENTS.md](docs/PAYMENTS.md)).

**Who decided what.** Every confirm, reject, registration, verification, dispute decision and sign-in goes to an
activity log with the person's name (**Accounts → Activity**). The name is stored with the account id and survives the
account being closed.

Sessions and rate limits live in the process and in SQLite, which suits the single server the site runs on. Behind
several app servers the rate limiter would have to move to a shared store.

### Disputes

A driver can dispute an issued citation once, within `DISPUTE_WINDOW_DAYS` of issue (default 30). The reasoning model
gives an advisory second look at the evidence against the driver's statement; it orders the queue but **never
decides**. A police officer or administrator upholds the citation or accepts the dispute (which withdraws it), and the
driver sees the reason. The driver's statement is treated as untrusted input to the model (`surveillance/disputes.py`
explains the guards).

### Dashboard

Signed in, the dashboard opens with the landing map and, beside it, four headline numbers, each with a small chart
(vehicles tracked, median speed between the footbridges, cases waiting for review, plates read). Below the latest case
and its trail come the charts, from one staff-only answer (`GET /api/dashboard`, counts only, no plates):

* **Corridor:** vehicles per minute at each camera, how many cameras saw each vehicle, plates read at each camera,
  journey times and speeds between neighbouring footbridges (median and the 60 km/h limit marked), classes, speed by
  class.
* **Enforcement:** cases by status (waiting, issued by the AI, confirmed by police, rejected, disputed, withdrawn,
  paid), by rule, time to a decision, cases per day for 30 days, the AI review's routing, dispute outcomes.
* **Time:** cases by hour of day, and by weekday (Saturday to Friday) and hour.
* **System:** GPU jobs by state, when the database was last copied and the data last backed up, disk use, accounts by
  role.

The charts are hand-written SVG (`web/viz.js`, no library): the site's green accent and greys, values labelled on the
marks, a table view on every card, light and dark themes, and a short note instead of a big 0 when there is no data
yet. The live road speed of a running camera is on the *Live cameras* tab.

### Landing map

The dashboard opens with a map of Dhaka. The places where cameras are working (for the demo, the three footbridge
cameras on New Airport Road, which recorded at the same time on 11 Dec 2026) are highlighted, and everything else is
greyed out. Tapping a camera shows its recorded clip in place of a live feed and offers **Enter the 3D road**. The map
and camera places are public (`/api/landing/sites` holds positions and recording times only); the clip and the 3D page
need a staff sign-in. The public map uses OpenStreetMap. It uses Google Maps only when `LANDING_GOOGLE_MAP_LOADS` is
set above 0 (a monthly cap counted by the server, falling back to OpenStreetMap beyond it), which should be done only
after the browser key is restricted to the site.

## The same vehicle on another camera

Each camera's tracker numbers vehicles independently. The linker gives them one identity, so a journey across the
city is a query rather than a pile of per-camera logs. It lives on the **Cameras** page (*Vehicles across these
cameras*) where the server analyses video itself; the corridor's own journeys are the 3D page's **Journeys** panel.

1. **Cameras → Add camera views**: pick every video of the same junction or road at once. Each becomes a camera; they
   are analysed one after another and matched at the end. Recording times come from the file names where possible,
   which puts the cameras on one clock.
2. When the last one finishes, matching runs by itself; **Match vehicles across cameras** re-runs it after adding
   footage. Click a vehicle for its journey: every camera it passed, in order, with the time between them.

**How a vehicle is recognised.** Every pass becomes a *tracklet*: when and where it crossed the zone's reference line
(metres across the carriageway, seconds on the wall clock), its speed, width, class, a colour signature and an
appearance vector. Matching happens in metres on the road plane, the same physics at every camera:

| Evidence | Where it comes from |
|---|---|
| Class must be **identical** | majority vote over the track; never Car↔Pickup or Motorbike↔Bicycle |
| Transit time = gap ÷ speed | the gap between cameras is **learned from the traffic**, not measured |
| Lateral position maps linearly | learned per route, mirrored when cameras face opposite ways |
| Speed and width agree | the same homography used for speed |
| Colour | HSV histogram + CIELAB of the body, or of the rider's clothing on a two-wheeler |
| Appearance vector | the team's ReID model (ResNet50-IBN-a, CityFlowV2 weights; [research/cityflow/README.md](research/cityflow/README.md)) in a background thread, with MobileNetV3 features as the fallback (`surveillance/embed.py`) |

Each cue becomes a log-likelihood ratio **fitted from the confident matches themselves**, and a cue that fails to
separate is switched off. The assignment is one-to-one, and leaving a vehicle unmatched has a cost, because most
traffic never reaches the next camera and forcing pairs invents journeys. Four safeguards exist because the matcher
failed these cases in testing: a flow is never taken in both directions; routes are ranked by how much traffic a fixed
distance explains; a route must beat a fixed delay; and a class is refused outright when no appearance cue separates
it and its vehicles arrive closer together than the timing can resolve.

| Synthetic traffic, known pairs (`tests/test_reid.py`) | Linked | Precision | Recall |
|---|---:|---:|---:|
| Mixed classes, 1.2 s headway | 99 | 99.3% | 98.7% |
| All CNGs, 1.2 s headway | 91 | 99.3% | 90.0% |
| All CNGs, dense 0.5 s | 78 | 95.3% | 74.3% |
| Identical fleet, no appearance vector | 0 | — | *refuses* |

Recall falls before precision does, which is the intended trade: an unlinked vehicle is a gap, a wrongly linked one is
a false journey attached to a plate. **This matcher is measured on synthetic traffic only.** The separate corridor
pipeline ([below](#corridor-3d-and-dhaka-re-id)) was measured on real three-camera footage against number plates.
`tools/reid_eval.py` measures how well the appearance cues separate vehicles on a given clip.

## Reviewing cases with a vision-language model

The rules decide **whether** a rule was broken. A vision-language model (VLM) is used to describe the scene and judge
whether the photographs back the finding up. It never detects anything: detection, tracking, speed and the rule
decision are given to it as facts.

- **Explain** (Review, on demand): a 2B model screens the case and an 8B model reasons on the cases it escalates, both
  run locally with llama.cpp (`./tools/setup_vlm.sh cascade`, then `./tools/vlm_server.sh --tier screen`; the dashboard
  starts the 8B when needed). Cloud backends can do the reasoning instead (`VLM_BACKEND=cloud` with `ANTHROPIC_API_KEY`,
  or `OPENAI_API_KEY` + `OPENAI_BASE_URL`). The answer is split into before / event / after / probable cause, with a
  verdict on the evidence: *supports*, *contradicts* or **not enough evidence**. An unparsable or unsupported answer
  always degrades to "not enough evidence", never to agreement. Design, models and measurements: [docs/VLM.md](docs/VLM.md).
- **Automatic review on the GPU service** (`surveillance/vlm_review.py`, a Qwen model through an OpenAI-compatible
  API: `DASHSCOPE_API_KEY`, `QWEN_BASE_URL`, `QWEN_REVIEW_MODEL`): a case is confirmed and cited automatically **only**
  when the model is confident it is a violation (`VLM_AUTO_ISSUE_MIN_CONF`) **and** the plate was read. Everything else
  goes to the police, and the model can never make a case disappear. Dates, times, places and plates on a notice come
  from the record, never from the model's text.

`tools/vlm_probe.py` checks that the model declines cases whose photographs cannot support the finding (the local 3B
model failed this at first; the prompt and an overrule guard fixed it). The small local models' verdicts are noisy:
use their narrative, treat their verdict as a prompt to look again, and use a cloud model for anything quoted in the
report. None of this output is evidence.

## GPU analysis service

The hosted site's server never analyses video itself (`ANALYSIS_BACKEND=runpod`). An administrator uploads a video;
the site sends a Runpod Serverless job to a GPU worker (`serverless/`), which fetches the code bundle, models and video
from the site over **HMAC-signed, expiring links** (`GPU_LINK_SECRET`), runs the field-test pipeline and uploads a
results archive back. The site imports each flagged event as a case and hands it to the automatic review. Raw videos
and run files are deleted `UPLOAD_TTL_DAYS` after last use (default 3); the evidence kept for cases stays. Settings:
`RUNPOD_API_KEY`, `RUNPOD_ENDPOINT_ID`, `GPU_LINK_SECRET`, `PUBLIC_BASE_URL`, plus `GPU_RULES`. The contract between
site and worker is [docs/fieldtest/GPU_SERVICE.md](docs/fieldtest/GPU_SERVICE.md); the worker's setup is
[serverless/README.md](serverless/README.md).

## Corridor 3D and Dhaka re-ID

Three phones filmed New Airport Road from the Kuril, Shewra and Kurmitola footbridges at the same time (11 Dec 2026).
`surveillance/corridor/` stabilises the hand-held videos and calibrates each camera from the lane paint. It turns every
vehicle into a path on the road and gives each vehicle one ID from camera to camera, using travel time, appearance
(ReID), colour, width and number plates. The **Corridor 3D** page (`/corridor`, staff only) replays it as one 3D road
in the style of a car's self-driving display:

- Overview, Follow and Camera views, with the three real videos in step.
- Journey times and speeds, and a minimap on the real street map.
- Each camera's own traffic-free road photo laid on the road.
- Stretches no camera sees shown as *estimated*.

The mouse and keys work like Google Maps (press `?` on the page). Accuracy is checked against number plates read at two
cameras. Plates cover mostly cars, so CNGs, motorbikes and buses were checked against labels made by eye. How it
works, how to run it (`tools/corridor.py`) and the measured results are in [docs/CORRIDOR.md](docs/CORRIDOR.md). What
makes re-ID work on Bangladeshi traffic (per-recording centring, whitening, models tried) is in [docs/REID_DHAKA.md](docs/REID_DHAKA.md).

The 3D vehicles are built in code, with no downloaded models (`web/vehicle3d.js`): one model per class the Bangladesh
detector reports, plus generic shapes for unidentified vehicles. `/static/fleet.html` lays them all out for review; it
is not linked from the menu.

## Hosting and deployment

The live site runs on an **Azure for Students VM** and uses **Oracle Cloud's Always Free tier for storage**: a private
S3-compatible bucket holds the database copy, the backups and the 3D corridor data. Moving the server itself to Oracle
is prepared but on hold: Oracle offered no free Arm (A1) capacity in its Singapore region in four days of tries, and
the scripts never fall back to a paid shape. The prepared Oracle setup, for when capacity appears:

- **Network.** A TCP network load balancer, which keeps the visitor's IP address, in front of one Arm (aarch64) Ubuntu
  server in a private subnet with no public IP. SSH reaches the server only through Oracle's Bastion service.
- **On the server.** Caddy terminates HTTPS (Let's Encrypt) and proxies to the dashboard on `127.0.0.1:8000`. Both run
  as sandboxed systemd services.
- **Storage.** A private S3-compatible bucket holds:
  - a copy of the SQLite database every 15 minutes (a consistent snapshot; a rebuilt server restores it before starting, via `deploy/db_restore.sh`);
  - an hourly backup of evidence and uploads;
  - the 3D corridor data, published from the laptop with `tools/corridor_publish.py` and pulled by the server with
    `tools/objstore_sync.py`.
- **Fallback.** The Azure VM stays available.

How to deploy, update, back up, restore and roll back: [deploy/README.md → Oracle Cloud](deploy/README.md#oracle-cloud).
The network, VM, load balancer and bucket are created by the scripts in `deploy/oracle/infra/`. Moving the live data
off Azure: `deploy/oracle/server/migrate_from_azure.sh`. The rest of [deploy/README.md](deploy/README.md) covers the
original Azure setup (`deploy/push.sh` from the laptop, `deploy/setup.sh` once on the server), Google sign-in, the
invite-only lists and the GPU service.

## Security

- **Secrets never enter the repository:**
  - the server's settings file `/etc/dhaka-traffic.env` (root-only) holds the session and media secrets, the admin
    password, API keys, the GPU link secret and the S3 keys;
  - the laptop keeps the Google Maps key in `mapAPI` (git-ignored) and the Oracle API key and S3 keys under `~/.oci/`
    (outside the repo, chmod 600).

  Tools that use keys never print them.
- **Data is staff-only.** Cases, evidence, plates, vehicle tracks and the corridor data need a police or administrator
  session; drivers reach only their own records through `/portal`. Answers are marked `no-store`, so nothing stays in
  a shared cache after signing out.
- **Plates are personal data.** They are shown only to staff (and to the registered owner). Footage and crops in
  `Dataset02/` and `dataset11december/` are git-ignored, apart from small metadata files, and go only to private
  storage. The plate labels (`Dataset02/labels/plates.jsonl`) are tracked in this repository, so the repository must
  stay private.
- **What a visitor can reach without signing in:**
  - the page shells, static files, `/privacy`;
  - the sign-in routes;
  - `/api/landing/sites` (camera positions and recording times) and `/api/landing/map-config` (which map provider);
  - SSLCommerz's payment returns, which count a payment only after SSLCommerz's validation API confirms it;
  - the GPU worker's signed links (`/api/gpu/...`) and signed media links (`/m/...`), each valid only with its HMAC
    signature;
  - the worker's start script (`/worker/start.sh`), which holds no secrets.

  The `/api/` guard fails shut: a new route is protected unless someone adds it to `PUBLIC_API` in
  `surveillance/server.py`, and `tests/test_public_shell.py` checks every route.
- **Server.** HTTPS with security headers (Caddy), services sandboxed by systemd, secrets in a root-only file, and a
  private bucket reached with a key that can use only that bucket. On Oracle the server also has no public IP and SSH
  goes only through the Bastion; the Azure VM (the live server) accepts SSH with keys only
  ([deploy/README.md](deploy/README.md#oracle-cloud)).

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -t .     # everything (several minutes; some tests load the models)
.venv/bin/python -m unittest tests.test_public_shell -v  # one suite
```

The suites in `tests/`, by area:

| Area | Suites |
|---|---|
| Rules and pipeline | `test_violations`, `test_behaviour`, `test_bus_lane`, `test_kerb_helmet`, `test_accuracy`, `test_surveillance`, `test_camera_motion`, `test_autozone`, `test_impact`, `test_impact_integration`, `test_worker_hooks` |
| Plates and labelling | `test_anpr`, `test_ocr_v5`, `test_label_plates`, `test_label_fixes` |
| Field test | `test_fieldtest_core`, `test_fieldtest_helmet`, `test_fieldtest_ocr_v4`, `test_fieldtest_plates`, `test_fieldtest_render`, `test_fieldtest_roadmarks`, `test_fieldtest_rules`, `test_fieldtest_turns`, `test_fieldtest_wrongway` |
| Website, accounts, security | `test_public_shell`, `test_auth`, `test_permissions`, `test_access_policy`, `test_google_signin`, `test_citation`, `test_disputes` |
| Fines and payments | `test_payments`, `test_registry`, `test_invoice`, `test_mailer` |
| GPU service | `test_gpu_jobs`, `test_serverless_worker` |
| Vision-language model | `test_vlm`, `test_vlm_review`, `test_cascade` |
| Vehicles across cameras | `test_reid`, `test_reid_async`, `test_embed`, `test_passed`, `test_lookalike`, `test_topology`, `test_map` |
| Query, storage, city | `test_query`, `test_storage`, `test_city`, `test_optimize`, `test_evaluation` |
| Corridor and re-ID lab | `test_corridor`, `test_reid_lab` |
| Object storage and backups | `test_objstore` |

## Command line (no dashboard)

```bash
.venv/bin/python violation_tracker.py --source video.mp4 --zones violation_zones.json
.venv/bin/python violation_tracker.py --source http://PHONE-IP:8080/video --zones violation_zones.json
```

Export zones from the zone editor (*Export JSON*) to use them here. Other tools, each with `--help`:

| Tool | Does |
|---|---|
| `tools/field_test.py` | the field-test pipeline on 8K footage: `harvest`, `stage`, `all`, `replay`, `check` ([docs/FIELDTEST.md](docs/FIELDTEST.md)) |
| `tools/corridor.py` | the three-camera corridor: calibration, build, eval, render, serve ([docs/CORRIDOR.md](docs/CORRIDOR.md)) |
| `tools/reid_lab.py` | re-ID benchmark and labelling page for the corridor ([docs/REID_DHAKA.md](docs/REID_DHAKA.md)) |
| `tools/evaluate.py` | the report's evaluation items, one JSON per item in `results/` ([docs/EVALUATION.md](docs/EVALUATION.md)) |
| `tools/bench_accuracy.py` | rule accuracy against a simulated camera with known motion |
| `tools/reid_eval.py` | do the appearance cues separate vehicles on this clip? |
| `tools/label_plates.py` | the private plate-labelling page ([docs/LABELLING.md](docs/LABELLING.md)) |
| `tools/vlm_check.py`, `tools/vlm_probe.py` | what the VLM costs on this machine; whether it declines unsupported cases |
| `tools/corridor_publish.py`, `tools/objstore_sync.py` | 3D data to the bucket (laptop); backups and the 3D data pull (server) |

## Performance (MacBook Air M5, Banani Kakoli 4K/60 fps footage)

| | |
|---|---|
| Detector | auto-exported to CoreML (Neural Engine): 90 FPS at 640 px vs 66 FPS on the GPU, same boxes |
| Video decoding | ffmpeg with VideoToolbox hardware decoding, 4K → 1080p |
| Full pipeline | ~60 FPS at 640 px, ~30 FPS at 960 px (1080p analysis); ~16 FPS at full 4K with helmets + plates |
| Live phone stream | full 25 fps processed, 0.02 s delay |

CPU-only figures (i5-11400H) are in [docs/CAPACITY.md](docs/CAPACITY.md).

## Project layout

```
app.py                  dashboard server entry point (FastAPI + uvicorn); start.sh creates .venv and runs it
violation_tracker.py    command-line runner + OpenCV zone calibration
violations/             the rules, zone geometry, evidence images
surveillance/           the server and everything behind it:
  server.py               pages, the /api/ guard, cases, cameras, accounts
  pipeline.py, detector.py, worker.py, sources.py, clips.py, camera_motion.py, autozone.py   video to cases
  anpr.py, citation.py, disputes.py, payments.py, registry.py, invoice.py, mailer.py      plates to fines
  auth.py, webauth.py, access_policy.py, google_signin.py                                 accounts and sign-in
  reid.py, embed.py, link.py, topology.py, geo.py, passed.py, lookalike.py                vehicles across cameras
  vlm.py, vlm_cascade.py, vlm_review.py, screening.py                                     vision-language review
  gpu_jobs.py           the GPU analysis service (website side)
  query.py, storage_mgr.py, ingest.py, optimize/, api_*.py                                 feature routers
  objstore.py           S3-compatible object storage (backups, 3D data)
  fieldtest/            the field-test pipeline (8K footage: plates, lane lines, turns, indicators)
  corridor/             the three-camera corridor: stabilisation, calibration, paths, matching, export, re-ID lab
web/                    the pages: dashboard (index.html, app.js), portal, landing map, corridor 3D, city, map, ...
web/vendor/             three.js and 3DTilesRendererJS (vendored, with licences)
models/                 detector, helmet and plate models (+ README with sources and accuracy); models/vlm/ is git-ignored
serverless/             the Runpod GPU worker
deploy/                 server setup and deployment (Azure, Oracle Cloud)
tools/                  command-line tools (table above) and the GPU pod scripts
training/               scripts and labels to rebuild / re-measure the helmet and plate models
research/               the team's ReID training (CityFlow)
evaluation/, results/   ground-truth specs and measured results for the report (REPORT_RESULTS.md)
docs/                   one document per feature (see "What's where")
tests/                  unit tests (see "Tests")
data/                   database, uploaded videos, evidence (created at runtime, git-ignored)
vehicle_tracker.py, speed_tracker.py   the original scripts (still work)
```
