# Corridor 3D: one road, three cameras, every vehicle re-identified

New Airport Road on 11 December 2026, 12:25–12:47 Dhaka time, filmed from three footbridges: **Kuril → Shewra →
Kurmitola** (vehicles pass them in that order). The videos are rebuilt as one 3D road where each vehicle keeps one
ID from camera to camera, in the style of a car's self-driving display. Page: `web/corridor.*`, code:
`surveillance/corridor/`, command line: `tools/corridor.py`, tests: `tests/test_corridor.py`.

Team decisions (11 Dec): re-identify across all three cameras; outputs = laptop page + page on trafficbd.me + MP4;
the stretches no camera sees are shown as *estimated*, clearly marked; extras accepted = accuracy check, real videos
beside the 3D, journey times and speeds; declined = the opposite carriageway. 3D background: OpenStreetMap
(stylised, free, stored) plus an optional **Google 3D** view streamed live (Google's terms forbid storing it).

## The data

`dataset11december/` (git-ignored, 22 GB of originals): `kuril/` (3 recordings, iPhone 15, 4K 30 fps, portrait),
`shewra/` (2, iPhone 13 Pro Max, 4K 30 fps; C003 is zoomed in ~2.2×), `kurmitola/` (2, Samsung, 4K 60 fps and
8K 30 fps). `time_matched/` (made with Codex) puts every frame on one timeline that starts at 12:25:05 Dhaka:
`frames.csv` maps each frame to it (`surveillance/corridor/site.py` reads it).

## Pipeline

| Step | Where | Command | Output |
| --- | --- | --- | --- |
| reference view of each recording | laptop | `tools/corridor.py refs` | `corridor/refs/` |
| lane paint → candidate lines | laptop | `tools/corridor.py calib-detect` | `corridor/calib/*_rays.jpg` |
| camera fit per recording | laptop | `tools/corridor.py calib-fit --stem … --lines …` | `corridor/calib/*_calib.json` |
| site calibration + overlays | laptop | `tools/corridor.py calib-finalize` | `surveillance/corridor/sites/airport_rd_20261211_calib.json` |
| detect, track, plates, crops, browser video | laptop GPU (`tools/corridor_local.sh`) or Runpod (`tools/pod_corridor.sh`) | `tools/corridor.py harvest` | `corridor/results/<recording>/` |
| plate reading (OCR v4) | same | `tools/field_test.py stage plates` | `…/plates/plates.json` |
| appearance vectors (team ReID) | same | `tools/corridor.py embed` | `…/corridor/reid.npz` |
| paths, joining, matching, export | laptop | `tools/corridor.py build` | `corridor/view/` |
| accuracy | laptop | `tools/corridor.py eval` | `view/accuracy_plates.json`, `view/check.html` |
| the page | laptop | `tools/corridor.py serve` → http://localhost:8765/ | |
| MP4 | laptop | `tools/corridor.py render --select auto` | `corridor/corridor.mp4` |

(`corridor/` = `dataset11december/corridor/`.)

### One decode pass per video

`tools/corridor.py harvest` is the field test's harvest (YOLO `bd_vehicles_best.pt` at 1920 px + BoT-SORT,
`surveillance/fieldtest/harvest.py`) with two consumers: the plate harvester and `surveillance/corridor/consumer.py`,
which in the same pass (1) stabilises, (2) keeps the 6 clearest crops of every track for re-identification and
thumbnails, (3) writes a small H.264 copy for the browser.

**The phones were hand-held**: the view drifts up to 13% of the frame. Every 3rd processed frame is matched to the
recording's reference view (ORB corners spread over the picture, vehicles masked, MAGSAC++ homography; a frame that
fails is chained through a recent keyframe), and frames in between are interpolated
(`surveillance/corridor/stabilize.py`). Kuril C004: 3,645 of 3,690 anchors matched the reference directly, 45 not.

**GTX 1650 note.** Half precision returns *no boxes at all* on this card and is 4× slower; `DETECTOR_FP32=1`
(set by `tools/corridor_local.sh`) keeps full precision. Measured: 0.12 s a frame at 1920 px, ~6–8 frames a
second overall. Every 2nd frame is processed (15 a second; every 4th on the 60 fps video).

## Calibration: picture → metres, from the paint only

Lane lines are evidence only when painted (project rule: in Dhaka vehicles straddle lines, so traffic proves
nothing). `surveillance/corridor/calib.py`:

1. White paint (top-hat, low saturation) → Hough segments → the road's vanishing point → candidate lines through it,
   numbered on an overlay; the lines of this carriageway are chosen by looking at the overlay (`--lines`).
2. Each chosen line is re-fitted to its own paint, and the vanishing point recomputed from those lines only.
3. A pinhole camera is fitted to the lines (focal length, look-down angle, yaw, roll, height). **Lines alone cannot
   fix the focal length** (a long lens far away fits as well as a wide lens close up), so it comes from the lens:
   the videos' metadata say *iPhone 15 26mm* / *iPhone 13 Pro Max 26mm*; vertical structures (lamp posts, shelter
   pillars) measured it at 66.7° (Kuril) and 66.1° (Kurmitola) across the long side. The scale comes from one
   assumption: the 3.5 m lane.
4. Dash lengths are then *read off* the fitted camera, as a check.

| Camera (fitted recording) | Height | Look-down | Lanes measured (m) | Dash period |
| --- | --- | --- | --- | --- |
| Kuril (C004) | 7.80 m | 35.9° | 3.06, 3.50 | 3.78 m (short dashes) |
| Kuril (C002, aimed further up the road) | 8.51 m | 27.3° | 3.10, 3.50 | — |
| Shewra (C001) | 9.12 m | 30.5° | 3.21, 3.50, 3.59, 3.64 | **6.07 m** |
| Kurmitola (4K60) | 8.08 m | 22.8° | 3.50, 3.55 | **6.06 m** |

**Checks.** (a) Shewra and Kurmitola, different phones calibrated independently, measure the same dash period
(6.07 / 6.06 m by dash ends; 6.3 / 5.8 m by autocorrelation): the scale agrees to ~5%. (b) Vehicle widths: a Toyota
HiAce comes out 1.75 m (real 1.69–1.88 m), sedans 1.76–1.78 m with mirrors, CNGs 1.42 m. At Kuril the same check
shows the left-centre lane really is narrower (3.06 m): with it at 3.5 m the cars would be 2.07 m wide. (c) The 3D
page's camera view drawn over the real frame: lane lines, kerb and every vehicle fall on their real counterparts.
**Known limit:** lines barely see the camera's roll; a 0.5° roll that the fit misses moves ground positions by at most
0.33 m across and 1.6% along over the whole picture out to 60 m (tested).

Other recordings of the same bridge are carried over through the homography between the two reference views (Kuril
C005, Shewra C003, Kurmitola 8K); Kuril C002 is fitted on its own. Overlays to check by eye:
`corridor/calib/<recording>_final.jpg` (lane lines and a 10 m grid on each reference view).

**Where the cameras stand** (OpenStreetMap footbridges, metres along the south-west-bound carriageway, way
24944538): Kuril = Bishwaroad Foot Over Bridge 937.6 m, Shewra = Shewra Foot Overbridge 1,491.1 m,
**Kurmitola = the bridge by Kurmitola General Hospital / Cantonment station bus stop, 1,857.7 m — the assistant's
reading of the view, please confirm** (the other candidate, by MES, is at 2,321.9 m). The measured travel times
support it: Shewra → Kurmitola takes a median 24 s, 50 km/h over 367 m; over 831 m it would be 125 km/h.

## Paths, re-identification and journeys

`surveillance/corridor/trajectories.py`: each box's ground point (the middle of its bottom edge = where the rear
touches the road) → stabilised → calibrated → corridor coordinates (s along the road, d from the middle lane line) on
the shared clock; Kalman + RTS smoothing with distance-dependent noise; only this carriageway; points where one pixel
covers more than 0.6 m of road are dropped. Fragments of one vehicle (the tracker lost it for a moment) are joined
when the later one starts where the earlier one would be, same lane band, compatible class and, when both have one,
similar appearance.

`surveillance/corridor/match.py`, per camera pair: hard gates (class group, later in time, average speed over the gap
2–86 km/h); costs from travel time (wide for buses, which stop at the bus stops), the team's ReID network
(ResNet50-IBN-a on 6 crops per track), colour, width; plates: two confident identical reads force a match, two
confident different reads forbid it. One exact assignment per pair (Jonker-Volgenant) with a "no match" price —
vehicles leave and join (the Kuril flyover ramps, side roads). A vehicle missed at Shewra is linked Kuril → Kurmitola
by a stricter pass over the leftovers. **Lane position is not used**: vehicles change lanes freely between cameras.

Journeys (`stats.json`, the Stats panel): per vehicle travel time and average speed per section; per section medians
and spreads, by class; vehicles per minute by class at each camera.

## Accuracy

`tools/corridor.py eval`:
* **Plates as ground truth.** Matching is re-run *without* plates; vehicles read confidently (≥ 0.8) at two cameras
  a plausible trip apart with identical text are known pairs. Precision = share of the matcher's links between plated
  vehicles that join the same plate; recall = share of known pairs the matcher found; Wilson 95% intervals.
  Bias: plated vehicles are the closer, sharper ones.
* **By eye.** `view/check.html` (served at http://localhost:8765/data/check.html): 50 random matched vehicles with
  each camera's picture; answer same / different / can't tell, download the answers, then
  `tools/corridor.py eval --answers corridor_check_answers.json`.

Results: see the end of this file (filled in after the full run).

## The page

Views: **Overview** (orbit), **Follow** (behind a vehicle, with its planned path in blue), **Camera** (through one of
the three phones, calibrated: compare with the real video). Panels: the vehicle card (speed, class, colour, plate,
which cameras saw it, journey times, each camera's picture), **Videos** (the three real videos in step, the selected
vehicle boxed; click a box to select), **Journeys** (every vehicle seen by two or more cameras, newest first, with
each leg's time and speed; find one by plate digits or its DV-number, keep one route or class, and click to ride with
it), **Stats**, timeline with each camera's recording spans. `?vehicle=<id>` opens the page riding with that vehicle
(the Passed vehicles page links there) and `?panel=journeys` opens the list.

Honesty rules: solid = a camera saw it at that moment; see-through = estimated between two sightings of the same
vehicle (a curve that meets both measured speeds and never drives backwards); an unmatched vehicle fades out where
its camera stopped seeing it. Lane paint near the cameras is the measured paint; elsewhere OSM's four lanes.

Website: `GET /corridor` (opens signed out as an empty shell with the sign-in card; drivers go to the portal),
`GET /api/corridor/<file>` (staff only; videos seekable), menu entry "Corridor 3D"
(`surveillance/api_corridor.py`). The built `view/` folder is copied to `<data>/corridor/view/` on the server.
The page itself is public, but everything it shows comes from `/api/corridor/*`, which needs a staff session: the
vehicles, their plates and the Journeys panel's plate search included (`tests/test_dashboard.py` checks that a visitor
gets 401 and no plate from every corridor route). The dashboard's corridor charts come from `GET /api/dashboard`
(counts only). Each corridor vehicle at each footbridge is also a row of **Passed vehicles** once the results are
imported (`tools/passed_import.py`, docs/VEHICLES.md).

### Google 3D

Google's Map Tiles API policy: *"you must not pre-fetch, index, store, or cache any Content"*, no bulk download, no
offline use, nothing traced or modelled from the tiles. So the Google 3D view **streams** the photorealistic tiles
each session (one billed root request per session of up to 3 hours; 1,000 sessions a month free, then $6 per 1,000),
draws only our own measured objects on top (vehicles, camera markers), hides every OpenStreetMap layer, and shows the
Google logo and the tiles' credits. Library: 3DTilesRendererJS 0.5.4 (Apache-2.0, `web/vendor/`). Key: on the
website the camera map's browser key (`/api/map/config`, set by an admin or `GOOGLE_MAPS_BROWSER_KEY`); on the
laptop the git-ignored `mapAPI` file. **Before it works:** billing on the key's Google Cloud project, the Map Tiles
API enabled, and the key restricted to `https://trafficbd.me/*` and `http://localhost:8765/*`. Whether Google has a
photorealistic mesh of Dhaka (rather than satellite imagery on terrain) is checked on the first load.

## Bus-stand check (Kurmitola)

The team pointed out (13 Dec) that the corridor's one well-visible bus stand is at Kurmitola. It is the OpenStreetMap
stop "Dhaka Cantt. Railway Station", just past the footbridge. Buses there should stop in the bus bay beside the
platform kerb. Two things count as violations: a bus that stops in a running lane (the 2nd lane from the kerb or
further out) instead of the bay, and any other vehicle standing in the bay. Buses that stop in the bay are listed
too, for comparison. Code: `surveillance/corridor/busstop.py`, run inside `tools/corridor_ask.py index`. It can be
asked about on the Ask page ("Which buses did not stop in the bus bay at Kurmitola?", docs/QUERY.md).

**Where the bay is** comes from the road, never from what vehicles do (Dhaka traffic keeps no lanes). Three points
on the painted dashed line between the bay and the running lanes project to d = -8.63, -8.71 and -8.82 m on the
calibrated view, so the bay line is d = -8.7 m. The platform kerb is about -12.2 m, so the bay is 3.5 m wide. The
lane lines further out are the calibration's -3.5, 0 and +3.55 m. The stand runs 5 to 60 m past the footbridge.

**How:** the Kurmitola tracks are placed on the road again exactly as for the 3D page, but with a lateral range that
reaches the kerb (-14 to +8.5 m; the 3D page keeps -9 to +8.5, which leaves most of the bay out). A vehicle is
standing while it moves slower than 1 m/s. A stop is a run of standing, with gaps under 2 s bridged: at least 5 s for
a bus, 10 s for any other vehicle, and 60 s or more counts as parked. Each stop gets one evidence picture from the
720p video: a red box for a bus outside the bay, orange for another vehicle in the bay, green for a bus in the bay,
and a shaded strip for the bay.

**Results** (both Kurmitola recordings, 12:27–12:36 and 12:37–12:47):

| | stops | vehicles | length |
|---|---|---|---|
| bus stopped outside the bay (violation) | 15 (13 in the 2nd lane, 2 in the 3rd) | 14 buses | 5–69 s |
| other vehicle standing in the bay (violation) | 33 | 30 (11 motorbikes, 7 cars, 7 CNGs, 4 MPVs, 1 bicycle); 15 over a minute | 10–338 s |
| bus stopped in the bay | 2 | 2 buses | 216–337 s |

The bay was occupied by other vehicles during all 15 of the bus stops outside it. The case the team pointed at is
stop bs46: bus DV-002149 stood 20 s in the 2nd lane from the kerb, 12:45:41 to 12:46:00, while a motorbike and a CNG
stood in the bay.

**Limits.** Positions come from one calibrated phone camera (about 0.3 m across near the camera, worse further
away). A vehicle hidden behind a bus is not seen. Why a bus stopped outside the bay is not measured, only where it
stood. Most vehicles in the bay have no corridor number (6 of 30), because the 3D page leaves the bay out; their
crops and the evidence picture still show them. The thresholds (5 s, 10 s, 60 s, 1 m/s) and the bay's extent are the
team's to confirm.

## Open items

* Confirm the Kurmitola footbridge (above).
* Google 3D: billing + Map Tiles API + key restrictions (team), then check Dhaka's coverage.
* Deploy to trafficbd.me (code push + copying `view/`, ~0.6 GB with the videos) — waiting for the team's go.
* The roll of the cameras is assumed level (see Calibration).

## Results

### Kuril → Shewra (first two recordings processed, 11 Dec 18:50; preliminary)

Kuril C004 (12:29:21–12:41:38) and Shewra C001 (12:25:05–12:35:08), so only Kuril exits before ~12:34 can reach
Shewra while it records.

* Kuril: 1,258 track pieces on this carriageway → 137 duplicate ids merged → 948 vehicles; median speed 30 km/h
  (24–36 for 70% of them; the Kuril Bishwa Road bus stop is in view); followed for a median 73 m each.
* Shewra: 900 vehicles. Plates read confidently (≥ 0.8): Kuril 325 tracks, Shewra 249.
* 219 vehicles linked Kuril → Shewra; travel time median 34 s, average speed median 49 km/h (37–60).
* The team's ReID network separates the two: cosine median 0.665 for plate-confirmed same vehicles, 0.27 for
  different ones.

**Accuracy against plates** (matching run without plates; 2-fold: costs fitted on one half of the timeline, scored
on the other):

| | precision (digits equal) | incl. one-digit misreads | strict full text | recall |
| --- | --- | --- | --- | --- |
| default costs | 76% (64–85%), 63 links | 84% | 52% | 89% (78–95%), 54 pairs |
| fold 1 | 79% (62–90%), 29 links | 83% | 62% | 85% (68–94%), 27 pairs |
| fold 2 | 81% (65–91%), 32 links | 94% | 50% | 96% (82–99%), 27 pairs |

Why digits: on the same vehicle at two cameras OCR v4 often reads the same six digits but a different Bangla series
letter or city word (CHA/GA, GHA/BA, CHATTOGRAM/DHAKA); scoring by full text would call most of those correct links
wrong. Bias: plate-read vehicles are mostly cars and MPVs seen up close; CNGs and motorbikes look more alike and are
likely harder (the by-eye check covers all classes).

Also learnt: true pairs travel ~20% faster between the cameras than at them (both camera zones are at bus stops), so
the travel-time cost is centred on that shift; the tracker gives one vehicle two ids at once surprisingly often where
vehicles come out from under the footbridge (merged before matching).

### All three cameras (all 7 recordings, 12 Dec 2026)

Final build: all seven recordings (Kuril C002, C004, C005; Shewra C001, C003; Kurmitola 122716, 123742), the
VERI-Wild ReID network (see below), each recording's mean vector removed and a mild whitening (256 dimensions, half
strength) before matching, costs fitted on 485 plate-confirmed pairs.

| | |
|---|---|
| Vehicles on this carriageway | 2,809 |
| seen by 3 / 2 / 1 cameras | 752 / 978 / 1,079 |
| Links between cameras | 2,482 |

**Accuracy against number plates** (six digits must match; matching run without plates; costs fitted on one half of
the timeline and scored on the other, both halves pooled):

| Pair | Links that are right | Plate pairs found |
|---|---|---|
| Kuril → Shewra | 139 / 169 = 82% | 139 / 152 = 91% |
| Shewra → Kurmitola | 331 / 371 = 89% | 331 / 369 = 90% |
| Kuril → Kurmitola, one ID end to end | 150 / 204 = 74% | 150 / 193 = 78% |

Untuned defaults on all pairs give similar numbers (Kuril → Shewra precision 0.82 [0.75, 0.87], recall 0.94; Shewra →
Kurmitola 0.89 [0.86, 0.92], 0.90; Kuril → Kurmitola 0.73 [0.67, 0.78], 0.87).

**Classes plates cannot check.** The team labelled 80 vehicles on `reid_lab/label.html` (47 matches, 22 "none of
these", 11 unsure; buses, CNGs, motorbikes, one truck). The matcher linked 45 of the 47 to the vehicle the person
picked, linked none of them to a wrong vehicle, and left 2 unlinked (a bus and a motorbike). The candidates shown came
from the team network's ranking, so this check slightly favours that network.

**Journeys** (median, with the 15th-85th percentile):

| | Vehicles | Travel time | Average speed |
|---|---|---|---|
| Kuril → Shewra (about 550 m) | 768 | 37 s (29-53) | 46 km/h (32-58) |
| Shewra → Kurmitola (about 370 m) | 1,514 | 27 s (22-38) | 46 km/h (33-55) |
| Kuril → Kurmitola, Shewra missed them | 200 | 68 s (51-157) | 46 km/h (21-59) |

**What this can and cannot claim.** Plate truth covers mostly cars and MPVs with readable plates; for them about four
links in five are right between neighbouring cameras, and three in four end to end. CNGs, buses and motorbikes rest on
80 hand-labelled vehicles, too few for a precise figure. Speeds are averages over the gap between footbridges, not spot
speeds, and the gaps between cameras are estimated (shown see-through on the page). One afternoon, one direction, one
road: nothing here is shown to hold for night, rain or other roads.

**ReID network: VERI-Wild instead of the team's.** With every vehicle of all seven recordings embedded by both
networks and matched the same way (`tools/reid_compare.py`, `reid_lab/compare.json`), fast-reid's public VERI-Wild
model (R50-IBN-a, trained on Chinese city cameras) was as good or better on every plate-checked pair (Kuril → Shewra
precision 0.83 vs 0.77, recall 0.91 vs 0.84; Shewra → Kurmitola equal at 0.89; Kuril → Kurmitola 0.74 vs 0.72, recall
0.79 vs 0.74). On the 47 labelled non-car matches the team network linked all 47 and VERI-Wild 45, neither made a wrong
link. The pipeline now embeds with VERI-Wild when its converted file is present (`tools/corridor.py embed --weights
auto|veriwild|team`); the team network's vectors are kept as `reid_team.npz` next to each `reid.npz`. VERI-Wild's
training data is licensed for research only: fine for the capstone, not for commercial use, and the website never runs
the network (it only shows the results).
