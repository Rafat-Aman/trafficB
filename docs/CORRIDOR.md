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
vehicle boxed; click a box to select), **Stats**, timeline with each camera's recording spans.

Honesty rules: solid = a camera saw it at that moment; see-through = estimated between two sightings of the same
vehicle (a curve that meets both measured speeds and never drives backwards); an unmatched vehicle fades out where
its camera stopped seeing it. Lane paint near the cameras is the measured paint; elsewhere OSM's four lanes.

Website: `GET /corridor` (opens signed out as an empty shell with the sign-in card; drivers go to the portal),
`GET /api/corridor/<file>` (staff only; videos seekable), menu entry "Corridor 3D"
(`surveillance/api_corridor.py`). The built `view/` folder is copied to `<data>/corridor/view/` on the server.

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

### All three cameras

(Filled in after the full run.)
