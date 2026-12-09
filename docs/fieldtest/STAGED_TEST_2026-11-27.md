# Staged violation test (videos recorded 2026-11-27)

The user and a friend rode a motorbike the wrong way, without helmets, past a camera on a footbridge, so the system
can be checked against violations whose truth is known. This page was written on 2026-11-29, **before any of these
videos was analysed**, so the results can be scored honestly. Times are Dhaka time (UTC+6); positions in a video are
mm:ss.

## The videos

| File | Recorded | Length | Format |
|---|---|---|---|
| `IMG_0210.MOV` | 16:14:03 | 14:31 | 4K HEVC, 120 fps, portrait, 9.8 GB |
| `20261127_162758.mp4` | 16:27:58 | 1:02 | 8K HEVC, 30 fps, portrait, 0.6 GB |
| `20261127_163642.mp4` | 16:36:42 | 2:11 | 8K HEVC, 30 fps, portrait, 1.3 GB |
| `20261127_164110.mp4` | 16:41:10 | 10:04 | 8K HEVC, 30 fps, portrait, 6.1 GB |

They are in `Dataset02/videos/27November2026/` (git-ignored). Their Google Drive share links are in the file
`drivelinks` in that folder, not in the repo.

## What happened (the truth to score against)

From the user (2026-11-29). Where they gave a time, the frames were checked, and what they show is noted.

**`20261127_163642.mp4`**
- **From about 1:50, the staged bike** (checked at 1:46-1:56). It rides away from the camera while the traffic on that
  carriageway comes toward it: **wrong way (V4)**. Two people (rider in a maroon top, passenger in a white T-shirt),
  **neither wearing a helmet (V6)**; a helmet hangs on the handlebar. Its rear plate faces the camera.
- A parked vehicle, parked where it is not allowed.
- Vehicles crossing solid lines (V5).

**`IMG_0210.MOV`** (analysed from 0:00 for 2:00)
- **0:18-0:26 the staged bike** (checked). The same two people, no helmets, come in at the right edge near the
  median kerb and ride away from the camera against the traffic: **V4 and V6**. Rear plate faces the camera.
- **1:27-1:35 the same again** (checked): **V4 and V6**.
- Other motorbikes in view, for example at 0:16 and 0:20, have helmets on and ride with the traffic: **these must
  not be flagged**.

**`20261127_162758.mp4`**
- Cars crossing lane markings (V5 for solid lines, V12 for a dashed line without an indicator).
- Vehicles parking where it is not allowed.
- Vehicles making U-turns that are not allowed (V13).
- The user hopes each case carries a picture of the vehicle and its plate.

**`20261127_164110.mp4`**: no events described. Not in the run unless the user adds it.

## What the system can catch

| What happened | Rule | Can it be caught? |
|---|---|---|
| Wrong way | V4 | Yes. The legal direction is learned from the majority of vehicles in each part of the road, so only where enough other traffic passed. |
| No helmet | V6 | Only as a test: switched off on the site because its classifier is not retrained. A helmet-test job turns it on for that job. Its cases always go to police review, never straight to a citation. |
| Crossing a solid line | V5 | Yes, where the road-markings stage found the solid line. |
| Dashed-line lane change without indicator | V12 | Yes. |
| Prohibited U-turn | V13 | Only where a straight-only road arrow or a sign forbids the turn. A U-turn on a road with no such marking is not judged. |
| Illegal parking | none | **Not covered.** The GPU pipeline has no parking rule (a parking check was turned down on 2026-11-16). These are listed as not covered, not as misses. |

## The run (started 2026-11-29, 18:07)

Each job is a Drive-link job (the worker downloads the video; nothing is uploaded from the laptop), with the helmet
test switched on. They were queued at 18:07 from the server's command line, through the same `register_job` call the
GPU page's Drive form makes, so no browser was needed. Each job's audit entry says so. The site sends them to the GPU
one at a time, in this order:

| Job | Site job | Drive link | Name | Start at (s) | Length (s) | Recording start |
|---|---|---|---|---|---|---|
| 1 | `af468373` | `drivelinks`, line 2 | `20261127_163642.mp4` | empty | empty | 16:36:42, from the name |
| 2 | `cc226c50` | `drivelinks`, line 4 | `IMG_0210.MOV` | 0 | 120 | 16:14:03, entered |
| 3 | `9b3e029c` | `drivelinks`, line 1 | `20261127_162758.mp4` | empty | empty | 16:27:58, from the name |

Drive's own download page was checked for each link just before queueing: the names and sizes match. Job 1 runs
first because it holds a staged pass and most of the other violations. Job 2's worker downloads the whole 9.8 GB
file before slicing it.

Before the run (all done on 2026-11-29):
1. **18:04: the helmet-test switch deployed** (`deploy/push.sh`). The server's site code matched the last commit, so
   the deploy added only the switch and the OCR v4 refactor (same readings, code moved).
2. **18:06: the GPU endpoint's maximum workers raised from 0 to 1.** Read back afterwards; nothing else on the
   endpoint changed.
3. The Runpod key restriction (reminder from 2026-11-21): the user decided not to do it.

After the run, set the maximum workers back to 0. **Done at 20:47 and read back**, after job 5 left the GPU.

**Plates for the dataset (user, 2026-11-29).** The project does not use Hugging Face for storage, so each job's
results are copied to this laptop as soon as the site has unpacked them, before the site's 3-day clean-up. Everything
but `render/` (the case stills and clips stay in the site's evidence) goes to `Dataset02/results/<name>/`, the same
layout as the roads already labelled. The folders are `20261127_163642`, `IMG_0210_0-120s` and `20261127_162758`.
The labelling and OCR-dataset tools read `plates/plates.json` and the crops in `plates/best/`
(`<track>_raw|fused|final.png`); the worker sends both. Each folder has a `SOURCE.json` naming its job and slice.
Git ignores all of it, like the rest of `Dataset02/`. To label these plates later, add the folder names to
`Dataset02/labels/split.json` with the split chosen for them. A new place makes a natural blind road.

**The rest of the footage (user, 2026-11-29, 18:45).** For the plate dataset the user asked for the whole videos.
Two more jobs were queued behind job 3 with the same settings (helmet test on). They are copied to the laptop the
same way:

| Job | Site job | Video | Slice | Recording start of the slice | Folder |
|---|---|---|---|---|---|
| 4 | `19b0a9f7` | `IMG_0210.MOV` | 120 s to the end (751.4 s) | 16:16:03 (16:14:03 + 120 s) | `IMG_0210_120s-end` |
| 5 | `33e6b946` | `20261127_164110.mp4` | whole video | 16:41:10, from the name | `20261127_164110` |

Together with job 2 (0-120 s), this covers all of `IMG_0210` without analysing its first two minutes twice. A second
pass would also have made duplicate cases and citations. The estimates come from tonight's rates: job 1 took 756 s
for 3,930 8K frames, and job 2 took 769 s for 14,394 4K frames. That gives about 80 min for job 4 and 60 min for job
5, inside the endpoint's 2-hour limit. The plate stage runs early, straight after the frame scan, so the plates
would be saved even if a job were cut short. The GPU endpoint stays at maximum 1 worker until job 5 is done.

**Bug found on the way (not fixed yet).** A sliced job's event times count from the start of the slice, but the site
adds them to the video's recording start. So the clock time on a slice's cases is early by the slice's start. The
2026-11-21 test slice (800-870 s of a video recorded from 10:37:54) shows its cases at 10:38 instead of 10:51. Job 4
avoids this because its entered start time is the slice's own start. The fix is to add `trim.start_s` to the event
time in `gpu_jobs.import_run` (and say on the form that the start time is the video's).

Budget: Runpod balance $14.52 at 18:05 (topped up since the morning's $4.52). The endpoint's only earlier job, a
70 s slice of an 8K video, took 532 s of pipeline time on an RTX A4500 plus 174 s to download 12 GB from Drive, and
cost $0.23. Expected here: about 20 min for job 1, 10 min for job 3, and 30 to 50 min for job 2 (120 fps makes two
minutes 14,400 frames). That is roughly $1.50 to $2.00 in total. The endpoint stops a job after 2 hours.

## Scoring after the run

For each staged pass:
- Was it flagged with the right rule, on the right vehicle, within a few seconds?
- Does the case have a vehicle picture and a plate reading? Is the reading right? The bike's number (from the user,
  2026-11-29) is in `Dataset02/videos/27November2026/bike_plate.json`, which git ignores. It is not written on this
  page.
- What did the AI check say, and where did the case go?

For every other case, the user marks it a real violation or a false alarm. Parking is reported as not covered.

## Results of jobs 1-3 (scored 2026-11-29, 18:50-19:15)

All three jobs ran on an RTX A4500 and finished with no warnings:

| Job | Frames | Pipeline time | Drive download | Cases |
|---|---|---|---|---|
| 1 | 3,930 | 756 s | 19 s | 5 |
| 2 | 14,394 | 769 s | 180 s | 6 |
| 3 | 1,865 | 584 s | 8 s | 11 |

The AI check sent all 20 non-helmet cases straight out as citations (DMP-2026-000001 to -000020; demo mode sends
them all to the test driver). The 2 helmet cases went to police review, as designed. It sent **no** case to the
police on its own judgement.

**The staged passes**

| Pass | Wrong way (V4) | No helmet (V6) | Plate |
|---|---|---|---|
| `163642` ~1:50 | **Caught** at 1:55, on the right bike (case #6 shows the two riders, no helmets) | Missed | Not on the case |
| `IMG_0210` 0:18 (track 78) | Missed | Missed | Not collected |
| `IMG_0210` 1:27 (track 344) | Missed. The bike got two solid-line cases instead (#10, #12) | Missed | Not collected |

Notes on the first pass:
- It was cited **twice**. Case #7 (2:03, track 1164) is the same bike: track 1164 starts 0.3 s after track 1100
  ends, and the wrong-way stage had already merged the riders' box, track 1076, into it. Tracker fragmentation
  produced a duplicate citation.
- Track 1076 **read the plate with one digit wrong** (5 of 6 right, confidence 0.78, status "read"). One of its crop
  versions, the fused one, had all 6 digits right. The case took its plate from track 1164 (unreadable), so the
  wrong number never reached the citation. A case built from track 1076 would have cited the wrong owner.

Why the misses happened:
- **No helmet, all passes (by design).** The helmet stage judges only bikes coming *toward* the camera. Its stated
  reason: from behind, the pillion hides the driver and a black helmet looks like hair. The staged bike always rode
  away. Its "vote if judged" on track 1076 was 5 of 7 crops bare-headed, which would have been enough to report it.
  A fair helmet test needs a bare-headed ride *toward* the camera.
- **Wrong way in `IMG_0210`: two minutes were too short for the kerb-side road cells.** This was first written up
  as "a 120 fps problem". That was wrong (corrected 2026-11-29, 20:55). The background stage split the slice into
  two camera views: 0-3.5 s, while the camera settled, and 4-120 s. The wrong-way stage abstained only on the
  3.5 s view (16 vehicles). On the main view it ran normally: 182 vehicles, 171 road cells judged. The staged bike
  was turned down there because most of its path crossed road cells with no learned direction. In 2 minutes the
  kerb-side strip it rode along had too little traffic, or traffic going both ways. Track 78 had 1 of its 4
  pieces in a judged cell and travelled 2.9 m against the flow there. Track 344 had 5 of 33 and 6.6 m. The rule
  needs 8 m. (Checked by rerunning the stage on the laptop from the saved results with the same code; it gives the
  same single event.) The rest of the same 120 fps video (job 4: 12.5 min, 1,372 vehicles) judged 266 cells,
  including that strip, and caught 12 wrong-way vehicles along it. So analyse whole videos, not two-minute slices.
  The one case on the main view, #13 at 1:28, is a rickshaw (2,392 of 2,397 detections say rickshaw) that also rode
  away from the camera from 1:11. That looks like a real wrong-way case of its own, not the staged bike.
- **The two solid-line cases on the staged bike (#10, #12)** are the bike running along the solid edge line beside
  the kerb (rule confidence 0.23 on #10). The AI check still confirmed them at 0.92-0.95.
- **Plates in `IMG_0210`:** no plate was collected for tracks 78 and 344, and track 347 was unreadable. Resolution
  is not the reason: this 4K video gave the largest plate crops of all five runs (median 111-132 px wide, against
  48-90 px in the 8K videos) and the best reading rate.

**Other cases for the user to mark** (every one has a still and a clip; 10 of the 22 cases have a plate reading):

| Job | Cases |
|---|---|
| 1 | V5 #3 (Easybike 0:56), #4 (CNG 0:59), #5 (car 1:53) |
| 2 | V12 #8 (0:13), #9 (0:27), #11 (1:44), all cars; V4 #13 (the rickshaw above) |
| 3 | V13 #16-#21 (six cars, 0:08-0:51, the U-turns?); V12 #14 (0:08), #15 (0:58); V4 #22 (CNG 0:17) |

Two more job-3 cases, V6 #23 (0:26) and #24 (0:39), look like **false alarms**: each is a man sitting on a parked
motorbike at the roadside stand, with a helmet hanging on the mirror. Both went to police review.

**What this test shows, in order of weight:**
1. The AI check does not filter. It confirmed all 20 cases at 0.85-0.98, including a duplicate citation and two
   weak edge-line cases.
2. A two-minute slice is too short for the wrong-way stage to learn the direction along the kerb, where the staged
   bike rode (not a frame-rate problem; see above). The tracker splits one vehicle into several cases.
3. The helmet check cannot see bikes riding away; parked bikes with seated riders get through.
4. The plate reader produced one "read" with a wrong digit on the staged bike.

## Results of jobs 4 and 5 (scored 2026-11-29, 20:50-21:00)

Both ran on an RTX A4500 with no warnings and finished at 20:45:

| Job | Frames | Pipeline time | Drive download | Cases |
|---|---|---|---|---|
| 4 (`IMG_0210` from 2:00) | 90,126 | 4,421 s | 135 s | 15 |
| 5 (`164110`, whole) | 18,101 | 2,330 s | 108 s | 11 |

The user described no staged events in this footage, so there is no list to score against. The cases are for the
user to mark. Times are in the whole video.

- **Job 4:** V4 ×12. Nine are rickshaws (#29 4:11, #30 4:25, #32 4:30, #33 7:16, #34 9:45, #35 10:47, #36 12:43,
  #37 12:53, #38 13:08). The others are an Easybike (#28 2:40), a van (#39 14:15) and a motorbike (#31 4:28).
  Also V5 #25 (Easybike 3:40), and V12 #26 (pickup 6:25) and #27 (CNG 10:12). The AI check issued all 15.
- **#31 may be the staged bike on a third pass.** It rides away along the median kerb at 4:28, seen from behind,
  and one rider is visible in the still. Its plate was not read. Only the user can say.
- **Job 5:** V4 ×5: rickshaws #41 (1:20), #43 (2:03), #44 (5:25) and #45 (9:10), and an Easybike, #42 (1:42).
  Also V12 #40 (car 9:55). All six were issued. V6 ×5 (#46 6:56, #47 7:07, #48 8:14, #49 8:16, #50 8:52) went to
  police review.
- **The helmet test's cases are mostly false alarms.** All five bikes came toward the camera, the only direction
  the stage judges. In #46-#49 the driver plainly wears a helmet; so does #46's pillion. #48's helmet is bright
  blue, yet 7 of its 7 crops voted bare-headed at P ≥ 0.8. In #50 the driver wears one, and a pillion may be
  hidden behind him. The AI check called all five violations at 0.92-0.99. Add job 3's two riders on parked bikes:
  none of the 7 helmet cases so far clearly shows a bare-headed rider.
- **Plates:** job 4 collected 269 plate tracks (196 read), job 5 713 (19 read). Job 5's plates are small: median
  48 px wide, against 85-132 px in the other runs. No reading in either job matches the staged bike's number,
  exactly or with one digit off.

**Why so few plates were read (asked by the user, 2026-11-29).** The main cause is motion blur in the 30 fps videos.
Plate size adds to it, and in `164110` it decides most of the result. For plates at least 80 px wide, the 120 fps
video (`IMG_0210`) read 169 of 216 (78%). The three 8K 30 fps videos read 45 of 246 (18%). In those three, the
largest plates (130 px or more) read worst: 2 of 57. Those are the vehicles nearest the camera, which cross the
picture fastest. In sample crops, the unread 8K plates are smeared into vertical streaks along the direction of
travel. The smear the vehicle speed allows at half the frame time is 29-71 px on those plates, against 4-6 px at
120 fps. At 120 fps the shutter can never stay open longer than 1/120 s; at 30 fps it can stay open up to 1/30 s.
Deblurring cannot recover a smear that long. `164110` also had the most image noise of the five (6.6, against
2.7-4.0). And 453 of its 713 plates were under 60 px wide, of which 3 were read. Some "unreadable" crops are not
plates at all: in a sample of 12, four showed a whole vehicle or a bush. For the next filming: 120 fps (or a shutter
of 1/500 s or faster in the phone's Pro video mode); 4K is enough; and frame the road so that passing plates are at
least 80-100 px wide.

**Kaggle (user, 2026-11-29).** All five result folders are in the **private** Kaggle dataset
`rafataman/dhaka-footbridge-2026-11-27`, uploaded from this laptop at 20:50. That is 8,026 files, 328 MB, including
each run's harvest cache (`tracks.jsonl`). The folders were scanned for signed links and keys before the upload.
Kaggle's file list was checked against the laptop afterwards: the same 8,026 paths and sizes, and the dataset is
private. The laptop copies stay in `Dataset02/results/`.

**Cost.** The endpoint's maximum workers went back to 0 at 20:47 (read back). The Runpod balance went from $14.52
(18:05) to $12.98 (20:48): $1.54 for the five jobs, about 2 h 40 min of GPU time.
