# Field test on Dataset02 — state and how to continue

Written 2026-11-16 23:30 Dhaka time (17:30 UTC) as a handover. It assumes no knowledge of the conversation that
produced it. Nothing here is committed to git: branch `rafat`, everything new is untracked, and the working tree
also holds the owner's own uncommitted work (Google sign-in, deploy scripts). Do not commit or stash without asking.

## 1. What the team asked for
Test, on two 8K phone videos filmed from footbridges, whether these work on real footage:
1. number-plate images as clear as possible (stack many frames, BoT-SORT tracks, motion-blur compensation);
2. persistent painted lane lines although vehicles hide them;
3. solid line = may not cross (V5); dashed line = may cross but must indicate (V12, new);
4. prohibited turn out of a lane painted with a straight arrow (V13, new);
5. an automatic engine that works out what each lane is for;
6. a Qwen VLM (via API) as a second opinion.

Decisions the owner made (2026-11-16):
- Prove everything as an offline test run first; wire into the website (trafficbd.me) only after they have seen results.
- The new rules are real violations, not advisory-only. Learned plate upscalers are allowed. No shoulder-parking check.
- The team is training its own Bangla plate OCR on hand-labelled data and will hand it over. Do NOT train or tune any
  OCR. Deliver the clearest plate image per vehicle, with a slot where their OCR plugs in.
- Qwen comes from their Alibaba Cloud Model Studio free trial, not self-hosted. The key is in `.env`
  (`DASHSCOPE_API_KEY`, `QWEN_BASE_URL`), but the account is risk-control restricted: every call returns
  `AccessDenied.Unpurchased` until the owner verifies the account. Export both variables when running the
  `roadrules` stage; it degrades to "vlm unavailable" by itself.
- GPU: RunPod, reached through the owner's Chrome login (no API key). Agreed spend stop: $10.

## 2. Footage
`Dataset02/` (git-ignored, except the plate labels `Dataset02/labels/plates.jsonl` and `split.json`, which are
committed to the private repo: see docs/LABELLING.md), same files in the owner's public Drive folder "dataset02".
- Video 1 `20261116_141252.mp4`: portrait 4320x7680, 30 fps, 1222 s, 36,644 frames. Steady camera, open road,
  vehicles drive toward the camera (front plates). Solid lines near, dashed far, one diagonal merge line.
- Video 2 `20261116_143408.mp4`: landscape 7680x4320, 30 fps, 513 s, 15,385 frames. Dense queue seen from behind
  (rear plates), straight arrows in the two right lanes, vehicles cut left to a median gap. The camera pans by
  4-8 % of the width a few times, so the video is a list of "views".
- Both files have dropped frames; frame f's time is f / (average fps), accurate to about 0.16 s.

## 3. Code (all new, under `surveillance/fieldtest/`)
One decode pass ("harvest") tracks vehicles and hands each full-resolution frame to plug-ins ("consumers"); then
"stages" work on what was harvested. CLI: `tools/field_test.py harvest | replay | stage | all | check`.

| File | Does | Tests |
|---|---|---|
| `video.py`, `cache.py`, `harvest.py`, `stages.py`, `resources.py`, `check.py` | reader (NVDEC / ffmpeg / cv2, exact frame numbers, rotation), track cache format, harvest + replay, stage runner | `test_fieldtest_core` (48, ~3.5 min: decodes 8K) |
| `plates.py` | `PlateHarvester` + stage: stack, deblur, rectify; writes `plates/best/<tid>_{raw,fused,final}.png`, sheets, `plates.json`; OCR slot `opts["ocr"]="module:Class"` | `test_fieldtest_plates` (51) |
| `background.py` | `BackgroundHarvester`: camera views, per-frame motion, vehicle-free road picture, coverage | `test_fieldtest_roadmarks` (14) |
| `roadmarks.py` | stage: lane lines as polylines with solid/dashed segments, arrows by shape, lanes | same |
| `indicators.py` | `IndicatorHarvester` + `signal_state()`: blink detection per vehicle side | `test_fieldtest_rules` (62) |
| `rules.py` | stage: V5 / V12 line crossings, `crossings.json`, calls `turns.detect` | same |
| `turns.py` | V13 prohibited turn, `movements.json` | `test_fieldtest_turns` (54) |
| `roadrules.py` | stage: completes the lane grid from the real lines (virtual boundaries), inherits lanes for short views, assigns arrows to lanes, lane-purpose sentences, Qwen client | same |
| `render.py`, `report.py` | annotated video, event stills/clips, self-contained `report/index.html` | `test_fieldtest_render` (15) |

Stage order: background, roadmarks, roadrules, plates, indicators, rules, render, report.
Data contracts and the working rules given to every build agent: `docs/fieldtest/AGENT_BRIEF.md`.
Helpers: `tools/pod.sh` (sync / run / pull / push / ssh), `tools/pod_pause.sh` (download everything, verify, stop pod).

## 4. What has been measured (dev clips of 20-180 s; there is NO ground truth yet)
- Harvest speed on the pod: 23-29 fps at 8K with NVDEC (frames bit-identical to OpenCV's). Video 2 full harvest:
  15,385 frames, no consumer errors, imgsz 1280. Video 1: imgsz 2560 (at 960 about half the far vehicles are missed).
- Plates: by eye on 12 sheets, final clearly clearer than the best raw frame on 4/6 (video 1) and 2/6 (video 2);
  stacking alone helps little (the phone already denoised), most gain is deblur + rectify + dropping bad frames.
  Simulation with known truth: +1.0 dB PSNR over the best single frame.
- Lane markings: video 1 solid/dashed correct where found; far dashes missed, false lines on kerbs. Video 2 (180 s):
  dashed line, solid edge line and the 2 large arrows found; 2 small far arrows missed; the left half never clears.
  A view needs about 60 s before its markings can be trusted in a queue (20 s is enough in free flow).
- Indicators: about 55 tracks checked by eye; no false blink in the front view, about 4 doubtful in the rear view.
- Line crossings: 18 checked by eye, 11 correct, 5 borderline, 0 wrong geometry. Of 48 dashed-line crossings the
  indicator could NOT be judged in 58 % (70 % in video 2). V12 is a review queue with confidence, not an automatic fine.
- Prohibited turns: 8 events on a 180 s stretch of video 2, all 8 real by eye; the automatic lane completion
  reproduces the same 8 from the real markings (boundaries within 0.06 lane widths of hand-traced ones).
- Annotated video on the laptop: about 7 decoded fps (video 2 about 37 min, video 1 about 90 min).

## 4e. Update 2026-11-17 ~10:55 Dhaka time (UTC+6; the owner wants Dhaka times) — read this first
**Session 3 finished and was checked.** Pod `dhaka-fieldtest-3` stopped itself (EXITED, MCP read). Laptop copies:
`Dataset02/results/v1` (video 1 in FULL for the first time) and `Dataset02/results/v2`; reports at
`Dataset02/results/<v>/report/index.html` (regenerated on the laptop after the report fixes below).
- Video 1: 36,644/36,644 frames, one tracker reset (BoT-SORT singular matrix) survived, all stages exit 0. The central
  line is now L3 (dashed far, solid near; checked against the plain background picture: on the paint, switch where the
  paint switches). 46 crossings → V5 17 (conf 0.24-0.95), V12 11 (0.13-0.38), V13 0 (no arrows on that road).
  By eye: 6/6 V5 and 2/2 V12 stills are real crossings of L3; 3 of the V5 are vehicles straddling/drifting along the
  line rather than clean lane changes; V5 includes 2 rickshaws + 1 easybike (policy question for the team).
  Plates: 1,249 vehicles, 634 read by the team OCR, 64 conflicts, 209 "mixed vehicles suspected".
- Video 2: re-render only; events identical to session 2 (V5 0, V12 20, V13 25); lane labels now in the right lanes.
- Open: L12 (a real solid line right of centre on video 1) is dropped as "not straight" because its bottom end merges
  into the footbridge, so its crossings are never judged (trim the bent tail instead of dropping the line);
  turns.py calls 1,147 of 4,799 video-1 movements "lane_change_left" on a straight front-view road (perspective
  bias?) — harmless there (no arrows) but would give false V13 on a front-view road with straight arrows;
  report "View N: … lanes" counts roadmarks' lanes, not the lane engine's; dense-traffic OCR labels overlap.
- Report fixes made (report.py): plate wording names the reader (was "OLD character model"), rows with a reading
  first (sign boards no longer on top), "conflict" shown. Report unit tests pass.

**New goal from the owner: a generalized pipeline for any road.** Same settings for every video. Two new 8K
videos (Drive ids `1GEJNexFsbjKqD8z5VZ7tg7sfdc3_uQfq` = `20261106_103754.mp4`, `1VJqPY2mg7YdDRRhUu7rZcBQ5PPvHtnHQ` =
`20261106_111532.mp4`; both portrait 4320x7680, ~36,300 frames, 12.2 GB) are now on the Global volume at
`/workspace/data/videos/<id>/` (with `.complete` markers): no Drive download needed again.
New generic job `tools/pod_job_videos.sh <drive ids...>` (volume copy first, else Drive; imgsz from frame size:
2560 for 8K; all stages; stops the pod). `tools/pod_setup.sh` takes `SKIP_DATASET02=1`.

**Session 4 (A40) was stopped by the owner's choice at ~10:52.** Pod `dhaka-fieldtest-4` (id ops4108b1qa4q1,
A40, $0.59/h, 9 vCPU, EU-SE-1) harvested at only 5-7 fps per video (PRO 4500 SE with 16 vCPU: ~27 fps): the
pipeline is CPU-limited, so a cheap card with few vCPUs is slower AND not cheaper per video. Logs kept at
`/workspace/data/results/logs_session4_a40/`. Cheaper cards (RTX 4000 Ada $0.28, RTX 3090 $0.50/32 vCPU) went out of
stock within minutes. Lessons: pick by vCPU (≥16; `gpu.minVcpuCountPerGpu` on create-pod), RunPod gives the quota in
`RUNPOD_CPU_COUNT` (no cgroup file); pod_setup's timer check self-matched an exec command that contained
"deadman_sleep" and skipped the timer (fixed: `pgrep -f '^deadman_sleep'`) — always confirm the timer process.

**NEW CHECKS BUILT 2026-11-17 afternoon (owner's choices: majority direction per carriageway is legal; wrong way
applies to ALL vehicles incl. rickshaws/bicycles; helmet: team labels crops, then measure/retrain).**
- V4 wrong way: `surveillance/fieldtest/wrongway.py` (called from rules.py; per-view learned flow grid, scale from car
  widths, live-rule gates; debug pictures `rules/wrongway_view<N>.jpg`). Laptop run on the 4 caches: v1 6, 103754 6,
  111532 3 plausible (shoulder riders against traffic), v2 4 weak. Not yet seen on video (stills need the pod).
- V6 no helmet: `surveillance/fieldtest/helmet.py` (HelmetHarvester consumer, now in harvest.DEFAULT_CONSUMERS;
  stage "helmet" before rules; live crop geometry + classifier models/helmet_cls.pt; vote 4 / 0.75 like the live
  rule; only bikes moving toward the camera judged by default; label pool `helmet/label_pool/` with labels.txt H/N/X).
- Tests: test_fieldtest_wrongway (24), test_fieldtest_helmet (46), rules/render/core updated, all pass.
- POD PASS DONE 16:51-17:55 Dhaka on pod 6 (restarted; ~$0.77; total spend now ~ $10, owner will top up). All 4
  videos, every step exit 0; results packed on the volume (`/workspace/data/results/<v>.tar`), NOT downloaded (slow
  Wi-Fi: fetch light parts later, exclude helmet/crops/). Events: v1 V4 6 / V6 55; v2 V4 4 / V6 0 (rear view, not
  judged); 103754 V4 6 / V6 ?; 111532 V4 3 / V6 116. V6 IS NOT USABLE: a 12-crop sample of v1's V6 showed 11 riders
  clearly WEARING helmets (the classifier, trained on low-res Indonesian + one Dhaka camera, fails on 8K front views)
  and 1 crop cut off at the head (expand_top too small for 8K). Next: team labels helmet/label_pool (80 per video),
  then measure + retrain; raise expand_top; keep V6 out of reports until then.
- LIGHT RESULTS DOWNLOADED 18:30-19:05 Dhaka (pod 6's host had no free GPU, so a throwaway CPU pod cpu3c x4, $0.12/h,
  EU-RO-1, mounted the Global volume, untarred light parts, rsynced, was TERMINATED; pod.env restored to pod 6). A CPU
  pod is the cheap way to read the volume. In Dataset02/results/<v>/: render/events/V4_*.jpg|mp4,
  rules/wrongway_view0.jpg, helmet/label_pool/ (v1 82 files, v2 57, 103754 82, 111532 82).
- V4 CHECKED BY EYE (19 events): v1 6/6 real (rickshaws, a van, a bike riding the left kerb against oncoming
  traffic). 103754: 4 real (bikes facing the camera on the kerb lane), 1 marginal (#12136 U-turn at a parked truck),
  1 FALSE (CNG #12311: tracker ID jumps at the frame bottom draw a fan of fake trails). v2: 2 real (bikes #116,
  #2740 facing the camera), 2 FALSE (cars #1591, #2317 in a stopped jam, seen from the rear: jitter read as backward
  motion). 111532: 2 real (van #12492, bicycle #13501), 1 marginal (bicycle #13653 crossing). About 14 real / 2
  marginal / 3 false. Fixes: reject tracks with jumps > ~1 vehicle width per frame; require a minimum net ground
  displacement (jam jitter); optional VLM reviewer "is this vehicle facing the camera?" vs the flow direction.
- QWEN WORKS NOW (checked 18:40 Dhaka): account verified; DASHSCOPE_API_KEY + QWEN_BASE_URL (workspace endpoint) in
  repo .env; qwen3-vl-plus text and image calls return HTTP 200. The VLM-as-reviewer items are now possible.
- (was:) Pod pass NOT RUN YET (budget: $9.22 billed at ~15:00, limit $10): `tools/pod_job_v4v6.sh` (replay helmet consumer,
  helmet, rules, render events only, report, save to volume, stop at once). Needs the PRO 4500 SE (hardware decoder);
  `bash tools/pod.sh code` now uploads models/helmet_cls.pt. Then fetch light results (exclude helmet/crops/).

**RESULTS OF THE RERUN (checked 13:50 Dhaka; light copies in `Dataset02/results/20261106_103754` and `_111532`,
no full annotated videos downloaded: they are in the tars on the volume; pod 6 stopped).** All stages exit 0 on both.
- 103754: 6,616 tracks, V5 8 (all conf 1.00, 5 buses), V12 0. FALSE: the V5 lines L14/L17 are jagged SHADOW edges
  (bus shadows, flyover shadow), not paint; the real dashed lines are split into short pieces, some called solid.
  L14/L17 are not in roadrules' real_lines yet rules used them: the rules' line vetting lets jagged lines through.
- 111532: 7,500 tracks, V12 25 (conf 0.07-0.41, 19 motorbikes) on L6/L3, which lie on real dashed lines; one still
  checked (car 6362) is a real crossing. 26 crossings were "unknown line type".
- Generalization verdict: line finding breaks under hard shadows and widely spaced dashes. Next fixes: reject
  jagged / shadow-edge lines (straightness + paint colour test) in BOTH roadmarks and rules vetting; join collinear
  dashes into one dashed line; make the decoder probe measure NVDEC speed.

**RERUN STARTED 11:13 Dhaka on pod `dhaka-fieldtest-6` (id 67wa6vfcpf1e08, RTX PRO 4500 SE, $0.72/h, stop timer 14:13).**
Laptop fetch runs detached (log `Dataset02/results/pod_fetch_session6.log`); results land in
`Dataset02/results/20261106_103754` and `..._111532`; check them with the same steps as 4e. KEY FINDING: the A40
(EU-SE-1) and RTX 3090 (EU-CZ-1, pod 5 `xeh71n6yl9w6wv`) hosts give containers NO hardware video decoder
(`cuvidGetDecoderCaps ... CUDA_ERROR_NO_DEVICE`, ffmpeg silently falls back to software: 6-8 fps at 8K), so vCPUs
were not the cause. Before any job, test: `ffmpeg -hwaccel cuda -hwaccel_output_format cuda -i V -frames:v 300 -f null -`
must show ~60 fps (PRO 4500 SE US-KS-2: 65 fps). The pipeline's decoder probe reports "cuda" even when NVDEC fails:
make it measure, not just open.

**Rerun (when a ≥16-vCPU card is in stock, ~1.3 h):** create-pod (template eh96nxm3ij, `mounts.global`
cmwjkwk4h000007kwahup6g0x at /workspace, ports 22/tcp, disk 80, env PUBLIC_KEY, minCudaVersion 12.8) → update
`~/.config/dhaka-traffic/pod.env` + `ssh-keyscan` into its known_hosts → `bash tools/pod.sh code` → MCP exec-pod:
`SKIP_DATASET02=1 setsid nohup bash /root/app/tools/pod_setup.sh 3 > /root/logs/setup.log 2>&1 &` (then check
`deadman_sleep` runs) → exec-pod: `tmux new-session -d -s job 'bash /root/app/tools/pod_job_videos.sh
1GEJNexFsbjKqD8z5VZ7tg7sfdc3_uQfq 1VJqPY2mg7YdDRRhUu7rZcBQ5PPvHtnHQ'` → laptop: `setsid nohup bash tools/pod_fetch.sh
> Dataset02/results/pod_fetch_session5.log 2>&1 &` (results land in `Dataset02/results/20261106_*`).
Spend (MCP billing read 10:30): $6.77 billed since 2026-11-16, plus ~$0.6 of session 3 not yet billed and ~$0.18
for session 4: about $7.55 of the $10 limit.

## 4d. SESSION 3 WAS RUNNING when this conversation closed (2026-11-17 ~03:30 UTC) — DONE, see 4e
- Pod `dhaka-fieldtest-3` (id `rgw3kn484vsia9`, RTX PRO 4500 SE, $0.73/h, started 03:15 UTC, Global volume at
  /workspace; ssh details in `~/.config/dhaka-traffic/pod.env`) runs `tools/pod_job2.sh` in tmux `job` since 03:21 UTC:
  video 1 in FULL (downloaded from the owner's third Drive copy `1ARm6Cx4dr8ukCtIy8lrIi1X4OlB0OXft`, which worked;
  a copy is being saved to `/workspace/data/Dataset02/`) and video 2 re-analysed + re-rendered. Logs on the pod:
  `/root/logs/{setup,v1,v2}.log`. Expected done ~04:30-04:45 UTC.
- On the laptop `tools/pod_fetch.sh` runs detached (log `Dataset02/results/pod_fetch_session3.log`): it waits for
  JOB_DONE, downloads to `Dataset02/results/v1` and `Dataset02/results/v2`, then the pod saves to the volume and
  stops itself. Hard stop timer 06:17 UTC. If the laptop was off, results are still in `/workspace/data/results/`
  (`v1.tar`, `v2.tar`) and the pod stopped itself after 45 min.
- Progress seen before closing: video 1 harvest COMPLETE (36,644 frames in 22m53s, 26.7 fps, no errors, no tracker
  reset needed); its stages started 03:45 UTC. Video 2 re-run finished 03:29 UTC (all exit 0).
- Previous results were moved aside: `Dataset02/results/v2_session2` (video 2 after the rules fix) and
  `Dataset02/results/v1_partial_837s_session2`.
- Next: confirm the pod is stopped (Runpod MCP `list-pods`, or the console), check `Dataset02/results/*/stage_*.json`
  and `logs/`, look at `report/index.html`, the annotated videos and a sample of event stills BY EYE (video 1 has
  never been checked end to end: its V5/V12 come from the newly found central line), then report to the owner.

## 4c. Update 2026-11-17 ~09:10 Dhaka time (03:10 UTC), Opus 5.5 lead — read this first
**Results exist for the full video 2** (fresh harvest, every stage, team OCR, annotated video, event clips, report):
laptop copy `Dataset02/results/v2/` (open `Dataset02/results/v2/report/index.html`; annotated video
`Dataset02/results/v2/render/annotated.mp4`), and as `v2.tar` on the Global volume (`/workspace/data/results/`).
Video 1 has only the analysis of its first 837 s (`Dataset02/results/v1/`, no video output), see below.

What happened since 4b:
- The pod job finished video 2 at 01:43 UTC (all stages exit 0). The laptop fetch never ran because
  `tools/pod_fetch.sh` was EDITED WHILE IT WAS RUNNING (bash reads scripts incrementally: never edit a running
  script). The job waited 45 min, saved to the volume and stopped the pod itself (02:28 UTC). Nothing was lost.
- The pods' stop timer never worked: `bash -c 'exec -a deadman_sleep sleep N; runpodctl stop ...'` — `exec`
  replaces the shell, so the stop after it never ran. Correct form (used since):
  `setsid nohup bash -c '( exec -a deadman_sleep sleep N ); . /root/.runpod_env; runpodctl stop pod "$RUNPOD_POD_ID"' &`.
  The pod's own key gets `Unauthorized` for `runpodctl get pod`, but stopping its own pod worked from the job.
- CPU pods cannot mount the Global volume (the deploy form offers no volume for CPU). Reading the volume needs a GPU
  pod: a retrieval pod `dhaka-fieldtest-fetch` (RTX A6000, $0.70/h, id r6jw10augqz30s) was used from 02:44 UTC.
  "Available" cards (RTX 2000 Ada, A40) still failed with "instance not available" once the volume was attached.
- `tools/pod.sh run` does `cd /root/app` first: on a fresh pod create `/root/app` (or sync) before using it.
  `pkill -f <pattern>` inside an ssh command matches the ssh command itself and kills the session: use `pgrep` with a
  bracket trick (`[f]ield_test.py`) or kill by pid.

Fixes made after looking at the full video 2 results:
- **False solid-line violations**: all 230 V5 events came from "lines" that are not paint (the jagged kerb edge of
  the median barrier, outlines of queued vehicles baked into the background). `rules.py` `vet_lines` now lets the
  rules cross only lines the lane engine trusts (`roadrules.trusted_lines`: long, straight, on well-covered road;
  only for real pipeline output; `--opt vet_lines=0` disables). Result on video 2: V5 230 → 0; V12 20 and V13 25
  unchanged. The old events are kept as `rules/events_before_vetting.json`.
- **Unreadable annotated video**: `render.py` `load_marks` now draws only the lines the rules use, no "unknown"
  markings, and only the arrows lanes cite. Video 2 was re-rendered on the pod with both fixes.

Checked by eye on video 2 (6 stills each): prohibited turns (V13) 6 of 6 plausible (left sweeps from the straight
arrow lanes toward the median gap); lane change without indicator (V12) 5 of 6 plausible, 1 a motorbike at the
bottom edge whose path wiggles on the line (confidence 0.24). V12 confidences are low (mostly 0.2-0.45) and
23 more dashed-line crossings had an indicator that could not be judged. A vehicle that cuts left typically gets
both V12 (crossed the dashed line) and V13 (the turn): the same manoeuvre counted twice.
Video 2 numbers: 2,048 tracks; plates for 1,296 vehicles (891 stacked, median 6 frames, sharpness ×1.16);
indicators 230 blinking / 183 not / 1,573 could not be judged; 4 camera views (one of 469 s).

**Video 1 (partial run) has a detector gap**: `roadmarks` misses the central white lane line (solid near, dashed
far; only its far dashed tip L8 is found), so the rules found no crossings to judge. On the 20 s dev clip the same
detector found it. A Sonnet agent was started to find and fix the cause in `roadmarks.py` (short local runs only).
After its fix: re-run roadmarks → roadrules → rules (and plates/indicators unchanged) for video 1 on a pod.

**Video 1 file**: both Drive links (original `1ieplS2v8rO7VH643zMn03car9Pv1et8d` and the owner's fresh copy
`1WDgZbPtHenlxTaBaRH2ewC9mNvZ3lswT`) fail with Drive's "Too many users have viewed or downloaded this file recently"
quota (copies seem to share it). Options: retry after ~24 h (free), or upload the laptop's copy (12 GB at ~1 MB/s ≈
3.5 h; through a GPU pod that idles at ≥ $0.69/h, or straight to the volume via its S3 API, which needs an S3 key
the owner must agree to create).

Money: RunPod balance $8.67 at 02:40 UTC before the retrieval pod (agreed floor $5.00). Global volume 7.7 GB
($0.69/month) holds video 2, `v1.tar`, `v2.tar`, logs.
After the retrieval session (stopped itself at 03:03 UTC): balance $8.49; all three pods show $0.00/h.
Laptop copies: `Dataset02/results/v2` (refreshed: V5 0, V12 20, V13 25, 45 event stills+clips, new annotated video)
and `Dataset02/results/v1` (partial run, no video output).

Renderer fix made after the retrieval (NOT yet in the rendered video): `render.py` `load_marks` let roadmarks'
own lanes keep their polygons and only took `allowed` from roadrules by id, but roadrules renumbers lanes, so the
label "LN2 straight" landed on the verge; now roadrules' lanes replace roadmarks' lanes wholesale, and arrows a lane
cites are drawn even when roadmarks still calls them "unknown" (M15 in video 2's long view).

### Runbook for the next pod session (video 1 in full + video 2 re-render), about 1 h, about $0.75
1. Deploy, preferably with the **Runpod MCP tools** (plugin `runpod@runpod`, signed in with OAuth on 2026-11-17; load skill `runpod:runpod-mcp`, `describe-tool create-pod` first, set `gpu.minCudaVersion` "12.8"), else in the console: PyTorch 2.8 template pinned to **CUDA 12.8.1**, overrides: TCP port 22, env
   `PUBLIC_KEY` = contents of `~/.config/dhaka-traffic/runpod_ed25519.pub`; Storage → Add volume → the Global volume
   `zygomorphic_harlequin_halibut`; a card with ≥ 12 vCPU if possible (CPU is the limit; RTX PRO 4500 worked well,
   RTX A6000 has only 9 vCPU). Put the pod's public IP / TCP port / id in `~/.config/dhaka-traffic/pod.env`.
2. Laptop: `bash tools/pod.sh code` (code + 4 models; seconds), then
   `bash tools/pod.sh run 'bash /root/app/tools/pod_setup.sh 3'` (packages, 3 h hard stop timer, videos from the
   volume or Drive; it prints whether video 1 is available — if not, the job still re-renders video 2).
3. `bash tools/pod.sh run 'tmux new-session -d -s job "bash /root/app/tools/pod_job2.sh"'`
4. Laptop: `bash tools/pod_fetch.sh` (waits for the job, downloads to `Dataset02/results/`, lets the pod stop).
   Do not edit `tools/pod_fetch.sh` or the job scripts while they run.

**Video 1 line detector fixed (2026-11-17, laptop copies only; not yet run on the pod):** the central line was glued
to the stop bar at the bottom of the picture (a T-junction) and the merged blob was dropped as "neither a line nor an
arrow". `roadmarks.split_stop_lines` assumed the bar lies exactly perpendicular to the MEAN flow, which on video 1 is
10° off (converging lanes); it now sweeps ±32° (constants STOP_TILT, STOP_STEP, STOP_KERNEL_PX, STOP_LEN_FACTOR;
tests `StopBarTests`). On the video 1 cache L8 is now the whole central line (solid near, dashed far, change where
the paint changes; checked by eye on `Dataset02/dev/cache/f_v1full/roadmarks/view0_overlay.jpg`) and roadrules trusts
it. Video 2, the 180 s stretch and v1_a keep the same lines; side effect: false "stop_line"/"arrow" pieces in video
2's short view 2 (no rule uses them; the renderer no longer draws uncited markings). Still open: the right edge of
video 1 is two "short" pieces because a parked car hides the middle (L10, L14).
`tools/pod_job2.sh` falls back, when video 1 cannot be downloaded, to re-analysing the 837 s cache in `v1.tar`
(roadmarks → roadrules → rules → report, no video output).


## 4b. Update 2026-11-17 07:10 Dhaka time (01:10 UTC) — read this before section 5
- The owner asked that NOTHING heavy runs on the laptop (low configuration): all processing goes to a pod. The
  laptop stage run described in section 5 was stopped at the plates stage of video 2 and is superseded.
- The team's own plate OCR arrived: `bd_plate_ocr_v4_best.zip` in the repo root is an Ultralytics YOLO11 checkpoint
  (107 classes: digits, 32 class letters, "Metro", 64 districts), copied to `models/bd_plate_ocr_v4_best.pt`. Adapter:
  `surveillance/fieldtest/ocr_v4.py` (`--opt ocr=surveillance.fieldtest.ocr_v4:PlateOCRv4`, tests in
  `tests/test_fieldtest_ocr_v4.py`). Checked by eye on 22 real crops: every legible plate read correctly, class
  letters right where the old model was wrong, nothing returned for non-plates. With a reader other than the old
  model the plates stage now takes the most confident of the raw / fused / final reads and marks disagreeing digits
  as `status: "conflict"` (stacking sometimes hurts or mixes two vehicles).
- Fixes made after the first full-video look: (1) `harvest.py` resets the tracker when it raises instead of ending
  the pass (ids continue above the highest used); (2) `roadrules.py` `_vet_markings`: arrows over ghost background
  are not used (coverage below 0.4 of normal) and an arrow-shaped "unknown" lying along the lane direction is read
  as straight. On the full video 2 this gives lanes 1 and 2 straight-only (the two real arrows) and drops the false
  one; the stage notes "13 % of vehicles turn left" from lane 2.
- New pod `dhaka-fieldtest-2` (id twcapu93z4va2f, RTX PRO 4500, $0.73/h, started 2026-11-17 00:51 UTC) with the
  owner's Global volume `zygomorphic_harlequin_halibut` mounted at `/workspace`. That volume is object storage
  (geesefs): fine for big files, bad for thousands of small ones, so work happens on the pod's local disk and
  `/root/save_to_volume.sh` packs each video's results into `/workspace/data/results/<v>.tar`; the two source videos
  are kept in `/workspace/data/Dataset02/`. The volume keeps billing (about $0.09 per GB per month) until deleted.
- The pod runs `tools/pod_job.sh` in tmux: both videos in parallel (harvest, all stages with the new OCR, annotated
  video, report), then waits up to 45 minutes for `bash tools/pod_fetch.sh` on the laptop (downloads the viewable
  results to `Dataset02/results/`), saves to the volume and STOPS ITSELF. A stop timer also fires 4.5 h after setup.
  RunPod balance was $9.84 before this pod; the agreed limit means it must not go below $5.00.
- Video 1 could NOT be downloaded to the new pod: Google Drive refuses the file after too many downloads in 24 h
  (gdown: "Cannot retrieve the public link ... or have had many accesses"). So in this run video 2 goes through the
  whole pipeline from a fresh harvest, and video 1 runs the analysis stages on the cache harvested on 2026-11-16
  (first 837 s, uploaded from `Dataset02/full/v1`; `/root/job_v1.sh` on the pod): no annotated video and no event
  clips for video 1 until its file is on the volume. To finish video 1 later: retry
  `gdown 1ieplS2v8rO7VH643zMn03car9Pv1et8d` into `/workspace/data/Dataset02/` (or ask the owner to make a copy of
  the file in Drive, which gets a fresh quota), then harvest it fully (the tracker fix is in) and run the stages.
- The old pod entry `dhaka-fieldtest` (stopped, $0.00/h, no disk) can be terminated in the console.
- To use a pod again later: deploy with the same Global volume attached, then `/workspace/data` already has the
  videos and the packed results (`tar -xf` them to `/root/data/full/` to continue without a new harvest).

## 5. State of the run (updated 2026-11-17 06:50 Dhaka time)
- The pod `dhaka-fieldtest` (RTX PRO 4500, $0.73/h, started 2026-11-16 11:02 UTC) no longer answers: it is stopped
  (pause script or its 19:30 UTC stop timer). Spend is between about $5 and $6.2 of the $10 limit. It had no
  persistent disk; the owner should press Terminate on its entry in the RunPod console.
- Video 2: harvested completely, 15,385 frames, no errors. Local copy `Dataset02/full/v2` (457 MB).
- Video 1: the harvest CRASHED at frame 25,107 of 36,644 (68 %) with `numpy.linalg.LinAlgError: Singular matrix`
  raised inside Ultralytics' BoT-SORT during `model.track` (see `Dataset02/full/v1/harvest_errors.json`). The
  partial cache was kept and downloaded: `Dataset02/full/v1` holds the first 837 s with tracks, plate samples,
  road background and indicator data, and is usable as it is. The last 385 s are not harvested.
  Fix to make before any new harvest: in `harvest.py` (`FieldDetector.track_conf` / the harvest loop) catch the
  tracker exception, reset the tracker, log the frame, and continue instead of ending the pass. The remainder can
  then be harvested into its own cache with `--start 25108` (GPU, or slowly on the laptop).
- Stages on the full videos were started on the laptop on 2026-11-17 06:43 with `tools/fieldtest_stages.sh`
  (video 2, then video 1, detached; progress in `Dataset02/full/v2/stages.log` and `.../v1/stages.log`;
  result page `Dataset02/full/<v>/report/index.html`). background, roadmarks and roadrules took under a minute
  for video 2; plates is the long one.
- First full-video finding (video 2, checked by eye on `roadmarks/view3_overlay.jpg`): 4 views (12 s, 2 s, 27 s and
  469 s; 75 unregistered frames). In the long view the dashed line and the solid edge line are right, but the ARROW
  LABELS ARE NOT: the large real arrow in the second lane (M15) came out "unknown" (it was "straight" on the 180 s
  dev stretch), ghost patches of queued vehicles were labelled as straight arrows (M9, M18), and a 20 px blob on the
  verge got "right, confidence 1.0" (M6). The lane-purpose stage therefore marked lanes 1 and 3 straight-only (lane 3
  on a false arrow) and missed lane 2. Treat prohibited-turn results on the full video as UNRELIABLE until the arrow
  step is fixed (ideas: ignore markings in low-coverage / ghost areas, a minimum size, the VLM as second opinion).

## 6. Next steps, in order
0. Read `Dataset02/full/v2/stages.log` and the stage_*.json files to see how far the detached run got and what
   failed; then fix the arrow labelling (section 5) and re-run `roadmarks`, `roadrules`, `rules`, `render`, `report`
   on video 2 (all fast except render). That is the shortest path to a trustworthy first full result.
1. Confirm the downloads (above). The pod is not needed again unless a harvester changes.
2. The stage commands, should they need re-running by hand (`tools/fieldtest_stages.sh <cache> <video>` does the
   same). `meta.json` holds the pod's video path, so pass the local one:
   ```bash
   C=Dataset02/full/v2; V=Dataset02/20261116_143408.mp4
   for s in background roadmarks roadrules plates indicators rules; do
     .venv/bin/python tools/field_test.py stage $s --out $C --opt video=$V || break; done
   .venv/bin/python tools/field_test.py stage render --out $C --opt video=$V --opt only=events
   .venv/bin/python tools/field_test.py stage report --out $C
   ```
   Then a 2-minute annotated sample (`--opt start=.. --opt stop=..`) before the full annotated pass. Same for video 1
   (`Dataset02/full/v1`, `Dataset02/20261116_141252.mp4`). The plates stage runs the old character model on CPU.
3. Look at the results yourself (overlays, event stills, plate sheets) before reporting; agents' own judgements were
   spot-checked only on a few pictures each.
4. Known problems to resolve or state plainly in the report:
   - `v2_b` clip: automatic lanes give 0 prohibited turns where hand-traced lanes gave 1 (track 17). Unexplained.
   - Plates: a track that mixes two vehicles yields a final image of the other plate (v2_b track 71: raw 12-8719,
     final 19-6958, `id_switch_suspected` false); the plate detector sometimes fires on window frames; crops are cut
     at the vehicle box edge (fixing that changes the harvester, which means a new harvest on a GPU).
   - Road markings: false lines on kerbs and vehicle ghosts; small far arrows undecided; other re-framings of video 2
     were not located by the author, so expect several views, some short (roadrules inherits lanes for those).
   - V12: two questionable decisions seen (signal 0.4 s after crossing; lamp lit but judged no blink). V5 currently
     applies to rickshaws and bicycles too: ask the team.
   - Render: lines following the camera pan is unit-tested only; V5/V13 stills and the plates table layout unseen.
   - No recall numbers anywhere. To get them the team must label a stretch (crossings, turns, indicator use).
5. Give the owner the report page and the honest summary. Only after they have seen it: wiring into the live
   pipeline (`violations/engine.py` RULES, UI labels, citations) — not started, by their choice.
6. Update `SUPERVISION.md` (the project tracker) with the outcome.

## 7. Working method that the owner asked for
The lead model orchestrates; Sonnet subagents do the coding, at most four at a time, one owner per file, new files
only. Each of the six agents used 250-560k tokens and together they exhausted a 5-hour usage window once: keep
briefs tight, ask for short reports, and prefer resuming an agent to re-explaining. Agent ids from this session
(resumable with SendMessage while this conversation exists): core `a1a7cc4cc610c1873`, plates `a8f9051ff9487bfc8`,
markings `a0a74717a6764a201`, indicators+rules `ae7ada1e420b54dc8`, turns+roadrules `a758629793c5142a0`,
render+report `a1728983dfe47649e`. If they are gone, start fresh agents from `docs/fieldtest/AGENT_BRIEF.md`.

## 8. If a GPU pod is needed again
Deploy from console.runpod.io (read the "Available" tab; template PyTorch 2.8 pinned to CUDA 12.8.1; 50 GB disk;
TCP port 22; environment variable `PUBLIC_KEY` = contents of `~/.config/dhaka-traffic/runpod_ed25519.pub`), then put
the new host/port in `~/.config/dhaka-traffic/pod.env`. On the pod: `python -m venv --system-site-packages /root/venv`,
`pip install ultralytics==8.4.187 lap gdown onnx onnxruntime-gpu==1.22.0 imageio-ffmpeg` (1.22: newer builds need
CUDA 13 and silently fall back to CPU), videos with `gdown 1ieplS2v8rO7VH643zMn03car9Pv1et8d` (video 1) and
`gdown 1W81jiRDR_nOwi4Mp1F9hiaQG6QRNO1Qh` (video 2) into `/root/data/Dataset02/`, then `tools/pod.sh sync`.
Run long jobs in tmux from a frozen copy of the code, and arm a stop timer (`runpodctl stop pod $RUNPOD_POD_ID`).

Dev clips cut on the pod (re-cut locally with `ffmpeg -ss S -i full.mp4 -t D -c copy -an` if needed): v1_a = video 1
15 s +20; v2_a = video 2 10 s +20; v2_b = 240 s +25; b_long = video 2 330 s +180; c_v1_long = video 1 300 s +120;
c_v2_long = video 2 238 s +100. Their track caches are in `Dataset02/pod_dev_cache/` and `Dataset02/dev/`.

## 4f. 2026-11-21: pipeline live on trafficbd.me (contract: docs/fieldtest/GPU_SERVICE.md)
- Live: Google-only login (3 pinned accounts in /etc/dhaka-traffic.env), GPU jobs (upload or Drive link + optional
  slice), Runpod Serverless endpoint `dhaka-traffic-gpu` (d6h9zsstfef5pq, stock image, no volume), Qwen review
  that auto-issues citations at >= 0.8 with a read plate, else police queue.
- First live run (Drive slice 800-870 s of 20261106_103754): 715 s, A4500, NVDEC 14 fps; 2 V4 motorbikes, Qwen
  violation 0.95 both, plates unreadable -> police queue. False CNG gone; one by-eye-real bike missing (check).
- PAUSED by the owner at ~11:15 Dhaka: endpoint workers max = 0. To resume: set workers max 1 (MCP update-endpoint).
- Open: restrict the Runpod key on the VM (it can list pods); balance $4.52; Global volume deleted.
