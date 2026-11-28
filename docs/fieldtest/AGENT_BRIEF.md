# Field test — common brief for all build agents (read fully before your own task)

Repo root: /home/rafat/Storage/STUDY/spring26/spring26/499B/AI-Traffic-Surveillance-System-for-Dhaka-City
Project: NSU CSE499 capstone, AI traffic surveillance for Dhaka. The team recorded two 8K phone videos from
footbridges and wants to see, on a rented GPU, whether these work on real footage:
1. number-plate reading (multi-frame stacking, BoT-SORT tracking, motion-blur compensation),
2. persistent painted lane lines (vehicles hide them in some frames),
3. lane rules: solid line = may not cross; dashed line = may cross but must signal with the indicator,
4. prohibited turns: lanes painted with a straight arrow, yet vehicles turn left from them,
5. an automatic road-marking engine that works out what each lane is for.
Each agent builds ONE plug-in of the harness in `surveillance/fieldtest/`. An orchestrator integrates afterwards.

## Hard rules
- Create NEW files only, and only the files your task names. Never edit a file you did not create (if you need a
  change in someone else's file, say so in your report). No git command that changes state. The tree holds the
  owner's uncommitted work.
- No new pip dependencies in code that must run on the laptop: numpy, opencv (cv2 5.0.0), torch, ultralytics
  8.4.187, lap, onnxruntime only. No scipy, no sklearn, no skimage. If a GPU-only extra would clearly help
  (e.g. a learned deblur model), make it an optional import that degrades to the classical path, and say so.
- Laptop: CPU only, 12 threads, 23 GB RAM, the owner is using it. Run Python as `.venv/bin/python` from the repo
  root. Keep local runs short (unit tests, a few frames). Do heavy runs on the pod.
- Do not read `API`, `ADMIN_PASSWORD`, `.env`. Do not touch `data/surveillance.db` or running servers.
- Tests: `unittest`, one test module per agent (`tests/test_fieldtest_<yours>.py`), synthetic data so they run
  in seconds without video or GPU. Run only your own module.
- Code style: plain Python like `surveillance/detector.py`; short docstrings that say WHY. Tunable numbers as
  named constants at the top of the module with a one-line reason each.
- Be honest in your report. A measured "this fails on X" is worth more than a claim that it works. Never tune
  until a number looks good on one clip and then present it as accuracy.

## The harness you plug into (already built — read these files first, they are short)
- `surveillance/fieldtest/harvest.py` — module docstring = the consumer protocol. One decode pass hands every
  processed full-resolution frame to each consumer: `start(meta, out_dir)`, `on_frame(frame, f, t, objs)`,
  `finish()`. `frame` is BGR, display orientation, READ-ONLY. `objs` is `[Obj(tid, cls, conf, box)]`, box =
  (x1, y1, x2, y2) in full-resolution display pixels. A consumer writes only under `<cache>/<its name>/`.
  Auto-loaded consumers: `surveillance.fieldtest.plates:PlateHarvester`,
  `surveillance.fieldtest.background:BackgroundHarvester`, `surveillance.fieldtest.indicators:IndicatorHarvester`.
- `surveillance/fieldtest/cache.py` — `load_meta`, `iter_frames`, `tracks_by_id`, `track_class`, `Obj`.
- `surveillance/fieldtest/stages.py` — post stages are modules `surveillance.fieldtest.<name>` with
  `run(cache_dir, opts) -> dict`; order: background, roadmarks, roadrules, plates, indicators, rules, render, report.
- `surveillance/fieldtest/video.py` — `VideoReader` (handles the rotation tags; `read_at(f)` for single frames).
- CLI: `tools/field_test.py harvest|replay|stage|all`. `replay --out CACHE --only-consumers NAME [--video V]`
  re-feeds frames + cached tracks to consumers WITHOUT re-running detection (track ids stay identical). Use
  replay, not harvest, while developing your consumer.

## Footage
- Video 1 `20261116_141252.mp4`: display 4320x7680 (portrait), 30 fps, 1221.9 s. Fixed camera on a footbridge,
  open multi-lane road, vehicles drive TOWARD the camera (front plates, front indicators). Lane lines: solid near
  the camera, dashed further away, one diagonal merge line on the right, parked vehicles on the right shoulder,
  a bridge beam covers the bottom-right corner. Plates are small and soft at mid distance (~70 px wide, heavy
  phone noise reduction) and grow as the vehicle approaches.
- Video 2 `20261116_143408.mp4`: display 7680x4320 (landscape), 30 fps, 513.1 s. Zoomed footbridge view from
  BEHIND the vehicles (rear plates ~200-300 px wide, brake lamps and rear indicators visible). Dense, slow,
  queueing traffic. White straight-ahead arrows painted in the two right-hand lanes, dashed lane lines, a solid
  edge line on the right. Vehicles cut left across lanes toward a gap in the median at the upper left: that is
  the prohibited turn. The camera framing CHANGES during the video (zoom/pan differ between t=15 s and t=250 s),
  so nothing may assume one fixed view per video.
- Dev clips (stream-copied, same rotation tags): `v1_a` = video 1 from 15 s (20 s long), `v2_a` = video 2 from
  10 s (20 s), `v2_b` = video 2 from 240 s (25 s).
  Laptop: clips `Dataset02/dev/<clip>.mp4`, caches `Dataset02/dev/cache/<clip>/` (tracks at step 2, imgsz 960).
  Pod: clips `/root/data/dev/<clip>.mp4`, caches `/root/data/dev/cache/<clip>/`, full videos
  `/root/data/Dataset02/*.mp4`.
  The caches are SHARED by all agents. You may write only inside your own sub-folder(s) of a cache
  (`<cache>/<consumer or stage name>/`). Never rewrite `tracks.jsonl` or `meta.json`.
  Need other footage (a view change, a lane change, a longer stretch)? On the pod cut your own clip from the full
  video with `ffmpeg -ss S -i full.mp4 -t D -c copy -an /root/data/dev/<yourletter>_<name>.mp4` and harvest it
  into `/root/data/dev/cache/<yourletter>_<name>/` (GPU: `--imgsz 1600 --step 1`).

## The GPU pod (RTX PRO 4500 32 GB, 16 vCPU, 87 GB RAM, costs money per hour, shared by four agents)
- `tools/pod.sh sync` copies the laptop's code to `/root/app` on the pod (rsync --delete: anything else inside
  /root/app is wiped, so write ALL pod outputs under `/root/data/`, never under /root/app).
- `tools/pod.sh run '<command>'` runs in /root/app with the right Python (plain `python`), e.g.
  `tools/pod.sh run 'python tools/field_test.py replay --out /root/data/dev/cache/v2_b --video /root/data/dev/v2_b.mp4 --only-consumers plates'`
- `tools/pod.sh pull <remote> <local>` brings results back (pull small things: JSON, a few JPEGs; put them under
  `Dataset02/dev/pulled/<yourletter>/`, which is git-ignored).
- Look at your own output images (the Read tool shows JPEG/PNG). Judging results by eye on real frames is part
  of the job; a metric alone is not enough here because there is no ground truth yet.
- Etiquette: edit locally, sync, run. Never edit on the pod. Do not install system packages. Do not start jobs
  longer than ~15 minutes; do not leave background jobs running when you finish. Do not process the full videos
  end to end (the orchestrator does that once everything is integrated).

## Shared data contracts (coordinates are ALWAYS full-resolution display pixels)
Views (written by the background plug-in; the camera framing can change, so a video is a list of views):
- `<cache>/background/views.json`:
  `{"version": 1, "views": [{"id": 0, "f0": int, "f1": int, "ref_f": int, "image": "background/view0.jpg",
    "coverage": "background/view0_cov.png", "scale": float}], "motion": "background/motion.jsonl"}`
  `image` = vehicle-free road picture of that view, stored at `scale` (image px = full-res px * scale).
  `coverage` = per pixel, how many unoccluded samples went into it (0 = never seen clear).
- `<cache>/background/motion.jsonl`: one line per processed frame `{"f": int, "view": int, "M": [a,b,tx,c,d,ty]}`
  = 2x3 affine taking that frame's pixels to the view's reference pixels (identity for a static camera);
  `"view": -1` while the camera is moving between views. Helper to expose in `background.py`:
  `load_motion(cache_dir) -> object with .to_ref(f, xy) -> (view_id, (x, y)) or (-1, None)`.
Road markings (written by the roadmarks stage):
- `<cache>/roadmarks/roadmarks.json`:
  `{"version": 1, "views": [{"id": 0,
     "lines": [{"id": "L1", "points": [[x,y],...], "color": "white"|"yellow", "width_px": float,
                "segments": [{"i0": int, "i1": int, "type": "solid"|"dashed"|"unknown",
                              "paint_fraction": float, "confidence": float}]}],
     "markings": [{"id": "M1", "kind": "arrow"|"text"|"stop_line"|"zebra"|"unknown",
                   "arrow": null|"straight"|"left"|"right"|"straight_left"|"straight_right"|"left_right"|"u_turn",
                   "polygon": [[x,y],...], "bbox": [x1,y1,x2,y2], "crop": "roadmarks/view0_M1.jpg",
                   "confidence": float, "source": "shape"|"vlm"}],
     "lanes": [{"id": "LN1", "left": "L1"|null, "right": "L2"|null, "polygon": [[x,y],...],
                "allowed": ["straight", ...], "evidence": ["M1"], "source": "arrows"|"vlm"|"default"}]}]}`
  `points` follow the painted line in order; a segment covers points i0..i1 inclusive. `allowed` uses the words
  straight, left, right, u_turn; an EMPTY list means "unknown, enforce nothing".
Violation events (written by the rules stage): `<cache>/rules/events.json` =
  `{"version": 1, "events": [{"code": "V5"|"V12"|"V13", "title": str, "tid": int, "cls": str, "f": int,
    "t": float, "view": int, "bbox": [x1,y1,x2,y2], "path": [[x,y],...], "confidence": float, "details": {}}]}`
  V5 "Crossed solid lane line" (existing code in the project), V12 "Changed lane without indicator" (new),
  V13 "Prohibited turn" (new).
Plates (written by the plates stage): `<cache>/plates/plates.json` = `{"<tid>": {"cls": str, "final": {"text":
  str|null, "status": str, "confidence": float}, ...}}`.

## Your final report (plain text; read by the orchestrator, not the user)
1. Files created. 2. Public functions/classes with signatures, and any deviation from the contracts above.
3. What you ran on real footage, with numbers, and what you saw in the output images (name the files).
4. Known failure cases and what you did NOT verify. 5. Requests for changes in files you do not own.
