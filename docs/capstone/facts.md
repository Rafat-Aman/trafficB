# Facts and numbers (single source for the report and the poster)

Built 2026-12-12 from commit c2f91cc. Every row has a status and a source. Paths are relative to the repository root
unless they start with `M:`, which means the main working tree
(`/home/rafat/Storage/STUDY/spring26/spring26/499B/AI-Traffic-Surveillance-System-for-Dhaka-City`, git-ignored data).

Status labels:
- **measured (Dhaka)** - real Dhaka footage, with ground truth or as stated;
- **synthetic** - simulator or scripted scenario written by the team;
- **external** - published or third-party benchmark, not Dhaka;
- **not measured** - no ground truth exists; no number may be quoted;
- **count** - a plain count of things (files, lines, tests), not an accuracy.

Plates: no real plate text appears in this file. Where a plate matters it is written XX-XXXX.

## 1. Data collected

| Value | Meaning | Status | Source |
|---|---|---|---|
| 7 recordings, 53.1 min in total (3,187 s) | Corridor footage, 11 Dec 2026, 12:25-12:47 Dhaka time, three footbridges on New Airport Road | count | `ffprobe` duration on the 7 files in `M:dataset11december/{kuril,shewra,kurmitola}/` (122.7 + 737.9 + 90.0 + 603.2 + 500.7 + 529.2 + 603.5 s) |
| 3 cameras: Kuril (3 recordings), Shewra (2), Kurmitola (2) | Camera sites of the corridor | count | `docs/CORRIDOR.md` "The data" |
| 4K 30 fps (Kuril, Shewra C001), 4K 60 fps and 8K 30 fps (Kurmitola), portrait 1214x2160 crop (Shewra C003) | Recording formats | count | `ffprobe` as above; `docs/CORRIDOR.md` |
| about 22 GB | Size of the corridor originals | count | `docs/CORRIDOR.md` "The data" |
| 2 videos, 8K, 1,222 s and 513 s (29.0 min) | Field-test footage "Dataset02", 16 Nov 2026 | count | `ffprobe` on `M:Dataset02/20261116_*.mp4`; `docs/FIELDTEST.md` section 2 |
| 2 more 8K videos, about 36,300 frames each (about 20 min each) | Field-test footage 6 Nov 2026 (`20261106_103754`, `20261106_111532`) | count | `docs/FIELDTEST.md` section 4e |
| 1 clip, 121 s, 1242x1440, 29.77 fps | The fixed-camera clip used for tracker and ReID checks (`20261025_092449_side1_1.mp4`) | count | `ffprobe`; `REPORT_RESULTS.md` X2 |
| 2,809 vehicles on the corridor carriageway | Unique vehicles after cross-camera joining | measured (Dhaka) | `M:dataset11december/corridor/view/stats.json` -> `matching.vehicles`; `docs/CORRIDOR.md` "All three cameras" |
| 752 / 978 / 1,079 seen by 3 / 2 / 1 cameras | Coverage of those vehicles | measured (Dhaka) | `stats.json` -> `matching.seen_by`; same counts from `vehicles.json` with Python `Counter(len(v["seen"]))` |
| 2,482 cross-camera links | Links made by the matcher | measured (Dhaka) | `stats.json` -> `matching.links` |
| Classes among the 2,809: Car 768, Motorbike 768, CNG 618, MPV 244, Bus 202, Pickup 104, Leguna 42, Bicycle 21, Truck 20, Easybike 9, Van 6, Bhotbhoti 4, Rickshaw 2, Wheelbarrow 1 | Vehicle mix | measured (Dhaka, detector labels, not hand-checked) | `vehicles.json` with Python `Counter(v["cls"])` |
| 1,303 of 2,809 have a confident plate read | Plated vehicles | measured (Dhaka) | `vehicles.json`, count of non-null `plate` |
| 1,885 lines in the plate-label file | Hand-labelled plate entries (includes unreadable and not-a-plate marks) | count | `wc -l M:Dataset02/labels/plates.jsonl`. Not a count of readable plates. |
| 675 plates labelled blind on the test road; 355 a person could read | OCR test set | count | `docs/OCR_V5.md` "What v5 has to beat" |
| 1,072 hand-checked plate crops in the team's own plate set (865 train, 105 val, 102 test) | Team plate data behind OCR v4 | count | `docs/OCR_V5.md` "The team's own dataset" |
| 80 vehicles hand-labelled for re-ID (47 match, 22 none, 11 unsure) | Check of buses, CNGs, motorbikes, one truck | count | `docs/CORRIDOR.md`; `M:dataset11december/corridor/reid_lab/label_answers.json` (Counter of answers: 47 = 26 + 21 camera names, 22 "none", 11 "unsure") |
| 8,026 files, 328 MB of staged-test results in a private Kaggle dataset | Field-test result folders | count | `docs/fieldtest/STAGED_TEST_2026-11-27.md` |

## 2. Models: accuracy and speed

Not measured, and so not to be quoted: detection mAP of the vehicle detector (needs a held-out Dhaka set), tracking
MOTA/IDF1 (no ground truth), per-rule precision and recall on real footage, refusal rate of the VLM, query MRR.
Source for all five: `REPORT_RESULTS.md` "Not measured" tables and `results/x1_detection.json` to `x7_grounding.json`.

| Value | Meaning | Status | Source |
|---|---|---|---|
| Vehicle detector: YOLOv8s, 80 epochs, 640 px, 16 classes | What `bd_vehicles_best.pt` is. The 499A report said YOLOv11. | count | `SUPERVISION.md` D1 and C-1 |
| Detector mAP on a held-out Dhaka set | - | **not measured in this repository** | `REPORT_RESULTS.md` X1. Training-video provenance of the weights is unknown (`SUPERVISION.md` DEC-2). The final report gives mAP@0.5 0.883 on the detector's own validation set (section 11 below); that is a different test. |
| 0.12 s per frame at 1920 px on the GTX 1650, 6-8 frames a second overall; half precision returns no boxes on this card | Corridor harvest speed | measured (Dhaka footage, laptop) | `docs/CORRIDOR.md` "GTX 1650 note" |
| 23-29 fps at 8K with a hardware decoder on a Runpod pod; 5-7 fps on a cheap 9-vCPU pod | Field-test harvest speed | measured (Dhaka footage) | `docs/FIELDTEST.md` sections 4 and 4e |
| 1,759 ms per frame (mean) detector on CPU at 960 px, i5-11400H, busy machine | CPU cost, no GPU | measured (Dhaka clip, CPU, load average 19) | `REPORT_RESULTS.md` X2; `results/x2_tracking.json` |
| ONNX vs PyTorch: 94.1% of torch's boxes matched (IoU 0.5), same class 99.3%; no reliable speed gain | CPU backend check, agreement not accuracy | measured (Dhaka clip) | `docs/CAPACITY.md` |
| Whole machine saturates at about 3-4 fps on CPU whatever the worker split | CPU capacity | measured (Dhaka clip, noisy) | `docs/CAPACITY.md` |
| ByteTrack 152 tracks, BoT-SORT 147 tracks in 60 s; tracker 3.58 vs 25.42 ms per frame; BoT-SORT agrees with ByteTrack at IDF1 0.976 (agreement only) | Tracker comparison without ground truth | measured (Dhaka clip, proxy) | `REPORT_RESULTS.md` X2; `results/x2_tracking.json` |
| Tracking MOTA / IDF1 / ID switches | - | **not measured** | `REPORT_RESULTS.md` X2 |
| Plate OCR v4 on the test road: 85.9% of readable plates right, 11.5% wrong number (41 plates), 2.5% no reading | Current plate reader (kept) | measured (Dhaka) | `docs/OCR_V5.md` "What v5 has to beat" |
| v4: numbers given on 138 of 188 plates nobody could read; on 1 of 132 non-plates | Over-reading | measured (Dhaka) | same |
| OCR v5 (blur-trained): 40 wrong numbers against v4's 41 on the test road, cost 680 against 697; in the live-style setting 25 wrong against 20 on the validation road. Decision: keep v4 | Tie, no gain | measured (Dhaka) | `docs/OCR_V5.md` "First result (2026-11-29)" |
| Character model `bd_plate_chars.pt`: mAP50 0.968 on 189 test images, 0% wrong numbers at 120-200 px plate width on 167 held-out plates, 0% read at 100 px or less | Earlier plate reader | measured (public NightLPBD data, with simulated blur) | `models/README.md` "Number plates" |
| Plates read at 80 px or wider: 78% (169 of 216) at 120 fps, 18% (45 of 246) in three 8K 30 fps videos | Why plates were missed: motion blur | measured (Dhaka) | `docs/fieldtest/STAGED_TEST_2026-11-27.md` |
| Helmet classifier at threshold 0.9: caught 3 of 11 bare-headed, 0 of 155 helmeted wrongly flagged | Single-crop test, 166 motorbikes | measured (Dhaka, one camera) | `models/README.md` "Helmet classifier" |
| Helmet rule end to end: 0 cases and no bare-headed rider caught on the 237-motorbike held-out stretch | The V6 rule | measured (Dhaka) | same |
| V6 on 8K field-test footage: 11 of 12 sampled "bare-headed" cases were helmeted riders; V6 kept out of reports | Helmet rule fails on 8K front views | measured (Dhaka, 12-crop sample) | `docs/FIELDTEST.md` section 4e |
| Re-ID model on CityFlowV2 S02 (US roads): rank-1 0.560, mAP 0.427; MTMC IDF1 40.54 default, 46.50 two-fold | Team ResNet50-IBN-a model | external | `REPORT_RESULTS.md` X6 (copied from `research/cityflow/README.md`) |
| Within one camera, the team ReID network picks the right vehicle first 97.4% (colour histogram 66.7%, MobileNetV3 69.2%) | 25 s of one clip, early against late crops | measured (Dhaka, same camera, easy) | `REPORT_RESULTS.md` X6 |
| VLM probes: Qwen2.5-VL-3B passed 1 of 3 at first, 3 of 3 after prompt and guard changes | Insufficient-evidence smoke test (not Dhaka cases) | measured (3 synthetic probes) | `models/README.md`; `REPORT_RESULTS.md` X5 |
| Qwen3-VL 2B screen: median 84.7 s per case (n=5); 8B reasoner: median 274.6 s (n=4), on a busy CPU, two photographs | Local CPU latency | measured (Dhaka cases, upper bound) | `docs/VLM.md` "Measured on this machine" |
| VLM accuracy against reviewer verdicts | - | **not measured** | `REPORT_RESULTS.md` X5; `docs/VLM.md` |
| Query panel: 81 tests; retrieval MRR / Recall@k | Tests count; accuracy | count / **not measured** | `docs/QUERY.md`; `REPORT_RESULTS.md` X7 |

## 3. Rules and violations

| Value | Meaning | Status | Source |
|---|---|---|---|
| 13 violation codes V1 to V13 | V10 and V11 are candidates for the VLM only; V12 and V13 run in the field-test pipeline | count | `README.md` "Violations" |
| Simulated rules, default run (detector errors on): speeding 6 of 6, standing in lane 2 of 2, wrong side 2 of 2, 0 false alarms | Regression check, 2-6 events per rule | synthetic | `REPORT_RESULTS.md` X3; `tools/bench_accuracy.py` (seed 0, 180 s) |
| Simulated speed error: MAE 2.08 km/h, bias +0.77, p95 7.11 (detector errors on); MAE 0.50, p95 2.54 (clean) | Speed estimation against simulated truth | synthetic | `REPORT_RESULTS.md` X3 |
| Rule precision and recall on real footage | - | **not measured** | `REPORT_RESULTS.md` X3 |
| Field test, line crossings: 18 checked by eye, 11 correct, 5 borderline, 0 wrong geometry | Early dev clips | measured (Dhaka, by eye) | `docs/FIELDTEST.md` section 4 |
| Field test, prohibited turns: 8 events on 180 s, all 8 real by eye | Video 2, dev stretch | measured (Dhaka, by eye) | same |
| Wrong-way V4, 19 events checked by eye: about 14 real, 2 marginal, 3 false | Field-test stills | measured (Dhaka, by eye) | `docs/FIELDTEST.md` section 4e |
| Indicator (V12): could not be judged in 58% of 48 dashed-line crossings; V12 is a review queue, not an automatic fine | Limits | measured (Dhaka) | `docs/FIELDTEST.md` section 4 |
| Impact score against simulated delay: Spearman 0.90 (calibrated), 0.95 (equal weights), 27 events | Checks the score tracks the simulator | synthetic | `REPORT_RESULTS.md` X4 |
| Impact score against human severity | - | **not measured** | `REPORT_RESULTS.md` X4 |
| Signal control, synthetic 3x3 grid at load 0.8: mean delay 183.5 s (fixed, equal), 135.4 s (fixed, tuned), 71.0 s (max pressure) | Simulator written by the team, not SUMO, not Dhaka data | synthetic | `REPORT_RESULTS.md` OPT; `results/optimize.json` |
| Emergency corridor, simulated: ambulance time 154.4 s without priority, 103.0 s hard corridor | same | synthetic | same |

## 4. Vision-language model on the live site

| Value | Meaning | Status | Source |
|---|---|---|---|
| Live review model: `qwen3-vl-plus` through Alibaba Model Studio's OpenAI-compatible API | Confirms or doubts each flagged case | count | `docs/fieldtest/GPU_SERVICE.md` section 1 and 8 (`QWEN_REVIEW_MODEL`) |
| Runpod Serverless GPU worker runs the video pipeline (detect, track, plates, rules) | The GPU worker does not run the Qwen review in the documented design | count | `docs/fieldtest/GPU_SERVICE.md`; `serverless/README.md` |
| Auto-issue only when verdict = violation, confidence at or above `VLM_AUTO_ISSUE_MIN_CONF`, plate read, no API error | Routing rule | count | `docs/fieldtest/GPU_SERVICE.md` section 8 |
| At most 80 Qwen reviews per job | Cost cap | count | `GPU_SERVICE.md` env table |
| Local fallback cascade: Qwen3-VL-2B-Instruct (screen) then Qwen3-VL-8B-Instruct (reasoner), Q4_K_M | Offline tier | count | `docs/VLM.md` "Models" |
| Staged test on the GPU service: 5 jobs, 2 h 40 min GPU time, USD 1.54 | Cost of one test round (balance 14.52 to 12.98) | measured (Dhaka) | `docs/fieldtest/STAGED_TEST_2026-11-27.md` "Cost" |
| In that test the AI check called all five helmet cases violations at 0.92-0.99 although the riders wore helmets | A VLM false-confirm | measured (Dhaka, by eye) | same, "The helmet test's cases are mostly false alarms" |
| Staged-test events have no scored ground truth | - | **not measured** | same: "no list to score against" |

## 5. Corridor and re-ID

| Value | Meaning | Status | Source |
|---|---|---|---|
| Kuril to Shewra: precision 139/169 = 0.822, recall 139/152 = 0.914 | Links right by plate digits; plate pairs found | measured (Dhaka, plate truth, 2-fold pooled) | Python on `M:.../corridor/view/accuracy_plates.json` (`fold1`+`fold2` `scores`, `links_judged`, `precision`, `truth_pairs`); `docs/CORRIDOR.md` |
| Shewra to Kurmitola: precision 331/371 = 0.892, recall 331/369 = 0.897 | same | same | same |
| Kuril to Kurmitola end to end: precision 150/204 = 0.735, recall 150/193 = 0.777 | One final id across all three cameras | same | same |
| Precision 95% intervals (untuned defaults, VERI-Wild): Kuril to Shewra 0.82 [0.75, 0.87]; Shewra to Kurmitola 0.89 [0.86, 0.92]; Kuril to Kurmitola 0.73 [0.67, 0.78] | Wilson intervals | measured (Dhaka) | `docs/CORRIDOR.md` |
| Plate truth covers mostly cars and MPVs with readable plates | Bias of the truth | measured (Dhaka), caveat | `docs/CORRIDOR.md` "What this can and cannot claim" |
| 80 hand labels: system linked 45 of 47 true matches to the right vehicle, 0 to a wrong one, 2 unlinked (a bus and a motorbike); 22 "none" answers, of which 6 were linked | Non-car check; candidates came from the team model's ranking, so it slightly favours that model | measured (Dhaka) | `M:.../reid_lab/compare.json` (`fastreid_veriwild.labels`); `docs/CORRIDOR.md` |
| Team model on the same 80: 47 of 47 right, 0 wrong | Comparison | measured (Dhaka) | `compare.json` (`team.labels`) |
| Plate precision, VERI-Wild against team model: Kuril to Shewra 0.83 vs 0.77, Shewra to Kurmitola 0.89 vs 0.89, Kuril to Kurmitola 0.74 vs 0.72; recall 0.91 vs 0.84, 0.90 vs 0.89, 0.79 vs 0.74 | Why VERI-Wild was chosen | measured (Dhaka) | `compare.json` `plates_2fold`; `docs/REID_DHAKA.md` "Decision" |
| Kuril to Shewra, about 550 m: 768 vehicles, median 37.2 s (15th-85th percentile 28.8-52.8), 45.6 km/h (32.2-57.8) | Journey 1 | measured (Dhaka) | `stats.json` -> `journeys["kuril->shewra"]` |
| Shewra to Kurmitola, about 370 m: 1,514 vehicles, median 27.1 s (22.1-38.3), 45.7 km/h (33.3-55.3) | Journey 2 | measured (Dhaka) | `stats.json` -> `journeys["shewra->kurmitola"]` |
| Kuril to Kurmitola, Shewra missed them: 200 vehicles, median 68.2 s (51.2-157.4), 45.6 km/h (21.1-58.6) | Journey 3 | measured (Dhaka) | `stats.json` -> `journeys["kuril->kurmitola"]` |
| Distances 553.5 m and 366.6 m along the road | From OpenStreetMap footbridge positions 937.6, 1,491.1, 1,857.7 m | measured (map), **Kurmitola bridge position is an unconfirmed reading** | `docs/CORRIDOR.md` "Where the cameras stand" |
| Camera heights 7.80 / 8.51 / 9.12 / 8.08 m; look-down 35.9 / 27.3 / 30.5 / 22.8 deg | Calibration from lane paint | measured (Dhaka) | `docs/CORRIDOR.md` calibration table |
| Dash period 6.07 m (Shewra) against 6.06 m (Kurmitola), two phones calibrated separately | Scale check, agrees to about 5% | measured (Dhaka) | same |
| A HiAce measures 1.75 m wide (real 1.69-1.88 m) | Width check of calibration | measured (Dhaka) | same |
| Kuril C004: 3,645 of 3,690 stabilisation anchors matched the reference directly | Stabiliser check | measured (Dhaka) | same |
| Re-ID post-processing: mean removed per recording, whitening to 256 dimensions, shrinkage 0.5; 5,213 vectors, 7 recordings; re-ID veto cap 8 | Settings | count | `stats.json` -> `matching.reid_post`; `docs/REID_DHAKA.md` "Decision" |
| Matcher costs fitted on 485 plate-confirmed pairs against 163,441 negatives; median cosine 0.751 (same) vs 0.016 (different) | Fitting data | measured (Dhaka) | `stats.json` -> `matching.costs` |
| Before the final settings, on the earlier build: precision 0.683 to 0.750, recall 0.796 to 0.833 (Kuril to Kurmitola); Kuril to Shewra precision 0.785 to 0.823 | Effect of centring and veto | measured (Dhaka) | `docs/REID_DHAKA.md` Summary 2 |
| Whitening at 256 dimensions: rank-1 on the held-out pair 0.895 | Retrieval | measured (Dhaka) | `docs/REID_DHAKA.md` Summary 3 |
| VeRi-Wild: 30,671 vehicles from Chinese city cameras | Training data of the chosen model | external | `docs/REID_DHAKA.md` Summary 4 |
| One afternoon, one direction, one road; not shown for night, rain or other roads | Scope limit | - | `docs/CORRIDOR.md` |

## 6. Software and tests

| Value | Meaning | Status | Source |
|---|---|---|---|
| 2,141 unit tests passed | Whole suite at commit c2f91cc | count | Run on 2026-12-12, commit c2f91cc: `<venv python> -m unittest discover -s tests -t .`. Not re-run for this file. |
| 55 test files | Files named `tests/test_*.py` | count | `git ls-files tests \| grep -c 'test_.*\.py'` |
| Earlier counts, for history: 1,285 (2026-10-29), 1,096 (2026-10-30 comparison note) | Growth | count | `SUPERVISION.md` Snapshot; `docs/COMPARISON_SHIHAB.md` |

## 7. Deployment

| Value | Meaning | Status | Source |
|---|---|---|---|
| Azure VM, region centralindia, Ubuntu 24.04, 2 vCPU, 4 GB | Live web server (region as given in the brief; the 2 vCPU / 4 GB size is from the 2026-11-21 contract) | count | `docs/fieldtest/GPU_SERVICE.md` top; `deploy/README.md` |
| Caddy (HTTPS, security headers, redirect) in front of FastAPI on 127.0.0.1:8000, systemd sandbox, SQLite | Web stack | count | `README.md` "Security"; `deploy/README.md` |
| Google-only sign-in; admin, police and driver address lists; admin wins on overlap | Access | count | `surveillance/access_policy.py` docstring |
| 46 tables, integrity ok, identical to the live copy | Restore drill | measured (the drill, given by the team) | Brief; not in a file in this tree. Team to attach the drill log. |
| Database snapshot every 15 minutes (gzip, sha256, integrity check); data folder backup every hour; corridor data pulled every 6 hours | Backup schedule | count | `deploy/README.md` lines 191-259 |
| Bucket `trafficbd-data`: private, versioning on, old versions deleted after 30 days, 20 GB free tier | Oracle Cloud storage | count | `deploy/oracle/infra/README.md` |
| Litestream 0.5.20 was tried first and refused (SignatureDoesNotMatch) | Reason for snapshots | count | `deploy/README.md` line 219 |
| Oracle ARM VM move: on hold, no free ARM capacity for days | Status | count | Brief; `deploy/oracle/infra/README.md` ("CAPACITY_WAIT_S" retry) |
| Public map: OpenStreetMap, three camera sites | Landing page | count | Brief; `web/landing.js`; `docs/CORRIDOR.md` |
| Landing visitors reach only the shell, static files, `/privacy`, sign-in routes, two landing endpoints, payment returns, signed links | Public allow-list | count | `README.md` "Security" |
| 38 distinct tables created by `CREATE TABLE IF NOT EXISTS` in `surveillance/*.py` | Schema size in code | count | `grep -o "CREATE TABLE IF NOT EXISTS [a-z_]*" surveillance/*.py`. The 46-table figure is from the restore drill; why the two differ was not checked (virtual and helper tables may count). |

## 8. Project size

Command: `git ls-files` at commit c2f91cc (branch `capstone-report`), lines with `wc -l`. Model weights and binaries are
left out of line counts. Per-folder Python lines: `git ls-files <dir> | grep '\.py$' | xargs cat | wc -l`.

| Value | Meaning | Status | Source |
|---|---|---|---|
| 401 tracked files | All files in git | count | `git ls-files \| wc -l` |
| 218 Python files, 82,303 lines (tests 27,001; `surveillance/` 43,995; `tools/` 4,903; `violations/` 2,325; `training/` 724) | Python size | count | as above |
| 36 JavaScript files, 30,268 lines (includes vendored libraries) | JS | count | as above |
| 12,365 lines of project JS/CSS/HTML (vendor folder left out) | The team's web code | count | `git ls-files web \| grep -v vendor \| grep -E '\.(js\|css\|html)$' \| xargs cat \| wc -l` |
| 11 CSS files 1,505 lines; 15 HTML files 956 lines; 26 shell scripts 2,698 lines; 40 Markdown files 8,305 lines | Others | count | as above |
| 42 commits on this branch; first 2026-10-20, last 2026-12-12 (commit c2f91cc) | History. The history is coarse: several commits hold weeks of work, so it understates the effort. 30 of the 42 commits are dated 11-12 Dec. | count | `git rev-list --count HEAD`; `git log --format=%ad --date=short` |
| 2 commit authors | No ranking of members is given | count | `git log --format=%an \| sort -u \| wc -l` |

## 9. Money (known items only)

| Item | Amount | Source |
|---|---|---|
| Azure VM | covered by student credit (Azure for Students: USD 100 for 12 months, renewable) | `deploy/README.md` lines 22-23; brief |
| Oracle Cloud | Always Free; zero-spend budget alarm set | `deploy/oracle/infra/README.md`; brief |
| Google Cloud (Maps key billing) | USD 30 paid | Brief |
| Runpod GPU, field test, up to 2026-11-17 | about USD 10 billed (agreed limit 10) | `docs/FIELDTEST.md` sections 1 and 4e |
| Runpod GPU, staged test of 2026-11-27 | USD 1.54 | `docs/fieldtest/STAGED_TEST_2026-11-27.md` |
| Runpod total to date | team to fill | no file holds it |
| Domain trafficbd.me (Namecheap) | team to fill | - |
| Kaggle (OCR training) | free tier, no amount recorded | `docs/OCR_V5.md` |
| Alibaba Model Studio (Qwen API) | free trial earlier; current spend team to fill | `docs/FIELDTEST.md` section 1 |

## 10. Conflicts and stale statements found (see also section 11)

1. **Where Qwen runs.** The brief says the Runpod GPU runs the Qwen model. The contract and code say the Runpod worker runs
   the video pipeline, and Qwen (`qwen3-vl-plus`) is called as an API from the web server (`docs/fieldtest/GPU_SERVICE.md`).
   The local Qwen3-VL 2B/8B cascade is the offline option. This file follows the documents.
2. **Detector name.** The 499A plan says YOLOv11; the weights are YOLOv8s (`SUPERVISION.md` D1).
3. **`REPORT_RESULTS.md` is from 2026-10-29/30.** Its X6 section has no Dhaka cross-camera numbers; the final ones are in
   section 5 above. Its test counts are from that date. Its "Not measured" list for X1, X2, X3, X5, X7 is still true.
4. **Shewra to Kurmitola time:** 24 s (early note in `docs/CORRIDOR.md`, preliminary two-camera run) against 27.1 s (final). Use 27.1 s.
5. **Kuril to Shewra precision:** 0.822 (final, `accuracy_plates.json`) against 0.827 (168 links in `compare.json`, a slightly different run). Use 0.822.
6. **Tracker default.** `SUPERVISION.md` T1 says ByteTrack is the default; the corridor and field test use BoT-SORT.
7. **Re-ID default.** `SUPERVISION.md` T5 and `models/README.md` name the team's CityFlow model as default; since 2026-12-12 the corridor embeds with VeRi-Wild when its converted file is present.
8. **`docs/STORAGE.md`** describes local retention and the ingest queue; the cloud backup is in `deploy/README.md`. Both are true; they cover different things.
9. **Kurmitola footbridge position** is "the assistant's reading, please confirm" in `docs/CORRIDOR.md`. The 370 m and km/h figures depend on it.
10. **Table count:** 46 (restore drill) against the 38 names grep finds (38); see section 7.

## 11. The team's final report (Word, 67 pages, dated Dec 2026) and how it relates to this repository

Report: "AI Driven Impact Assessment and Smart Traffic Management System", copy at
`/home/rafat/Storage/STUDY/spring26/spring26/499B/report_update/original/final_report_2026-12-04.pdf`. Page numbers below
are PDF pages (printed page number = PDF page minus 9).

**Which system is which.** The report describes the team's main implementation (Shihab's stack: NestJS backend, Next.js
portals, MongoDB, a Python vision service, Kakoli footbridge footage, YOLOv8s 16 classes with ByteTrack, DINOv2
Vehicle IDs, local Qwen3.5-2B explanations, SSLCommerz payments). This repository is the second implementation, built
from the same vision code (`docs/COMPARISON_SHIHAB.md`): the live site, the three-camera corridor with real re-ID, and
the hosted GPU. Label every number with the system it was measured on.

| Value | Meaning | System, data | Status | Source |
|---|---|---|---|---|
| mAP@0.5 0.883 (precision 0.850, recall 0.815, mAP@0.5:0.95 0.678) | Vehicle detector YOLOv8s on its validation set | report system; detector validation set (different from the Dhaka held-out test not measured here) | measured (validation set) | final report, PDF p. 5 and Table 4.3, p. 46 |
| Plate characters (YOLO11s): mAP@0.5 0.628, precision 0.638, recall 0.607 | Plate character detector validation | report system | measured (validation set) | final report, Table 4.3, p. 46 |
| Helmet classifier top-1 accuracy 0.952 | Validation; did not carry over to the Kakoli camera | report system | measured (validation set) | final report, p. 46 |
| Confirmed plates correct 85.3% (261 of 306), on 1,109 vehicles in one 8K video; 88.5% on plates 150 px or wider; 31.8% of all vehicles read correctly; no plate narrower than 110 px read correctly; motorbikes 0 of 302, CNGs 12 of 250 | Plate reading checked by eye | report system; 8K street video of 6 Nov 2026 (20 min) | measured (Dhaka, by eye) | final report, Table 4.6 and text, pp. 49-50 |
| Simulated second camera: precision 93.9%, recall 78.6% (158 of 201); other scenarios 93.8-94.9% and 78.1-82.1% | Vehicle ID carry-over, DINOv2 + colour histogram, online thresholds | report system; **simulated** second camera (a retouched copy of the clip) | synthetic | final report, Table 4.7, p. 50 |
| 8 rules: buses outside bus stops, speeding, wrong kerb parking, wrong side, solid line, no helmet, lane blocking, banned vehicles (V1-V8); the seven non-speed rules were each triggered at least once in a test | Rule set | report system | count | final report, pp. 5 and 61 (list on p. 61) |
| About 20 FPS (speed box) and about 10 FPS (violations box, 9 FPS with plates) on an RTX 2050 laptop (4 GB); detector 90 FPS on an Apple M5 Neural Engine, 66 FPS GPU; AI explanation 10-25 s; clip about 30 s | Speed | report system | measured | final report, Table 4.8, p. 51 |
| Speed estimate error 2.2 km/h mean, 8.3 km/h at the 95th percentile (3.8 in steady driving), simulated detector noise; no radar or GPS check yet | Speed rule | report system | synthetic | final report, p. 50 |
| Local VLM: 7 of 8 verdicts right (one per rule); two-word look right on about 28 of 34 passed vehicles | AI explanation | report system, local Qwen3.5-2B | measured (small sample) | final report, p. 51 |
| HNSW look-alike index 0.6-1.1 ms for 10,000-200,000 vehicles | Search speed | report system | measured | final report, p. 51 |
| Kakoli test clip 147 s, 12 cases, about 7 min at about 10 FPS | Violation test | report system | measured (Dhaka) | final report, p. 46 |

**Two re-ID results, side by side. They use different methods and different data. Neither improves on or replaces the other.**

| | Report: Vehicle ID | This repository: corridor re-ID |
|---|---|---|
| Method | DINOv2 vector plus colour histogram, with plate and gate checks and online thresholds | fast-reid VeRi-Wild model, per-recording centring and whitening, offline LAPJV assignment within time windows |
| Data | Kakoli clip plus a simulated second camera | three real footbridge cameras, 7 recordings, 11 Dec 2026 |
| Result | precision 93.9%, recall 78.6% | Kuril to Shewra precision 0.822, recall 0.914; Shewra to Kurmitola 0.892 and 0.897; Kuril to Kurmitola 0.735 and 0.777 |
| Truth | the simulation's own known IDs | number-plate reads (two-fold), plus 80 hand labels |
| Status | synthetic | measured (Dhaka) |
| Source | final report Table 4.7, p. 50 | section 5 above |

**Conflict kept visible: who issues a ticket (team decision).**
- The report says an officer checks every case and the system never issues a ticket on its own: section 4.4 (PDF p. 52,
  "makes no guesses about a plate or issues a ticket on its own, and an officer checks each incident"), section 5.1
  (p. 53), section 5.3 (p. 54), and Table 7.2 attribute A4 (p. 60). Also p. 50: "the officer verifies each number before
  sending a ticket".
- The live site (this repository) lets the AI issue a citation itself when it is confident and has read the plate;
  officers review the rest, decide disputes and can file by hand. This is the police role agreed on 2026-12-12 (the police
  portal is designed, not built). Source: `docs/fieldtest/GPU_SERVICE.md` section 8.
- Both are stated as they are. Which one the final text and poster present as policy is a **team decision**.

**Other differences between the report and this repository**
- Detector accuracy: the report gives 0.883 on the validation set; this repository's own tests found no held-out Dhaka set (`REPORT_RESULTS.md` X1). Both are true; they are different tests.
- Re-ID default: the report uses DINOv2; `surveillance/reid.py` in this repository uses a ResNet50-IBN-a model and the corridor uses VeRi-Wild.
- Local VLM: the report uses Qwen3.5-2B; this repository documents Qwen3-VL 2B/8B offline and Qwen3-VL-Plus (API) on the live site.
- Tests: the report was written before 2026-12-12; the 2,141-test figure is for this repository's commit c2f91cc.
- Rules: the report counts 8 rules; this repository documents 13 codes (V1-V13).

## 12. Recording locations (team statement)

| Value | Meaning | Status | Source |
|---|---|---|---|
| Number-plate footage at the Purbachal flyover and the Kuril flyover, 8K phone videos | Field-test footage (Dataset02 and the 6 Nov videos) | count | User's statement of 2026-12-12. `docs/FIELDTEST.md` describes the clips as footbridge footage and names no location; team to confirm which video is where. |
| City-wide tracking demo: Kuril, Shewra, Kurmitola footbridges, filmed at the same time | Corridor | count | `docs/CORRIDOR.md`; user statement |
