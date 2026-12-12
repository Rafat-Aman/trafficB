# Models and algorithms

Built 2026-12-12 from commit c2f91cc. Numbers come from `facts.md`; each card repeats the source. "Laptop" is the team's
GTX 1650 machine (4 GB). "Runpod" is the rented serverless GPU. "Azure CPU" is the live web server (2 vCPU, 4 GB).
"[check]" marks a licence or detail that no local file confirms.

## Summary

| Job | Model or method | Trained or tuned by the team? | Input | Runs on | Headline result (status) | Licence |
|---|---|---|---|---|---|---|
| Vehicle detection | YOLOv8s, 16 classes (`bd_vehicles_best.pt`) | Yes, earlier; training data unknown | 640 px trained, 1920 px used for corridor, 2560 px for 8K | Laptop, Runpod | mAP **not measured** | AGPL-3.0 (Ultralytics) [check] |
| Tracking | BoT-SORT (field test, corridor); ByteTrack (live default) | No | detector boxes | Laptop, Runpod | BoT-SORT agrees with ByteTrack at IDF1 0.976 (proxy); MOTA **not measured** | AGPL-3.0 (Ultralytics) [check] |
| Plate detection | YOLO11 licence-plate model (`plate_detector.onnx`) | No | ONNX, fixed size [check] | Laptop, Runpod | no separate number | AGPL-3.0 |
| Plate reading (OCR) | YOLO-style character detector v4 (`bd_plate_ocr_v4_best.pt`), 107 classes | Yes | plate crop | Laptop, Runpod | 85.9% right, 11.5% wrong (measured, test road) | AGPL-3.0 (Ultralytics) [check] |
| Plate reading, v5 | v4 fine-tuned with blur and public data | Yes | same | Kaggle (trained) | tie with v4, not adopted | as above |
| Helmet check | YOLO11s-cls classifier (`helmet_cls.pt`) | Yes, fine-tuned | 224 px crop | Laptop, Runpod | 3 of 11 bare heads caught, 0 of 155 helmets flagged; not usable on 8K | AGPL-3.0 (Ultralytics) [check] |
| Case review (live) | Qwen3-VL-Plus via API | No | 2 photographs + facts | Alibaba Model Studio (cloud API) | accuracy **not measured** | API terms [check] |
| Case review (offline) | Qwen3-VL-2B screen, Qwen3-VL-8B reasoner, Q4_K_M | No | 768 px photographs | Laptop CPU or Azure CPU (slow) | 84.7 s / 274.6 s per case on a busy CPU (measured) | Apache-2.0 [check for Qwen3-VL] |
| Vehicle re-ID (chosen) | fast-reid BoT R50-IBN-a, VeRi-Wild weights | No (public model) | 256 px | Laptop | Plate precision 0.82 / 0.89 / 0.74 (measured) | Code Apache-2.0; data research-only |
| Vehicle re-ID (team model) | ResNet50-IBN-a, CityFlowV2 + VehicleX | Yes, trained earlier | 320 px | Laptop | CityFlowV2 mAP 0.427 (external); plate precision 0.77 / 0.89 / 0.72 | Team's; data terms [check] |
| Lane calibration | Paint to camera: Hough lines, vanishing point, pinhole fit | Method written by the team | video frame | Laptop | dash period 6.07 vs 6.06 m (measured) | Own code |
| Speed estimation | Least-squares slope of road-plane positions | Own code | calibrated paths | Laptop, Runpod, Azure | 2.08 km/h MAE (synthetic); not checked on real speeds | Own code |
| Video stabilisation | ORB + MAGSAC++ homography to a reference view | Own code | frames | Laptop | 3,645 of 3,690 anchors direct (measured) | Own code |
| Cross-camera matching | Cost matrix + LAPJV assignment | Own code | tracks | Laptop | see re-ID rows | Own code |
| Natural-language query | Rule parser + index + optional VLM | Own code | question | Azure CPU | 81 tests; retrieval **not measured** | Own code |
| Signal optimisation | Max-pressure controller in a team-written simulator | Own code | traffic state | Azure CPU | synthetic only | Own code |
| Impact score | Weighted sum, NNLS calibration | Own code | traffic state | any | Spearman 0.90 vs simulated delay (synthetic) | Own code |

---

## Vehicle detection

- **Job.** Find every vehicle in each frame and name its class.
- **Architecture.** YOLOv8s (small variant), 16 classes: the usual road classes plus CNG, rickshaw, leguna, easy-bike. There is no separate "human hauler" class (folded into Leguna). Source: `SUPERVISION.md` D1, D2.
- **Weights.** `bd_vehicles_best.pt` in the repository root, trained by the team in 499A on Dhaka footage. The 499A report said YOLOv11. The weights are YOLOv8s, 80 epochs, 640 px.
- **Training data.** The team does not know which videos it was trained on (`SUPERVISION.md` DEC-2). Because of that no test set could be shown to be unseen.
- **Input size.** 640 px at training. Used at 960 px for upload clips, 1920 px for the corridor, 2560 px for 8K footage (`docs/FIELDTEST.md`: at 960 px about half of the far vehicles are missed).
- **Runs on.** Laptop (full precision only: half precision returns no boxes on the GTX 1650), Runpod.
- **Speed.** 0.12 s per frame at 1920 px on the GTX 1650 (6-8 frames/s overall); 23-29 fps at 8K on Runpod with a hardware decoder; 1,759 ms per frame on the busy laptop CPU at 960 px. Sources: `docs/CORRIDOR.md`, `docs/FIELDTEST.md`, `REPORT_RESULTS.md` X2.
- **Accuracy.** mAP **not measured**. No held-out Dhaka set exists (`REPORT_RESULTS.md` X1).
- **Licence.** Ultralytics YOLO is AGPL-3.0 [check]; `models/README.md` states AGPL-3.0 for the plate detector it fine-tunes from.
- **Code.** `vehicle_tracker.py`, `surveillance/detector.py`, `surveillance/fieldtest/harvest.py`. Optional ONNX backend: 94.1% box agreement with PyTorch, no proven speed gain (`docs/CAPACITY.md`).

## Tracking

- **Job.** Give each vehicle one id from frame to frame in one camera.
- **Architecture.** Tracking by detection. BoT-SORT adds camera-motion compensation and score fusion. The live default is ByteTrack; the field test and corridor use BoT-SORT (`SUPERVISION.md` T1).
- **Weights, data.** None; both ship with Ultralytics. Re-ID inside the tracker is off.
- **Speed.** 3.58 ms (ByteTrack) and 25.42 ms (BoT-SORT) per frame on CPU.
- **Accuracy.** Only a proxy: 152 against 147 tracks in 60 s; BoT-SORT matches ByteTrack at IDF1 0.976. MOTA, IDF1 and ID switches **not measured**.
- **Known failure.** One run hit a singular matrix in BoT-SORT; the harvest reset the tracker and carried on (`docs/FIELDTEST.md` section 4e).
- **Code.** `surveillance/fieldtest/harvest.py` (`make_detector`).

## Plate detection

- **Job.** Find the number plate in a vehicle crop.
- **Weights.** `plate_detector.onnx`, the `license-plate-finetune-v1s.onnx` file of morsetechlab/yolov11-license-plate-detection (Hugging Face). Not fine-tuned by the team. ONNX cannot execute code when loaded.
- **Licence.** AGPL-3.0 (`models/README.md`).
- **Code.** `surveillance/anpr.py`, `models/README.md` "Plate detector".

## Plate OCR (v4 kept; v5 not adopted)

- **Job.** Read the Bangla plate: six digits, district word, class letter.
- **Architecture.** A YOLO-style character detector with 107 classes. A reading rule on top: a number is reported only when several crops agree and every digit is at least 0.7 sure (`surveillance/anpr.py`). The rule: an unreadable plate is acceptable, a wrong number is not.
- **v4.** `models/bd_plate_ocr_v4_best.pt` (19.2 MB). The team trained it on 1,072 hand-checked Dhaka plate crops plus synthetic plates (69 of the 107 classes had no real plate). The training set was thought lost and was recovered from a Kaggle dataset on 2026-11-29.
- **Test result (blind, test road, 2026-11-28).** Of 355 plates a person could read: 85.9% right, 11.5% wrong, 2.5% no reading. A number was still given on 138 of 188 plates nobody could read. Most errors are look-alike digits. Status: measured (Dhaka). Source: `docs/OCR_V5.md`.
- **v5.** Fine-tuned from v4 on the team's labels, 2,508 BLPD public pictures and an on-the-fly camera-blur model, 30 epochs, SGD, two Kaggle runs (A sharp, B blur). Result: 40 wrong numbers against 41 on the test road; in the live-style setting 25 against 20 on the validation road. A tie. **Decision: keep v4.**
- **Earlier character model.** `bd_plate_chars.pt`, YOLO11n, 320 px, 45 epochs, trained on NightLPBD (CC BY 4.0), mAP50 0.968. Cite: Hasan and Ahsan, IEEE COMPAS 2025 (see `references.md`).
- **Why plates were missed.** Motion blur at 30 fps. At 80 px or wider: 78% read at 120 fps against 18% in three 8K 30 fps videos (`docs/fieldtest/STAGED_TEST_2026-11-27.md`). Advice for filming: 120 fps or a 1/500 s shutter, plates at least 80-100 px wide.
- **Runs on.** Laptop, Runpod.
- **Privacy.** Plates are personal data. Real plate pictures leave the machine only as a private Kaggle dataset. Do not print plate text in the report: use XX-XXXX.
- **Code.** `surveillance/anpr.py`, `surveillance/fieldtest/plates.py`, `ocr_dataset.py`, `plate_degrade.py`, `tools/eval_plate_ocr.py`, `training/ocr_v5/`.

## Helmet check (V6)

- **Job.** Flag a motorbike where someone is bare-headed.
- **Architecture.** YOLO11s-cls image classifier, 224 px, fine-tuned 14 epochs. Votes over many sightings of one bike.
- **Data.** 1,372 helmeted and 227 bare-headed crops from an Indonesian dataset (MIT) plus 157 helmeted and 11 bare-headed Dhaka crops. The Dhaka labels were made by eye by the AI assistant and should be spot-checked (`models/README.md`).
- **Result.** 3 of 11 bare heads caught and 0 of 155 helmets flagged at 0.9. On the 237-bike held-out stretch the rule gave no cases. On 8K front views it flagged helmeted riders (11 of 12 sampled), so V6 is kept out of reports.
- **Code.** `violations/helmet.py`, `surveillance/fieldtest/helmet.py`.

## Vision-language model (case review)

- **Job.** Read the evidence photographs and the measured facts, then say: violation, not a violation, or unsure. It must be able to refuse. A "supported" verdict that does not mention the vehicle type is forced down to "insufficient".
- **Live setup (Azure + API).** `qwen3-vl-plus` through Alibaba Model Studio. Auto-issue only when the verdict is "violation", confidence is at or above a set level, the plate was read and there was no error. Otherwise the case goes to police. A confident "not a violation" still goes to police, labelled. Max 80 reviews per job. Demo mode sends every citation to a test driver. Source: `docs/fieldtest/GPU_SERVICE.md`.
- **Offline setup.** Qwen3-VL-2B-Instruct screens every case; Qwen3-VL-8B-Instruct reasons only on cases the screen escalates (asymmetric rule: missing a real case costs 10, escalating an empty one costs 1). Q4_K_M weights with F16 projectors, run by llama.cpp. Files 1.9 GB and 6.2 GB with SHA-256 in `docs/VLM.md`.
- **Fine-tuning.** None. The task is carried by the prompt.
- **Input.** Two photographs at 768 px; the red label painted out first.
- **Speed.** Median 84.7 s (2B) and 274.6 s (8B) per case on the busy laptop CPU (upper bound).
- **Accuracy.** **Not measured** on real cases. A 3-probe smoke test went from 1 of 3 to 3 of 3. In the staged test of 2026-11-27 the AI check called five helmeted riders violations at 0.92-0.99. Treat the VLM as a reviewer that needs police oversight, as designed.
- **Where it runs.** Cloud API (live); Laptop or Azure CPU for the offline tier. The Runpod GPU runs the video pipeline, not this review [conflict with brief, see `facts.md` section 10].
- **Licence.** Qwen2.5-VL-3B is Apache-2.0 (`models/README.md`); Qwen3-VL [check]. llama.cpp is MIT.
- **Code.** `surveillance/vlm.py`, `vlm_cascade.py`, `vlm_review.py`, `screening.py`.

## Vehicle re-identification

**Job.** Say whether a vehicle at one footbridge is the same as one at the next.

**Chosen: fast-reid BoT R50-IBN-a with VeRi-Wild weights.**
- Architecture: ResNet-50 with instance-batch normalisation, "bag of tricks" head. Input 256 px. Trained on VeRi-Wild, 30,671 vehicles from Chinese city cameras. Used as published (zero-shot), then converted by `tools/reid_lab.py convert-fastreid`.
- After the network: each recording's mean vector removed, whitening to 256 dimensions at shrinkage 0.5, and the matcher may veto a pair (penalty cap 8).
- Licence: fast-reid code is Apache-2.0. VeRi-Wild data terms are **research-only**: fine for the capstone, not for commercial use. The website never runs the network; it shows results only.
- Code: `surveillance/corridor/embedding.py`, `reid_post.py`, `match.py`, `tools/corridor.py embed --weights auto|veriwild|team`.

**Not chosen: the team's own network.**
- ResNet50-IBN-a, 320 px, trained on CityFlowV2 plus VehicleX synthetic vehicles, excluding scene S02 (`reid_resnet50_ibn_a_320_syn_exclS02.pth`). On CityFlowV2 S02 it scores rank-1 0.560, mAP 0.427 (external; US roads).
- Why VeRi-Wild won (`docs/REID_DHAKA.md` Decision, 12 Dec 2026): after a fair test with all seven recordings embedded by both, same post-processing, matcher-level, plate truth, two folds: as good or better on every pair (Kuril to Shewra precision 0.83 against 0.77, recall 0.91 against 0.84; Shewra to Kurmitola equal at 0.89; Kuril to Kurmitola 0.74 against 0.72, recall 0.79 against 0.74). On the 47 labelled non-car matches the team network linked 47 and VeRi-Wild 45, neither made a wrong link. Earlier retrieval-only numbers for VeRi-Wild were on partial galleries and are not comparable.
- Fine-tuning on the team's own footage was proposed (`tools/reid_finetune.py`, dry run only), not done.
- Also tried and rejected: k-reciprocal re-ranking (hurt every pair); zero-shot DINOv2 and CLIP (worse; fusing hurt); set-to-set crop matching (neutral).

**Other cues.** Colour (CIELAB), width, class, travel time and, as a hard rule, two confident identical plate reads (force a match) or two confident different reads (forbid it). Lane position is **not** used.

## Cross-camera matching

- Hard gates: same class group, later in time, average speed over the gap 2-86 km/h.
- Cost terms: travel time (wide for buses), re-ID distance, colour, width. Fitted on 485 plate-confirmed pairs.
- One exact assignment per camera pair with the Jonker-Volgenant algorithm (LAPJV) and a "no match" price. A stricter pass links Kuril to Kurmitola for vehicles missed at Shewra.
- Code: `surveillance/corridor/match.py`. Result: 2,809 vehicles, 2,482 links (`facts.md` section 5).

## Lane calibration (paint only)

- **Job.** Turn picture pixels into metres on the road.
- **Method.** White paint (top-hat filter) to Hough segments, then the vanishing point; the team picks the lines of the carriageway on a numbered overlay; each line is refitted to its own paint; a pinhole camera (focal length, look-down angle, yaw, roll, height) is fitted. Focal length comes from the phone's lens metadata (26 mm equivalent), measured from lamp posts at 66.7 and 66.1 degrees. Scale comes from one assumption: a 3.5 m lane.
- **Rule.** Lane lines are evidence only when painted (or taken from OpenStreetMap). Vehicle behaviour is never used to infer lanes, because Dhaka traffic has little lane discipline.
- **Checks.** Two phones, calibrated apart, give dash periods of 6.07 and 6.06 m. A HiAce measures 1.75 m wide. Known limit: a camera roll of 0.5 degrees would move ground positions by at most 0.33 m across.
- **Code.** `surveillance/corridor/calib.py`; for live cameras `surveillance/autozone.py`, `violations/zones.py`; field test `surveillance/fieldtest/roadmarks.py`, `roadrules.py`.

## Speed estimation

- **Method.** Positions on the road plane from the calibration; speed is the slope of a least-squares line through recent positions, refitted without outliers (`surveillance/speed.py`). It works with dropped frames. In the corridor, paths are Kalman and RTS smoothed with noise that grows with distance.
- **Accuracy.** Simulated: MAE 2.08 km/h with detector errors, 0.50 km/h clean (synthetic). Not checked against a radar or a known-speed vehicle. Corridor speeds (about 46 km/h median) are averages over the gap between footbridges, not spot speeds.

## Video stabilisation

Hand-held phones drift up to 13% of the frame. Every third processed frame is matched to the recording's reference view (ORB corners, vehicles masked, MAGSAC++ homography); frames in between are interpolated. `surveillance/corridor/stabilize.py`; `surveillance/camera_motion.py` for live cameras.

## Natural-language query

- **Job.** Answer questions such as "red bus heading south near Karwan Bazar" by retrieval, then reasoning.
- **Method.** Stage A parses the question by rules (optional LLM, validated) into a structured query. Ranked 10-second segments come from a stored index (SQLite FTS5 over a motion sentence per vehicle per window), with no video read. Stage B routes descriptive questions to index rows and causal ones to a VLM that must cite segments; anything weak becomes "insufficient evidence".
- **Accuracy.** 81 tests, synthetic labelled queries. MRR and Recall@k on real footage **not measured**.
- **Code.** `surveillance/query.py`, `segment_index.py`, `api_query.py`. Source: `docs/QUERY.md`.

## Signal optimisation

- **Method.** Max-pressure signal control (Varaiya's rule, minimum green 15 s) in a mesoscopic simulator the team wrote (not SUMO). Also k-alternative routing and an emergency-vehicle corridor. A 3D page shows it (`/city`).
- **Result.** Synthetic 3x3 grid, load 0.8: mean delay 183.5 s (fixed, equal), 135.4 s (fixed, tuned), 71.0 s (max pressure). Nothing was applied to a real signal. Default demand is invented; saturation flow of 1,200 vehicles per hour per lane is an assumption.
- **Google rule.** Google traffic data is used only when an admin enables it and never in the recommendation or simulation.
- **Code.** `surveillance/optimize/`, `api_optimize.py`, `tools/signal_sim.py`. Source: `docs/OPTIMIZE.md`.

## Impact score

Weighted sum of queue length, speed, occupancy, density and waiting time against a time-of-day baseline; weights fitted by non-negative least squares to excess delay. On 27 simulated events the calibrated score has Spearman 0.90 against simulated delay (equal weights 0.95, so equal weights are kept). Not checked against human severity. `surveillance/impact.py`, `traffic_state.py`.

## Other pieces

- **Evidence seal.** SHA-256 per file and a bundle hash on each citation; `surveillance/citation.py`. Evidence, not prevention: no external timestamp.
- **Dispute re-check.** Driver disputes within 30 days get an advisory 8B re-check (never shown to the driver) and a four-eyes decision by police or admin. `surveillance/disputes.py`.
- **3D page.** three.js, vehicle models in `web/vehicle3d.js`; Google 3D tiles streamed live, never stored (Google's terms).
- **Fines and payment.** SSLCommerz sandbox integration, invoice PDF: `docs/PAYMENTS.md`. By default no fine amount is set; an admin sets each amount with its legal reference, and the team must check them against the law (`docs/PAYMENTS.md`).
