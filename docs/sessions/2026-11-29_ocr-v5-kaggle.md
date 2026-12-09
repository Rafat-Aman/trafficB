# Session notes: 2026-11-29 (Dhaka time, UTC+6)

Continues docs/sessions/2026-11-27_vlm-distillation_ocr-blur.md (sections 1-10).

## 1. The team's dataset recovered (00:35-00:55)
- The user downloaded `bd_plates_own_v4` from Kaggle (on Shihab's account): the data v4 was trained on.
  - 1,072 hand-checked real plates in v4's class ids. 1,005 of them are from our two train roads, none from the test
    or validation road.
  - It also holds the team's synthetic-plate generator (not used yet).
  - Unpacked in `Dataset02/public/team_v4/`, without its model files.
- The generator's letter table (synth_plates.py lines 53-54) confirms the letter-name fix of 2026-11-28: ট Ta,
  ঠ THA, ড Da, ঢ DHA, ত TA, থ Tha, দ DA, ধ Dha.
- v4 agrees with 97-99% of its digit boxes, as expected: it was trained on them.
- The builder now reads `classes.txt` and the team's `plates.csv` split. `pick.py` scores each check set separately.
- Bundle rebuilt (00:58), `Dataset02/ocr_v5_kaggle.zip`, 517 MB.
  - Training: 2,508 BLPD + 956 team plates.
  - Validation road: 2,079 boxed pictures + 439 with nothing to read, plus all 1,152 plates for scoring.
  - Check sets: BLPD 170, team 101.
  - No test-road file.
- The user no longer needs to label the train roads: the team's dataset covers them.
- Next: upload the zip as a new version of the private Kaggle dataset, run the notebook, send back `report.md`.

## 2. The Kaggle run (01:21-01:57; results read back 08:30)
- Notebook cell 2 sat silent for minutes: it copied ~12,000 small files off Kaggle's input disk. It now reads the
  pictures where they are (changed 01:13; the copy inside the bundle zip is still the old one).
- On T4 x2 the two runs trained side by side: A_sharp in 14 min, B_blur in 16 min, 30 epochs each. `pick.py` then
  scored v4 and 16 checkpoints in 19 min.
- The user downloaded `ocr_v5_out.zip` to `training/ocr_v5/` (now git-ignored). Unpacked in `Dataset02/ocr_v5_out/`.
- Kaggle's v4 row matches the laptop's v4 validation baseline exactly, so both machines score the same way.
- Validation road (713 plates a person read, 273 nobody could read, 166 not plates), most confident of 3 pictures:

| | v4 | A_sharp, its best (epoch15) | **B_blur last.pt (chosen)** |
|---|---|---|---|
| Correct | 656 | 652 | 662 |
| **Wrong** | 41 | 41 | **37** |
| No read | 16 | 20 | 14 |
| Numbers on plates nobody could read | 61 | 61 | 66 |
| Numbers on things that aren't plates | 17 | 14 | 7 |
| Cost | 582 | 580 | **530** |
| Check BLPD (correct of 170, wrong) | 141, 24 | 151, 17 | 149, 20 |
| Check team (correct of 101, wrong) | 87, 14 | 84, 16 | 85, 15 |

- What it shows:
  - **Sharp fine-tuning (A) didn't help the real road.** 41-49 wrong across its checkpoints. From epoch 10 on it
    lost 3-4 of the team's held-out Dhaka plates. Every A checkpoint was rejected, even though it read the clear
    BLPD photos better (141 -> 151).
  - **With the blur (B), the gain is steady.** Every checkpoint from epoch 5 on is at or below v4's cost
    (578 -> 530), with 37-41 wrong. It isn't one lucky epoch.
  - **The gain is small.** 4 fewer wrong numbers out of 713. Picking the best of 16 checkpoints on this same road
    flatters it a little.
  - B's team check is 85 of 101 against v4's 87: inside the 2-point margin, but only just (1.98 points).
  - B gives numbers on 5 more plates nobody could read, and on 10 fewer things that aren't plates.

## 3. The final exam (test road)
- Rule written down before scoring, the same as the picker's: **v5 replaces v4 only if on the test road it gives
  no more wrong numbers than v4's 41 and has a lower cost than v4's 697.** Otherwise v4 stays. Nothing is tuned
  on this result.
- Model: `bd_plate_ocr_v5_B_blur.pt` (B_blur last.pt), the picker's choice. A_sharp is not scored on the test road:
  choosing between A and B by the test would be tuning to the exam.
- Scored once, 08:37-08:39 (2 min on the laptop). Just before, the laptop re-scored v5 on the validation road and
  got exactly Kaggle's numbers (cost 530).

Test road, most confident of 3 pictures, no threshold (the picker's setting):

| | v4 | v5 (B_blur) |
|---|---|---|
| Correct (of 355 a person read) | 305 | 305 |
| **Wrong** | 41 | 40 |
| No read | 9 | 10 |
| Numbers on plates nobody could read (188) | 138 | 133 |
| Numbers on things that aren't plates (132) | 1 | 2 |
| Cost | 697 | 680 |
| Letter right, when the number was right | 87.4% | 84.8% |

- **By the rule, v5 passes** (40 wrong against 41; cost 680 against 697).
- **Plate by plate it is a tie.** v5 fixes 4 of v4's wrong numbers and makes 3 new ones. 37 plates are wrong in
  both, 33 of them with the same wrong number. The commonest mix-up is still ৯ read as ১ (10 plates).
- **The live pipeline filters readings, and the picker didn't.** `surveillance/anpr.py` reports a number only when
  several crops agree and every digit is at least 0.7 confident. The closest offline setting is "2 of 3 pictures
  agree, digits >= 0.7":

| In the live setting | v4 wrong | v5 wrong | v5 fixes / adds | v4 cost | v5 cost |
|---|---|---|---|---|---|
| Validation road | 20 | 25 | 5 / 10 | 303 | 349 |
| Test road | 34 | 32 | 4 / 2 | 566 | 529 |

- None of these differences is beyond chance (sign tests on the plates that changed: p = 0.30-1.0). The one real
  change: on the validation road v5 gives fewer numbers on things that aren't plates (17 -> 7, p = 0.01).
- v5's confidences run lower. At a 0.95 threshold v4 still reads 66% of the test plates right, v5 only 7%. A
  threshold above about 0.85 would behave very differently with v5.
- **Recommendation (the team decides): keep v4 live.** v5 passes the rule but shows no real gain. In the
  pipeline's own setting, the validation road (where decisions are made) leans to v4. v5 stays in
  `Dataset02/ocr_v5_out/` as a candidate.
- What it teaches:
  - Fine-tuning on sharp public plates alone makes the real road worse. The camera blur brings it back to about
    even, but no further.
  - The remaining mistakes are the same plates for both models, so their cause is in those plates (a label slip, an
    unusual plate, part of a digit hidden), not blur.
  - The picker must also score in the live pipeline's setting, and a winner must not lose there.
- Next (proposed): look at the validation road's plates both models get wrong (33; 23 with the identical wrong
  number). Validation road only: nothing is chosen from the test road.

## 4. Both follow-ups done (08:45-08:50)
- `pick.py` scores the validation road the live way too (`ocr_eval.LIVE` = 2 of 3 agree, digits >= 0.7, checked
  against `anpr.MIN_DIGIT_CONF` by a test) and rejects a checkpoint that loses there. Replayed on the first run's
  numbers, it would have kept v4. 38 tests pass. The bundle zip still has the old picker: re-bundle before the next run.
- `tools/review_plate_mistakes.py` built `Dataset02/ocr_audit/val_shared_wrong.html`: the 33 validation plates both
  models get wrong (23 with the same wrong number), three pictures each, a cause button and a note per plate,
  answers downloadable as JSON. Local only: it holds plates and numbers.

## 5. The review of the 33 shared mistakes (answers 08:59)
- The user marked all 33 (`Dataset02/ocr_audit/val_shared_wrong_review.json`):
  - **My label was wrong: 12.** In 10 both models gave the same number; 2 have the right number in the note.
    1 more ("label", but the two models disagree) needs a look.
  - **Clear plate, model just wrong: 10.** Mostly ৯ read as ১ (and ১ as ৯), on 89-139 px plates.
  - **Part of a digit hidden: 9.** Most have low confidence (0.38-0.78), so the live 0.7 filter drops most.
  - **Other: 2.** One is a pipeline fault: the stacked picture mixed in another vehicle's plate.
- With the 12 labels corrected (preview only, the labels file is unchanged), validation road:
  - v4: 93.4% right, 31 wrong (4.3%); the live way 91.0% right, 11 wrong (1.5%).
  - v5: 94.2% right, 27 wrong (3.8%); the live way 91.9% right, 15 wrong (2.1%).
  - The live-way gap stays: v4 still has fewer wrong numbers there. Keeping v4 stands.
- So about a third of the "wrong numbers" were labelling slips; the model's real weak spot is ৯/১.

## 6. Labels fixed, repeats found, a blind check of the rest (09:05-09:40)
- **12 validation labels corrected** (`tools/fix_plate_labels.py`, new). Each fix is a new line in `plates.jsonl`
  (mode "review", with the reason), so the old answer stays as history; backup taken first. Two of the user's
  notes were typed in Bangla digits, which a first quick check misread; the tool goes through `clean_label`.
- **The user noticed repeats, and they are big.** The tracker splits one vehicle into several tracks, and many
  overlap in time (duplicate tracks):
  - validation road: 713 readable tracks are **253 vehicles** (one plate appears in up to 24 tracks);
  - test road: 355 readable tracks are 325 vehicles; the review page's 33 cards were 28 vehicles.
  - So per-track counts are weighted toward a few vehicles that sat in view. Per vehicle, v4 and v5 make the
    same number of mistakes on the validation road (13.8 and 14.2): v5's 37 vs 41 came from repeated vehicles.
  - The labelling cost too: 460 of the 713 readable validation tracks were repeats of another track. For the
    next road, group tracks by vehicle before labelling.
  - In the live system the same split would give one vehicle several readings (and possibly several citations).
    Not looked at yet.
- **Scoring now counts each vehicle once** (`ocr_eval.summarize(per_vehicle=True)`, report section 1b): the tracks
  of a vehicle seen in n tracks count 1/n. Vehicles are matched by the person's label (same video, same digits),
  so only readable plates are matched. `pick.py` picks on vehicles. The bundle needs rebuilding before the next run.
- Scores, each vehicle once, after the 12 fixes (test road labels not yet checked):

| | Validation road (253 vehicles) | Test road (325 vehicles) |
|---|---|---|
| v4, every reading | 93.2% right, 5.5% wrong | 85.3% right, 12.5% wrong |
| v4, live way | 90.3% right, **1.5% wrong** | 84.7% right, **10.3% wrong** |
| v5, live way | 91.2% right, 2.6% wrong | 82.6% right, 9.5% wrong |

- **Blind check page** (`tools/review_plate_mistakes.py check`): `Dataset02/ocr_audit/check_test_val.html`,
  61 vehicles: every readable test plate where either model disagrees with the label (45), and the validation
  plates not covered by the first review (16). Choices (the old label and the models' readings) in a fixed random
  order, unmarked; repeats merged into one card. Answers download as fixes for `fix_plate_labels.py`.

## 7. The blind check, applied (answers 09:25, applied 09:59)
- 63 tracks (61 cards): **30 labels confirmed, 11 numbers corrected** (all on the test road), **22 now "Can't read"**
  (16 test, 6 validation). On the validation road the user kept their own reading on all 11 plates they could read.
- Final scores, each vehicle once (`--rescore --relabel`; the first scores are kept as `*_before_fixes`):

| | Test road (309 vehicles) | Validation road (250 vehicles) |
|---|---|---|
| v4, every reading | 93.1% right, 4.5% wrong | 94.2% right, 4.5% wrong |
| **v4, live way** | **92.1% right, 3.6% wrong** | **91.6% right, 1.1% wrong** |
| v5, live way | 89.8% right, 3.0% wrong | 92.6% right, 1.8% wrong |
| v4 live way: numbers on plates nobody could read | 116 of 204 tracks | 27 of 279 tracks |

- v4 vs v5, live way, per vehicle: test road 2 vehicles better, 1 worse (p = 1.00); validation 3 better, 7 worse
  (p = 0.34). Still a tie: keep v4.
- **What changed:** of v4's 41 "wrong numbers" on the test road, 11 were label slips and 16 were plates a person
  can't read for sure. On plates a person can read, v4 gives a wrong number about 4% of the time, not 11.5%.
- Caveat: only plates where a model disagreed were looked at again, so these numbers flatter both models a little.
- **The problem that's left:** numbers on plates nobody can read. On the test road, read the live way, v4 gives a
  number on 116 of 204 such tracks (57%), and nobody can check those. The next OCR work should target when to give
  no number, chosen on the validation road.

## 8. Staged violation test prepared (10:20-10:50, nothing run yet)
- The user recorded staged violations on 2026-11-27: a motorbike ridden the wrong way by two people without helmets,
  plus ordinary traffic with line crossings, U-turns and parking. Truth and plan:
  `docs/fieldtest/STAGED_TEST_2026-11-27.md`, written before any analysis. The three staged passes were checked on
  frames: 163642 from 1:50, IMG_0210 at 0:18 and 1:27; wrong way, no helmets (one hangs on the handlebar).
- Parking is not covered by the GPU pipeline; U-turns only where an arrow or sign forbids them.
- **Helmet test switch** added to the site (not deployed yet): a job can add V6 for itself (`extra_rules`,
  `gpu_jobs.TEST_RULES`, a box on the GPU page). V6 cases always go to police review (no driver explanation).
  Tests: test_gpu_jobs and test_vlm_review, 182 pass.
- Runpod (reads 2026-11-29): balance $4.52; endpoint dhaka-traffic-gpu (d6h9zsstfef5pq) idle, max workers **0**
  (must be raised to 1 to run), timeout 2 h; it has cost $0.23 in total so far (one job, 2026-11-21).
- Before the run: deploy (`deploy/push.sh`), max workers 0 -> 1, restrict the Runpod key. After: max workers -> 0.
