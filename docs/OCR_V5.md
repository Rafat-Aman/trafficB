# Plate OCR v5: data, training and choosing the model

How the next plate reader (v5) is built from the team model v4 (`models/bd_plate_ocr_v4_best.pt`). The goal
follows the project's rule: **an unreadable plate is acceptable, a wrong number is not.** Labelling is described in
`docs/LABELLING.md`; the reasoning and dates are in `docs/sessions/2026-11-27_vlm-distillation_ocr-blur.md`.

## What v5 has to beat

v4 on the test road (675 plates labelled blind, 2026-11-28, `tools/eval_plate_ocr.py`):

| | v4 |
|---|---|
| Plates a person read (355): right number | 85.9% |
| **Wrong number** | **11.5%** (41 plates; 36 of them at confidence 0.9 or more) |
| No reading | 2.5% |
| Numbers given on plates nobody could read | 138 of 188 |
| Numbers given on things that aren't plates | 1 of 132 |

Most wrong numbers are one look-alike digit (৯/১, ৩/৬, ১/২, ৫/৬). A stricter confidence threshold doesn't fix them.

## The data

| Source | Becomes | How |
|---|---|---|
| Train roads (`20261106_103754`, `20261106_111532`), labelled on the page | training pictures | the person's reading is put onto v4's character boxes |
| Validation road (v2), labelled blind | YOLO validation + whole-plate scoring (`eval/val.jsonl`) | same |
| Test road (v1), labelled blind | **nothing here** | scored once at the end, on the laptop |
| The team's own dataset `bd_plates_own_v4` (1,072 real plates, mostly from the train roads) | training pictures; its 102 test plates become a check set | labels already in v4's classes; checked against v4 like a public set |
| Public datasets with character boxes (e.g. BLPD) | training pictures; their test split becomes a "check" set | class names mapped onto v4's, checked against v4 |

Rules the builder (`surveillance/fieldtest/ocr_dataset.py`) enforces:
- **Boxes come from v4, readings from people.** v4 must find exactly six digit boxes, lined up. Detection floors
  of 0.25, then 0.15, then 0.08 are tried. The person's six digits go onto the boxes in reading order. The person's
  district, Metro and letter go onto v4's boxes for them.
- **Nothing is guessed.** If a symbol the person read has no box, or v4 found 5 or 7 digits, the picture goes to
  `rejects.jsonl` (to box by hand later) instead of into training.
- **What nobody could read is painted over.** A district or letter marked "Can't tell" is inpainted, so the model
  is never taught that a real symbol is background.
- **"Can't read" and "Not a plate" become pictures with nothing to read.** These come from the Real frame only. They
  teach the model to give no number.
- **Public datasets are audited.** Each class is compared with what v4 reads in the same boxes. A class v4 mostly
  reads as something else (e.g. their `Ta` = our `TA`) is left out until a person has looked at the letter sheet
  and passed `--accept`. Pictures are also dropped when v4 sees a confident symbol on no box (missing labels), or
  when v4 agrees with almost none of the boxes (mirrored or mislabelled).
- **Duplicates.** Near-identical public pictures are kept once (64-bit difference hash, within 3 bits). At most 4
  pictures of one plate number are kept. A check picture whose number is also in training is dropped from the
  check set.
- **Class order.** The class order is exactly v4's 107 classes, so fine-tuning keeps v4's output layer (verified:
  "Transferred 499/499 items").

### The team's own dataset (`bd_plates_own_v4`, recovered 2026-11-29)

This is the data v4 was trained on. It had been thought lost, but it was still a Kaggle dataset on Shihab's account,
packed 2026-11-15. It is unpacked in `Dataset02/public/team_v4/`, without its `weights/*.pt`.
- `real/`: 1,072 hand-checked plate crops (648 corrected, 424 accepted), YOLO labels in v4's class ids
  (`classes.txt`), and the team's split in `real/plates.csv` (865 train, 105 val, 102 test, grouped by plate text).
- **Where they come from:** 1,005 plates are from **our two train roads** (`20261106_103754`, `20261106_111532`),
  the other 67 from `20261029_153055` and `Kurmitola_lane_violation`. **None** are from the test or validation
  road.
- `synth_code/`: the team's synthetic-plate generator. Its letter table (lines 53-54) defines the team's letter
  names: ট `Ta`, ঠ `THA`, ড `Da`, ঢ `DHA`, ত `TA`, থ `Tha`, দ `DA`, ধ `Dha`. That matches the labelling page's
  table since its fix. The README says 69 of the 107 classes had no real plate and were learned from synthetic ones
  only. The generator is not used yet: running it means reading its 677 lines first.

The build uses it as `--public team=Dataset02/public/team_v4/real`. Its train and val plates are trained on. Its
102 test plates are a second check set: real Dhaka video plates, closer to our use than BLPD's photos. `pick.py`
scores each check set separately and rejects a checkpoint that drops on either one.

### BLPD (the public set in use)

[BLPD](https://github.com/prosensarker4/BLPD) (Sarker et al., PLOS ONE 2026): `LPNR_Dataset`, 7,217 plate crops with
a box on every character. The repository has no licence file. Cite the paper, and ask the authors before
publishing a model trained on it. Download only `LPNR_Dataset/*/images`, `*/labels/*.txt` and `LPNR_data.yaml`,
never its `.pt` or `.cache` files. What the audit found (2026-11-28):
- **Names.** Its class names are nearly v4's: the team's v3 was probably built from it. Seven districts are
  spelled differently, and its `Dha` is ঢ, which v4 calls `DHA` (`ALIASES["blpd"]`). Its other look-alike letters
  already use v4's names: `Ta` ট, `Da` ড, `DA` দ, `Tha` থ, `THA` ঠ.
- **Unusable pictures.**
  - "comb_" pictures are mosaics of four plates with the digits covered by white boxes: left out (not six digits).
  - Synthetic text renders, and numbers repeated up to 288 times: capped at 12 per number and 4 per plate.
- **Stretched pictures.** Every picture was stretched to 640×640: digits are 1.9× taller than wide, against 1.5×
  on our cameras. Pictures taller than 1.7 are widened into our cameras' range.
- **Box geometry.** Some boxes are misplaced. As for our own plates, the class comes from the label and the box
  from v4. A plate with a digit box that has no symbol under it is left out.
- **Leaking splits.** BLPD's own test split shares numbers and near-copies with its training split. The check set
  keeps only the 170 that don't.
- **Rare districts.** Bagerhat, Chapainawabganj and Meherpur were flagged because v4 misreads them. Their pictures
  show the right names, so the build uses `--accept Bagerhat Chapainawabganj Meherpur`.

Result: 2,508 BLPD training pictures (from 7,217).

## The blur (`surveillance/fieldtest/plate_degrade.py`)

Applied on the fly during training. The camera's order is: shrink to a real plate size (60-180 px wide) → motion
smear (straight or shaky) → softness → noise → JPEG → enlarge back.
- **Strength** comes from Dataset02: smear about 2 px (median) and 3-4 px (p90), softness up to sigma 1.4.
- **Readability cap:** smear plus softness together never exceed 1.6% of the plate width. Noise and JPEG are
  milder on small plates. This was set after the preview showed small plates coming out unreadable while keeping
  their labels.
- **What gets blurred:** 40% of public pictures stay sharp. **Our own camera's pictures are never blurred again**:
  they are real video already.
- **Made unreadable:** 5% of pictures (run B) are made unreadable with all labels removed.

Check it by eye before training: `tools/build_ocr_dataset.py preview` writes `Dataset02/ocr_audit/degrade_preview.jpg`.
Every cell except "unreadable" must still be readable by a person.

## Commands (laptop)

```bash
.venv/bin/python tools/build_ocr_dataset.py audit  --public blpd=<path>/BLPD/LPNR_Dataset   # look at the sheets
.venv/bin/python tools/build_ocr_dataset.py build  --public blpd=<path>/BLPD/LPNR_Dataset [--accept CLASS ...]
.venv/bin/python tools/build_ocr_dataset.py preview
.venv/bin/python tools/build_ocr_dataset.py bundle          # -> Dataset02/ocr_v5_kaggle.zip
```

Everything goes under `Dataset02/` (git-ignored): `ocr_v5/` (the dataset, `rejects.jsonl`, `build.json`, audits)
and `ocr_audit/` (audit text, look-alike letter sheets, blur preview). Building reads the labels file without
writing to it, so it is safe while the labelling server runs.

## Training on Kaggle

1. Kaggle → Datasets → New Dataset → upload `ocr_v5_kaggle.zip` → **Private**.
2. Kaggle → Code → Import Notebook → `training/ocr_v5/kaggle_ocr_v5.ipynb` (also inside the zip).
   - Add Input: the dataset.
   - Accelerator: GPU T4 x2 (one T4 works, more slowly).
   - Internet: On.
3. Save Version → Save & Run All. It runs in the background, about 1-2 h.
   - Two runs from v4, identical except for the blur: **A_sharp** and **B_blur**.
   - Each run: 30 epochs, SGD with lr0 0.001 (half of v4's), no mirroring, no mosaic.
   - A checkpoint is saved every 5 epochs.
4. `pick.py` (last notebook cell) scores every checkpoint on whole plates of the validation road:
   - **cost = missed + 10 × wrong + 2 × numbers on plates nobody could read**;
   - it scores the validation road twice: every reading, and the live pipeline's way (`ocr_eval.LIVE`: 2 of 3
     pictures agree, every digit at least 0.7 sure, as in `surveillance/anpr.py`);
   - it also scores the check sets, to catch forgetting.
   - A checkpoint is kept only if it has no more wrong numbers than v4 and a lower cost, doesn't lose to v4 in the
     live setting, and doesn't lose more than 2 points on any check set. (Live scoring was added 2026-11-29, after
     the first run.)
   - Counts are vehicles, not tracks: one vehicle split into n tracks counts 1/n per track (added 2026-11-29;
     713 readable validation tracks are 253 vehicles).
5. Download `ocr_v5_out.zip` from the version's Output. It contains `report.md`, `scores.json`, the chosen
   `bd_plate_ocr_v5_*.pt` and the training curves.

## The final exam (once)

```bash
.venv/bin/python tools/eval_plate_ocr.py --model models/bd_plate_ocr_v5_<run>.pt --split test
```

Compare it with the v4 table above. Don't tune anything on this result. If v5 disappoints, change the training
using the validation road, and label a new road for the next exam.

## First result (2026-11-29)

The first Kaggle run chose B_blur (with the camera blur), last epoch. On the test road it passed the exam rule: 40
wrong numbers against v4's 41, cost 680 against 697. **Recommended: keep v4 for now.**
- Plate by plate it is a tie. v5 fixes 4 of v4's wrong numbers and makes 3 new ones. 33 of the 37 plates both get
  wrong get the same wrong number.
- The live pipeline (`surveillance/anpr.py`) reports a number only when several crops agree and every digit is at
  least 0.7 confident. In that setting v5 gives more wrong numbers than v4 on the validation road (25 against 20).
  None of the differences is beyond chance.
- Sharp fine-tuning (A_sharp) made the real road worse. The blur brought it back to about even.
- Next: look at the plates both models get wrong, on the validation road only:
  `tools/review_plate_mistakes.py <v4 val json> <v5 val json>` writes a local review page
  (`Dataset02/ocr_audit/val_shared_wrong.html`) with a cause button per plate. `pick.py` now also scores the live
  way (re-bundle before the next Kaggle run). Details: `docs/sessions/2026-11-29_ocr-v5-kaggle.md` sections 2-3.

## Guards against overfitting

- **Memorising plates:** the split is by road, so no vehicle or plate number appears in more than one set. Public
  repeats are capped and de-duplicated.
- **Learning the fake blur:** our own pictures stay real. The blur is capped at readable. Runs A and B show whether
  the blur helps on real video at all.
- **Tuning to the exam:** checkpoints are picked on the validation road only. The test road isn't in the bundle.
- **Forgetting:** the learning rate is lower, and the check set of clear public plates is scored for every
  checkpoint. `--freeze 11` (backbone frozen) is available in `train_run.py` if forgetting shows up.

## Privacy

The bundle and `Dataset02/` contain real plates. The labels file and the split are committed to the **private**
repo (see `docs/LABELLING.md`). Plate pictures go to Kaggle only as a private dataset. Reports printed to the
terminal and `report.md` contain counts only.
