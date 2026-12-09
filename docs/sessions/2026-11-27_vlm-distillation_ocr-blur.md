# Session notes: 2026-11-27 (Dhaka time, UTC+6)

Topics: distilling the Qwen VLM, then improving the Bangla plate OCR for blurred and small plates.
Nothing in the pipeline code was changed in this session.

## 1. Distilling the Qwen VLM (discussion only)
- What runs now: the live reviewer `surveillance/vlm_review.py` calls `qwen3-vl-plus` (DashScope API). Locally, the
  cascade has Qwen3-VL-2B and Qwen3-VL-8B (GGUF, llama.cpp).
- Plan:
  - teacher `qwen3-vl-plus`, student Qwen3-VL-2B;
  - response distillation (the API gives text, not logits): log the inputs and the teacher's JSON for every case,
    then LoRA-fine-tune the student on them;
  - deploy as GGUF through `llama-server`.
- Data: we don't annotate whole videos. The pipeline flags cases with a wide net, the teacher labels all of them,
  and people label about 200 cases as a test set, plus the risky teacher labels.
- Current stock: about 250 flagged cases in `Dataset02/results/`. That isn't enough yet.
- Check before starting: whether Alibaba's terms allow training on `qwen3-vl-plus` outputs (if not, use the local
  8B as teacher); the free-trial quota; ethics approval for filming faces and plates.
- Status: parked. The OCR work comes first.

## 2. Plate OCR: what we found
- Model: `models/bd_plate_ocr_v4_best.pt`, the team's model: YOLO11s character detector, 107 classes, 320 px.
- Its saved training settings show:
  - fine-tuned from v3 on Kaggle;
  - stopped by a 1.5 h time limit after 6 of 74 planned epochs, with early stopping off;
  - almost no blur augmentation (`erasing` and `auto_augment` only apply to classification);
  - validation mAP50-95 swinging between 0.914 and 0.951 from epoch to epoch.
- **The annotated dataset v4 was trained on is lost** (2026-11-27). Only the weights remain.
- Dataset02 results (4 videos, about 6,300 tracks):
  - Under 90 px, v4 still "reads" many plates, but its raw, fused and final images give different numbers in
    30-74% of those reads.
  - Plates over 180 px are the sharpest, yet only 37-45% get read in the two 20261106 videos. That isn't a blur
    problem.
  - Measured motion smear: about 2 px median, 3-4 px at p90, at real plate size, in any direction. There is also
    an overall softness of about sigma 1.4 px.
  - The deblurred "final" image gave the most confident read on only 16-21% of plates.
- The old model's 0% wrong numbers was measured on synthetic blurred copies, not on real video.

## 3. Plate OCR: plan agreed so far
1. Label plates from our own videos: v4 pre-reads, a person approves or corrects.
   - Test plates are typed blind (without seeing v4's reading).
   - Record the full reading (district, Metro, class letter, 6 digits), "unreadable" or "not a plate".
2. Training labels: approved readings use v4's boxes; corrections with the same number of characters are mapped
   onto v4's boxes; the rest get their boxes fixed in CVAT or Label Studio.
3. Train v5 from v4 on a Kaggle T4:
   - degrade images on the fly in the camera's order (shrink → blur → softness → noise → JPEG → enlarge), with
     about 40% left sharp, and blur capped at what a person can read;
   - mix in public datasets (NightLPBD, Bangla LPDB-A, Kaggle character sets);
   - lower learning rate, optionally `freeze=11`;
   - two runs, identical except for the blur.
4. Score on the test set: read rate and wrong-number rate per plate width. Repeat in rounds.
5. Watch for three kinds of overfitting (memorising plates, learning fake blur, tuning to the test set) and for
   forgetting.
6. Keep the labels in two private, versioned places. Never commit them to git.

## 4. Videos (organised 2026-11-27 14:22)
All four are in `Dataset02/videos/` (git-ignored). Links are left at the old `Dataset02/2026111*.mp4` paths.
- 4 different roads: 2 incoming (front plates), 2 outgoing (rear plates).
- Direction measured from the data: incoming roads show each track's biggest plate late in the track (v1 89%,
  111532 87%); outgoing roads show it early (v2 62%, 103754 85%).

## 5. Split and labelling page (built 2026-11-27, 15:00-15:20)
- Split by plate count, saved in `Dataset02/labels/split.json` (15:13). Plates 60-400 px wide, on tracks that are one
  vehicle. Detections wider than 400 px were bus name boards and roofs, so they are left out.
  - test = v1 (`20261116_141252`, incoming): 675 plates, blind
  - val = v2 (`20261116_143408`, outgoing): 1,152 plates, blind
  - train = `20261106_103754` (outgoing, 1,535) + `20261106_111532` (incoming, 1,189)
- Labelling page: `tools/label_plates.py` (split / setup / serve / status). Guide: `docs/LABELLING.md`.
  - HTTPS with a private CA whose key is discarded; scrypt password; login limits; SameSite=Strict cookie; strict CSP.
  - Tested: 26 unit tests; a real HTTPS run (certificate checked, TLS 1.1 refused); the page clicked through in
    Chrome.
- Checked on real plates: the team model calls 53 of 60 CNG plates `Tha`, and Dhaka CNG plates carry থ, so lower
  case = dental letter. Cars গ, motorbikes ল/হ, buses ব, microbuses চ, pickups ন are as expected.
- Found: `ocr_v4.parse` upper-cases the class letter in its text, so the text cannot tell ট/ত, ঠ/থ, ড/দ, ঢ/ধ apart.
  The digits are not affected. The page asks the person to choose.
- Git: `Dataset02/`, keys and certificates, `.claude/settings.local.json` and root-level zips are ignored.
  `models/bd_plate_ocr_v4_best.pt` is NOT ignored (the other model weights are committed too).
- Remote access: the laptop is on the Wi-Fi at the router `192.168.0.1`. The first hop after the router is a
  private address (172.16.x), which suggests the ISP uses CGNAT, so port forwarding would not work. Not confirmed:
  compare the router's WAN IP with the public IP. Tailscale is the recommended route (docs/LABELLING.md).

## 6. Next steps
- Run `tools/label_plates.py setup` yourself (the password is shown only to you), then `serve`.
- Label the test road first (300-400 plates, blind), then validation, then train.
- Later: dataset builder (labels → YOLO with v4's boxes), evaluation script, Kaggle notebook.
- Open reminder: restrict the Runpod API key on the VM to the `dhaka-traffic-gpu` serverless endpoint.

## 7. Test road labelled, v4 baseline (2026-11-28)
- Test set finished (labelled 2026-11-27 20:47 to 2026-11-28 01:01): 675 plates. People read 355, could not read
  188, and 132 were not plates.
- `tools/eval_plate_ocr.py` (new) re-reads every labelled plate's three pictures with a model and scores it. v4 on
  test, taking the most confident of its three pictures:
  - Plates people read: 85.9% correct, **11.5% wrong number**, 2.5% no read. Of the numbers it gives, 11.8% are
    wrong (95% upper bound 15.7%).
  - Image choice: the real frame alone is worse (22% wrong). Stacked and sharpened are about equal. "2 of 3 pictures
    agree" is barely better (11.1%).
  - Confidence doesn't separate wrong from right: 36 of the 41 wrong numbers have confidence >= 0.9. Dropping
    readings below 0.9 still leaves 9.7% wrong.
  - Plates people could NOT read: v4 still gives a number on 138 of 188 (65 at confidence >= 0.9). These numbers
    can't be checked. On non-plates it gives a number once out of 132.
  - When the number is right: district 99.0%, Metro 99.3%, letter 87.4% (it mixes গ/ঘ).
  - Wrong numbers are mostly one digit off (33 of 41). The digits are confusable Bangla shapes: ৯→১ (8), ৩→৬ (5),
    ১→২ (5), ৫→৬ (4), ১→৯ (4). Some of these may be labelling slips.
- Meaning for v5: the target is fewer confident wrong digits on look-alike pairs, and refusing plates a person can't
  read. More reads matter less. The old 0% wrong figure came from synthetic data and doesn't hold on real video.

## 8. Public datasets, labels in git, v5 pipeline (2026-11-28, about 10:45-12:20)
- **Labels in git (team decision, the GitHub repo is private):**
  - `.gitignore` now lets only `Dataset02/labels/plates.jsonl` and `split.json` through. Backups, evaluation
    files, built datasets, videos and pictures stay ignored.
  - Commit after each labelling session (docs/LABELLING.md).
  - This replaces "never commit" in section 3, item 6.
- **The "lost" v4 dataset may still exist.** v4's checkpoint shows it was trained on Kaggle from
  `/kaggle/working/plates_v4/data.yaml`. Its starting weights (v3) were loaded from a Kaggle dataset named
  `bd-plates-own-v4` on Shihab's account. Ask him to look in Kaggle → Your Work → Datasets.
- **Public datasets found** (details in the reply of 2026-11-28; downloads need the user's OK):
  - BLPD (GitHub `prosensarker4/BLPD`, PLOS ONE 2026): `LPNR_Dataset` has 7,217 plate crops with character boxes
    in YOLO format, 286 MB. 105 classes, nearly v4's own names, so the team probably built v3 from it. No licence
    file.
  - Bangla LPDB-A (Zenodo, CC BY 4.0, 874 MB): 2,662 cropped plates, 720 of them synthetic, 102 classes (names
    unknown).
  - Syed Nahin Hossain (Kaggle, Apache-2.0, 1.85 GB): VOC boxes, but only 27 classes.
  - MMHQ (Kaggle): 13,629 crops, 102 classes; metadata needs a login.
  - Plate collections without character labels: 2.5k (Zenodo, CC BY 4.0, 296 MB) and NightLPD-BD (Mendeley).
  - Not worth it: NightLPBD (Hugging Face, 2.8 GB), whose classes include fragments of words.
- **Built:**
  - `tools/build_ocr_dataset.py` (audit / preview / build / bundle) with `surveillance/fieldtest/ocr_dataset.py`;
  - `plate_degrade.py` (training blur); `ocr_eval.py` (scoring, shared with Kaggle);
  - `training/ocr_v5/` (`train_run.py`, `pick.py`, `kaggle_ocr_v5.ipynb`);
  - guide: `docs/OCR_V5.md`; tests: `tests/test_ocr_v5.py` (30).
- **Checked on real data:**
  - 31 validation labels: 35 of 42 readable pictures got clean boxes. The rest are listed for hand-boxing (4 digit
    boxes, or no district box).
  - Drawn boxes sit on the right characters, and "Can't tell" letters are painted over.
  - One CPU epoch trained end to end with the blur hook ("Transferred 499/499" from v4), and `pick.py` scored the
    checkpoints.
- **Blur decision from the preview sheet:**
  - Blurring small plates made them unreadable while keeping their labels. Smear and softness are now capped
    together at 1.6% of the plate width, and noise and JPEG are milder on small plates.
  - Our own camera pictures are never blurred again: they are real video. The blur is for sharp public plates.
- Validation plate `v2~1448`: the Real frame caught the tail lights. The label came from Stacked, and the builder
  skips that Real frame by itself.
- Still to do:
  - the user's OK to download BLPD;
  - look at BLPD's look-alike letter sheet (its `Ta`, `Da`, `Tha` names against ours);
  - label about 200 validation plates and some train plates;
  - build, bundle and run on Kaggle.

## 9. BLPD downloaded and audited; letter names fixed; bundle ready (2026-11-28, 12:20-13:10)
- Downloads (user's OK):
  - BLPD's `LPNR_Dataset` (297 MB, sparse git checkout, no `.pt` or `.cache` files) is in `Dataset02/public/blpd/`.
  - Bangla LPDB-A: Zenodo answered 403 (blocks automated downloads), so it must come through a browser.
- **Letter names: the labelling page had two pairs the wrong way round.**
  - v4 (like BLPD, which it was probably built from) calls ট `Ta`, ড `Da` and দ `DA`. The page saved ট as `TA`, ড as
    `DA` and দ as `Da`.
  - Checked on BLPD's letter sheet, v4's reads of it, and v4's reads on our roads (a truck's ট is `Ta`).
  - `labelling.LETTERS` is fixed. No saved label used these letters, so no labels needed changing. The running
    labelling server needs a restart to pick it up.
  - `THA` ঠ, `Tha` থ and `DHA` ঢ were already right. `TA` ত and `Dha` ধ are what's left.
- BLPD findings are in docs/OCR_V5.md:
  - aliases (including `Dha` → `DHA`);
  - masked "comb_" mosaics;
  - synthetic template numbers repeated up to 288 times;
  - stretching to 640×640 (digits 1.9× taller than wide; widened into our cameras' 1.35-1.75);
  - misplaced boxes (snapped to v4's boxes; plates with a misplaced digit dropped);
  - BLPD's leaking test split.
- Build (13:10): 2,508 BLPD training pictures; validation road 247 boxed pictures + 117 "nothing to read"; 205
  validation plates for scoring; 170 check plates; 17 own pictures need hand-boxing.
- Bundle: `Dataset02/ocr_v5_kaggle.zip`, 244 MB. No train-road labels yet, so training is BLPD-only for now.

## 10. Validation road fully labelled; bundle rebuilt (2026-11-29, 00:15-00:30)
- All of the validation road is labelled: 1,152 plates (713 read, 273 can't read, 166 not a plate).
- v4 on the validation road, taking the most confident of its three pictures:
  - 92.0% right numbers and **5.8% wrong** (41 of 713). The road is easier than the test road (11.5% wrong):
    rear plates, and bigger.
  - Numbers on 61 of the 273 plates nobody could read.
  - Half the wrong numbers are on 110-139 px plates (21 of 41).
- Rebuilt and re-bundled: `Dataset02/ocr_v5_kaggle.zip`, 509 MB.
  - Training: 2,508 BLPD pictures.
  - Validation road: 2,079 pictures with boxes and 439 with nothing to read, plus all 1,152 plates for scoring.
  - 170 check plates.
  - 60 own pictures need boxes drawn by hand.
- Next:
  - commit the labels;
  - run the bundle on Kaggle (first experiment: public plates only);
  - label train-road plates (500-1,000), then rebuild for run 2;
  - test road once at the end.
