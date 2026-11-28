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
