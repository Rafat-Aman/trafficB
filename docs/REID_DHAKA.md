# Vehicle re-ID on Dhaka roads: measurements and plan (corridor, 2026-12-11)

This note asks how well the appearance vector finds the same vehicle at the next footbridge camera (Kuril → Shewra
→ Kurmitola), and what makes it better on Bangladeshi traffic. It was written by the ReID lab session of 2026-12-11,
between 18:55 and 20:45 Dhaka time.

- Code: `surveillance/corridor/reid_lab.py` (the benchmark), `surveillance/corridor/reid_post.py` (the change to
  wire in), `tools/reid_lab.py` (the CLI), `tools/reid_finetune.py` (proposal only), `tests/test_reid_lab.py`.
- Outputs go to `dataset11december/corridor/reid_lab/`, which is git-ignored because crops and plates are
  sensitive.

## Summary

1. **The team ReID network already carries the cross-camera matching.** It ranks the right car first among the
   plausible candidates in 80–91% of plate-confirmed cases. Travel time alone does that in 32%, and colour, width
   and class together in 7%.
2. **Recommended now (safe):**
   - centre the vectors per recording;
   - let appearance veto a pair by raising the ReID penalty cap from 4 to 8.

   Over the whole corridor (Kuril → Kurmitola, the same final vehicle id by any route, 2-fold): precision
   0.683 → 0.750 and recall 0.796 → 0.833. On Kuril → Shewra, precision goes 0.785 → 0.823. No camera pair gets
   worse.
3. **Promising, needs labels first:** PCA whitening of the centred vectors.
   - It is the clearest retrieval gain on the held-out pair (Shewra → Kurmitola, 133 pairs never used for tuning):
     at 1024 dimensions, rank-1 goes 0.797 → 0.977, mAP +0.109 [+0.069, +0.151], 24 wins and 0 losses. At 256
     dimensions it is 0.895, +0.058 [+0.026, +0.095].
   - Inside the matcher it helps only when appearance is given a near on/off weight, fitted on plate-read cars that
     are almost perfectly separable. Before that weight is trusted for CNGs, motorbikes and buses, those classes
     need ground truth. The labelling page below collects it.
4. **What did not help:**
   - k-reciprocal re-ranking: it hurts on every pair.
   - Zero-shot DINOv2 or CLIP, alone or fused: they are much worse, and fusing them in hurts.
   - Set-to-set crop matching and top-3 crops instead of the built top-6: neutral.

   **What did help, besides centring and whitening:** the public **VeRi-Wild** model (fast-reid zoo, BoT
   R50-IBN-a), zero-shot. It is the same architecture as the team model, trained on 30,671 vehicles from Chinese
   city CCTV.

   | Pair | Team model rank-1 | VeRi-Wild rank-1 | mAP change [95% CI] | Wins/losses |
   |---|---|---|---|---|
   | Kuril → Shewra (dev) | 0.907 | 0.981 | — | — |
   | Shewra → Kurmitola (test) | 0.797 | 0.925 | +0.076 [+0.033, +0.118] | +20/−3 |

   Fused with the centred team model it reaches 0.947 on the test pair. A wilder, bigger training set transfers to
   Dhaka better than CityFlow does.

   Its matcher-level effect is not measured yet: that needs vectors for all ~2,700 vehicles, about 3–5 minutes on
   the GPU once the harvest queue is done (see "Reproduce").

   Licence note: fast-reid's code is Apache-2.0, but VERI-Wild's data terms are research-only. That suits the
   capstone; check before any commercial use.
5. **The plate truth is at its ceiling for cars.** On Shewra → Kurmitola:
   - 131 of 155 judged links have equal digits, and 19 are one digit apart (almost surely OCR misreads);
   - one link is clearly wrong.

   Further ReID gains can only show on the vehicles plates cannot check.
6. **A scoring artifact in `evaluate.plate_check`:** the Kuril → Kurmitola recall counts only direct skip links,
   so it shows 0.11. Counted by the final vehicle id, the same run's recall is 0.80. See integration step 3.

## Decision (12 Dec 2026)

- **In the pipeline:** each recording's mean vector removed, then whitening to 256 dimensions at half strength
  (chosen on the team's 47 labelled non-car matches: 47/47 linked right, and plate precision Kuril → Shewra up from
  0.77 to 0.81 with the team network), and the appearance penalty may veto a link (cap 8, twice the no-match price).
- **Network:** fast-reid's VERI-Wild model replaced the team's after a fair test (every vehicle of all seven
  recordings embedded by both; full galleries; same post-processing; matcher-level, 2-fold on plates): as good or
  better on every plate-checked pair, two fewer links on the labelled non-car set and no wrong ones. Numbers:
  docs/CORRIDOR.md "All three cameras". Research-only training data.
- **Earlier retrieval-only numbers for VERI-Wild, DINOv2 and CLIP** in this file were measured on galleries that
  covered only part of the vehicles (their feature files were subsets), which inflates rank-1. `tools/reid_lab.py
  bench` now marks such results "[SUBSET gallery: not comparable]". Only the full-gallery comparison above counts.
- **Not done:** fine-tuning on our own footage (the plan below). With VERI-Wild in place the case for it rests on the
  non-car classes, which need more labels first.

## What the literature offers, and what fits a Dhaka corridor

Source: Zhedong Zheng's list, https://github.com/layumi/Vehicle_reID-Collection, read 2026-12-11. These are the
entries that apply to three hand-held phone cameras on footbridges, a mixed fleet, and a 4 GB laptop GPU:

| Idea (from the list) | What it means here | Status |
|---|---|---|
| AI City 2020 1st place (layumi/AICIty-reID-2020) and 2021 2nd place: post-processing | Camera-aware feature centring, k-reciprocal re-ranking, query expansion | **Measured below.** Centring helps; re-ranking does not. |
| Model ensembles (all the AI City winners) and public vehicle-ReID models (VERI-Wild, VehicleID in the dataset list; fast-reid model zoo) | Add a second, differently trained model and fuse the scores | **Measured below.** DINOv2 and CLIP (general-purpose) hurt. The VERI-Wild ReID model helps clearly. |
| VehicleX / "Simulating content consistent vehicle datasets" (ECCV 2020) | Synthetic vehicles | Already in the team model (CityFlowV2 + VehicleX). No synthetic CNGs, rickshaws or legunas exist. |
| Unsupervised domain adaptation ("UDA ReID: theory and practice", PR 2020; "Progressive adaptation", IJCAI 2020; VR-PROUD; the clustering and pseudo-label rounds of the AI City teams) | Train on our own unlabeled footage with pseudo-identities | **Proposed** (see "Fine-tuning"). Script written and dry-run only. |
| Space-time prior ("Vehicle ReID with the space-time prior", CVPR-W 2018; "Visual-spatio-temporal path proposals", ICCV 2017) | Travel-time gate and cost | Already in `match.py`. |
| Video / set-based ReID ("PhD learning", CVPR 2021) | Compare a vehicle's set of crops, not one average | **Measured below** (set-to-set similarity). |
| Orientation and viewpoint-aware models (VANet, PVEN, SPAN, ...) | Different views of one vehicle | Low priority: all three bridges see the *rear* of this carriageway's traffic from a similar height (pitch 23–36°). |
| GPU fast re-ranking | — | Not needed: the gates leave about 50 candidates per query. |

Why AI City models fall short on Bangladeshi roads (from the footage and the class mix):

- **Classes AI City never had:** CNG auto-rickshaws, rickshaws, legunas, easybikes, human haulers. The team model
  saw only cars, SUVs, vans, buses and trucks on American roads.
- **Fleet look-alikes:** CNGs are all the same green, and buses of one company share a livery. Appearance alone has
  a ceiling there; travel time, plates and painted bus numbers must carry it.
- **Motorbikes:** the identity is the rider's clothes and luggage, not the vehicle.
- **Phone footage:** motion blur, rolling shutter, compression, and night or haze in other sessions.
- **Dense, occluded traffic:** crops often include parts of the neighbouring vehicles.

## The benchmark (`tools/reid_lab.py bench`)

**Ground truth.** Plates, by six digits, the same rule as `evaluate.plate_check`: both reads confident (≥ 0.8),
the same digits, and 0 < gap < 900 s.

**Protocol.** The query is the vehicle at the later camera. The gallery is the earlier camera's vehicles that pass
the matcher's own hard gates against it: same class group, earlier, implied speed 2–86 km/h. Scores:

- rank-1: is the right vehicle the most alike?
- mAP: one right answer per query, so AP = 1 / its rank.
- bootstrap 95% intervals over queries.
- methods compared paired on the same queries: the mAP difference with its interval, rank-1 wins and losses, and a
  sign test.

A "time-only" gallery (any class, 0–900 s) gives the same numbers here, because cross-class candidates never
outrank.

**Data** (all recordings with vectors at 19:45):

| Camera | Recording | Vehicles |
|---|---|---|
| Kuril | C004 | 912 |
| Shewra | C001 | 900 |
| Kurmitola | 122716 | 932 |

Plate-known pairs:

- Kuril → Shewra: 54. This was the development set; the settings were chosen here.
- Shewra → Kurmitola: 134 (133 inside the gates). This is the test set.
- Kuril → Kurmitola: 54.

They are 190 cars, 48 MPVs, 3 buses and 1 pickup, and no CNG, motorbike or truck. Median gated gallery: 52 at
Kuril → Shewra, 216 at Shewra → Kurmitola.

### Retrieval: gated rank-1 / mAP, change in mAP against "as built" [95% CI], rank-1 wins/losses

| Method | Kuril → Shewra (dev, n 54) | Shewra → Kurmitola (test, n 133) | Kuril → Kurmitola (n 54) |
|---|---|---|---|
| team, as built (quality-weighted top-6 crops) | 0.907 / 0.951 | 0.797 / 0.874 | 0.907 / 0.939 |
| + centre per recording | 0.944 / 0.969, +0.019 [−0.006, +0.053] | 0.812 / 0.881, +0.007 [−0.020, +0.037], +7/−5 | 0.926 / 0.952, +0.013 |
| + centre + PCA 256 whitened | 1.000 / 1.000, +0.049 [+0.012, +0.096] | **0.895 / 0.932, +0.058 [+0.026, +0.095], +16/−3, p = 0.004** | 0.944 / 0.963, +0.024 |
| + centre + PCA 1024 whitened | 1.000, +0.049 | **0.977 / 0.982, +0.109 [+0.069, +0.151], +24/−0** | 0.981, +0.043 |
| k-reciprocal re-ranking (k1 20, k2 6, λ 0.3) | 0.815 / 0.896, −0.054 [−0.105, −0.017] | 0.722 / 0.824, −0.050 [−0.085, −0.019], +3/−13 | 0.667 / 0.798, −0.141 |
| centre + k-reciprocal, other camera only | 0.944 / 0.969 (= centre) | — | — |

Whitening rises steadily with the number of PCA dimensions on the test pair:

| PCA dims | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| rank-1, Shewra → Kurmitola | 0.73 | 0.87 | 0.90 | 0.93 | 0.98 |

A steady trend, not one lucky setting. Below 128 dimensions it loses information and hurts.

Per-crop vectors (dev pair only; only the 345 vehicles the benchmark needs were embedded on the CPU):

| Method | rank-1 / mAP | Change in mAP against "as built" |
|---|---|---|
| team, top-3 crops, plain mean | 0.870 / 0.935 | −0.015 |
| team, centred, set-to-set (each crop's best match, averaged both ways) | 0.926 / 0.960 | +0.009 (+3/−2) |
| CLIP ViT-B/16 (OpenAI), zero-shot | 0.463 / 0.633 | −0.317 [−0.420, −0.225] |
| CLIP centred / centred set-to-set | 0.556 / 0.699; 0.630 / 0.743 | — |
| fuse team + CLIP (centred, z-scored sum) | 0.870 / 0.927 | −0.023 [−0.085, +0.032] |
| DINOv2 ViT-S/14, zero-shot | 0.463 / 0.588 | −0.362 [−0.468, −0.258] |
| DINOv2 centred | 0.556 / 0.639 | — |
| fuse team + DINOv2 (centred) | 0.741 / 0.845 | −0.106 [−0.173, −0.046], p = 0.012 |
| VeRi-Wild BoT R50-IBN (fast-reid zoo), zero-shot, 256 px, GeM p 3 | 0.981 / 0.991 | +0.040 [+0.000, +0.090], +5/−1 |
| VeRi-Wild, centred | 0.981 / 0.991 | +0.040 |
| fuse team + VeRi-Wild (both centred) | 1.000 / 1.000 | +0.049 [+0.012, +0.096] |

The same comparison on the **test pair**, Shewra → Kurmitola (n 133; all galleries embedded):

| Method | Rank-1 | mAP | mAP change [95% CI] | Wins/losses, p |
|---|---|---|---|---|
| team, as built | 0.797 | 0.874 | — | — |
| team + centre | 0.812 | 0.881 | +0.007 | — |
| **team + centre + PCA 1024 whitened** | **0.977** | **0.982** | **+0.109 [+0.069, +0.151]** | **+24/−0, p < 0.001** |
| VeRi-Wild, zero-shot | 0.925 | 0.949 | +0.076 [+0.033, +0.118] | +20/−3, p < 0.001 |
| VeRi-Wild + centre | 0.932 | 0.954 | +0.081 [+0.039, +0.124] | +21/−3 |
| fuse team + VeRi-Wild (both centred) | 0.947 | 0.965 | +0.091 [+0.052, +0.133] | +22/−2 |

Results: `reid_lab/veriwild_check.json`.

General-purpose image features do not tell two similar cars apart. Only the ReID-trained network does, so
adaptation must fine-tune that network, not replace it.

### What the matcher's cues do on their own (dev pair, gated rank-1)

| Cue | Rank-1 |
|---|---|
| travel time | 0.315 |
| colour + width + class | 0.074 |
| both | 0.333 |
| ReID | 0.907 |
| ReID + time | 0.926 |
| all, as the matcher adds them | 0.944 |
| all, with centred ReID | 0.981 |

### Inside the matcher (`match.link` without plates, 2-fold by timeline halves as `tools/corridor.py eval`)

Counted by the final vehicle id (any route), on the test half of each fold.

- **P:** among the pairs given one id where both have a confident plate, the share with the same digits. "1-digit"
  also counts digits one apart as right.
- **R:** the share of plate pairs that got one id.

The real `match.py` code is used, with the vectors post-processed and the penalty cap changed in memory. Full
numbers are in `reid_lab/integration_check.json`.

| Setting | Kuril → Shewra P (1-digit) / R | Shewra → Kurmitola P (1-digit) / R | Kuril → Kurmitola P (1-digit) / R |
|---|---|---|---|
| as today | 0.785 [0.67, 0.87] (0.862) / 0.944 | 0.845 (0.968) / 0.978 | 0.683 [0.56, 0.78] (0.778) / 0.796 [0.67, 0.88] |
| penalty cap 8 only | 0.810 (0.889) / 0.944 | 0.845 (0.968) / 0.978 | 0.705 (0.803) / 0.796 |
| **centre + cap 8 (recommended)** | **0.823 [0.71, 0.90] (0.903) / 0.944** | **0.846 (0.968) / 0.985** | **0.750 [0.63, 0.84] (0.850) / 0.833 [0.71, 0.91]** |
| centre + whiten 1024 + cap 8, fit limits widened (slope hits 0.003: near on/off) | 0.881 [0.78, 0.94] (0.966) / 0.963 | 0.841 (0.962) / 0.985 | 0.790 [0.67, 0.87] (0.887) / 0.907 [0.80, 0.96] |
| same, slope calibrated = (median same − median different) / 8 | 0.836 (0.918) / 0.944 | 0.846 (0.968) / 0.985 | 0.714 (0.810) / 0.833 |
| centre + whiten 512 + cap 8, limits widened | 0.833 (0.917) / 0.926 | 0.846 (0.968) / 0.985 | 0.726 (0.823) / 0.833 |

With about 60 judged links per pair, the intervals overlap. Each step's direction is the same on both outer pairs,
but no single step is significant on its own.

Why a cap of 8: today the ReID term is clipped at +4, equal to the no-match price (4). So a pair with a good travel
time is linked even at cosine 0.05. Two such links are in the dev pair, with cosine 0.05 and 0.22.

Why whitening is not recommended yet: its matcher gain needs a very steep appearance weight. The plate-read cars it
is fitted on are almost perfectly separable after whitening, so the fit cannot say how steep is safe for a CNG.

## Ground truth for the classes plates cannot check: the labelling page

`tools/reid_lab.py label-page` writes `reid_lab/label.html` and `reid_lab/label_img/`. Open the file in a browser;
it needs no server.

- It has 80 questions: 26 CNG, 23 bus, 23 motorbike and 8 truck, across Kuril → Shewra and Shewra → Kurmitola.
- Each shows a vehicle at the later camera and its 6 most alike gated candidates at the earlier camera, in random
  order. The candidates alternate between the centred and the whitened ranking, so the labels favour neither.
- Answers: the match, "None of these" or "Can't tell". They stay in the browser until downloaded.
- Score them with `tools/reid_lab.py bench --answers reid_label_answers.json`.

About 20 minutes of a team member's time gives the first non-car numbers. They also settle the whitening question.

## Fine-tuning on our own footage (proposal: not run)

`tools/reid_finetune.py` is written and passed `--dry-run`. Nothing has been trained. With the three finished
recordings (C004, C001, 122716), the first half of the timeline (cut at t = 449 s) gives:

- 1,219 pseudo-identities;
- 7,937 crops;
- 136 identities that span two or three cameras.

The four recordings still in the queue will add more. It can start from the team checkpoint or from the VeRi-Wild
one (`--init reid_lab/candidates/reid_veriwild_bot_r50ibn_256.pth`). The VeRi-Wild start is the better bet, given
the zero-shot result.

**Pseudo-identities, from the TRAIN half of the timeline only:**

- one identity per vehicle path at one camera: its crops at different distances are positives;
- high-confidence matcher links (cost ≤ −3, plates on) merge identities across cameras: the positives the network
  most needs;
- the batch sampler keeps one class group per batch, so the negatives are hard: same-looking CNGs and same-fleet
  buses.

Then re-embed, re-link and train another round, the usual pseudo-label loop of unsupervised domain adaptation and
the AI City teams' test-set adaptation.

**Training:**

- loss: cross-entropy (label smoothing 0.1) + batch-hard triplet (margin 0.3);
- Adam: backbone 3.5e-5, head 3.5e-4;
- stem and stage 1 frozen;
- light augmentation;
- input: the 320 px squash used at inference.

Checkpoints go to `dataset11december/corridor/reid_lab/candidates/`. That folder is git-ignored; a `.pth` under
`models/reid/candidates/` would NOT be, because only `models/reid/*.pth` is ignored. The pipeline never picks
these checkpoints up automatically.

**Evaluation:** on the OTHER half, using plate pairs and the labelling page's answers. Then swap halves for a second
model, so the whole day is covered by a model that never saw it.

| Option | Where | Time (estimate) | Cost | Data leaves the laptop? |
|---|---|---|---|---|
| A. laptop GTX 1650 | local, after the harvest queue ends | ~1 h per round per half at 256 px, batch 32, FP32 (FP16 is broken on this card); 2 rounds × 2 halves + re-embedding → about 4–5 h, one evening or night | free | no |
| B. Runpod RTX 4080 SUPER | community cloud; read at 19:05: in stock, LOW | ~25 min of training + ~20 min setup and copying | $0.28/h → about $0.30 | yes: the vehicle crops (sensitive) go to a rented machine |
| C. do nothing now | — | — | — | — |

Option C means: wire in centre + cap 8, collect the labelling page first, and decide on A or B once there is
non-car ground truth to measure against. This is the recommended order. Fine-tuning can then be judged on the
classes it is meant to fix.

Every other card was out of stock in that 19:05 read at CUDA ≥ 12.8, apart from the H200 at $3.59/h. Expected
gain, from the literature: unsupervised adaptation typically adds 5–15 mAP points over a source-only model on a new
city. That is a planning figure only; it must be measured here.

## Integration steps (for `tools/corridor.py` and `match.py`)

1. **Centre (now).** In `tools/corridor.py`, in both `cmd_build` and `cmd_eval`, right after
   `recs, cal, scene, packs, cameras = _load_paths(a)`, add:

   ```python
   from surveillance.corridor import reid_post as RP
   post = RP.postprocess(cameras, whiten=False)
   ```

   In `cmd_build`, also store `post` in `st["matching"]["reid_post"]`. Nothing after `_load_paths` reads `vec`
   except `match.py`. `merge_duplicates` and `join_fragments` run inside `_load_paths` on the raw vectors, and
   their 0.4 cosine veto stays valid.
2. **Cap 8 (now).** In `match.pair_cost` (`surveillance/corridor/match.py`, line 104), change the clip
   `-4.0, 6.0` to `-8.0, 6.0`, so appearance can veto a pair.
3. **Scoring fix (now).** In `evaluate.plate_check`, count `recall` (and optionally `precision`) by the final
   vehicle id (`gid` equal, any route) as well as by direct link. The Kuril → Kurmitola pair is otherwise
   under-reported (0.11 instead of 0.80).
4. **VeRi-Wild (next, GPU free).** Embed every vehicle with the VeRi-Wild model without touching the team's
   `reid.npz`:

   ```
   ~/.venvs/dhaka-gpu/bin/python -I tools/reid_lab.py embed --model fastreid_veriwild --device cuda --top 6
   ```

   Then measure it inside the matcher with
   `bench --links --models fastreid_veriwild --link-methods "fastreid_veriwild + centre"` and the fused variant.
   That run needs only torch; timm is not needed for this model.

   If it holds, switch the pipeline. `reid_lab/candidates/reid_veriwild_bot_r50ibn_256.pth` is already in the
   team format, and `reid_backbone.load` accepts it strictly, so pass it as `weights=` to `corridor/embedding.run`.
   But `embedding._embed` calls `RB.prepare(crops)` at the default 320 px. It must pass `model.size` (256) for this
   checkpoint. A new `reid.npz` also means re-checking the 0.4 cosine veto in `merge_duplicates`, which was set for
   the team model.
5. **Whitening (after labels).** Use `RP.postprocess(cameras, dim=1024, shrink=1.0)`. It also needs `fit_costs`
   limits widened: `reid_mid` lower bound 0.2 → −0.5 and `reid_scale` lower bound 0.02 → 0.003. Whitened cosines of
   true pairs sit near 0.26 and of others near 0.

   Also decide the slope from the labelled CNG, bus and motorbike answers, not from plate-read cars alone. The
   unfitted `DEFAULTS` (0.55 / 0.08) do not suit whitened vectors either.

## Reproduce

```
.venv/bin/python tools/reid_lab.py crops --top 3 --refresh       # after new recordings finish
~/.venvs/reid-lab/bin/python -I tools/reid_lab.py embed --model dinov2_s --only dataset11december/corridor/reid_lab/bench_keys.json
.venv/bin/python tools/reid_lab.py bench --models team dinov2_s clip_b16 [--links] [--answers FILE]
.venv/bin/python tools/reid_lab.py label-page --n 80
.venv/bin/python -m unittest tests.test_reid_lab
```

`~/.venvs/reid-lab` is a separate CPU venv (torch 2.14.1+cpu, timm 1.0.32). The harvest's GPU venv was left
untouched. Downloads went to their own folders:

- Hugging Face weights: `reid_lab/hf/`
- fast-reid checkpoint: `reid_lab/dl_fastreid/`, loaded with `weights_only=True`
