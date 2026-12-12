# Chart captions and sources

Make with `make_charts.py` (project venv python). Each chart is saved as SVG, PDF and 300 dpi PNG. Colours match the final report figures (blue #2f5f9e, green #007a63, orange #c2551c, grey #878887; font DejaVu Sans). All numbers are in `../facts.md`.
#0f7b50 and blue #3b4fd8 from `web/app.css`; grey for the comparison. All numbers are in `../facts.md`.
| File | Caption | Status | Source |
|---|---|---|---|
| `reid_precision_recall` | Re-ID against number-plate truth on the three-camera corridor, both halves of the timeline pooled. Precision is the share of links that are right; recall is the share of plate-confirmed pairs found. Plate truth favours cars and MPVs with readable plates. | measured (Dhaka) | `dataset11december/corridor/view/accuracy_plates.json` (fold1 + fold2); `docs/CORRIDOR.md` |
| `coverage_by_cameras` | Of 2,809 vehicles, 752 were seen by all three cameras, 978 by two and 1,079 by one. | measured (Dhaka) | `.../view/stats.json` `matching.seen_by` |
| `journey_times` | Journey time between footbridges. Black line: median (37 s, 27 s, 68 s). The right panel holds vehicles Shewra missed, so it mixes real long trips and missed links. | measured (Dhaka) | `.../view/stats.json` `journeys.*.samples` |
| `reid_model_comparison` | Team-trained model against the public VeRi-Wild model on the same matcher and plate truth. VeRi-Wild is as good or better on every pair. | measured (Dhaka) | `.../reid_lab/compare.json` `plates_2fold`; `docs/REID_DHAKA.md` Decision |
| `ocr_v4_test` | Plate reader v4 on 355 plates a person could read, blind test road. | measured (Dhaka) | `docs/OCR_V5.md` |
| `plates_read_by_fps` | Share of plates at least 80 px wide that were read. Motion blur at 30 fps is the main cause. | measured (Dhaka) | `docs/fieldtest/STAGED_TEST_2026-11-27.md` |
| `signal_control_synthetic` | Simulated delay on a made-up 3x3 grid. Not Dhaka data; nothing was run on a real signal. | **synthetic** | `REPORT_RESULTS.md` OPT; `results/optimize.json` |

Not charted because never measured: detector mAP, tracker MOTA/IDF1, per-rule precision and recall on real footage,
VLM accuracy, query MRR.
