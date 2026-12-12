# Capstone report and poster material (NSU CSE499, Group 05)

Updated 2026-12-12 after the team's final report arrived (`report_material.md` was dropped at the coordinator's request; a separate agent updates the report). Built 2026-12-12 from commit c2f91cc (branch `capstone-report`). Local files only. Nothing was published.
The team must rewrite the prose in their own words and follow the department's policy on AI-written text.

## Checklist

- [x] 1. `facts.md` - every number, with status and source
- [x] 2. `models.md` - model and algorithm cards
- [x] 3. `diagrams/` - Graphviz and SVG diagrams (a to k)
- [x] 4. `charts/` - measured-result charts and `CAPTIONS.md`
- [x] 5. `screenshots/` - images and `SHOT_LIST.md`
- [x] 7. `poster.md` and `poster/` - plan and draft poster (HTML, PDF, PNG)
- [x] 8. `references.md`
- [x] 9. `glossary.md`

(Ticks are added as each item is finished.)

## What is where

- `facts.md`: all numbers with status and source; section 10 lists conflicts in the docs.
- `diagrams/`: `.dot` sources (a to k; g is a hand-written SVG), SVG, PDF, PNG at 300 dpi. Re-render with `diagrams/render.sh`.
- `charts/`: `make_charts.py`, 7 charts as SVG, PDF, PNG; `CAPTIONS.md`.
- `screenshots/`: 4 images (plates masked) and `SHOT_LIST.md` for the pages to take after dashboard-v2 merges.
- `poster/`: `poster.html`, `poster_A1.pdf`, `poster_A1.png`.

- `facts.md` section 11: the final report's own numbers, side by side with ours; two re-ID results shown separately; the auto-issue against officer-checks-all conflict is kept visible as a team decision.
- Diagrams and charts now use the final report's figure colours (blue #2f5f9e on #dfe9f7, orange #c2551c on #fde7da, green #007a63 on #d9f2ea, grey #878887 on #edeeed; DejaVu Sans, white background).
