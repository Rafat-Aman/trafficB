# Poster plan

Draft poster: `poster/poster.html`, rendered to `poster/poster_A1.pdf` (vector text, A1) and `poster/poster_A1.png`
(4490 x 6358 px, about 190 dpi). The team designs the final poster; this is a layout and wording draft.

## Size and how to change it

Default: A1 portrait, 594 x 841 mm. In `poster/poster.html` change three things together: `@page{size:...}`, `--W`,
`--H`. For A0 portrait use 841 x 1189 mm and raise the text sizes by about 1.4. Render again:

```
google-chrome --headless=new --hide-scrollbars --no-pdf-header-footer --print-to-pdf=poster_A1.pdf poster.html
google-chrome --headless=new --hide-scrollbars --window-size=2245,3179 --force-device-scale-factor=2 --screenshot=poster_A1.png poster.html
```

(Window size = width and height in mm x 3.78. Check your print shop's size and bleed.)

## Grid

3 columns, 10 mm gutters, 14 mm outer margin, a title band on top and a footer. Read order: left column top to bottom,
then middle, then right.

## Sections, word limits and figures

| Column | Section | Words | Figure or content |
|---|---|---|---|
| Top | Title and team | title up to 12; team line up to 30 | Logos: placeholders. Names, supervisor, department: placeholders. |
| Left | The problem | up to 50 | none |
| Left | What we built | up to 50 | bullet list of 5; add `diagrams/a_architecture.png` if you redraw it bigger |
| Left | How a case works | up to 50 | `diagrams/c_decision.png` (redraw with bigger text for print) |
| Middle | Three-camera corridor | up to 60 | `screenshots/corridor_overview.png`; add `diagrams/e1_corridor_pipeline.png` only if the text is legible |
| Middle | Results | up to 40 plus 4 big numbers | `charts/reid_precision_recall.png` |
| Right | What we did not measure | up to 40 | list |
| Right | Who sees what | up to 30 | `diagrams/f_roles.png` |
| Right | Live system | up to 30 | QR code placeholder to https://trafficbd.me; "under construction" note |
| Right | Next | up to 40 | list |
| Footer | Acknowledgements | up to 50 | licence notes (VeRi-Wild research use), OpenStreetMap credit |

Big numbers used (each in `facts.md`): 2,809 vehicles followed (752 seen by all three); 82-89% of links right between
neighbouring cameras (0.822 and 0.892; 74% end to end); 45 of 47 hand-checked non-car matches linked right, none wrong;
2,141 unit tests passed (2026-12-12). Alternatives: plate reader 85.9% right / 11.5% wrong.

## Placeholders to fill

Team names and IDs, supervisor, department, two logos, sponsor logo, QR code (no QR library is installed here; make the
code in your own tool from https://trafficbd.me), acknowledgements.

## Colours

Taken from the site's `web/app.css`. Green `#0f7b50` (headings, title band), lime `#7cc242` (accent), blue `#3b4fd8`
(second series), amber `#e7a417` (warnings), text `#18221c`, grey text `#4b564f`, page `#f7f8f5`, cards `#ffffff`, soft
green `#e2f1e4`, border `#c7cdc4`.

## Fonts and sizes (read from 1.5 m)

Font: Noto Sans (installed here; use any plain sans on your machine). Minimum sizes on A1: title 76 pt; section
headings 40 pt; body 26 pt; captions 20 pt; never below 20 pt. Big numbers 54 pt or more. Check by printing the page at
25% size on A4: you should still read the body text from arm's length. Diagram text inside images is small; if a
diagram is on the poster, redraw it with fewer words or larger type.

## Honesty on the poster

Show the "what we did not measure" box. Say "one afternoon, one road". Mark the portals "under construction". Mask every
plate. Replace the draft screenshot of the landing page after the dashboard-v2 merge.

## Update after the final report (2026-12-12)

- Title, the four team names, supervisor and date follow the team's final report. Student IDs are a placeholder ("IDs: [add]"); do not put IDs in files inside the repository.
- Logo: `poster/NSU.png` (copied from the report's figures folder). Department and sponsor logos are placeholders.
- Palette now follows the report's figures and the 499A slides: white page, serif titles with a rule under them, blue #2f5f9e / #dfe9f7, orange #c2551c / #fde7da, green #007a63 / #d9f2ea, grey #edeeed. The earlier site palette (section "Colours" above) can still be used.
- Results show both systems, each labelled: main system (report, Kakoli): detector mAP@0.5 0.883 on its validation set, confirmed plates 85.3% right on 1,109 vehicles; corridor (this repository, three real cameras): 2,809 vehicles, 82-89% of links right. The report's simulated second-camera result (93.9% precision, 78.6% recall) is a different method and data from the corridor re-ID; the poster says "not a comparison".
- The "who issues a ticket" conflict is printed on the poster as "Team decision pending" with both statements. Remove or settle it once the team decides.
