# Screenshots

## Taken (2026-12-12, headless Chrome, no sign-in)

| File | What | Notes |
|---|---|---|
| `corridor_overview.png` | Corridor 3D overview at 12:26:32, daylight theme | from http://127.0.0.1:8765/?theme=day&shot=1 |
| `corridor_follow.png` | Follow view behind one grey car (id 277, seen by all three cameras) at 12:32:46 | `?select=277&mode=follow&t=461`. Plate text and the three crop thumbnails are masked. |
| `corridor_vehicle_card.png` | Vehicle details card for the same car | Plate box masked and thumbnails pixelated. Card still names the vehicle id "DV-000277" (not a plate). |
| `live_landing_signed_out_RETAKE_after_dashboard-v2.png` | https://trafficbd.me/ signed out: map of three camera sites | **Retake after the dashboard-v2 merge.** It already shows the sidebar that the merge may change. No plates visible. |

Every image was viewed after masking. Raw unmasked captures were deleted.

## To take after dashboard-v2 is merged (signed in as the team; blur every plate)

| # | Page | State | Show |
|---|---|---|---|
| 1 | Landing, signed out | after merge | Map of 3 sites; the blurred preview of the admin view with made-up data |
| 2 | Sign-in popup | Google chooser open | Invite-only: a refused address showing "invite-only" |
| 3 | Dashboard (admin) | with the new statistics | Counts, charts, review queue |
| 4 | Review queue (police) | one pending case open | Still, clip, plate (masked), AI check verdict and explanation |
| 5 | Case page | AI auto-issued case | "AI check" as the confirmer, citation number |
| 6 | Case page | case "filed by officer" | The mark; needs the police portal first |
| 7 | Disputes | one open dispute | Driver statement, model re-check (advisory), decision buttons |
| 8 | Driver portal | one citation | Notice, evidence, pay button (test gateway), dispute button |
| 9 | Accounts / allow-lists (admin) | adding a police and a driver address | Use made-up addresses only; hide real ones |
| 10 | Passed vehicles | list with filters | Class, colour, time; plates masked |
| 11 | Corridor page (merged: journeys, camera map, 3D city) | one vehicle selected | The merged page, minimap with pin, Stats panel |
| 12 | Corridor Videos panel | three videos in step, a vehicle boxed | Real footage next to 3D; mask plates |
| 13 | Camera feeds page | one camera live or recorded | Zones drawn over the picture |
| 14 | GPU job page | a finished job | Progress, summary, cost note |
| 15 | Storage page | plan preview | Retention rules and sizes |
| 16 | Ask the cameras | one question and answer | Cited segments |
| 17 | Fines and payments (admin) | fines table | Amounts "team to fill" if empty |
| 18 | Police area assignment (when built) | an officer with two cameras | Area-scoped view |

Use 1440x900 or larger. Take light theme for print. Run `mask` on every picture that can show a plate, then look at it.
