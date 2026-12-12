# Poster: content and assets for the designer

The draft poster is `poster_A1.pdf`, with `poster_A1.png` beside it. Its source is `poster.html`.

Redesign it in any tool you like. This file has the facts, which must stay as they are. The layout, colours and fonts are free.

## Fixed facts

**Title:** An Explainable, Low-Cost AI System for Traffic Enforcement and City-Wide Vehicle Tracking in Dhaka

**Team:** Md Rafat Aman, Shihab Al Rezwan, Md. Istiaque Khan, Rifa Rahanuma (CSE499, Group 05). Add the student IDs yourself. Keep them out of this repository, because it may be public.

**Supervisor:** Dr. Salekul Islam (SLE), Department of ECE, North South University. December 2026.

**Problem:** With low resources and inexpensive cameras, can we make an AI traffic monitoring system in Dhaka with automatic citations, explanations from a vision-language model (VLM), city-wide tracking and the other features we set out to build?

## What we recorded
- **Number plates:** 8K phone videos at the 300 Feet (Purbachal) flyover and the Kuril flyover.
- **City-wide tracking demo:** three footbridge cameras (Kuril, Shewra, Kurmitola) filmed at the same time on 11 Dec 2026. That is 7 recordings, 53 minutes.

## Results (use these numbers exactly)

| Number | Meaning | Where it was measured |
|---|---|---|
| 85.9% | readable plates read correctly (355 plates, Bangla OCR v4) | 300 Feet / Kuril footage |
| 78% vs 18% | plates read at 120 fps vs 30 fps (plates 80 px or wider) | staged field test |
| 2,809 | vehicles followed; 752 seen by all three cameras | Kuril–Shewra–Kurmitola |
| 82–89% | cross-camera links right between neighbouring cameras (74% end to end) | checked against plate reads, mostly cars |

Never measured (keep this honest): detector accuracy on a separate Dhaka test set, each rule on real footage, and AI review accuracy.

Each number's source is in `../facts.md` (sections 5, 11 and 12).

## The whole system (one box)

Top to bottom:
1. **Cameras:** inexpensive phones on footbridges and flyovers.
2. **Upload:** through the web site.
3. **Web server:** Azure VM, Caddy (HTTPS), FastAPI.
4. **SQLite database:** cases, citations, vehicles, accounts, audit log.
5. **Pages:** HTML/JS, three.js 3D, Leaflet and OpenStreetMap.
6. **GPU jobs (Runpod serverless):** YOLOv8s (16 classes), BoT-SORT/ByteTrack, plate detector plus Bangla OCR, rule engine V1–V13, fast-reid re-ID.
7. **AI review:** Qwen3-VL-Plus on Alibaba Model Studio (cloud). Local Qwen3-VL 2B/8B is the offline fallback.
8. **Storage (Oracle Object Storage):** a database copy every 15 minutes, an hourly backup, the corridor data.
9. **People:** Google sign-in for admin, police and driver; public visitors.

Under the box: one system, two setups. The lab setup uses NestJS, Next.js, MongoDB and SSLCommerz. The public setup is the stack above, live at trafficbd.me.

## How a case works
1. A video is uploaded, and the GPU finds vehicles and rule breaks.
2. The plate is read and the evidence is saved.
3. The AI reviews the photos and facts.
4. If the verdict and the plate are both confident, the AI issues the citation.
5. Anything else goes to a police officer.

Officers decide disputes. Drivers can dispute within 30 days.

## Who sees what

| Who | Can do |
|---|---|
| Visitor | landing page and map |
| Driver | own citations; dispute |
| Police | review cases and disputes; file by hand; look up vehicles |
| Admin | everything; adds users; supervises police |

Sign-in is Google only, by invitation.

## Next
- **Impact as delay:** measured from real travel times between cameras.
- **Bus stops and road signs:** find them automatically and tell a proper bus stop from lane blocking.
- **Future:** a congestion map, ambulance priority and RL signal control.
- **Signal optimiser:** it exists, but only in simulation.

## Assets in this folder and nearby
- **NSU logo:** `NSU.png`.
- **3D corridor screenshots** (plates masked): `../screenshots/`. Pick the overview, follow view or vehicle card.
- **Charts:** `../charts/` (SVG, PDF, PNG). Captions are in `../charts/CAPTIONS.md`.
- **Diagrams:** `../diagrams/` (SVG, PDF, PNG). Their text is small, so use them on the poster only if they stay readable.
- **Placeholders still to fill:** the QR code to https://trafficbd.me, the department and sponsor logos, other acknowledgements, and the student IDs.

## Rules
- Never show a readable number plate.
- Never put student IDs or email addresses into this repository.
- Keep the label of where each number was measured.

## Re-render the draft
```
google-chrome --headless=new --hide-scrollbars --no-pdf-header-footer --print-to-pdf=poster_A1.pdf poster.html
google-chrome --headless=new --hide-scrollbars --window-size=2245,3179 --force-device-scale-factor=2 --screenshot=poster_A1.png poster.html
```
