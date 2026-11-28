# Evidence reviewers expect for smart-city traffic dashboard and planning papers, compared with this project's evidence

Compiled 2026-11-19. About 65 searches and fetches were used, well over the 30-40 target, because many PDFs and publisher pages could not be parsed. Search used topic words only (no team names, emails, domain or repo name). No PDFs or datasets were downloaded on purpose; two PDF fetches (TAG M3.1, one Dhaka SUMO paper) were saved automatically by the fetch tool but were unreadable and I did not use them.

**Verification tags.** **[V]** = I fetched the page and read it; the fact comes from that page. **[S]** = secondary: a search-result summary, news report, aggregator, or a fact quoted second-hand by a page I read. **[U]** = unverified: search snippet only, or my background knowledge. Repo facts cite file paths (no URL). Items marked "(proposed)" are my inferences, not from a source. Pod/cloud-GPU costs are flagged where relevant; the dev laptop is CPU-only.

---

## 1. Validation standards and an evaluation playbook per paper angle (A-E)

### Takeaway
There is no single "dashboard" standard; reviewers borrow three families of acceptance tests: (a) count and speed accuracy against manual, GNSS or LiDAR references, (b) microsimulation calibration rules (FHWA Traffic Analysis Toolbox Vol. III, UK TAG M3.1, GEH, travel-time bands), and (c) signal-control benchmarks (RESCO, LibSignal) with fixed-time/Webster/actuated/max-pressure baselines. The project currently has synthetic numbers only, from its own non-SUMO simulator, so none of the three families can be claimed yet.

### Cited Findings

**Simulation calibration and validation criteria**
- FHWA Traffic Analysis Toolbox Vol. III, 2019 update (FHWA-HOP-18-036), ch. 5, defines four criteria on time-variant travel-time/speed profiles: (I) at least 95% of outputs inside c(t) +/- 1.96 sigma(t) (one outlier allowed if fewer than 20 intervals); (II) at least two-thirds (66.7%) inside the 1-sigma band, with both critical intervals (the highest and a non-adjacent second-highest travel time) inside; (III) average absolute error <= a "bounded dynamic absolute error" threshold taken from day-to-day variation; (IV) |average signed error| <= 1/3 of that threshold. The page states no GEH threshold and no numeric volume criterion. — [V] [FHWA ch. 5](https://ops.fhwa.dot.gov/publications/fhwahop18036/chapter5.htm)
- Same page: calibration uses a single run per travel condition; a model is acceptable only if one run meets all criteria for all measures and locations; large variation across random seeds means the model is unstable and should not be used for alternatives analysis. — [V] [FHWA ch. 5](https://ops.fhwa.dot.gov/publications/fhwahop18036/chapter5.htm)
- FHWA Vol. III, 2004 version, sect. 5, example criteria table (Wisconsin DOT freeway model): GEH < 5 for more than 85% of individual link flows; GEH < 4 for the sum of all link flows; flows 700-2,700 veh/h within 15% in >85% of cases; flows <700 within 100 veh/h; flows >2,700 within 400 veh/h; sum of link flows within 5%; travel times within 15% (or 1 minute if larger) in >85% of cases; plus visual audits of speed-flow and bottlenecks. — [V] [FHWA 2004 sect. 5](https://ops.fhwa.dot.gov/trafficanalysistools/tat_vol3/sect5.htm)
- TxDOT states the 2019 Vol. III guidelines are required for FHWA-reviewed projects and recommended in urban areas with suitable data, and its own older criteria use GEH < 5 for at least 85% of local segments. — [S] [TxDOT 13.5.2](https://www.txdot.gov/manuals/des/tsp/chapter-13-microsimulation-analysis/13-5-calibration/13-5-2-acceptability-criteria.html)
- UK TAG Unit M3.1 (Highway Assignment Modelling; gov.uk lists several PDF versions, one reported as May 2024; current edition not confirmed) as quoted in council validation reports: link flows within 100 veh/h (<700), 15% (700-2,700), 400 veh/h (>2,700), each in >85% of cases; GEH < 5 for >85% of individual flows; a link is satisfactory if it meets either the GEH or the flow test; modelled route journey times within 15% of surveyed (or 1 minute if larger) for >85% of routes. I could not read the TAG PDF itself. — [S] [St Albans model review](https://www.stalbans.gov.uk/sites/default/files/attachments/Planning%20Policy/Exa/SADCED42.%20Appendix%202.6%20-%20240409%20COMET%202014%20Base%20Year%20Model%20Review-SRN_FINAL%2012.04.24.pdf), [Camden](https://contentauthortraining.camden.gov.uk/documents/20142/18572877/ONE+Model+Validation.pdf/ecbdab2b-5188-7c96-9b45-1eae811e732c), [Lincolnshire](https://www.lincolnshire.gov.uk/downloads/file/9275/gltm-local-model-validation-report-part2); TAG PDF: [gov.uk](https://assets.publishing.service.gov.uk/media/664dad464f29e1d07fadcc39/tag-m3-1-highway-assignment-modelling.pdf)
- GEH = sqrt(2(M-C)^2/(M+C)) on hourly volumes (convert shorter counts to hourly): < 5 good match, 5-10 investigate, > 10 probable data or model problem; DMRB: 85% of volumes should have GEH < 5; "Scalable GEH" (Friedrich et al., TRR 2673(4), 2019) is the cited refinement. — [S] [Wikipedia GEH](https://en.wikipedia.org/wiki/GEH_statistic)

**Counts and speeds from video (closest published templates)**
- A 2026 Nepal paper (International Journal on Engineering Technology 3(2), CC BY 4.0) turns one elevated 4K 24 fps smartphone video at a Kathmandu intersection into trajectories with YOLOv8x + ByteTrack and per-approach homography; validation: 29 stratified clips, 1,805 manually counted vehicles, GEH (100% pass) and class-wise MAPE 2.48%; 31,882 trajectories from two peak-hour datasets; no ethics statement on the page. — [V] [nepjol](https://www.nepjol.info/index.php/injet/article/view/95661)
- A YOLOv8-DeepSORT framework (HETRA) reports class-wise directional counting of 14 Indian traffic categories; validation metrics not seen. — [S] [HETRA paper, thesai.org](https://thesai.org/Downloads/Volume17No7/Paper_25-HETRA_A_Real_Time_Traffic_Detection.pdf)
- BrnoCompSpeed: 21 full-HD videos of about 1 h at six locations, 20,865 vehicle instances, speeds from LiDAR optical gates verified with GPS tracks; error reporting is per-vehicle. — [S] [arXiv 1702.06441](https://arxiv.org/abs/1702.06441v1)
- OIML R 91 (radar speed meters) has a 2025 edition split into Parts 1, 2 and 4, replacing the 1990 edition; I could not retrieve the error table. — [S] [OIML R91 Part 1](https://www.oiml.org/en/files/pdf_r/r091-1-e25.pdf)

**Dhaka and South Asian simulation studies (what reviewers will compare against)**
- Dhaka SUMO: Uttara four-arm junction, field survey in peak hours, SUMO "calibrated to local driving behaviour"; scenarios: existing manual police control, turn-lane channelisation with current timings, channelisation + Webster fixed-time; metrics delay, queue, LOS, fuel, CO2; reported: channelisation alone cut delay by up to 40%, with Webster timings delay < 40 s/veh, queues down > 70%, fuel/CO2 down 25-35%. The page gives no calibration statistics. — [V] [ASEAN J. Sci. Technol. Reports 29(4), Mar 2026](https://ph02.tci-thaijo.org/index.php/tsujournal/article/view/261278)
- BUET CSE paper on AI signalling for Dhaka (NHT-1071, 1,071 images, ~30,000 objects; YOLO on a Raspberry Pi 4B; live RTSP): baseline was manual police signalling at Palashi; metrics were max/average waiting vehicles per link, CPU load, latency (NCNN YOLOv9t about 1,995 ms/frame, end-to-end about 8 s); no simulator, no calibration, no numeric on-road comparison; authors state ethics-committee approval for on-road data collection. — [V] [arXiv 2510.16622](https://arxiv.org/html/2510.16622v1)
- Dhaka VISSIM studies: a KUET calibration of a 340 m corridor with pedal rickshaws reports GEH < 3; Mirpur-10 roundabout driving-behaviour calibration (2018); BUET machine-learning calibration of Wiedemann 99 for Dhaka-like traffic. — [S] [KUET ICCESD](https://iccesd.kuet.ac.bd/Papers/1355.pdf), [Dey et al. listing](https://eee.academia.edu/AmitDey), [Hoque, J. Eng. Sci.](https://banglajol.info/index.php/JES/article/view/82663)
- A University of Dhaka bottleneck paper states three bottlenecks (Kawran Bazar, Mohammadpur bus stand, Dhanmondi 32) were "validated using SUMO". — [S] [SciTePress 2025](https://scitepress.org/PublishedPapers/2025/132962)
- "Calibration of SUMO for Indian Heterogeneous Traffic Conditions" (Chennai, 2 km test bed, compared with a calibrated VISSIM model; Springer Lecture Notes in Civil Engineering vol. 69). Title and summary only. — [S] [Springer](https://link.springer.com/10.1007/978-981-15-3742-4_13)

**Signal-control benchmarks and baselines**
- RESCO (Ault and Sharon, NeurIPS 2021 Datasets and Benchmarks): SUMO scenarios from Cologne, Luxembourg and Salt Lake City; static baselines Fixed Time, Max Pressure, Max Wave; learning methods such as IDQN; GPL-3.0. Number of seeds not stated on the README. — [V] [GitHub](https://github.com/Pi-Star-Lab/RESCO), [NeurIPS](https://neurips.cc/virtual/2021/22729)
- LibSignal (arXiv 2211.10649): unified metrics across SUMO and CityFlow, simulators calibrated to be comparable; paper CC BY 4.0. Metrics not named on the abstract page. The journal reference (Machine Learning 113(8), 2024) comes from a search summary. — [V] [arXiv abs](https://arxiv.org/abs/2211.10649)
- Max-pressure evidence for a US corridor (Minnesota, CTS): SUMO models calibrated with signal-timing data and 15-minute counts; delay cut sometimes > 50% against actuated-coordinated control (modelled); algorithm integrated into a Q-Free MaxTime controller (hardware test); live-road test still planned. No field before-after found. — [S] [CTS news 2025](https://www.cts.umn.edu/news-pubs/news/2025/march/signals), [CTS project](https://www.cts.umn.edu/research/project/towards-implementation-of-max-pressure-control-on-minnesota-roads-phase-2)
- Signal Timing Manual, Second Edition (NCHRP Report 812; doi 10.17226/22097) has sections on intersection-, arterial- and network-level performance measures and evaluation/field measurement; the 2008 first edition names stops, delay and arterial travel time as measures. — [S] [NAP](https://www.nap.edu/read/22097/chapter/2), [FHWA arterial pubs](https://ops.fhwa.dot.gov/arterial_mgmt/pubs.htm)

**Capacity, PCU and saturation flow in mixed traffic**
- HCM 7th Edition (TRB, 2022): signalised-intersection methods in chapters 19 and 31; software implementing HCM applies saturation-flow adjustments for bus stops and parking manoeuvres. — [S] [PTV Visum help](https://cgi.ptvgroup.com/vision-help/VISUM_2025_ENG/Content/1_Benutzermodell%20IV/1_5_Signalisierte%20Knoten.htm)
- Indo-HCM (CSIR-CRRI, released 2018 per lecture slides; often cited as 2017) gives static PCUs (for example motorised two-wheelers 0.25 single-lane, 0.30 intermediate/two-lane; standard car 1.00) and critics argue its saturation-flow model rests on homogeneous traffic and that dynamic PCU is more reliable for design. — [S] [CRRI summary](https://crridom.gov.in/sites/default/files/news/Development-of-Indian-Highway-Capacity-Manual-Executive-Summary-15-04-2014.pdf), [slides](https://de.slideshare.net/VijaiKrishnanV/capacity-level-of-service-highways-signalized-intersections-indohcm)
- A Dhaka micro-simulation study concludes PCU is not applicable to mixed motorised and non-motorised flow and instead regresses saturation flow (veh/h) on road width, turning share and heavy and non-motorised shares. The repo's `network.py` cites the same study (Hossain, Transportation Research Part A 35(2), 2001). — [S] [EconBiz record](https://www.econbiz.de/Record/estimation-of-saturation-flow-at-signalised-intersections-of-developing-cities-a-micro-simulation-modelling-approach/10005236161); repo: `surveillance/optimize/network.py:38-53`
- Rickshaw passenger-car-equivalent at Dhaka mid-blocks was estimated from the speed reduction of cars in mixed flow (Rahman and Nakamura, 2005). — [S] [J-STAGE EASTS](https://www.jstage.jst.go.jp/article/easts/6/0/6_0_119/_article/-char/ja)

**Natural-language / VLM video querying (angle E)**
- CityFlow-NL / AI City vehicle retrieval uses mean reciprocal rank (MRR) as the main metric with Recall@5 and @10 also reported. — [S] [OMG paper](https://arxiv.org/pdf/2204.08209), [CityFlow-NL](https://arxiv.org/abs/2101.04741v1)
- 2025 systems: LAVA (ACM MM 2025: selection, top-k and aggregation queries over traffic video), a BUT Brno retrieve-then-VQA pipeline benchmarked on SUTD-TrafficQA, a Sensors 2025 scene-graph query-by-example benchmark of 1,000 scenes, TrafficLens (multi-camera video to text for LLM RAG). I found no operator-facing evaluation among them. — [S] [LAVA](https://arxiv.org/pdf/2507.19821), [BUT Brno](https://excel.fit.vutbr.cz/submissions/2025/014/14.pdf), [Sensors](https://mdpi.com/1424-8220/25/8/2546), [TrafficLens](https://arxiv.org/html/2511.20965v1)
- AI City Challenge 2025 (9th) had four tracks, including traffic video QA on the Woven Traffic Safety dataset; data went out via Hugging Face; the 2026 SynWTS set is gated. — [S] [arXiv 2508.13564](https://arxiv.org/abs/2508.13564v1), [SynWTS](https://huggingface.co/datasets/mlcglab/synwts)

### Inferences
Playbook per angle. Thresholds marked "cited" come from the findings above; "(proposed)" targets are mine.

| Angle | Validation methods a reviewer expects | Metrics | Acceptance thresholds | Baselines | Minimum sample (proposed) |
|---|---|---|---|---|---|
| **A. End-to-end platform** | Count/speed accuracy on real footage at 2+ sites; module-level error budget; system performance; one operator study (section 2); positioning against the live DMP and DTCA systems (section 4) | Per-class count MAPE and GEH; speed MAE/p95 vs GNSS; per-stage latency, throughput per CPU/GPU, cost per camera; SUS and task success | GEH < 5 on >= 85% of intervals (cited, FHWA 2004/TAG form); MAPE per class (proposed: <= 10% on classes with >= 100 vehicles); latency reported, no threshold in sources | Manual counts; commercial or open counters if allowed; existing police practice | 2+ sites, >= 2 h each, day and one off-peak |
| **B. Violation impact on capacity and delay** | Paired comparison of flow, speed, discharge headway and delay with vs without a kerb-parked vehicle, stopped bus or lane block, using time-aligned video; control for demand and signal phase; check against HCM-style bus-blockage and parking adjustments | Delay per event, saturation-flow reduction %, speed-flow shift, event labelling precision | Event counts: repo asks >= 20 true events per rule (`docs/EVALUATION.md` §3 via `PUBLICATION_READINESS.md` §7); effect sizes with CIs (proposed) | Matched no-event periods; HCM adjustment factors; probe-car travel time | >= 20 events per type, 2+ raters for event labels (kappa) |
| **C. Video-derived parameters for signal planning** | Class-wise counts vs manual; speeds vs GNSS probe runs; saturation headway from stop-line discharge; PCU or veh/h saturation flow by class mix; speed-flow-density fits with enough density range; sensitivity of timing plan to PCU set | MAPE per class, GEH, speed MAE/p95, saturation flow veh/h/lane, PCU by headway ratio, fit R^2 | GEH < 5 (cited); Nepal template reports class-wise MAPE 2.48% and 100% GEH pass (cited, single site) | RHD/Indo-HCM static PCUs; HCM base 1,900 (repo cites it); manual count | 2-3 sites, >= 30 clips as in Nepal template (29 clips, 1,805 vehicles) |
| **D. Camera-informed signal control and routing** | Calibrate a SUMO (or equivalent) model of a real junction/corridor against counts and travel times; run controllers with several seeds; evaluate with detector noise injected from the measured camera error; report sensitivity to saturation flow | Delay, queue, travel time, throughput, stops; calibration: GEH, FHWA 2019 criteria I-IV or 2004 travel-time 15%/1 min | FHWA 2019 criteria I-IV or GEH < 5 in >= 85% and travel time within 15% or 1 min in >= 85% (cited); single run must meet criteria, seed spread reported (cited) | Tuned fixed-time, Webster (Uttara paper), SUMO actuated, max-pressure, Max Wave (RESCO); police manual control where observed | >= 10 seeds (proposed), 3 demand levels, 1 real junction |
| **E. NL / VLM querying** | Real operator question set; ground-truth relevant segments; retrieval metrics; descriptive-count accuracy vs manual; causal-answer faithfulness (cites, "insufficient evidence" behaviour); latency/cost per query; ablations; operator task study | Recall@k, MRR; count error; citation validity; refusal precision; time-to-answer | No source states thresholds; proposed: report with Wilson CIs | Keyword/FTS only, embedding retrieval, VLM-free pipeline, manual browsing time | >= 100 questions (proposed), 5+ operators or proxies |

Other inferences:
- GEH belongs to UK TAG and the 2004 FHWA tradition; the 2019 FHWA chapter uses travel-time bands that need multi-day travel-time data. For Dhaka, report both where possible, and say which is used.
- A Dhaka paper that calibrates SUMO and compares to police manual control (Uttara, 2026) already exists, but it gives no calibration statistics; publishing the statistics is a way to differ (proposed).
- The repo's own simulator (`surveillance/optimize/sim.py`, "SUMO is not available here ... NOT a calibrated model of Dhaka") will draw the question "why not SUMO?"; angle D needs at least one SUMO-reproduced result.
- Google travel times should not be used as ground truth: `docs/OPTIMIZE.md` (rule R-8) records that Google content cannot be shown off a Google map and that nothing Google returns is written to disk. Probe-car GNSS runs avoid this.

### Gaps
- TAG M3.1 PDF could not be parsed; exact current criteria and edition unconfirmed (council reports used).
- No source found for SUMO sublane/lateral-resolution parameters for rickshaws or easybikes, or for Dhaka SUMO calibration statistics.
- Conflicting PCU factor sets seen only in search summaries (Road and Highway Department 2005 manual: CNG 0.75, cycle rickshaw 2.0; JICA STRADA: rickshaw 0.4, auto-rickshaw 0.7); source pages not identified, so do not quote them until read.
- Video-based parking/bus-stop capacity studies exist (Indonesia 2013, Istanbul municipal cameras, Manila, Varanasi side friction) but I could not map specific numbers to URLs; leads: [Istanbul/Indonesia/Manila list](https://distantreader.org/stacks/journals/etasr/etasr-5897.pdf) and [LPNU parking-delay record](https://science.lpnu.ua/node/21512).
- HCM 7th Edition bus-blockage and parking equations not retrieved.
- The mapping of the KUET (GEH < 3) and Mirpur-10 claims to the URLs above comes from search-result ordering and should be re-checked before citing.
- OIML R 91 (2025) error limits not retrieved; the Swiss ordinance figures seen in search (plus or minus 3 km/h to 100 km/h, 3% above) are not confirmed as OIML limits.
- No published field before-after for max-pressure found; no published reviewer acceptance threshold for video counts (MAPE) found.

---

## 2. Dashboard and decision-support evaluation (usability, usefulness, system performance)

### Takeaway
Published traffic-operations dashboards are evaluated with SUS (benchmark about 68), NASA-TLX workload, timed and scored tasks and interviews, with small expert samples; many camera-platform papers skip user studies entirely. IEEE-family venues expect an ethics-oversight and consent statement whenever human participants are involved.

### Cited Findings
- SUS: Sauro and Lewis norms put the average at 68; simulations show a sample mean from 5 users is within 6 points of a very large-sample score only half the time; MeasuringU has sample-size tables for testing SUS against a benchmark (values not retrieved). — [S] [MeasuringU benchmark sample sizes](https://measuringu.com/sample-sizes-for-SUS-benchmark-tests), [Lewis 2018, JUS](https://uxpajournal.org/wp-content/uploads/sites/7/pdf/JUS_Lewis_May2018.pdf)
- An event-driven freeway ramp-metering platform with an operator dashboard exists (Kibangou et al., arXiv 1703.02810). A search summary attributes to it a 24-participant SUS comparison (median 49 vs 69) and faster decisions with the revised dashboard; the abstract page does not show this. — [V] abstract only; SUS result [U] [arXiv](https://arxiv.org/abs/1703.02810)
- NASA Ames uncrewed-aircraft traffic-management dashboard studies use NASA-TLX, SUS, response time and risk-assessment accuracy, 16 participants, paired t-tests (aviation, not road). — [S] [NASA Ames, AHFE 2023](https://hsi.arc.nasa.gov/publications/Feldman_AHFE_2023.pdf)
- Of 255 IEEE VIS 2024-25 papers, 189 (74.1%) involved human participants; only 6 (3.2%) reported ethics approval, an approval identifier and informed consent; 26 (13.8%) reported approval and consent. The paper quotes the IEEE PSPB Operations Manual: authors of research involving human subjects must state that an institutional review board (or equivalent) oversaw it and that consent was obtained or why not. — [V] for the VIS statistics [arXiv 2608.13295](https://arxiv.org/html/2608.13295); the PSPB wording is [S] (quoted second-hand)
- The IEEE T-ITS journal page I found says nothing about human-subject policy. — [S] [IEEE ITSS T-ITS](https://ieee-itss.org/pub/t-its/)
- System-performance reporting precedent: BUET CSE paper reports CPU utilisation, CPU temperature, per-frame latency and end-to-end latency on a Raspberry Pi; no cost per camera. — [V] [arXiv 2510.16622](https://arxiv.org/html/2510.16622v1)
- Annotation quality precedent: UVH-26 used about 568 crowd participants, about 4.97 annotators per image, hidden gold images (5 of 15 per level), majority voting and STAPLE consensus, IoU 0.60 matching, an 80/20 split; no agreement statistic such as kappa was reported. — [V] [arXiv 2511.02563](https://arxiv.org/html/2511.02563v1)

### Inferences
Proposed study design (not from a source):
| Item | Proposal |
|---|---|
| Participants | 8-12 for a quantitative within-subject task study, including at least 3-5 domain people (police traffic officers, DTCA/city-corporation engineers, BUET transport researchers); 5-8 more for interviews. No source gives an accepted minimum; say it is a formative study and give CIs. |
| Tasks | 6-8 timed tasks per dashboard area (find a violation, read link state, accept or reject a signal recommendation, answer a natural-language question), against a baseline (browsing clips by hand or a spreadsheet). |
| Measures | Task success and time, SUS (compare with 68), NASA-TLX [U: Hart and Staveland 1988, from memory], accept/override rate of recommendations, semi-structured interview with thematic coding. |
| Ethics | Written consent, anonymised responses, approval or written exemption from the university's research ethics body before recruiting; state it in the paper (IEEE rule, above). |
| System metrics | Per-stage latency idle CPU and (paid, ask first) one GPU run, throughput as video-hours per CPU per day (`docs/CAPACITY.md` method), cost per camera model, review minutes per case from the audit log. |

### Gaps
- No source stating a sample size that reviewers "accept" for traffic-operator dashboards; only examples (16, 24 participants) and the SUS precision simulation.
- No operator-facing evaluation of NL/VLM traffic-video querying found.
- NASA-TLX original reference and scoring were not retrieved.
- The 49-to-69 SUS result and n = 24 are unverified.

---

## 3. Open datasets, benchmarks and simulators usable for Dhaka mixed traffic

### Takeaway
Dhaka-specific open data is mostly image-level vehicle detection (Dhaka-AI, Poribohon-BD, BadODD). I found no open Dhaka trajectory, count, speed or signal-timing dataset and no public Dhaka SUMO network. Indian CCTV datasets (UVH-26, BMD-45) are the closest openly licensed mixed-traffic analogues; speed ground truth exists only in BrnoCompSpeed (Czech roads, by request).

### Cited Findings
| Resource | Content | Licence and access | Use here | Tag and URL |
|---|---|---|---|---|
| Dhaka-AI (2020) | 3,953 images, 21 classes (car, bus, CNG, rickshaw, human hauler, auto rickshaw and others), splits 3,003 / 500 / 450; 956 images unlabelled | Dataset Ninja page states GNU GPL 2.0; Kaggle and Harvard Dataverse (doi:10.7910/DVN/POREXF) are the hosts; a search summary instead said CC0 1.0, so the licence is unresolved; the Dataverse page did not load | Detector mAP on Dhaka classes; contamination risk if `bd_vehicles_best.pt` used it (`PUBLICATION_READINESS.md` §2) | [S] [Dataset Ninja](https://datasetninja.com/dhaka-ai), [Kaggle](https://www.kaggle.com/datasets/rifat963/dhakaai-dhaka-based-traffic-detection-dataset) |
| Dhaka-AI + Poribohon-BD + own images | 7,390 images, 21 types (used in a 2022 YOLO comparison) | Not stated | Shows combined-set practice | [S] [arXiv 2212.09144](https://arxiv.org/pdf/2212.09144) |
| Poribohon-BD (Data in Brief 2020) | 15 native Bangladeshi vehicle classes, 9,058 images, annotations | Mendeley Data; licence not captured | Extra rickshaw/leguna-type classes | [S] [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7642820), [Mendeley](https://data.mendeley.com/datasets/pwyyg8zmk5/2) |
| BadODD (arXiv 2401.10659) | Driving-scene detection, 9 Bangladeshi districts, smartphone, day and night; classes by characteristics, not local names | Paper CC BY 4.0; dataset link and licence not stated on the page | Cross-site generalisation | [V] [arXiv](https://arxiv.org/abs/2401.10659) |
| BNVD (2024) | Bangladeshi native vehicle detection set | Download status unknown | Lead only | [S] [listing](https://arxiv.deeppaper.ai/papers/2405.12150v1) |
| NHT-1071 (BUET CSE) | 1,071 Dhaka images, ~30,000 objects, 4 classes | Release not stated | Lead only | [V] [arXiv 2510.16622](https://arxiv.org/html/2510.16622v1) |
| NightLPD-BD / Bangla plate sets | Night plates; Mendeley listings | Repo records NightLPBD as CC BY 4.0; LPDB-A is CC BY 4.0 (`PUBLICATION_READINESS.md` §3B) | Plates (P6), not angles A-E | [S] [Mendeley](https://data.mendeley.com/datasets/bnw8r23dgf/1) |
| UVH-26 (IISc, Nov 2025) | 26,646 1080p frames from Bengaluru Safe City CCTV, ~1.8M boxes, 14 India-specific classes (including three-wheeler, two-wheeler, mini-bus), 90 GB; faces, plates and overlays blurred after annotation; non-anonymised data not released | Dataset CC BY 4.0; models Apache 2.0; no gating shown | Best open fixed-CCTV mixed-traffic detector benchmark; CCTV domain like Dhaka | [V] [HF card](https://huggingface.co/datasets/iisc-aim/UVH-26), [arXiv](https://arxiv.org/html/2511.02563v1) |
| BMD-45 (CVPR 2026 Findings) | ~480K boxes, 45K images, 3.6K CCTV cameras, 14 classes; UA-DETRAC-trained models reach 33.6% mAP@0.50:0.95 vs 83.8% in-domain; no Dhaka | On Hugging Face (iisc-aim/BMD-45); dataset licence not verified | Same, larger | [V] for paper [arXiv 2604.24419](https://arxiv.org/abs/2604.24419) |
| BrnoCompSpeed | 21 videos, 6 sites, 20,865 instances with LiDAR-gate speeds | Request by email to the author (per a README copy); "non-commercial" only on an aggregator; very large archives | Speed accuracy of `surveillance/speed.py`; ask before downloading | [S] [arXiv](https://arxiv.org/abs/1702.06441v1), [README copy](https://rosap.ntl.bts.gov/view/dot/61384/dot_61384_DS1.pdf), [HyperAI](https://hyper.ai/en/datasets/9228) |
| AI City / CityFlow-NL / WTS | MTMC, NL vehicle retrieval (MRR), traffic video QA | Challenge data terms; SynWTS gated on Hugging Face | Angle E sanity benchmark; ReID | [S] [arXiv 2508.13564](https://arxiv.org/abs/2508.13564v1) |
| BUET-ARI-derived crash set | 49,566 Bangladesh crash records from four sources including ARI (2007-2021 part) | Mendeley; third-party compilation, not an ARI release | Exposure/safety context only | [S] [Mendeley](https://data.mendeley.com/datasets/p2kgkb5cd2/2) |
| SUMO + OpenStreetMap | `netconvert` imports an OSM extract to a SUMO network; lane connections are guessed, only turn restrictions come from OSM | SUMO docs; I did not verify the SUMO licence (EPL-2.0 per memory) or OSM's ODbL [U] | Build a Dhaka junction network; expect hand-editing | [S] [SUMO wiki](https://sumo.dlr.de/wiki/Networks/Import/OpenStreetMap) |
| Public Dhaka SUMO network | None found; one SUMO-based Dubai corridor dataset exists as a template | HF dataset | Template only | [S] [HF Dubai 2dsumo](https://huggingface.co/datasets/tahamidhossain/2dsumo-dataset) |
| RESCO, LibSignal | SUMO/CityFlow RL signal benchmarks | RESCO GPL-3.0; LibSignal paper CC BY 4.0 | Baselines for angle D (GPL means code reuse affects licence) | [V] [RESCO](https://github.com/Pi-Star-Lab/RESCO), [LibSignal](https://arxiv.org/abs/2211.10649) |

### Inferences
- One labelling effort serves many angles: a manually labelled gold clip set (per-class counts, tracks, events, plate readability) feeds A (accuracy), B (event labels and delay), C (count and class accuracy), D (demand and calibration targets), E (relevant-segment labels). Detail in section 6.
- Check the Dhaka-AI licence on Kaggle/Dataverse before any redistribution; if GPL-2.0 holds, derived annotation files carry GPL terms.
- UVH-26 is the model for dataset hygiene: annotate on raw frames, blur afterwards, release only blurred.
- Evaluate on UVH-26 or BMD-45 only as a cross-domain check; class maps (three-wheeler vs CNG, two-wheeler vs motorbike) lose the 16-class Dhaka detail.

### Gaps
- No open Dhaka trajectory, turning-movement, saturation-flow, signal-timing or speed ground-truth dataset found. UA-DETRAC, IDD, pNEUMA licences were not checked.
- Poribohon-BD, BNVD, BadODD dataset licences not confirmed; Dhaka-AI licence conflicts between sources.
- UVH-26's blur is described in the paper, not on the card.

---

## 4. Dhaka and Bangladesh data sources and institutional partners

### Takeaway
The Dhaka signal and enforcement landscape moved fast in 2025-26: DTCA, DMP, the two city corporations and BUET are rolling out locally built automated signals and AI CCTV enforcement. That raises the bar for novelty on enforcement, but it also creates a natural partner set and an evaluation question the team can help with. I found no published data-sharing route from DTCA, DMP, DNCC/DSCC, BRTA or a2i, so a partnership letter is the only documented path.

### Cited Findings
- DMP Traffic Division's AI-based CCTV enforcement went live 7 May 2026: "AI-based Road Transport Act 2018 Violation Detection Software" reads number plates and flags red-light running, stop-line crossing, wrong-way driving, passenger pickup obstruction, illegal parking and left-lane blocking; notices by registered post and SMS; named sites include Shahbagh, InterContinental, Banglamotor, Karwan Bazar, Bijoy Sarani and the Airport Road corridor; no vendor named; no retention or access policy in the article. — [V] [Dhaka Tribune](https://www.dhakatribune.com/bangladesh/dhaka/409621/ai-based-traffic-case-system-goes-live-in-dhaka)
- 120 intersections in phases, first phase 76 junctions; signals developed by BUET (automatic with manual override); pilot from 1 Sept 2025 at seven locations (Jahangir Gate, Farmgate, Karwan Bazar and others); DMP traffic division controls the signals, DTCA coordinates, the two city corporations finance; the article notes earlier World Bank and JICA signal efforts largely failed. — [V] [Bonik Barta, 18 June 2026](https://en.bonikbarta.com/bangladesh/pr9vkrHF2gQOeBrq)
- DTCA reactivated 178 signals from 31 Aug 2025 in an experimental rollout; a joint team of DTCA, BUET, the city corporations and the police traffic division monitors it. — [S] [Jagonews24](https://www.jagonews24.com/en/national/news/85561)
- A search summary says an Additional IGP stated the AI CCTV project has no facial recognition, and that coverage raises privacy questions about expansion; I did not open the page, so the exact attribution is unconfirmed. — [S] [Asia News Network coverage](https://asianews.network/the-cameras-are-watching-dhakas-drivers-and-bikers-are-finally-following-rules/)
- World Bank "Bangladesh Road Safety Project: ITMIDS systems design, rollout and support services" shows status Awarded (May 2026); scope for Dhaka signals not confirmed. — [S] [DevelopmentAid listing](https://www.developmentaid.org/tenders/view/1320687/bangladesh-road-safety-project-itmids-systems-design-rollout-and-support-services)
- JICA's Strategic Transport Plan revision reports include household-interview, cordon and screenline survey appendices with data codes; DTCA hosts a 2015 World Bank-supported "Open Transport Development" report with draft data-sharing agreements (a draft, not a live portal). — [S] [JICA report](https://openjicareport.jica.go.jp/pdf/12268306.pdf), [DTCA portal PDF](https://dtca.portal.gov.bd//sites/default/files/files/dtca.portal.gov.bd/page/842fadb5_d2ed_4e8a_a5ab_c0c462ab0e2c/DhakaOpenTransportDevelopment_130616_v7-0_NoAppendices%20(1).pdf)
- BUET Accident Research Institute: no documented access procedure found; ARI records appear only in a third-party Mendeley compilation. — [S] [Mendeley](https://data.mendeley.com/datasets/p2kgkb5cd2/2)
- BRTA registrations (news citing BRTA): 3.08 lakh vehicles registered in 2024, 14.69% fewer than 2023; peak 5.78 lakh in 2022; about 88% motorcycles. — [S] [TBS](https://www.tbsnews.net/node/1033676)
- How researchers got Dhaka data: BUET CSE used its own IP cameras and obtained university ethics-committee approval for on-road collection, comparing with police manual signalling at Palashi. — [V] [arXiv 2510.16622](https://arxiv.org/html/2510.16622v1). IISc obtained Safe City footage from Bengaluru police and published only blurred images (India precedent). — [V] [arXiv 2511.02563](https://arxiv.org/html/2511.02563v1)

### Inferences
| Candidate | What they could give | Route (proposed) |
|---|---|---|
| BUET CSE and BUET transport/signal group | Signal-timing logic of the new automatic signals; field counts; co-supervision; ethics precedent | Supervisor-to-faculty letter; offer an offline evaluation of camera counts |
| DTCA | Signal inventory, Strategic Transport Plan surveys, coordination role for the 120-junction rollout | Formal letter via the supervisor; ask only for survey extracts and a letter of support |
| DMP Traffic Division | Permission to record at junctions; real signal plans; user feedback | Same; stress no citations and no plate release |
| DNCC / DSCC | Funders of the signal rollout; camera and road asset data | Not found as data publishers; approach after DTCA |
| BRTA, a2i | Registry and open-data channels | No researcher route found |
| JICA / World Bank / ADB projects | Reports and survey appendices (open) | Use published reports only |

DMP's live AI enforcement means a standalone "violation detection" claim is no longer novel in Dhaka; the planning, impact and decision-support angle (B, C, D) is the better differentiator (proposed). Angle D can be pitched as an independent evaluation tool for the signals now being rolled out, since earlier donor signal projects reportedly failed to stay operational.

### Gaps
- No evidence found of a DTCA, DMP, DNCC/DSCC, BRTA or a2i data-sharing programme for researchers; a2i and BRTA open-data portals were not found.
- Donor-project scope for 2024-26 (JICA, ADB) not confirmed beyond the World Bank listing; an ADB/JFPR "Updated Revised Strategic Transport Plan" draft (March 2025) appeared in a search summary only.
- Contact names and current officials not verified.

---

## 5. Ethics and law

### Takeaway
IEEE-family venues require a statement of ethics oversight and consent for human-subject work, and good dataset practice is to annotate raw frames, blur faces and plates before release, and publish no raw footage. Bangladesh enacted a Personal Data Protection Act in April 2026, but I could not retrieve its text; its exemptions and its application to CCTV are unclear, so the team needs written permission and a university ethics decision rather than relying on any exemption.

### Cited Findings
- IEEE PSPB policy (via the VIS ethics paper): research with human subjects needs a statement of IRB or equivalent oversight and consent or an explanation. — [S] [arXiv 2608.13295](https://arxiv.org/html/2608.13295)
- UVH-26 practice: Gaussian blur of plates, faces and on-frame text applied after all annotation; non-anonymised data not released; police provided footage and are thanked. — [V] [arXiv 2511.02563](https://arxiv.org/html/2511.02563v1)
- The Nepal smartphone-video paper shows no ethics statement on its page; the BUET CSE paper states ethics-committee approval. — [V] [nepjol](https://www.nepjol.info/index.php/injet/article/view/95661), [arXiv 2510.16622](https://arxiv.org/html/2510.16622v1)
- Bangladesh: a Personal Data Protection Ordinance was approved by the Advisory Council on 9 Oct 2025 and gazetted in November 2025 (BSS 9 Nov 2025), reportedly in force from 6 Nov 2025. The 9 Oct approval date comes from a law-firm note that predates the gazette. — [S] [BSS](https://www.bssnews.net/news-flash/330104), [Prothom Alo](https://en.prothomalo.com/bangladesh/government/teeopu4dfv), [Mahbub law note](https://mahbub-law.com/key-highlights-of-the-personal-data-protection-ordinance-2025-for-businesses), [Dhaka Tribune](https://www.dhakatribune.com/bangladesh/393590/bangladesh-government-approves-personal-data)
- It became the Personal Data Protection Act, 2026: one source says Act No. 63 of 2026 dated 10 April 2026, another says 15 April 2026 (date conflict). Reported content: consent must be free, specific, clear and revocable; sensitive data includes biometric and real-time location data; fines up to Tk 25 lakh (Tk 50 lakh for a significant data fiduciary); complaint and fine sections 31-35 take effect later, 18 months after issue; no mandatory breach notification. — [S] [MiHCM](https://mihcm.com/blog/bangladesh-personal-data-protection-hr-payroll), [Daily Star](https://www.thedailystar.net/slow-reads/big-picture/news/why-bangladeshs-new-data-protection-law-may-fail-protect-your-data-4217396)
- The regulator is named differently across sources (National Data Management Authority vs National Data Governance Authority) and operates under the Prime Minister's Office; under Section 49 the government may direct it on national security or public order. — [V] for the Daily Star statements [Daily Star](https://www.thedailystar.net/slow-reads/big-picture/news/why-bangladeshs-new-data-protection-law-may-fail-protect-your-data-4217396); naming conflict [S] [Consentstack](https://www.consentstack.io/regulations/bd-pdpo)
- Commentators single out Section 24 exemptions as broad and unclear. — [S] [TBS](https://www.tbsnews.net/node/1416106), [Financial Express](https://today.thefinancialexpress.com.bd/print/is-privacy-truly-protected-in-bangladesh-1781538668)
- A February 2026 amendment ordinance (No. 23 of 2026) changed data-residency rules for critical information infrastructure before the Act replaced it. — [S] [Digital Policy Alert](https://digitalpolicyalert.org/event/38601-president-implemented-personal-data-protection-amendment-ordinance-2026-ordinance-no-23-of-2026)
- No source I found addresses CCTV, public-road recording, or number plates specifically.

### Inferences
- Plates and faces in footage are plausibly personal data, and a plate-to-owner lookup (`surveillance/registry.py`) is a processing step; plan as if consent or a lawful basis is needed, and do not rely on a research or public-interest exemption (proposed; not legal advice).
- Minimum package before any release or user study (proposed): written recording permission from the controlling authority or site owner; a university ethics committee decision (approval or written exemption) for the operator study; blur faces and plates in anything leaving the machine (`tools/redact.py` is proposed in `PUBLICATION_READINESS.md` §4 P3, not built); no real-owner lookups in evaluation; keep the existing retention limits (`docs/STORAGE.md` via `PUBLICATION_READINESS.md` §3G); put an ethics and data statement in every paper.
- The repo's Section 7 risk list already flags undocumented permission and unblurred 8K footage in third-party public notebooks; these are reviewer-visible issues.

### Gaps
- Official text of the Act not retrieved; Section 24 wording, any research exemption, and CCTV rules not confirmed.
- Ordinance-stage exemptions (crime prevention, statistical research, court orders, regulatory functions, journalism, household use) appeared in a search summary only; not carried over verified.
- University ethics board rules and T-ITS/ITSC-specific human-subject wording not retrieved.

---

## 6. Gap analysis against the repo's evidence

### Takeaway
The code is far ahead of the evidence. Every angle is blocked by the same shortage: no human-labelled ground truth on real Dhaka footage, no SUMO validation, no operator study, and no documented permission. Four shared work packages (S1-S4 below) unlock most of the table.

### Cited Findings
Repo evidence used in the table (read-only):
- No enforcement or accuracy metric exists against ground truth on real Dhaka footage; every rule-accuracy figure comes from the team's simulator; about 13 minutes of unlabelled footage from one afternoon; no GNSS, GPS, radar or LiDAR speed truth; detector mAP not found; no permission or ethics record; no redaction code. — `PUBLICATION_READINESS.md` §1, §2, §3G, §7
- Synthetic results: impact score Spearman 0.90 (calibrated) vs 0.95 (equal weights); max-pressure mean delay 71.0 +/- 1.3 s vs 135.4 +/- 1.4 s for tuned fixed-time (own simulator, `--quick`); speed MAE 2.08 km/h, MAPE 12.4% (n = 4,907). — `PUBLICATION_READINESS.md` §2 (rows "Impact and optimisation", "Overspeeding")
- Optimiser limits: own mesoscopic simulator, not SUMO, not calibrated to Dhaka; default demand invented; 1,200 veh/h/lane saturation flow is an assumption; nothing applied to a real signal; Google content rules (R-8). — `docs/OPTIMIZE.md` "Honest limits"; `surveillance/optimize/network.py:38-53`; `surveillance/optimize/sim.py:1-6`
- Query panel: retrieve-then-reason over a segment index (10 s windows) built only from pipeline rows; absence of a row is not absence of vehicles; test queries `tests/data/queries.jsonl` are 16 synthetic lines; VLM cost 84.7 s (2B) and 274.6 s (8B) per case on a loaded CPU. — `docs/QUERY.md` lines 1-60; `PUBLICATION_READINESS.md` §2.1, §2
- Field test (Dataset02, four 8K footbridge videos): full pipeline runs end to end; V4 checked by eye 14 real / 2 marginal / 3 false of 19; V5/V12 line crossings 11 correct, 5 borderline of 18 checked; V6 helmet unusable; line finding breaks under hard shadows; no ground truth yet; plates read 634 of 1,249 vehicles (video 1) with the team's OCR; Qwen API works. — `docs/FIELDTEST.md` §4 and §4e
- Efficiency partial: CPU timings under load, no GPU latency, no cost per camera; not deployed live; roles and retention exist. — `PUBLICATION_READINESS.md` §3F, §2 ("System")
- Repo-wide search: no PCU, GEH, fundamental-diagram, SUMO export, SUS or NASA-TLX code or documents (only `surveillance/optimize/network.py` comments on PCU and saturation flow); `evaluation/` has detection, tracking, events, retrieval, stats but no counts module. — grep over repo (this audit)

### Inferences

**Gap table.** Effort in person-days (pd); "(PR)" = taken from `PUBLICATION_READINESS.md`, "est." = my estimate. Shared packages S1-S6 are counted once; each angle row shows only its incremental effort.

| Angle | Evidence a reviewer expects | What exists (path) | What is missing | Concrete task | Effort (pd) | Repo modules touched |
|---|---|---|---|---|---|---|
| **A. Platform** | Accuracy on real footage, error budget, per-stage latency and cost per camera, operator study, deployment or pilot, ethics statement, positioning vs DMP/DTCA | Full stack, roles, retention, deploy scripts (`surveillance/server.py`, `web/`, `deploy/`); CPU timings (`docs/CAPACITY.md`); Dataset02 full-pipeline run (`docs/FIELDTEST.md` §4e) | Ground truth (S2); GPU latency and cost model; live VM never run; operator study (S4) | Re-time on idle CPU and write cost-per-camera model; one rented-GPU timing run (paid, ask first); deploy to the Azure VM and run a 2-week replay pilot; write positioning paragraph on DMP/DTCA systems | 1.5 (PR F) + 1 GPU (PR F) + 3 (est.) + writing 8-10 (PR) | `docs/CAPACITY.md` method, `deploy/`, `surveillance/server.py`, `worker.py`, `store.py` |
| **B. Violation impact on capacity/delay** | Measured delay and capacity effect with vs without kerb parking, bus stops, lane blocks; >= 20 events per type with verified labels; compare with HCM-style adjustments; severity ratings | Impact score and event table (`surveillance/impact.py`, `traffic_state.py`, `results/x4_impact.json`, synthetic); V1/V3/V7 rules with synthetic 2/2, 4/4 (`PUBLICATION_READINESS.md` §2) | Real labelled events; per-event delay vs ground truth; counterfactual (no-event) periods; human severity ratings; capacity numbers | Label V1/V3/V7 events in the gold set (S2); compute upstream/downstream travel time and discharge headway per event vs matched controls; two raters rate 40 cases for severity (PR P7); probe-car run through the segment with and without a blockage (S3); compare with HCM bus-blockage and parking factors | Events: in S2; delay measure 4-5 (est.); severity 3-4 (PR P7); HCM comparison 1-2 (est.); extra recording for >= 20 events 3 (est.) | `surveillance/impact.py`, `traffic_state.py`, `violations/{bus_blocking,illegal_parking,road_blocking}.py`, `evaluation/`, `tools/evaluate.py x4` |
| **C. Video-derived traffic parameters** | Class-wise counts vs manual (MAPE, GEH), speed vs GNSS, saturation flow / PCU with validation, speed-flow-density curves, comparison with RHD/Indo-HCM | Zone density, speed, queue (`traffic_state.py`); speed estimator and auto-calibration with conflicting accuracy claims +/-8-9% vs +/-15% (`surveillance/speed.py`, `autozone.py`, `PUBLICATION_READINESS.md` §7); passed-vehicle counts (`surveillance/passed.py`); cached tracks for 4 videos | Any manual count; detector mAP; GNSS truth; PCU or saturation-headway module; fundamental-diagram fits; validated class labels | New `evaluation/counts.py` (GEH, MAPE per class per interval, bootstrap CIs); manual class counts (S2); GNSS probe runs (S3); extract stop-line discharge headways and compute PCU by headway ratio vs RHD/Indo-HCM sets; speed-flow-density fits at one site; detector mAP on held-out Dhaka plus Dhaka-AI | counts script 2 (est.); headway/PCU 5-6 (est.); FD fits 3-4 (est.); detector mAP 3-3.5 (PR E1.2) | `evaluation/` (new `counts.py`), `traffic_state.py`, `passed.py`, `speed.py`, `autozone.py`, `tools/evaluate.py x1`, new `tools/convert_dhaka_ai.py` (PR) |
| **D. Signal control and routing** | Calibrated SUMO model of a real junction or corridor (FHWA/GEH/travel-time), baselines (tuned fixed-time, Webster, actuated, max-pressure), seeds with CIs, sensitivity to saturation flow and detector noise, ideally comparison with police manual control | Own simulator and max-pressure (71.0 vs 135.4 s, synthetic): `surveillance/optimize/{sim,signals,network,routing}.py`, `tools/signal_sim.py`, `results/optimize.json`; saturation flow assumption 1,200 | SUMO model and exporter; calibration to real counts and travel times; actuated and Webster baselines; sensitivity and noise injection; measured saturation headway | New `tools/sumo_export.py` (network, demand, signals to SUMO files); calibrate to S2 counts and S3 travel times (S5); run Webster, actuated, max-pressure through TraCI and compare with the own simulator to show the sim-to-SUMO gap; sweep saturation flow 900/1,200/1,500 and inject camera count error; measure saturation headway from camera discharge (shared with C) | exporter 3 (est.); baselines 4 (est.); sensitivity 2 (est.); SUMO network and calibration in S5 | `surveillance/optimize/*`, `tools/signal_sim.py`, `surveillance/api_optimize.py`, new `tools/sumo_export.py`, `evaluation/` |
| **E. NL / VLM querying** | Real operator questions, labelled relevant segments, Recall@k/MRR, count accuracy, citation validity and refusal behaviour, latency and cost, ablations, operator study | Query stack (`surveillance/query.py`, `segment_index.py`, `api_query.py`, `web/query.*`); 81 tests; 16 synthetic queries and X7 metrics (`tests/data/queries.jsonl`); Qwen API now works (`docs/FIELDTEST.md` §4e) | Real question log; ground-truth segments; VLM accuracy on real cases; baselines; operator study (S4) | Collect >= 100 questions from operators or proxies (S6); label relevant segments on the gold set; extend X7 metrics to Recall@5, MRR, count error, citation validity, refusal precision; baselines: FTS only, embedding retrieval, no VLM; optional CityFlow-NL/SUTD-TrafficQA sanity run (GPU, paid, ask first) | labelling 3-4 (est.); metrics 2 (est.); baselines 3 (est.); optional 4-6 (est.) | `surveillance/query.py`, `segment_index.py`, `api_query.py`, `tests/data/queries.jsonl`, `tools/evaluate.py` (x7) |

**Shared work packages (one effort, several angles).**

| Id | Work | Serves | Effort (pd) | Notes |
|---|---|---|---|---|
| S1 | Recording permission, ethics decision, redaction pass (blur faces and plates) | A-E and every release | 3-5 plus waiting (PR P3); redaction 3-4 (PR §3G) | Blocking for all publishable figures; start first |
| S2 | Gold clip set: >= 2 h at 3-4 sites, day and off-peak, two raters; per-class counts per 5-min bin, events (V1/V3/V7/V4/V5), tracks for 2 x 60 s, plate readability | A, B, C, D, E | events 6-7 (PR E1.1); counts about 5 (est.); tracking GT 2-3 (PR A) | Can reuse the cached Dataset02 tracks for a subset; by-eye checks in `docs/FIELDTEST.md` are not ground truth |
| S3 | GNSS probe-car runs through camera zones (10+ passes), with and without a blockage | A (speed), B (delay), C (speed), D (travel time) | 2-3 (PR speed) to 3-5 (PR E4.3) | Replaces Google travel times as reference |
| S4 | Operator and expert study (SUS, tasks, interview) | A, D (recommendation acceptance), E | 5-8 (est.) plus ethics approval | Needs partner access (section 4) |
| S5 | SUMO network and calibration of one real junction or corridor from OSM, S2 counts and S3 travel times | D, B (counterfactual capacity) | 10-14 (est.) | No public Dhaka SUMO network exists |
| S6 | Real operator question log | E, A | 3-4 (est.) | Today's queries are synthetic |

Rough incremental totals beyond S1-S6 (estimates): A about 14-16 including writing; B about 11-14; C about 13-16; D about 9-10; E about 8-9 plus 4-6 optional. Shared S1-S6 about 35-50 pd. With the team's roughly 8 pd/week (`PUBLICATION_READINESS.md` conventions) this is a multi-month programme, so pick two angles, not five. B and C share S2 and S3 almost entirely and use the same footage as D; A and E share S4 (proposed).

### Gaps
- Effort figures for B, C, D, E and S4-S6 are my estimates; only the items labelled (PR) come from the repo.
- I read `PUBLICATION_READINESS.md` §1-4 and §7, `docs/OPTIMIZE.md`, the first 60 lines of `docs/QUERY.md` and `docs/FIELDTEST.md` §1-4e, plus a repo grep; other files were not audited.
- Test count differs between sources (1,285 in the readiness audit; about 1,600 in the brief); not reconciled.
