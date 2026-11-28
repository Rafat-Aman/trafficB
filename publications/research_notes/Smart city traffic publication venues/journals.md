# Journals for a Dhaka smart-city traffic dashboard and planning paper (2026-2027)

Research date: 2026-11-19. Label key: **V** = verified on a journal, society or publisher page; **S** = secondary (third-party listing, aggregator, news, or a search-result summary); **U** = unverified or conflicting.

Access limits that shape this note:
- Scimago (Cloudflare bot check; I did not bypass it) and Clarivate JCR were not reachable. Every SJR, CiteScore and JIF below is therefore V only where a journal or publisher page shows it, otherwise S.
- Research4Life, MDPI, ScienceDirect and Elsevier pages returned HTTP 403 to the fetcher.
- The effort ran past the 30-40 call target, mainly because of these blocks.
- No team names, emails, domain or repo name were used in any search.

---

## 1. Which journals fit each angle, with ambitious / realistic / safe shortlists

### Takeaway
Only three scopes were read on the journal's own pages: IEEE T-ITS, IEEE OJ-ITS and IEEE IoT-J. Fit for the other journals is judged from titles, publisher descriptions and search summaries. The shortlists are inference. Because the project has almost no ground truth on real footage (no mAP, no per-rule precision/recall, no validated counts or speeds), the "ambitious" picks are out of reach until measured results exist. The realistic and safe picks suit a system or case-study paper with at least a small validated sample.

### Cited Findings

**Scope and article types read from journal pages (V)**
| Journal | What the page says | Source |
|---|---|---|
| IEEE T-ITS | Fundamental and applied work on transportation systems (sensing, communications, control, planning, implementation); needs "a clear application to transportation operations". Article types: Regular (10 pp suggested), Short (6), Practitioner (6), Survey (18). Max 3 review rounds since Jan 2022. | [T-ITS page](https://ieee-itss.org/pub/t-its/) |
| IEEE OJ-ITS | Scope includes big data/ML/AI, decision systems, imaging, sensors, simulation, smart public transport, traffic flow modelling and control, and "ITS in developing countries". No page limit (recommends 10 pp). Datasets allowed as supplementary material. Single-blind, 2+ reviewers. | [OJ-ITS page](https://ieee-itss.org/pub/oj-its/) |
| IEEE IoT-J | Scope mentions "smart cities, smart environments, smart homes"; no mention of ITS on the home page. Weak fit for traffic-planning content. | [IoT-J](https://ieee-iotj.org) |
| IEEE ITS Magazine (S) | Publishes peer-reviewed articles reporting "significant application case studies"; about 23% of submissions accepted; the only fee found was an excess-page fee. Full article-type list and page limit not found. | [ITSS magazine page](https://ieee-itss.org/pub/its-magazine/), [listing](https://www.eshukan.com/displayj.aspx?jid=18537) |
| Case Studies on Transport Policy (S) | Elsevier sister journal to Transport Policy; aim is a repository of material supporting teaching and transferability of experience. | [Elsevier shop](https://shop.elsevier.com/journals/case-studies-on-transport-policy/2213-624X) |

**Shortlists per angle (inference; "free" = see Section 3)**
| Angle | Ambitious | Realistic | Safe |
|---|---|---|---|
| A. Camera-to-planning platform for a Global South megacity | IEEE T-ITS (Practitioner or Short Paper); IEEE ITS Magazine (application case study) | IEEE OJ-ITS (developing-country scope is explicit); Transportation Research Interdisciplinary Perspectives; IATSS Research | IEEE Access; IET Smart Cities; Smart Cities (MDPI); Journal of Big Data |
| B. Violations reduce capacity and add delay | Transportation Research Part A or Part C; Transport Policy | Case Studies on Transport Policy; Transportation Research Interdisciplinary Perspectives; Multimodal Transportation; IATSS Research | Int. J. Transportation Science and Technology; J. Traffic and Transportation Engineering (Engl. ed.); Transportation in Developing Economies; Future Transportation |
| C. Video-derived parameters for heterogeneous traffic (class counts, PCU, saturation flow) | Transportation Research Part C; Transportation Research Record | Transportation in Developing Economies; Int. J. Transportation Science and Technology; IATSS Research; J. Intelligent Transportation Systems | Data in Brief (data article, only if the dataset can be shared); Asian Transport Studies; IET ITS |
| D. Camera-informed signal control and routing | Transportation Research Part C; IEEE T-ITS; Computer-Aided Civil and Infrastructure Engineering | J. Intelligent Transportation Systems; Transportation Letters; IET ITS | IEEE OJ-ITS; IEEE Access; Multimodal Transportation; Future Transportation |
| E. Natural-language / VLM querying of traffic video for operators | IEEE T-ITS (Short or Practitioner) | IEEE OJ-ITS; IEEE Access; Journal of Big Data | Sensors; Smart Cities; ISPRS IJGI (if geospatial framing); Scientific Reports |
| F. Enforcement accuracy (mention only) | IEEE T-ITS | IEEE OJ-ITS; IET ITS | IEEE Access; Sensors |

### Inferences
- The shortlists rest on journal names and aims, not on closely reading each scope page. Scope pages not read: TR-C, TR-A, TRR, E&P B, CACAIE, J. Urban Technology, Cities, CEUS and Transportation Letters.
- Angle B and C papers depend on measured ground truth (hand-counted flows, timed delays). That does not exist yet. Doing those measurements would also make an angle A paper far stronger.
- Angle D is weakened by the signal results coming only from the team's own mesoscopic simulator with no SUMO calibration. This pushes it to the realistic or safe tier.
- Angle E and the VLM work have no validation either. That favours fast-review journals (OJ-ITS, Access) over TR-C or T-ITS regular papers.
- A data article (Data in Brief) needs shareable video-derived data. The project has no recording permission or ethics approval on record, so this needs resolving first.

### Gaps
- Scope text for most journals on the list was not read.
- No acceptance rates found for most titles.
- Search results confirmed no developing-country-specific section for T-ITS beyond the APC waiver text.

---

## 2. Latest metrics (2025 JIF released June 2026, CiteScore, SJR)

### Takeaway
JCR 2026 was released on 17 June 2026 (S). Publisher and journal pages gave a 2025 JIF only for T-ITS, Communications in Transportation Research and the JITS listing. Most other 2025 JIFs come from the aggregator bioxbio (S). The 1 Nov audit figures turn out to be mostly 2024 values or are contradicted: see the reconciliation table.

### Cited Findings

**JCR release date**
- JCR 2026 was published on 17 June 2026, covering 22,643 journals, with impact factors based on 2025 citation data (via a Clarivate press release) — [Journal Metrics release guide](https://www.journalmetrics.org/blog/jcr-2026-impact-factor-release-guide) (S); see also [Clarivate blog](https://clarivate.com/academia-government/blog/journal-citation-reports-2026-supporting-transparent-responsible-journal-evaluation/).

**Metrics by journal** (JIF year as stated; "2025 (2026 update)" is bioxbio's own label for the JCR 2026 release)
| Journal | 2025 JIF | Other | Label | Source |
|---|---|---|---|---|
| IEEE T-ITS | 9.1 (2025) | 2024: 8.4; 2023: 7.9 | V (9.1 on society page); S for earlier years | [T-ITS page](https://ieee-itss.org/pub/t-its/), [bioxbio](https://www.bioxbio.com/journal/IEEE-T-INTELL-TRANSP) |
| IEEE OJ-ITS | Society page: "5.3", year not given; a search-result summary of Journal Metrics gave 4.6 as a 2026 JIF (2025 citations); I could not open that page (HTTP 429) | CiteScore 10.3, year not given | U (conflict) | [OJ-ITS page](https://ieee-itss.org/pub/oj-its/), [Journal Metrics](https://www.journalmetrics.org/journal/ieee-open-journal-of-intelligent-transportation-systems) |
| IEEE IoT-J | Journal page shows JCR 2024 = 8.9, JCR 2023 = 8.2, 5-yr 9.6; no 2025 figure shown | Aggregator SciJournal (own estimate) 9.870 for 2025 | V for 2024 only; 2025 U | [IoT-J](https://ieee-iotj.org), [SciJournal](https://scijournal.org/ieee-internet-of-things-journal) |
| IET ITS | 2.7 (2025), 2.5 (2024), 2.3 (2023) | | S | [bioxbio](https://www.bioxbio.com/journal/IET-INTELL-TRANSP-SY) |
| IET Smart Cities | not found | | U | none |
| Transportation Research Part C | 8.4 (2025), 7.9 (2024), 7.6 (2023) | CiteScore 15.4 (Slogix) vs 14.7 (Researcher.life), conflicting; SJR 2025 = 2.396, Q1 (Scimago listing in a search summary; page not opened) | S / U | [bioxbio](https://www.bioxbio.com/journal/TRANSPORT-RES-C-EMER), [Slogix](https://slogix.in/research/journals/transportation-research-part-c-emerging-technologies/), [Researcher.life](https://researcher.life/amp/journal/transportation-research-part-c-emerging-technologies/5645), [Scimago](https://www.scimagojr.com/journalsearch.php?q=20893&tip=sid) |
| Transportation Research Part A | 7.2 (2025), 6.8 (2024), 6.3 (2023) | | S | [bioxbio](https://www.bioxbio.com/journal/TRANSPORT-RES-A-POL) |
| Transport Policy | 6.2 (2025), 5.3 (2024), 6.3 (2023) | | S | [bioxbio](https://www.bioxbio.com/journal/TRANSPORT-POLICY) |
| Cities | 7.0 (2025), 6.6 (2024) | | S | [bioxbio](https://www.bioxbio.com/journal/CITIES) |
| Sustainable Cities and Society | Conflicting: 12.8 (2025, impactfactorforjournal.com), 14.5 (2025, SciJournal estimate); Elsevier shop page shows "Impact factor: 13.3; 5 Year: 12.6" with no year | | U | [IFJ](https://impactfactorforjournal.com/sustainable-cities-and-society-impact-factor/), [SciJournal](https://scijournal.org/sust-cities-soc), [Elsevier shop](https://shop.elsevier.com/journals/sustainable-cities-and-society/2210-6707) |
| Case Studies on Transport Policy | Elsevier shop page: "Impact factor: 3.3; 5 Year: 3.5", no year | | V (undated) | [Elsevier shop](https://shop.elsevier.com/journals/case-studies-on-transport-policy/2213-624X) |
| Communications in Transportation Research | 12.7 (2025, "per JCR") | CiteScore 13.6 (2025, Scopus) on the publisher's SciOpen page; Journal Metrics aggregator says 14.5 | V (publisher site) vs S | [SciOpen](https://www.sciopen.com/journal/2772-4247), [Journal Metrics](https://www.journalmetrics.org/journal/communications-in-transportation-research-2) |
| Journal of Intelligent Transportation Systems | 3.9 (2025), 5-yr 4.3, CiteScore 10.0 (2025) per the T&F "about" page as summarised by search; Journal Metrics gives 2.8 (2025) | | U (conflict) | [T&F](https://www.tandfonline.com/journals/gits20/about-this-journal), [Journal Metrics](https://www.journalmetrics.org/journal/journal-of-intelligent-transportation-systems-2) |
| Transportation Research Interdisciplinary Perspectives | Editor's note (Nov 2024): IF 3.9, CiteScore 12.9, year basis unclear; aggregators give other numbers | | U | [editorial record](https://library.kab.ac.ug/Record/doaj-art-431c62f4a1f64c22a75755a585e536e2) |
| Smart Cities (MDPI) | 5.5 (2024), 5-yr 6.4 (2024); 2025 not found. CiteScore 14.7 announced June 2025 | | V (2024 on MDPI page, per search) | [MDPI about](https://www.mdpi.com/journal/smartcities/about) |
| Sensors (MDPI) | 4.0 (2025), 3.5 (2024) | | S | [bioxbio](https://www.bioxbio.com/journal/SENSORS-BASEL) |
| Transportation in Developing Economies | Conflicting: IF 2.3 / WoS Q3 (colab.ws), Journal Metrics score 3.2 (OpenAlex-based, Q2); Scopus indexing not confirmed | | U | [Journal Metrics](https://www.journalmetrics.org/journal/transportation-in-developing-economies), [colab.ws](https://colab.ws/journals/29483), [LetPub](https://www.letpub.com/journal-selector/journal/17450) |

**Reconciliation of the 1 Nov audit figures**
| Audit figure | Finding | Source |
|---|---|---|
| T-ITS 8.4 | This is the 2024 JIF; 2025 is 9.1 | [T-ITS page](https://ieee-itss.org/pub/t-its/), [bioxbio](https://www.bioxbio.com/journal/IEEE-T-INTELL-TRANSP) |
| TR-C 7.9 | This is the 2024 JIF; 2025 is 8.4 (S) | [bioxbio](https://www.bioxbio.com/journal/TRANSPORT-RES-C-EMER) |
| Communications in Transportation Research 14.5 | Publisher page says 12.7 (2025); 14.5 appears only on an aggregator | [SciOpen](https://www.sciopen.com/journal/2772-4247) |
| IEEE IoT-J 8.9 | This is JCR 2024 on the journal's page; no 2025 figure shown | [IoT-J](https://ieee-iotj.org) |
| Sustainable Cities and Society 12.0 | Not supported for 2025; sources show 12.8, 13.3 (undated) or 14.5 | see table above |
| IEEE OJ-ITS 4.6 | Matches one secondary "2026 JIF" claim; the society page says 5.3 | see table above |
| IET ITS 2.7 | Matches bioxbio's 2025 value | [bioxbio](https://www.bioxbio.com/journal/IET-INTELL-TRANSP-SY) |
| IET Smart Cities 3.4 | No source found | none |

### Inferences
- bioxbio's pattern (2025 values equal the audit's number for IET ITS, while 2024 values equal the audit's for T-ITS and TR-C) suggests the audit mixed JCR years. This is an inference from the match pattern.
- For the Elsevier hybrid journals the safe way to report is a range with the source, not a single number, until someone with JCR or Scopus access confirms.

### Gaps
- No JCR or Scimago pages were readable, so no confirmed 2025 JIF, CiteScore or SJR quartile exists for TR-A, Transport Policy, Cities, CEUS, SCS, IET ITS, IET Smart Cities, ITS Magazine, TRR, E&P B, CACAIE, Transportation Letters, Journal of Urban Technology, Multimodal Transportation, IATSS Research, IJTST, JTTE, ETRR, J Big Data, J Adv Transp, Asian Transport Studies, Future Transportation, IJGI, Scientific Data, Scientific Reports, PLOS ONE and Data in Brief.
- Someone with institutional JCR, Scimago or Scopus access should fill in this table.

---

## 3. Cost, no-fee routes and Bangladesh waivers

### Takeaway
Bangladesh authors currently qualify for automatic waivers where the publisher uses Research4Life (Elsevier, Wiley), but not (as far as the pages show) where the publisher uses World Bank income and GDP tiers (Springer Nature, Taylor & Francis). The LDC graduation due on 24 Nov 2026 has been postponed to 24 Nov 2029, so it does not change anything now. IEEE's discount for fully OA journals depends on a country group I could not read.

### Cited Findings

**LDC graduation and Research4Life**
- The UN General Assembly adopted a resolution extending Bangladesh's LDC preparatory period by three years, moving graduation from 24 Nov 2026 to 24 Nov 2029; Nepal received the same extension. Reports date the vote 29-30 Oct 2026 (a plenary starting 1:00 am on a Friday) — [Prothom Alo](https://en.prothomalo.com/bangladesh/addcsizr3s), [UNB](https://unb.com.bd/category/Bangladesh/bangladesh-gets-three-years-more-to-prepare-for-ldc-graduation/199100), [Financial Express](https://thefinancialexpress.com.bd/economy/bangladeshs-ldc-graduation-deferred-by-three-years) (S; the UN's own record was not reached, the UN OHRLLS page returned HTTP 403).
- WIPO ARDI's eligibility page, which uses Research4Life's country lists, lists Bangladesh under "Group A (free access)" — [WIPO ARDI](https://www.wipo.int/en/web/ardi/eligibility) (S for Research4Life; the Research4Life page itself returned HTTP 403: [R4L eligibility](https://research4life.org/access/eligibility/)).
- Springer Nature and Taylor & Francis now base waivers on World Bank classifications rather than LDC status or Research4Life groups (details below).

**Publisher rules**
| Publisher | Rule for Bangladesh-based authors | Source |
|---|---|---|
| Elsevier | Research4Life Group A: full waiver; Group B: 50% discount. Applied automatically to **fully open access** journals when all author groups are based in an eligible country. Not applied to hybrid journals; hybrid authors can publish under the subscription model at no cost. Country lists are not on the page. | [Elsevier pricing](https://www.elsevier.com/about/policies-and-standards/pricing) (V) |
| Wiley | Bangladesh appears in the waiver country list under "Geographical Waivers"; applies only to fully OA journals; at least 50% of authors must be in eligible countries of the same group as the corresponding author. The 100% vs 50% tier for Bangladesh was not displayed. | [Wiley waivers](https://authors.wiley.com/author-resources/Journal-Authors/open-access/article-publication-charges/waivers-and-discounts.html) (V) |
| Springer Nature | Full waiver for low-income locations; 50% for lower-middle-income locations with GDP below USD 200 billion (World Bank, 1 July 2026). **Bangladesh is not listed in either tier.** Hybrid and transformative titles are excluded. A separate discretionary route exists for financial need. | [Springer Nature waiver countries](https://www.springernature.com/gp/open-research/policies/journal-policies/apc-waiver-countries) (V) |
| Taylor & Francis | 100% waiver: low-income and GDP under USD 100 billion; 50%: lower-middle-income and GDP under USD 200 billion. Fully OA journals only (not Open Select hybrid); corresponding author only. The page does not say whether Bangladesh is on the eligible list. | [T&F waivers](https://authorservices.taylorandfrancis.com/publishing-open-access/requesting-an-apc-waiver/) (V) |
| IEEE | Discount programme for **fully OA** journals only (not hybrid). Group A 100% (all authors in Group A), Group B 50%, Group C 25%; tiers follow World Bank GNI per capita; all authors' countries count. The 2026 country list is a PDF that I did not open, so Bangladesh's group is unknown. | [IEEE programme](https://open.ieee.org/for-authors/ieee-low-and-lower-middle-income-country-open-access-discount-program/) (V) |
| MDPI | Waivers or discounts are case by case; no automatic country scheme found. The MDPI APC page returned HTTP 403. | [Scholarly Kitchen](https://scholarlykitchen.sspnet.org/2023/03/09/guest-post-article-processing-charges-are-a-heavy-burden-for-middle-income-countries/) (S) |
| PLOS | Fee assistance exists (URL from DOAJ); terms not read. | [PLOS](https://www.plos.org/fee-assistance) (U) |

**APCs for fully OA candidates (USD unless stated; DOAJ-recorded maxima, which can lag the current price list)**
| Journal | APC | Waiver flagged in DOAJ | Source |
|---|---|---|---|
| IEEE OJ-ITS | 2,160 | yes (IEEE programme) | [DOAJ](https://doaj.org/api/search/journals/issn%3A%282169-3536%20OR%202687-7813%20OR%202631-7680%20OR%202624-6511%20OR%201424-8220%29) |
| IEEE Access | 2,160 | yes | same |
| IET Smart Cities | 2,400 | yes (Wiley) | same |
| IET ITS | up to 2,800 | yes (Wiley) | [DOAJ](https://doaj.org/api/search/journals/issn:1751-9578) |
| Journal of Advanced Transportation | 2,860 | yes (Wiley) | [DOAJ](https://doaj.org/api/search/journals/issn%3A%282046-0430%20OR%201867-0717%20OR%202196-1115%20OR%200197-6729%20OR%202185-5560%20OR%202165-0020%29) |
| Smart Cities (MDPI) | 2,000 CHF | yes (case by case) | DOAJ batch 1 |
| Sensors (MDPI) | 2,600 CHF | yes | DOAJ batch 1 |
| Future Transportation (MDPI) | 1,000 CHF | yes | [DOAJ](https://doaj.org/api/search/journals/issn%3A%282673-7590%20OR%202220-9964%20OR%202045-2322%20OR%201932-6203%20OR%202052-4463%20OR%202352-3409%29) |
| ISPRS IJGI (MDPI) | 1,700 CHF | yes | same |
| Scientific Reports | 2,850 | yes (Springer rules) | same |
| Scientific Data | 2,690 | yes (Springer rules) | same |
| PLOS ONE | 2,477 | yes | same |
| Data in Brief | 1,330 | yes (Elsevier) | same |
| Transportation Research Interdisciplinary Perspectives | 2,130 | yes (Elsevier) | [DOAJ](https://doaj.org/api/search/journals/issn%3A%282590-1982%20OR%202213-624X%20OR%202772-4247%20OR%202095-7564%20OR%202772-5863%20OR%200386-1112%29) |
| IATSS Research | 1,450 | yes (Elsevier) | same |
| Multimodal Transportation | 1,800 | yes (Elsevier) | same |
| Communications in Transportation Research | **No APC listed** | n/a | same (see caveat below) |
| J. Traffic and Transportation Engineering (Engl. ed.) | **No APC listed** | n/a | same |
| Int. J. Transportation Science and Technology | 1,000 | yes ([KeAi](https://www.keaipublishing.com/en/journals/international-journal-of-transportation-science-and-technology/open-access-journal/), page not opened) | DOAJ batch 4 |
| European Transport Research Review | 1,990 (1,690 EUR) | yes (Springer rules) | DOAJ batch 4 |
| Journal of Big Data | 2,290 (1,990 EUR) | yes (Springer rules) | DOAJ batch 4 |
| Urban, Planning and Transport Research | 2,370 | yes (T&F) | DOAJ batch 4 |
| Asian Transport Studies | 1,200 | **no waiver listed** | DOAJ batch 4 |

**Hybrid route facts**
- IEEE T-ITS is hybrid. OA fee USD 2,495, rising to 2,995 for papers submitted in 2027. A mandatory over-length charge of USD 175 per extra page applies after acceptance; suggested lengths can be exceeded by up to 6 pages — [T-ITS page](https://ieee-itss.org/pub/t-its/) (V). The T-ITS page also says corresponding authors from low-income countries may be eligible for waived or reduced APCs. IEEE's discount programme excludes hybrid journals ([IEEE programme](https://open.ieee.org/for-authors/ieee-low-and-lower-middle-income-country-open-access-discount-program/)).
- IEEE says gold OA in hybrid journals is chosen after acceptance; the FAQ does not state that the subscription route is free but other IEEE pages imply OA is optional — [IEEE FAQ](https://open.ieee.org/about/faqs/) (V on the choice point).
- IEEE OJ-ITS APC history: USD 1,850 (2022 submissions), 1,950 (2023); IEEE members 5% and ITS Society members 20% discount; no discount for students — [OJ-ITS page](https://ieee-itss.org/pub/oj-its/) (V, outdated amounts).

**Communications in Transportation Research APC caveat**
- DOAJ lists no APC ([DOAJ](https://doaj.org/api/search/journals/issn%3A%282590-1982%20OR%202213-624X%20OR%202772-4247%20OR%202095-7564%20OR%202772-5863%20OR%200386-1112%29)). The SciOpen page says "fully open access" and states no fee amount ([SciOpen](https://www.sciopen.com/journal/2772-4247)).
- A search-result summary reported that Tsinghua University Press was covering the open access fee for 2024-2025 (source page not pinned down) and an aggregator listed USD 1,250 ([Journalsinsights](https://journalsinsights.com/journals/communications-in-transportation-research)). The 2026-2027 position is therefore U; ask the editorial office before submission.

**Audit's IET figure**
- The audit's "about USD 2,200" does not match DOAJ (IET ITS up to USD 2,800; IET Smart Cities USD 2,400) or LetPub (USD 2,530, S: [LetPub](https://www.letpub.com/journal-selector/journal/3449)). "No submission fee" for IET was not verified.

### Free-to-publish list (subscription route or likely full waiver for a Bangladesh-only author team)
| Route | Journals | Confidence |
|---|---|---|
| Subscription route in a hybrid journal (no APC) | IEEE T-ITS (stay inside page limits to avoid USD 175 per page) | V for T-ITS |
| Subscription route, Elsevier hybrid titles | TR-C, TR-A, Transport Policy, Sustainable Cities and Society, Cities, CEUS, Case Studies on Transport Policy | Elsevier rule V; hybrid status of each title U (Case Studies on Transport Policy was missing from DOAJ, which hints it is not gold-only; unconfirmed) |
| Full waiver, Elsevier fully OA, Research4Life Group A | Transportation Research Interdisciplinary Perspectives, IATSS Research, Multimodal Transportation, Data in Brief | Rule V; Bangladesh in Group A per WIPO (S); all authors must be in eligible countries |
| Waiver or discount, Wiley fully OA | IET ITS, IET Smart Cities, J. Advanced Transportation | Bangladesh listed (V); 100% vs 50% tier U |
| No APC listed | J. Traffic and Transportation Engineering (Engl. ed.); Communications in Transportation Research (caveat above) | DOAJ only (S) |
| Possible but unconfirmed | IJTST (USD 1,000 with waiver, Bangladesh eligibility not read); IEEE OJ-ITS / IEEE Access (discount programme; Bangladesh's group not read; likely a partial discount, not free); PLOS ONE (fee assistance, terms not read) | U |
| Not free (per verified pages) | Springer Nature fully OA titles (Sci Rep, Sci Data, ETRR, J Big Data): Bangladesh not on the waiver lists; MDPI titles: case-by-case only; Asian Transport Studies: no waiver listed | V / S |

### Inferences
- Postponed graduation means no Bangladesh eligibility cliff on 24 Nov 2026 for any publisher scheme. Springer Nature, T&F and IEEE use World Bank income or GDP measures, so LDC status was never their criterion (inference from the page wording above).
- Bangladesh's lower-middle-income status with a GDP above USD 200 billion would explain its absence from Springer's list; I did not verify the GDP figure.
- With no card and little money, the cleanest verified no-cost paths are: (1) Elsevier fully OA journals via the automatic Group A waiver, (2) hybrid subscription route at Elsevier or IEEE T-ITS, (3) Wiley's IET titles if the waiver tier turns out to be 100%.

### Gaps
- Bangladesh's tier in Wiley's list and in IEEE's 2026 country list.
- Whether Research4Life's Group A/B list has been revised since the WIPO page was written (page undated).
- Hybrid status of individual Elsevier, T&F, SAGE, Wiley (CACAIE) and Springer (Transportation in Developing Economies) titles.
- Current APCs for hybrid or T&F titles (JITS, Transportation Letters, J. Urban Technology), TRR, E&P B, CACAIE and TDE.
- A TDE aggregator quotes USD 3,890 (not source-confirmed).

---

## 4. Speed and selectivity

### Takeaway
Few journals publish acceptance rates. Review-speed figures are mostly self-reported "weeks from submission to publication" in DOAJ, plus a few journal-page figures. Fastest: Communications in Transportation Research, MDPI titles, IEEE Access and OJ-ITS. Slowest: IATSS Research, Multimodal Transportation, Transportation Research Interdisciplinary Perspectives.

### Cited Findings
| Journal | Speed figure | Source |
|---|---|---|
| Communications in Transportation Research | First decision 7 days; acceptance 55 days after submission; online 50 days after acceptance (publisher page) | [SciOpen](https://www.sciopen.com/journal/2772-4247) (V) |
| IEEE IoT-J | 6.9 weeks to first decision; 14.5 weeks to e-publication | [IoT-J](https://ieee-iotj.org) (V) |
| IEEE OJ-ITS | About 10 weeks to publication for most accepted papers | [T-ITS page](https://ieee-itss.org/pub/t-its/) (V); DOAJ also records 10 weeks |
| IEEE T-ITS | No standard time given; max 3 review rounds | [T-ITS page](https://ieee-itss.org/pub/t-its/) (V) |
| IEEE ITS Magazine | About 23% accepted | [listing](https://www.eshukan.com/displayj.aspx?jid=18537) (S) |
| MDPI Smart Cities | About 25-26 days to first decision | [MDPI about](https://www.mdpi.com/journal/smartcities/about) (V, via search) |
| DOAJ weeks, submission to publication (self-reported) | IEEE Access 6; Sensors 6; Smart Cities 6; IJGI 6; Future Transportation 7; IET Smart Cities 21; IET ITS 32; J Adv Transp 20; ETRR 13; J Big Data 13; IJTST 12; JTTE 15; UPTR 20; Asian Transport Studies 18; Data in Brief 15; Sci Data 16; Sci Rep 20; PLOS ONE 29; TRIP 31; Multimodal Transportation 35; IATSS Research 42; CTR 8 | DOAJ batches: [1](https://doaj.org/api/search/journals/issn%3A%282169-3536%20OR%202687-7813%20OR%202631-7680%20OR%202624-6511%20OR%201424-8220%29), [2](https://doaj.org/api/search/journals/issn%3A%282673-7590%20OR%202220-9964%20OR%202045-2322%20OR%201932-6203%20OR%202052-4463%20OR%202352-3409%29), [3](https://doaj.org/api/search/journals/issn%3A%282590-1982%20OR%202213-624X%20OR%202772-4247%20OR%202095-7564%20OR%202772-5863%20OR%200386-1112%29), [4](https://doaj.org/api/search/journals/issn%3A%282046-0430%20OR%201867-0717%20OR%202196-1115%20OR%200197-6729%20OR%202185-5560%20OR%202165-0020%29), [IET ITS](https://doaj.org/api/search/journals/issn:1751-9578) (S) |

### Inferences
- Six-week MDPI and IEEE Access figures reflect speed, not selectivity. They suit a paper that needs a quick publication but carry less weight than T-ITS or TR-C.
- DOAJ weeks are publisher-declared and may be out of date.

### Gaps
- No acceptance rates for T-ITS, TR-C, TR-A, Cities, SCS or most others.
- No time-to-first-decision figures for the Elsevier titles (ScienceDirect blocked).

---

## 5. Policies: extensions, preprints, data and code, limits, article types

### Takeaway
Only IEEE T-ITS and OJ-ITS policies were read. Everything else needs checking on the Guide for Authors page before submission.

### Cited Findings
- T-ITS allows conference-paper extensions: the prior work must be cited, the journal paper may not be identical or overlap by more than 40%, and it must add substantive novelty, stated at citation — [T-ITS page](https://ieee-itss.org/pub/t-its/) (V).
- OJ-ITS: papers based on a prior publication (such as a conference paper) must cite it and state the differences; ORCID required to submit; plagiarism screening; single-blind peer review — [OJ-ITS page](https://ieee-itss.org/pub/oj-its/) (V).
- T-ITS article types and suggested lengths: Regular 10 pp, Short 6, Practitioner 6, Survey 18 — [T-ITS page](https://ieee-itss.org/pub/t-its/) (V).
- OJ-ITS: no page limit, recommended 10 pages; datasets, graphical abstracts and multimedia allowed as supplementary material — [OJ-ITS page](https://ieee-itss.org/pub/oj-its/) (V).

### Inferences
- A Short or Practitioner paper at T-ITS (6 pages) is the lowest-cost IEEE test for angle A or E.

### Gaps
- Preprint (arXiv) policy and data/code availability statement rules were not verified for any journal.
- Word and page limits, and article types such as "data article", "case study" and "short communication", were not verified for Elsevier, Springer, T&F, Wiley, SAGE or MDPI titles.

---

## 6. Red flags (Scopus discontinuation, WoS removals, JCR suppression, special-issue mills, retraction waves)

### Takeaway
No target title was found named in any 2023-2026 suppression or delisting report, but this check was limited (Clarivate's Master Journal List, the JCR suppression list and the Scopus discontinued list were not reachable). The one title with a concrete integrity history is Journal of Advanced Transportation, formerly a Hindawi journal.

### Cited Findings
- JCR suppression is a one-year metric action separate from removal from Web of Science; suppressed titles can return — [JCR help: title suppressions](https://journalcitationreports.zendesk.com/hc/en-gb/articles/28351398819089-Title-Suppressions) (S via search summary).
- One analysis reports Clarivate removed 128 journals from the Web of Science Core Collection during 2025, naming Cureus (October 2025) and Science of the Total Environment (18 Nov 2025); another says 20 journals lost impact factors in JCR 2025 and 17 in 2024 — [Retraction Watch on Cureus](https://retractionwatch.com/2025/10/27/embattled-journal-cureus-delisted-from-web-of-science-loses-impact-factor), [Journal Metrics guide](https://www.journalmetrics.org/blog/jcr-2026-impact-factor-release-guide) (S; counts unconfirmed).
- Journal of Advanced Transportation (Hindawi origin, now Wiley): an aggregator counts about 40 retractions; Hindawi/Wiley retraction notices cite "systematic manipulation of the publication process" including peer-review manipulation, and retraction notices appear as late as 2025 — [Researcher.life](https://researcher.life/amp/journal/journal-of-advanced-transportation/1120), [example notice](https://trid.trb.org/View/1934453) (S). In 2023, Times Higher Education reported nineteen Hindawi journals delisted from Web of Science; I did not find this title named in that report — [THE](https://resouces-cms.prd.timeshighereducation.com/news/nineteen-hindawi-journals-delisted-clarivates-web-science) (S).
- Transportation in Developing Economies: Scopus indexing could not be confirmed; one aggregator lists it under SCIE and another gives CiteScore 0 — [LetPub](https://www.letpub.com/journal-selector/journal/17450), [colab.ws](https://colab.ws/journals/29483) (U).

### Inferences
- J. Advanced Transportation is the title to treat with caution for a first-time team; its reputational risk outweighs its cost-free appeal even if a Wiley waiver applies.
- Check Transportation in Developing Economies on the Scopus Sources list before investing in it.

### Gaps
- Scopus discontinued-titles status was not checked for any journal.
- Clarivate's 2026 JCR suppression list and Master Journal List status were not checked for any target title.
- Special-issue mill behaviour (for example MDPI special issues) and retraction waves at MDPI or IEEE Access were not investigated.
