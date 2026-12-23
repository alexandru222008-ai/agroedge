# Moldova economic evidence and scenario analysis — 23 December 2026

## Published local cost evidence (not farm invoices)

| Input | Published value | Interpretation |
|---|---:|---|
| One spraying operation | 500–800 MDL/ha | Moldova's Agricultural and Rural Advisory Centre (CCAR), 2025; general agricultural estimate, not a specific apple-orchard quotation [1]. |
| Additional orchard protection against new biological risks | USD 500–600/ha for early varieties; USD 1,200–1,300/ha for susceptible late varieties under high infection pressure | MAIA's August 2026 regulatory impact assessment [2], approximately 9,377–11,253 and 22,505–24,380 MDL/ha respectively using the NBM 22 Dec 2026 official rate of 18.7542 MDL/USD [3]. These are additional risk-related costs, NOT routine fungicide program prices. |
| Orchard maintenance | 65,000–100,000 MDL/ha | 2025 government consultation document; broad maintenance including pruning, protection, fertilizer and irrigation, not an isolated spray cost [4]. |
| Minimum legal wage | 37.28 MDL/hour | Government decision 771/2025, effective Jan 1 2026 [5]. Lower-bound labour proxy, not an actual specialist agronomist quote or fully loaded employer cost. |
| New entry-level laptop | 7,990 MDL | Darwin catalogue, Asus VivoBook 15 X1504VA, Core i3-1315U, 8 GB RAM/256 GB SSD [6]. Indicative list price as viewed Dec 23 2026; not a purchased/tested unit. |

## Device/software bill of materials

Existing laptop and camera/phone can be reused, so incremental device purchase is zero in the reuse scenario; costs of operating existing hardware still exist. A new-laptop scenario uses the cited 7,990 MDL catalogue price. Existing phone/camera, charger and local storage are assumed reused. Python/Streamlit/PyTorch/ONNX Runtime have no per-inference subscription cost for the prototype (subject to applicable licenses). No Android deployment or dedicated edge board has been tested. Optional power bank, repairs, transport, electricity, data, training, and employer contributions must be included from quotations if incurred; they are excluded from the base scenario. The laptop is a reference purchase cost, not a claim of identical runtime latency.

## Scenario (one hypothetical operation, a 10 ha orchard)

The generic CCAR range, not an orchard invoice, provides a **650 MDL/ha midpoint proxy**. Assume 8 additional hours of scouting at the legal wage floor (298.24 MDL), and that an independent agronomist determines that the area/cost subject to one operation can be reduced by 15%. The latter is purely hypothetical; no system performance result establishes it.

- Baseline: 10 × 650 = 6,500 MDL.
- Counterfactual treatment: 10 × 85% × 650 = 5,525 MDL.
- Additional scouting: 8 × 37.28 = 298.24 MDL.
- Operating difference: 6,500 − 5,525 − 298.24 = **676.76 MDL per operation** (10.41% of baseline).
- New laptop break-even: 7,990 / 676.76 = 11.81 comparable operations, rounded up to 12; assumes repeated identical opportunities and no other costs. Not calendar-time payback.
- After 12 comparable operations: modeled operating difference = 8,121.12 MDL; net after laptop = 131.12 MDL; hardware ROI = 1.64% (not measured ROI).

### Sensitivity — operating difference per hypothetical operation (MDL)

| Proxy cost/ha | No reduction (0%) | 10% | 15% | 20% |
|---:|---:|---:|---:|---:|
| 500 | −298.24 | 201.76 | 451.76 | 701.76 |
| 650 | −298.24 | 351.76 | 676.76 | 1,001.76 |
| 800 | −298.24 | 501.76 | 901.76 | 1,301.76 |

At zero reduction the operating difference is negative. If the agronomist requires identical treatment, there is no treatment saving; any value must come from better monitoring or separately measured labour gains. No claim of safe spray reduction, measured economic savings, yield effects, or orchard-level efficacy is made. Current limitations: generalized spraying proxy rather than crop-specific quote, legal wage floor rather than actual labour cost, unmeasured field performance, omitted ancillary costs, no local trial. Collect local invoices and an expert-approved field protocol before deployment.

## Alternatives

| Tool | Public pricing | Function and boundary |
|---|---|---|
| AgroEdge | No software fee; reference purchase 7,990 MDL laptop, or reused hardware | Local image classification, local CSV scouting record, transparent scenario calculator. Research prototype; only preliminary PlantVillage evaluation. |
| Plantix | Free farmer app [7] | Photo-based crop problem identification and expert/community advice; commercial service; do not assume equivalent coverage, offline performance, or accuracy. |
| OneSoil Scouting | Free basic monitoring; paid advanced features, area-dependent pricing [8] | Geolocated notes, weather and satellite monitoring; different workflow from leaf-image screening; not directly equivalent. |

AgroEdge's value proposition is local execution and auditability, not that it is necessarily cheaper than free commercial products. Compare representative field cases and total costs before claiming superiority.

## Sources (accessed 23 December 2026)

1. CCAR, *Riscuri fitosanitare în 2025: ce trebuie să știe fermierii despre protecția plantelor*. https://ccar.gov.md/riscuri-fitosanitare-in-2025-ce-trebuie-sa-stie-fermierii-despre-protectia-plantelor/
2. MAIA, August 2026 regulatory impact assessment, section 4.3, p. 9. https://gov.md/sites/default/files/media/documents/sedinte-de-guvern/2026-08/810-MAIA-2026.pdf#page=9
3. National Bank of Moldova, official exchange rates, 22 December 2026. https://www.bnm.md/en/content/official-exchange-rates
4. Government consultation explanatory material, 2025, p. 2. https://particip.gov.md/ro/download_attachment/28937#page=2
5. Government of Moldova, Decision 771/2025 (17 Dec 2025), minimum wage. https://www.legis.md/cautare/downloadpdf/152064
6. Darwin Moldova, Intel Core i3 laptop catalogue. https://darwin.md/laptopuri/intel-core-i3
7. Plantix official product page. https://plantix.net/en/
8. OneSoil official Mobile Monitoring Subscription help article. https://help.onesoil.ai/en/articles/14885036-mobile-monitoring-subscription

## Calculation rules

Baseline = area × baseline fraction × per-hectare cost. Operating difference = baseline − counterfactual cost − scouting and other incremental operating costs. Hardware payback operations = device cost / positive operating difference; undefined for nonpositive operating difference. Hardware ROI after N comparable operations = (N × operating difference − device cost) / device cost. These are arithmetic scenarios, not advice about agronomic treatment.
