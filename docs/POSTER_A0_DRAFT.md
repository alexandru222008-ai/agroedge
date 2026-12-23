# AgroEdge — preliminary results poster

See the actual print-ready [A0 poster](deliverables/AgroEdge_Poster_A0.pdf) and [visual annex](deliverables/AgroEdge_Visual_Annex.pdf).

**Author:** Alexandru Arhirii, Orizont, solo entry. **Supervisor:** Azamat Jauysh. **Status:** preliminary measured results, 23 December 2026.

- Research: offline leaf-image screening, compact CNN comparison, local scouting; no diagnosis/treatment.
- Method: 38 PlantVillage classes, 1,824/456/608 group-separated train/val/test, three frozen-backbone epochs, Tesla T4.
- Result: MobileNetV3-Small leads the preliminary comparison (90.625% accuracy, 0.9026 macro-F1; image-level bootstrap 95% CI 0.8760–0.9231); median FP32 CPU 9.295 ms (N=30); dynamic INT8 state −29.60%, unchanged macro-F1.
- H1 static QDQ untested; H2 provisionally supported. Full-data target, ≥120 benchmark runs and p95, actual orchard invoices and external validation remain open.
- Economic scenario: general Moldovan spraying proxy 500–800 MDL/ha (CCAR 2025); minimum wage 37.28 MDL/h; 10 ha, 15% hypothetical difference, 8 extra hours produces 676.76 MDL operating difference at midpoint price. No actual savings or agronomic recommendation. [Sources and sensitivity](ROI_METHOD.md).
- Visuals: [model trade-offs](../results/preliminary/plots/model_tradeoffs.png), [loss curves](../results/preliminary/plots/loss_curves.png), [confusion matrix](../results/preliminary/plots/mobilenet_v3_small_confusion.png).
- AI assistance documented in REFERENCES.md.
