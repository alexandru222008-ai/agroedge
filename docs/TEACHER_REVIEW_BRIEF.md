# Teacher review brief — AgroEdge

**Student:** Alexandru Arhirii  
**Institution:** Orizont  
**Supervisor:** Azamat Jauysh  
**Team:** Solo  
**Project:** AgroEdge — Offline Crop-Leaf Screening & Targeted Scouting Planner  
**Proposed category:** Information Technology (software development / artificial intelligence)  
**Repository:** https://github.com/alexandru222008-ai/agroedge  
**Status:** Prototype with completed preliminary three-model training, held-out evaluation and dynamic INT8 benchmarks; full scientific validation remains incomplete.

## Project concept

AgroEdge is a local-first prototype for preliminary crop-leaf image screening and field scouting records. It explores whether compact image-classification models can run locally and whether model compression changes model size and CPU inference latency. It also contains an explicitly hypothetical area/cost scenario calculator.

The system does not diagnose plant disease, recommend pesticides, or establish safe treatment thresholds. Any field action requires qualified agronomic assessment.

## Work already present in the repository

- Streamlit application with image upload, local checkpoint inference, scouting log, and scenario calculator.
- Training pipeline for MobileNetV3-Small, ResNet18, and EfficientNet-B0.
- Dataset manifest and train/validation/test split tooling.
- Evaluation pipeline with accuracy, macro-F1, confusion matrix, per-class metrics, and image-level bootstrap interval.
- CPU benchmark for FP32 versus dynamic quantization of supported Linear layers.
- Economic calculation module with input validation and unit tests.
- Research plan, dataset guide, architecture, references register, preliminary abstract, dated logbook, defense notes, and competition checklist.
- GitHub Actions workflow for automated software tests.

## Preliminary measured findings (22 December 2026)

Three ImageNet-pretrained models were fitted using frozen backbones and three classifier epochs on 1,824 images, selected on 456 validation images, and evaluated on the same balanced, leaf-group-separated 608-image held-out test subset (38 classes). MobileNetV3-Small achieved 90.63% accuracy (macro-F1 0.9026), EfficientNet-B0 89.97% (0.8990), and ResNet18 86.35% (0.8587). MobileNetV3-Small dynamic Linear-layer INT8 preserved accuracy and reduced serialized state size by 29.60%. No reliable speedup is claimed from its small measured timing difference.

The [measured report](PRELIMINARY_RESULTS.md), raw evaluation artifacts, exact manifest and trained MobileNetV3-Small checkpoint are in the repository. Full fine-tuning, static INT8 and local field validation remain undone.

## 23 December update
- Published Moldovan cost proxies and sensitivity analysis: [ROI_METHOD.md](ROI_METHOD.md).
- Secondary bootstrap analysis and charts from the original preliminary results.
- [Abstract PDF](deliverables/AgroEdge_Abstract.pdf), [visual annex](deliverables/AgroEdge_Visual_Annex.pdf), [A0 poster](deliverables/AgroEdge_Poster_A0.pdf).
- Full training, static quantization and >=120 latency runs remain unexecuted.

## Decisions and supervision requested

1. Confirm whether the project is eligible for Mold SEF 2027 and whether the student's work began during 2026 as required by the current announcement.
2. Confirm the appropriate category, research question, scope, and supervisor.
3. Approve a legally usable dataset and the split/evaluation protocol.
4. Review and supervise the actual model training, held-out testing, and benchmark.
5. Advise whether local expert validation and locally sourced economic inputs can be obtained in time.
6. Review the abstract, research logbook, poster, and presentation before submission.

## Current scientific limitations

A trained preliminary MobileNetV3-Small checkpoint and measured subset accuracy are now present, but no completed full-data experiment, field trial, locally validated economic benefit, or completed experimental logbook is claimed. The abstract must distinguish measured preliminary results from future work.

## Time-sensitive Mold SEF 2027 information

The official ANCE announcement states that the event is scheduled for 15–17 January 2027, applications close on 25 December 2026, and projects must have been developed during 2026 under teacher or researcher guidance. Please verify current instructions directly:

- Announcement: https://ance.gov.md/node/2075
- Regulation: https://ance.gov.md/sites/default/files/regulament_moldsef_ordinmec_1697din2021.pdf
- Detailed project requirements in this repository: [MOLDSEF_2027_REQUIREMENTS.md](MOLDSEF_2027_REQUIREMENTS.md)

**This brief is for teacher review. It is not a claim that the project is ready for competition submission.**
