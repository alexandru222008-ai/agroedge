# AgroEdge — Offline Crop-Leaf Disease Screening & Targeted Treatment Planner

**Competition track:** Infomatrix Software Development / MoldSEF Information Technology  
**Research status:** Engineering prototype and reproducible experiment framework. No accuracy, latency, pesticide-saving, or field-performance claims are made until the experiments described below are run.

## 1. Problem and research question

Uniform spraying can waste inputs when only part of an orchard or vineyard is affected. AgroEdge explores whether a compact image classifier can provide an **offline preliminary leaf-condition screening aid**, and whether model compression can reduce inference cost while preserving classification quality.

**Important safety boundary:** AgroEdge is not an agronomist, laboratory test, or pesticide prescription system. A photo prediction is not a confirmed diagnosis. The app never recommends a chemical or invents a dosage. Treatment decisions must follow local regulations, the product label, and qualified agronomic advice.

## 2. Testable hypothesis

H1: *For the same training split and evaluation set, post-training dynamic quantization of the selected CPU model will reduce serialized model size and median inference latency compared with its FP32 baseline, while reducing macro-F1 by no more than 0.03.*

H2: *A location-aware scouting workflow that records only confirmed affected trees/plots can reduce the estimated treated area compared with a whole-block treatment scenario. The actual percentage must be measured from field observations; it is not assumed in advance.*

## 3. What is included

- Offline-capable Streamlit prototype for image screening and scouting records.
- Training pipeline for three comparable pretrained image architectures: MobileNetV3-Small, ResNet18, and EfficientNet-B0.
- Dataset split manifest generation, class-balanced metrics, confusion matrix, per-class report.
- FP32 vs dynamic-quantized CPU benchmark with repeated runs.
- CSV export for field scouting and a transparent area-based scenario calculator.
- Research plan, experiment protocol, logbook template, abstract template, and poster/presentation checklist.

## 4. Quick start

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Download and prepare a dataset for which you have permission to use it. The pipeline expects:

```text
data/
  images/
    class_name_1/
      image001.jpg
    class_name_2/
      image002.jpg
```

Create a deterministic split:

```bash
python -m agroedge.prepare_data --input data/images --output data/splits --seed 42
```

Train one or more models:

```bash
python -m agroedge.train --split data/splits --model mobilenet_v3_small --epochs 15
python -m agroedge.train --split data/splits --model resnet18 --epochs 15
python -m agroedge.train --split data/splits --model efficientnet_b0 --epochs 15
```

Evaluate a checkpoint:

```bash
python -m agroedge.evaluate --split data/splits --checkpoint artifacts/mobilenet_v3_small/best.pt
```

Benchmark FP32 and quantized CPU inference:

```bash
python -m agroedge.benchmark --checkpoint artifacts/mobilenet_v3_small/best.pt --runs 120
```

Run the prototype:

```bash
streamlit run app.py
```

The app starts in a safe **demo mode** until a trained checkpoint and class map exist. It does not label an untrained model as accurate.

## 5. Dataset and scientific integrity

Do not put a dataset into this repository unless its license permits redistribution. Keep the dataset locally or use a documented download process. Record:
- exact dataset name, URL, version/date accessed, license, and citation;
- number of images per class and any excluded files;
- split seed and train/validation/test counts;
- device, OS, Python/PyTorch versions;
- every experiment configuration and all failed runs.

A random image-level split can overestimate generalization when near-duplicate images or images from the same plant/session appear in multiple splits. Prefer a plant-, plot-, or source-group split when metadata permits. State clearly if that is not possible.

## 6. Evaluation

Primary metric: **macro-F1**, because class imbalance can make accuracy misleading. Also report accuracy, per-class precision/recall/F1, confusion matrix, model size, and median/p95 CPU latency. The test set must remain untouched until model selection is complete.

Run at least 100 measured inference trials after warm-up. Report the hardware and do not generalize a laptop CPU benchmark to every phone.

## 7. Economic model

The scenario calculator uses user-entered values:
- orchard/vineyard area (ha);
- observed affected fraction;
- treatment cost per hectare;
- fraction of the area that would otherwise be blanket-treated.

Estimated avoided cost is a **scenario estimate**, not proof of actual savings. Do not enter an assumed 30–40% saving as a measured result. Validate with a local agronomist and field records.

## 8. Responsible use

- Inference is a screening suggestion, not a confirmed diagnosis.
- The app does not prescribe pesticide products or doses.
- Do not upload identifiable people, private farm records, or location data without consent.
- GPS is not collected by default; scouting locations are optional user-entered plot/tree labels.
- Keep model and dataset licenses in `docs/REFERENCES.md`.
- Human review is required before any operational decision.

## 9. Repository map

```text
AgroEdge/
├── agroedge/                 # data, training, evaluation, benchmark modules
├── docs/                     # research plan, logbook, abstract, references
├── tests/                    # unit tests
├── artifacts/                # generated checkpoints/reports (gitignored)
├── data/                     # local datasets (gitignored)
├── app.py                    # offline-capable prototype UI
├── requirements.txt
└── .gitignore
```

## 10. Competition deliverables still requiring real work

1. Run experiments on a legally usable dataset and insert measured results.
2. Collect local scouting data and validate predictions with an agronomist.
3. Measure treatment-cost assumptions using Moldova-specific supplier/field data.
4. Keep dated logbook entries and commit changes as work is completed.
5. Replace the abstract placeholders with actual methods and results.
6. Prepare the A0 poster and rehearse a 3-minute pitch plus Q&A.

**Never fabricate a confusion matrix, F1-score, ROI, number of field trials, or logbook dates.**
