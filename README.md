# AgroEdge — Offline Crop-Leaf Screening & Targeted Scouting Planner

**Competition track:** Infomatrix Software Development / MoldSEF Information Technology  
**Research status:** Engineering prototype and reproducible experiment framework. No accuracy, latency, pesticide-saving, or field-performance claims are made until experiments are run on documented data.

## 1. Problem and research question

Uniform spraying can waste inputs when only part of an orchard or vineyard is affected. AgroEdge explores whether a compact image classifier can provide an **offline preliminary leaf-condition screening aid**, and whether model compression can reduce inference cost while preserving classification quality.

**Safety boundary:** AgroEdge is not an agronomist, laboratory test, or pesticide prescription system. A photo prediction is not a confirmed diagnosis. The app never recommends a chemical or invents a dosage. Treatment decisions must follow local regulations, product labels, and qualified agronomic advice.

## 2. Testable hypotheses

- H1: Post-training dynamic quantization of supported Linear layers will reduce serialized state-dict size and median CPU inference latency compared with FP32, while reducing macro-F1 by no more than 0.03. This must be tested; it is not guaranteed.
- H2: A location-aware scouting workflow that records confirmed affected plots can support an area-based scenario estimate. Real savings must be measured in a field study and are not assumed by the calculator.

## 3. Included features

- Streamlit prototype with local checkpoint inference, scouting CSV, and transparent area/cost scenario calculator.
- Training pipelines for MobileNetV3-Small, ResNet18, and EfficientNet-B0.
- Dataset manifest generation, evaluation metrics, confusion matrix, and per-class report.
- FP32 vs dynamic-quantized CPU benchmark with warm-up and repeated runs.
- Research plan, dataset guide, logbook, abstract template, architecture, references, and defense checklist.

## 4. Setup

Use Python 3.10 or newer. In a terminal opened in the repository:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Dataset

The pipeline expects one folder per class:

```text
data/
  images/
    healthy/
      image001.jpg
    disease_class/
      image002.jpg
```

Read [docs/DATASET_GUIDE.md](docs/DATASET_GUIDE.md) first. Confirm the dataset license and citation in [docs/REFERENCES.md](docs/REFERENCES.md). Do not commit restricted datasets. The `data/` and `artifacts/` directories are gitignored.

Create a deterministic image-level split:

```bash
python -m agroedge.prepare_data --input data/images --output data/splits --seed 42
```

Review the generated manifest. If metadata permits, split by plant, plot, or collection source to reduce leakage; the starter splitter is image-level and does not perform group-aware splitting. Disclose this limitation if random image splitting is used.

## 6. Train and evaluate

```bash
python -m agroedge.train --split data/splits --model mobilenet_v3_small --epochs 15
python -m agroedge.train --split data/splits --model resnet18 --epochs 15
python -m agroedge.train --split data/splits --model efficientnet_b0 --epochs 15

python -m agroedge.evaluate --split data/splits --checkpoint artifacts/mobilenet_v3_small/best.pt
```

Repeat for each architecture. Select models using validation results only; use the held-out test set only for final reporting. The primary metric is macro-F1. Also report per-class precision/recall/F1, accuracy, confusion matrix, sample counts, software versions, and hardware.

## 7. Benchmark and run the app

```bash
python -m agroedge.benchmark --checkpoint artifacts/mobilenet_v3_small/best.pt --runs 120
streamlit run app.py
```

The benchmark compares FP32 and dynamic quantization of supported Linear layers only; this is **not full INT8 quantization**. It measures a synthetic input tensor, not a leaf photo. Report that limitation. The benchmark writes state-dict sizes to make the FP32/quantized file comparison consistent. CPU latency is hardware- and runtime-dependent.

The app loads the local MobileNetV3-Small checkpoint if it exists. Model scores are softmax outputs, not calibrated probabilities. The output is only a screening aid and requires human review.

## 8. Economic scenario

The calculator uses user-entered values: total block area, observed affected fraction, blanket-treatment fraction, and treatment cost per hectare. It displays a mathematical scenario difference. It is **not evidence of real savings** and does not establish that treatment can safely be restricted to the observed area. Obtain qualified agronomic advice and validate costs locally.

## 9. Scientific integrity and responsible use

Record dataset name, source, version, license, access date, class counts, exclusions, split seed, hardware, OS, Python/PyTorch versions, training parameters, and every experiment. Keep dated logbook entries; never backdate them.

A public dataset result does not establish performance on Moldovan farms. Local external validation requires permission, independent expert labels, and a separately reported sample. Do not fabricate a confusion matrix, F1-score, ROI, field trial, or logbook entry.

## 10. Competition deliverables still requiring real work

1. Select and document a legally usable dataset.
2. Run training for all three models and save complete logs.
3. Evaluate the held-out test set and compare architectures.
4. Run CPU benchmarks on the target hardware and record the limitations.
5. Collect local samples and obtain expert validation if possible.
6. Replace abstract placeholders with actual methods and measured results.
7. Verify Moldova-specific cost assumptions and competition rules.
8. Prepare the poster, presentation, and defense using the real results.


## Additional research and competition materials
- [Economic methodology and ROI assumptions](docs/ROI_METHOD.md)
- [Abstract draft](docs/ABSTRACT_TEMPLATE.md) — placeholders must be completed with actual results.
- [Dated laboratory logbook template](docs/LOGBOOK_TEMPLATE.md)
- [Competition compliance checklist](docs/COMPETITION_CHECKLIST.md)
- [Defense notes](docs/DEFENSE_NOTES.md)
- [References and AI assistance register](docs/REFERENCES.md)

Generate a comparison CSV from completed model evaluation and benchmark artifacts with:

```bash
python -m agroedge.compare --artifacts artifacts
```

The economic arithmetic can be imported from `agroedge.economics`; it validates input ranges and accounts for scouting and other incremental costs. Its output remains a scenario estimate, not measured farm savings.
