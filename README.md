# AgroEdge — Offline Crop-Leaf Screening & Targeted Scouting Planner

**Competition track:** Infomatrix Software Development / MoldSEF Information Technology  
**Research status:** Engineering prototype and reproducible experiment framework. No accuracy, latency, pesticide-saving, or field-performance claims are made until experiments are run on documented data.

## 1. Problem and research question

Uniform spraying can waste inputs when only part of an orchard or vineyard is affected. AgroEdge explores whether a compact image classifier can provide an **offline preliminary leaf-condition screening aid**, and whether model compression can reduce inference cost while preserving classification quality.

**Safety boundary:** AgroEdge is not an agronomist, laboratory test, or pesticide prescription system. A photo prediction is not a confirmed diagnosis. The app never recommends a chemical or invents a dosage. Treatment decisions must follow local regulations, product labels, and qualified agronomic advice.

## 2. Testable hypotheses

- H1: Post-training dynamic quantization of supported Linear layers will reduce serialized state-dict size and median CPU inference latency compared with FP32, while reducing macro-F1 by no more than 0.03. This must be tested; it is not guaranteed.
- H2: Among MobileNetV3-Small, ResNet18, and EfficientNet-B0, at least one model provides a better measured accuracy/latency/size trade-off for the target hardware. This must be tested.

## 3. Included features

- Streamlit prototype with local checkpoint inference, scouting CSV, and transparent area/cost scenario calculator.
- Training pipelines for MobileNetV3-Small, ResNet18, and EfficientNet-B0.
- Dataset manifest generation with non-empty train/validation/test splits.
- Evaluation metrics, confusion matrix, per-class report, and image-level bootstrap 95% CI for macro-F1.
- FP32 vs dynamic-quantized CPU benchmark with warm-up and repeated runs.
- Research plan, dataset guide, logbook template, abstract template, architecture, references, defense checklist, and current Mold SEF 2027 requirements.

## 4. Setup

Use Python 3.10 or newer. In a terminal opened in the repository:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. One-click cloud training (recommended)

Open [the AgroEdge Google Colab training notebook](https://colab.research.google.com/github/alexandru222008-ai/aquaguards/blob/main/notebooks/AgroEdge_Train_and_Evaluate.ipynb), select **Runtime → Change runtime type → GPU**, then run the cells from top to bottom. It downloads the public PlantVillage dataset, creates group-aware train/validation/test partitions, trains all three architectures, evaluates the held-out test set, and packages the generated artifacts for download. Training can take several hours and depends on Colab GPU availability. The notebook does not upload model artifacts or datasets to this repository.

The dataset is listed as CC BY-SA 3.0 on Hugging Face. Review its terms and cite the original paper before using results in a competition submission. Results apply to PlantVillage only; they do not establish performance on Moldovan farms.

## 6. Dataset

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

Each class needs at least three valid images so train, validation, and test partitions are non-empty. Create a deterministic image-level split:

```bash
python -m agroedge.prepare_data --input data/images --output data/splits --seed 42
```

Review the generated manifest. If metadata permits, split by plant, plot, or collection source to reduce leakage; the included splitter is image-level and does not perform group-aware splitting. Disclose this limitation if random image splitting is used.

## 7. Train and evaluate

```bash
python -m agroedge.train --split data/splits --model mobilenet_v3_small --epochs 15
python -m agroedge.train --split data/splits --model resnet18 --epochs 15
python -m agroedge.train --split data/splits --model efficientnet_b0 --epochs 15

python -m agroedge.evaluate --split data/splits --checkpoint artifacts/mobilenet_v3_small/best.pt
python -m agroedge.evaluate --split data/splits --checkpoint artifacts/resnet18/best.pt
python -m agroedge.evaluate --split data/splits --checkpoint artifacts/efficientnet_b0/best.pt
python -m agroedge.compare --artifacts artifacts
```

Select models using validation results only; use the held-out test set only for final reporting. Report per-class precision/recall/F1, accuracy, confusion matrix, sample counts, software versions, and hardware. The bootstrap interval resamples individual images, not plant/plot groups, so it may understate uncertainty when observations are clustered.

## 8. Benchmark and run the app

```bash
python -m agroedge.benchmark --checkpoint artifacts/mobilenet_v3_small/best.pt --runs 120
streamlit run app.py
```

The benchmark compares FP32 and dynamic quantization of supported Linear layers only; this is **not full INT8 quantization**. It measures a synthetic input tensor, not a leaf photo. Report that limitation. CPU latency is hardware- and runtime-dependent.

The app loads the local MobileNetV3-Small checkpoint if it exists. Model scores are softmax outputs, not calibrated probabilities. The output is only a screening aid and requires human review.

## 9. Economic scenario

The calculator uses user-entered values: total block area, observed affected fraction, blanket-treatment fraction, and treatment cost per hectare. It displays a mathematical scenario difference. It is **not evidence of real savings** and does not establish that treatment can safely be restricted to the observed area. Obtain qualified agronomic advice and validate costs locally.

## 10. Scientific integrity and responsible use

Record dataset name, source, version, license, access date, class counts, exclusions, split seed, hardware, OS, Python/PyTorch versions, training parameters, and every experiment. Keep dated logbook entries; never backdate them.

A public dataset result does not establish performance on Moldovan farms. Local external validation requires permission, independent expert labels, and a separately reported sample. Do not fabricate a confusion matrix, F1-score, ROI, field trial, or logbook entry.

## 11. Competition status and required work

The repository is a software prototype and reproducibility framework. It is not a completed scientific validation. The following still require real work:
1. Confirm eligibility, supervisor, and the 2026 research period.
2. Select and document a legally usable dataset.
3. Run training for all three models and save complete logs.
4. Evaluate the held-out test set and compare architectures.
5. Run CPU benchmarks on the target hardware and record limitations.
6. Collect local samples and obtain expert validation if possible.
7. Replace abstract placeholders with actual methods and measured results.
8. Verify local cost assumptions and prepare the poster and presentation using real results.

See [docs/TEACHER_REVIEW_BRIEF.md](docs/TEACHER_REVIEW_BRIEF.md) for a concise supervisor handoff, and [docs/MOLDSEF_2027_REQUIREMENTS.md](docs/MOLDSEF_2027_REQUIREMENTS.md) for the official Mold SEF 2027 announcement and requirements summary.

## 12. Tests

Run locally:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

GitHub Actions runs the test suite on pushes to `main` and pull requests. Passing software tests confirms only the tested code paths; it does not validate the AI model or the agronomic claims.

## Additional materials

- [Economic methodology and ROI assumptions](docs/ROI_METHOD.md)
- [Abstract draft](docs/ABSTRACT_TEMPLATE.md) — placeholders must be completed with actual results.
- [Dated laboratory logbook template](docs/LOGBOOK_TEMPLATE.md)
- [Competition compliance checklist](docs/COMPETITION_CHECKLIST.md)
- [Defense notes](docs/DEFENSE_NOTES.md)
- [References and AI assistance register](docs/REFERENCES.md)
- [Architecture](docs/ARCHITECTURE.md)
