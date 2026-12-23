# AgroEdge — Offline Crop-Leaf Screening & Targeted Scouting Planner

**Competition track:** Infomatrix Software Development / MoldSEF Information Technology  
**Research status:** Prototype with completed preliminary training, held-out evaluation and dynamic INT8 benchmarking for all three models (22 December 2026). Full-data fine-tuning, static INT8, field validation and economic evidence remain open.

## Measured preliminary results

| Model | Test accuracy | Macro-F1 | Median FP32 CPU latency |
|---|---:|---:|---:|
| MobileNetV3-Small | **90.63%** | **0.9026** | **9.29 ms** |
| ResNet18 | 86.35% | 0.8587 | 74.91 ms |
| EfficientNet-B0 | 89.97% | 0.8990 | 34.52 ms |

All models were evaluated on the same 608-image balanced, group-separated PlantVillage test subset after three epochs of frozen-backbone classifier training. MobileNetV3-Small dynamic INT8 reduced serialized state size by 29.60% with unchanged accuracy; a reliable latency improvement is not established.

**[Full experiment report and evidence](docs/PRELIMINARY_RESULTS.md)** · [Raw comparison CSV](results/preliminary/comparison.csv) · [Artifact hashes](results/preliminary/artifact_checksums.json) · [Exact sample manifest](results/preliminary/manifest.json)

These are preliminary results, not full-data validation or field performance.

## 1. Research question and safety boundary

AgroEdge explores whether compact image classifiers can support preliminary crop-leaf screening and whether model compression can reduce CPU inference cost while preserving classification quality.

AgroEdge is not an agronomist, laboratory test, or pesticide prescription system. A photo prediction is not a confirmed diagnosis. The app never recommends a chemical or dosage. Treatment decisions must follow local regulations, product labels, and qualified agronomic advice.

## 2. Testable hypotheses

- **H1:** ONNX Runtime static post-training INT8 QDQ quantization reduces model size and CPU latency while limiting held-out macro-F1 loss to 0.03 or less. Dynamic quantization of supported Linear layers is a separate baseline. This is testable with the updated pipeline; it is not a result.
- **H2:** At least one of MobileNetV3-Small, ResNet18, and EfficientNet-B0 offers a better measured accuracy/latency/size trade-off on the selected hardware. This requires completed, comparable runs.

**Quantization methods:** The repository contains (1) dynamic qint8 quantization of supported Linear layers and (2) an ONNX Runtime static post-training INT8 QDQ pipeline calibrated on the training split. The static pipeline must be executed and its operator coverage, warnings, model size, macro-F1, and CPU latency inspected before claiming successful full-model quantization. Do not claim a result from code presence alone.

## 3. Current software features

- Streamlit prototype with file upload and camera capture.
- Model selector for local MobileNetV3-Small, ResNet18, and EfficientNet-B0 checkpoints.
- Local inference and scouting CSV.
- Economic scenario calculator connected to `agroedge/economics.py`, with treatment and scouting costs entered by the user.
- Training-only augmentation; validation and test images are not augmented.
- Training history and configuration output.
- Held-out test evaluation with accuracy, macro-F1, per-class report, confusion matrix data, and image-level bootstrap interval.
- FP32 vs dynamic quantized macro-F1 evaluation and CPU latency timing on real preprocessed held-out leaf images.
- Notebook cells to create confusion matrices, training curves, and available latency/size plots.

The preliminary experiment has been executed and its recorded metrics checked against the confusion matrices. The full-data notebook and static INT8 pipeline have not completed end-to-end.

## 4. Setup

Use Python 3.10 or newer:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## 5. Run the Colab experiment

Open the [AgroEdge Google Colab training notebook](https://colab.research.google.com/github/alexandru222008-ai/agroedge/blob/main/notebooks/AgroEdge_Train_and_Evaluate.ipynb), choose **Runtime → Change runtime type → GPU**, and run all cells from top to bottom.

The notebook:
1. Downloads PlantVillage from Hugging Face.
2. Preserves the upstream held-out test split and creates a group-aware train/validation split using `leaf_id`.
3. Trains MobileNetV3-Small, ResNet18, and EfficientNet-B0.
4. Evaluates each model on the held-out test partition.
5. Benchmarks FP32 and dynamic quantization on actual preprocessed test images, with at least 120 measured runs.
6. Calibrates ONNX Runtime static INT8 QDQ quantization on training images and measures FP32 ONNX vs static INT8 macro-F1, size, and latency on the held-out test set.
7. Generates comparison CSV and plots, then packages the artifacts for download.

Training can take several hours and depends on Colab GPU availability. The notebook does not upload data or model artifacts to this repository. Download and preserve the ZIP and executed notebook as experiment evidence.

Dataset: [mohanty/PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), whose dataset card lists CC BY-SA 3.0. Verify the exact revision and applicable terms at run time and cite Mohanty et al. (2016). Results on PlantVillage do not establish performance on Moldovan farms.

## 6. Local training commands

After preparing a compatible folder-per-class dataset and manifest:

```bash
python -m agroedge.prepare_data --input data/images --output data/splits --seed 42

python -m agroedge.train --split data/splits --model mobilenet_v3_small --epochs 15
python -m agroedge.train --split data/splits --model resnet18 --epochs 15
python -m agroedge.train --split data/splits --model efficientnet_b0 --epochs 15

python -m agroedge.evaluate --split data/splits --checkpoint artifacts/mobilenet_v3_small/best.pt
python -m agroedge.evaluate --split data/splits --checkpoint artifacts/resnet18/best.pt
python -m agroedge.evaluate --split data/splits --checkpoint artifacts/efficientnet_b0/best.pt

python -m agroedge.benchmark --split data/splits --checkpoint artifacts/mobilenet_v3_small/best.pt --runs 120
pip install -r requirements-quantization.txt
python -m agroedge.quantize_onnx --split data/splits --checkpoint artifacts/mobilenet_v3_small/best.pt --runs 120 --calibration-samples 500
python -m agroedge.compare --artifacts artifacts
```

Use validation data for model selection. Do not tune based on the held-out test set. Record the dataset revision, class counts, split strategy, seed, hardware, operating system, Python/PyTorch versions, hyperparameters, run date, and failures/restarts.

## 7. Run the application

```bash
streamlit run app.py
```

The app supports upload or camera capture and loads only local checkpoints. The tested preliminary MobileNetV3-Small checkpoint is included at `artifacts/mobilenet_v3_small/best.pt`; select that model to try the app without retraining. The other two checkpoints are retained in the original experiment ZIP and can be installed at `artifacts/<model_name>/best.pt`. The application does not download a model automatically. Scores are softmax outputs, not calibrated probabilities.

## 8. Economic scenario

The calculator includes published Moldovan general cost proxies and editable assumptions for area, treatment fractions, labour cost, device purchase and operation count. It calculates a mathematical scenario and net difference.

This is not measured savings, verified ROI, or proof that treatment can safely be restricted. Obtain dated local quotations/invoices and qualified agronomic advice. The published proxy and openly hypothetical assumptions are not crop-specific invoices or a field result.

## 9. Scientific integrity and limitations

- A public dataset result is not independent validation on Moldovan orchards or vineyards.
- Group-aware splitting reduces leaf-level leakage where upstream `leaf_id` metadata is available; document the exact split and check for other correlated samples.
- The bootstrap interval resamples individual images and may understate uncertainty when observations are clustered.
- Dynamic Linear-layer quantization is not full-network static INT8.
- Benchmark results depend on hardware, thread count, runtime, and image preprocessing.
- No pesticide recommendation, field efficacy, or treatment reduction can be inferred from image classification alone.
- Do not fabricate accuracy, confusion matrices, latency, cost savings, ROI, field trials, or logbook entries.

## 10. Competition documents and next steps

- [Research plan](docs/RESEARCH_PLAN.md)
- [Abstract draft](docs/ABSTRACT_TEMPLATE.md) — preliminary results; revise after full experiments.
- [Laboratory logbook](docs/LOGBOOK_TEMPLATE.md) — includes a dated engineering-change entry; append future entries on the day work occurs.
- [References and AI assistance disclosure](docs/REFERENCES.md)
- [Economic methodology](docs/ROI_METHOD.md)
- [Competition checklist](docs/COMPETITION_CHECKLIST.md)
- [Teacher review brief](docs/TEACHER_REVIEW_BRIEF.md)
- [Defense notes](docs/DEFENSE_NOTES.md)
- [A0 poster content draft](docs/POSTER_A0_DRAFT.md)
- [Bilingual 3-minute pitch draft](docs/PITCH_3_MINUTES_DRAFT.md)

Before claiming full validation, complete the full-data notebook, independently reproduce the results, collect local cost evidence if making economic claims, and prepare the poster/defense using only measured findings. The preliminary evidence is available in the report above.

## 11. Tests

```bash
python -m pytest -q
```

Passing software tests checks only the covered code paths. It does not validate model performance, quantization quality, or agronomic claims.

## 12. Attribution

See [docs/REFERENCES.md](docs/REFERENCES.md) for dataset, architecture, software, and AI assistance attribution.

## 13. December 23 resubmission package (preliminary results)
- [Moldovan economic evidence, scenario and alternative comparison](docs/ROI_METHOD.md).
- [Two-page preliminary abstract](docs/deliverables/AgroEdge_Abstract.pdf), [single-page visual annex](docs/deliverables/AgroEdge_Visual_Annex.pdf), [A0 print poster](docs/deliverables/AgroEdge_Poster_A0.pdf).
- [Bootstrap confidence intervals](results/preliminary/bootstrap_summary.json) and [measured trade-offs](results/preliminary/plots/model_tradeoffs.png); these were computed from the Dec 22 saved evidence, not new training.
- [Three demo images with attribution](demo/README.md) are available in the app. The MobileNet checkpoint is included. Install the other two independently retained checkpoints at their existing paths to use their selectors.
- [Updated logbook](docs/LOGBOOK_TEMPLATE.md), [bilingual pitch](docs/PITCH_3_MINUTES_DRAFT.md), [oral defense notes](docs/DEFENSE_NOTES.md).
- Full-data training / static ONNX INT8 / ≥120 timed runs remain necessary for final validation; do not call the current results final. Supervisor: Azamat Jauysh. The institution is Orizont; participant Alexandru Arhirii is competing solo.


## Full-data experiment and stand-folder paper (23 December 2026 update)

The full-data Colab notebook has been started on a Tesla T4, successfully prepared 36,736 training / 6,570 validation / 10,709 test images, and began training MobileNetV3-Small. **This is an in-progress experiment, not a completed result.** Final accuracy, static INT8 H1 outcome, and 120-run latency reports must be verified before announcing completion.

- [Full research paper (PDF)](docs/deliverables/AgroEdge_Full_Research_Paper.pdf) and [editable source](docs/FULL_RESEARCH_PAPER.md) — based on the measured preliminary study pending full results.
- [Final-run instructions and continuation cell](docs/FINAL_RUN.md) — including how to package the already-running Colab notebook.
- [Evidence-driven finalizer](docs/finalize_results.py) — generates final figures, PDF deliverables, pitch, run summary and complete comparison from verified full-data artifacts. It refuses incomplete reports.
