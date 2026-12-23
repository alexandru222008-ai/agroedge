# Laboratory logbook — AgroEdge

**Researcher:** Alexandru Arhirii  
**Institution:** Orizont (as supplied by Alexandru)    
**Supervisor:** Azamat Jauysh  
**Team:** Solo

> Entries must be added on the actual date work is performed. Never backdate, invent experiments, or copy planned work into completed work. Attach raw outputs, screenshots, dataset manifests, and commit hashes.

## 2026-12-22 — AI-assisted repository code and documentation revision

- **Objective:** Address the software and documentation gaps identified in the supplied project evaluation.
- **Question / hypothesis:** Can the training pipeline apply augmentation only to the training split, and can FP32 and quantized variants be compared on held-out leaf images?
- **Materials and software:** GitHub repository `alexandru222008-ai/aquaguards`; Python source; Google Colab notebook; ChatGPT assistance.
- **Work performed:** Added training-only image augmentation and training configuration output; updated the benchmark to measure FP32 and dynamic-quantized macro-F1 and CPU latency on held-out leaf images; expanded the comparison CSV; added ONNX Runtime static post-training INT8 QDQ quantization code with train-split calibration; added notebook cells for both quantization experiments and result plots; added camera capture and model selection to the Streamlit app; connected the app to the economics module; changed the economic math tests to test the production calculation; revised the README and AI assistance disclosure.
- **Raw observations / outputs:** Repository commits were created for the edits. No Colab execution, model training, held-out evaluation, latency measurement, quantization validation, local agricultural cost collection, or field experiment was performed in this session.
- **Interpretation:** These are implementation changes, not experimental results. The ONNX static INT8 pipeline must be run and its operator coverage, warnings, model size, macro-F1, and CPU latency inspected. Code presence does not establish successful quantization or improved performance.
- **Errors or unexpected results:** Not yet established; tests and end-to-end execution remain pending.
- **Decision / next step:** Run the full notebook, preserve original outputs and environment details, inspect all generated charts and metrics, run pytest, and append a new dated entry with actual observations.
- **AI assistance:** ChatGPT was used for code review, code generation/editing, and documentation drafting. See [REFERENCES.md](REFERENCES.md) for the disclosure.
- **Git commit:** See the repository's commit history for the changes made on this date.
- **Supervisor review / signature:** Pending.

## 2026-12-22 — Preliminary Colab run (entry reconstructed 2026-12-23 from saved evidence)
- Objective: establish an initial three-architecture comparison on PlantVillage.
- Procedure: Tesla T4, seed 42, frozen pretrained backbones, three epochs; 38 classes, 1,824 training / 456 validation / 608 test images; zero overlap of recorded leaf IDs across sampled splits; validation-loss checkpoint selection.
- Results: MobileNetV3-Small accuracy 90.625%, macro-F1 0.902596, 9.295 ms median CPU FP32 (30 images); ResNet18 86.349%, 0.858661, 74.907 ms; EfficientNet-B0 89.967%, 0.898964, 34.524 ms. Linear-only dynamic quantization reduced MobileNet's serialized weights by 29.60%, with unchanged macro-F1.
- Evidence: [experiment report](PRELIMINARY_RESULTS.md), [configuration](../results/preliminary/experiment.json), [checksums](../results/preliminary/artifact_checksums.json), [raw comparison](../results/preliminary/comparison.csv).
- Limitation: full-data run was interrupted; no static INT8 or field validation occurred. Latency N=30 does not meet the final rubric. Do not infer pesticide savings.
- Supervisor review: not yet recorded.

## 2026-12-23 — Analysis and competition package (AI-assisted)
- Reconstructed the true/predicted class pairs from each saved 38×38 confusion matrix. Recomputed macro-F1 and 5,000-resample image-level 95% bootstrap intervals (seed 42); plotted raw loss curves, confusion matrices and FP32 vs dynamic INT8 comparisons.
- Added published Moldovan cost sources (CCAR, MAIA, government decision, NBM and vendor pricing), transparent sensitivity analysis, indicative hardware cost and payback calculator, and alternatives comparison; no local invoices or savings measurements collected.
- Updated app interface, sample photos and research documents; increased benchmark minimum to 120 runs and preserved raw timing samples in future reports. Static quantization and full-data results remain unexecuted.
- Manual economics assertions and Python compilation succeeded in a CPU-only environment. ML runtime tests were not possible here (PyTorch/ONNX Runtime unavailable).
- Student must verify and understand changes; AI assistance disclosed in REFERENCES.md.
- Supervisor review: not yet recorded.

## 2026-12-23 — Competition identity and repository rename
- Student confirmed Orizont, solo participation, and supervisor Azamat Jauysh.
- Repository renamed from aquaguards to [agroedge](https://github.com/alexandru222008-ai/agroedge); current links and reproducible notebook clone URL updated. Historical experiment entries remain unchanged.
- No additional training/evaluation was conducted.

## Remaining milestones — not completed results
1. Independently reproduce full-data training and preserve logs/checkpoints.
2. Audit full-data split integrity and dataset license.
3. Evaluate full-data models on the held-out test split.
4. Run dynamic and static INT8 benchmarks; inspect warnings, operator coverage, and the actual size/latency/F1 trade-off.
5. Validate predictions on an independent, locally collected dataset with qualified expert labels if possible.
6. Obtain dated local agricultural cost quotations and calculate a clearly labelled scenario.
7. Complete the final abstract, visual annex, poster, and defense using actual results.

## Entry template for future sessions
### [YYYY-MM-DD] — [Activity]
- Objective:
- Question / hypothesis:
- Materials and software versions:
- Dataset / sample IDs and license:
- Reproducible procedure:
- Parameters changed:
- Raw observations / output paths:
- Errors or unexpected results:
- Interpretation (separate from observation):
- Decision / next step:
- Git commit hash:
- Supervisor review / signature:


## 2026-12-23 — Full-data Colab run initiated; stand-folder draft (AI-assisted)

- Objective: execute the previously planned full dataset training, held-out evaluation and both compression benchmarks.
- Observed in Colab: Tesla T4 GPU, CUDA available, PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130. Metadata loaded: 43,596 upstream training rows and 10,709 test rows. Excluded 290 overlapping recorded training rows. Final manifest split: 36,736 train / 6,570 validation / 10,709 test. Archive extraction completed; MobileNetV3-Small training started.
- The experiment was still running when this entry was prepared. No new accuracy, p95 or static INT8 result is claimed. Record actual completion separately.
- Added AI-assisted full research paper with preliminary findings, PDF renderer and an evidence-driven final deliverable generator. Tested the renderer with isolated synthetic fixtures solely for layout and safeguards, not scientific evidence.
- Student and supervisor must review the actual outputs, explain the independent student contributions and complete the genuine post-run entry; no quotation or agronomist interview was collected.

## 2026-12-23 — Optimized full-data run preparation
- Student requested faster execution and approved restarting the unfinished first training epoch. Optimized configuration uses batch size 32, CUDA AMP with gradient scaling, parallel DataLoader workers, pinned memory and device-resident metric accumulation. Full dataset, eight epochs per architecture and validation/test protocol are retained. Use a distinct output directory; do not combine partial artifacts. Actual speedup and results must be verified after execution.
