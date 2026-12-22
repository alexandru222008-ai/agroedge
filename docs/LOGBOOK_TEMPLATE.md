# Laboratory logbook — AgroEdge

**Researcher:** Alexandru Arhirii  
**Institution:** To be completed by the student  
**Supervisor:** To be completed by the student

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

## Planned milestones — not completed results
1. Audit the dataset revision, license, class counts, and split integrity.
2. Execute the three training runs and preserve logs/checkpoints.
3. Evaluate all three models on the held-out test split.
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
