# Laboratory logbook — AgroEdge

**Researcher:** Alexandru Arhirii  
**Institution:** To be completed by the student  
**Supervisor:** To be completed by the student

> Entries must be added on the actual date work is performed. Never backdate, invent experiments, or copy planned work into completed work. Attach raw outputs, screenshots, dataset manifests, and commit hashes.

## 2026-12-22 — AI-assisted repository code and documentation revision

- **Objective:** Address the software and documentation gaps identified in the supplied project evaluation.
- **Question / hypothesis:** Can the training pipeline apply augmentation only to the training split, and can the benchmark compare FP32 and dynamic-quantized models on held-out leaf images?
- **Materials and software:** GitHub repository `alexandru222008-ai/aquaguards`; Python source; Google Colab notebook; ChatGPT assistance.
- **Work performed:** Added training-only image augmentation; recorded training configuration; changed the CPU benchmark to evaluate FP32 and dynamic-quantized macro-F1 on the held-out manifest and time actual preprocessed test images; extended the model comparison CSV; added notebook cells for benchmark and result plots; added camera capture and model selection to the Streamlit app; connected the app to the project economics module; changed the economic math test to import the production calculation; completed the AI assistance disclosure.
- **Raw observations / outputs:** Repository commits were created for the edits. No Colab execution, model training, test-set evaluation, latency measurement, quantization validation, or local agricultural cost collection was performed in this session.
- **Interpretation:** These are implementation changes, not experimental results. The current quantization path remains dynamic INT8 for supported Linear layers only; it is not full-network static INT8. The updated pipeline still needs execution and independent verification.
- **Errors or unexpected results:** Not yet established; tests and end-to-end execution remain pending.
- **Decision / next step:** Run the full notebook, preserve the original outputs and environment details, inspect all generated charts and metrics, run pytest, and append a new dated entry with actual observations.
- **AI assistance:** ChatGPT was used for code review, code generation/editing, and documentation drafting. See [REFERENCES.md](REFERENCES.md) for the disclosure.
- **Git commit:** See the repository's commit history for the changes made on this date.
- **Supervisor review / signature:** Pending.

## Planned milestones — not completed results
1. Audit the dataset revision, license, class counts, and split integrity.
2. Execute the three training runs and preserve logs/checkpoints.
3. Evaluate all three models on the held-out test split.
4. Run FP32/dynamic quantization benchmarks and assess whether a true static INT8 implementation is feasible.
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
