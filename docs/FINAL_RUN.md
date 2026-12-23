# Final experiment: run, verify, submit

## 23 December 2026 — execution started, not yet completed

A Google Colab T4 runtime was allocated and the existing full-data notebook was started. Visible notebook output confirmed PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA available and Tesla T4. Dataset metadata: 43,596 upstream training rows, 10,709 test rows; 290 overlapping recorded training groups excluded. The generated split is 36,736 train, 6,570 validation and 10,709 held-out test images. The archive was downloaded/extracted, and MobileNetV3-Small full-data training began. These are observations from the running notebook, not completed experiment results. No final macro-F1, p95 or H1 conclusion is available in this entry.

The original preliminary artifacts remain unchanged. The full research paper is now available in [editable Markdown](FULL_RESEARCH_PAPER.md) and [print-ready PDF](deliverables/AgroEdge_Full_Research_Paper.pdf); it expressly states the preliminary evidence and unfinished full-data experiment.

## Running the full experiment

Open the [Colab notebook](https://colab.research.google.com/github/alexandru222008-ai/agroedge/blob/main/notebooks/AgroEdge_Train_and_Evaluate.ipynb), choose a T4 GPU and run all cells. Runtime limits vary, and all three model runs can take hours. Do not restart a running session unnecessarily. The current run began using the preceding notebook revision before the final packaging updates below.

When complete, verify that all three models have `test_metrics.json`, `history.json`, `training_config.json`, `benchmark.json`, and `static_int8_report.json`. The reports must contain actual measured data, not placeholders. All four inference variants must have 120 or more timing samples and a median and p95. H1 is supported for an architecture only if its ONNX static INT8 artifact is smaller and its median latency lower than the corresponding ONNX FP32 artifact, and absolute macro-F1 change is at most 0.03. Negative findings are legitimate.

## Finish the already-running (older-revision) Colab notebook

After the currently running notebook has finished **all** training, evaluation and quantization cells, run this one extra code cell in the same runtime. This updates only the documentation/packaging code, not the weights or evidence of the earlier experiment.

```python
from pathlib import Path
import subprocess, sys, shutil
subprocess.run(["git", "-C", "/content/aquaguards", "pull", "--ff-only"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "reportlab"], check=True)
root = Path("/content/agroedge_fast_artifacts")  # optimized-run folder
manifest = Path("/content/agroedge_data/splits/manifest.json")
shutil.copy2(manifest, root / "manifest.json")
subprocess.run([sys.executable, "docs/finalize_results.py",
                "--artifacts", str(root),
                "--manifest", str(manifest),
                "--output", str(root / "final_deliverables")],
               cwd="/content/aquaguards", check=True)
archive = shutil.make_archive("/content/AgroEdge_training_results_FINAL", "zip", str(root))
from google.colab import files
files.download(archive)
```

The revised notebook performs this step automatically on subsequent runs. The finalization script refuses missing reports, incomplete full-data counts, missing classes, group overlap, invalid confusion matrices, incomplete epochs or timing series below 120. It derives a comparison CSV with p95 and sample counts, final plots, two-page abstract, one-page annex, A0 poster, bilingual pitch, research paper supplement, and run summary from files actually produced. A synthetic fixture was used only to test the report renderer; synthetic values are not published.

If a runtime disconnects, only checkpoints persisted outside ephemeral runtime storage survive a complete VM reset. If a fresh run is needed, use the notebook's optional Drive output directory after mounting Drive yourself and recording that path. A resumed training run must use the same manifest and training settings; record interruptions.

## Before the teacher receives a final submission

- Preserve the full archive and original notebook output; check actual GPU, epochs, timestamps and resulting report JSONs.
- Review the generated documents and append a genuine logbook entry with completion date, failures, results, hardware and commit. Do not backdate or claim field validation.
- Commit the measured reports, charts and updated final documents, preserving the original preliminary evidence.
- Obtain a real dated local quotation/consultation if possible. Ask the provider to itemize spraying cost per hectare, labour, chemicals, machinery, transport and VAT, and clarify crop and date. Keep the quote and permission to cite it. Do not invent one.
- Practice independently explaining the preprocessing, group split, macro-F1, confusion matrix, dynamic vs static quantization, calibration, p95 and H1 outcome. The student should make a small live change themselves.

## Optimized full-data training configuration

At the student’s request, the unfinished first epoch of the initial run was selected for restart using a separate full-data output directory. The optimized protocol retains all images, all three architectures, eight epochs per architecture, the same seed, augmentation and learning rate; the batch size increases from 16 to 32. CUDA AMP (float16 autocast with gradient scaling), two DataLoader workers, pinned memory, channels-last tensors and asynchronous transfers are used to improve throughput. Validation and test inference remain FP32. CuDNN kernel selection may vary despite the seed. Progress is printed every 200 training batches. No speedup ratio is claimed until actual timings are observed, and the revised run must not be combined with earlier partial artifacts. The final logbook must record the restart and actual duration.
