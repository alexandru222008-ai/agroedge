# Research Plan

## Title
AgroEdge: Evaluating Lightweight Offline Image Models for Preliminary Crop-Leaf Condition Screening

## Research question
Can CPU-oriented model compression reduce inference time and model size while preserving classification performance on a held-out leaf-image test set?

## Hypotheses
- H1: ONNX Runtime static post-training INT8 quantization reduces model artifact size and median CPU latency versus FP32, with absolute macro-F1 loss no greater than 0.03. Dynamic quantization of supported Linear layers is a separate baseline.
- H2: Among MobileNetV3-Small, ResNet18, and EfficientNet-B0, at least one model provides a better measured accuracy/latency/size trade-off for the target CPU.

## Variables
- Independent: architecture, precision/compression mode.
- Dependent: macro-F1, per-class recall, serialized size, median latency, p95 latency.
- Controlled: data split, image resolution, preprocessing, test images, batch size, device, warm-up count, software versions.

## Method
1. Select a legally usable dataset and document its license, exact revision, and access date.
2. Remove corrupt images; inspect class balance and duplicates.
3. Preserve the upstream leaf-grouped test partition and create a group-aware validation split using leaf identifiers.
4. Train all architectures using the same split and comparable optimization budget, with augmentation applied only to the training split.
5. Select models using validation data only.
6. Evaluate final checkpoints once on the held-out test set.
7. Benchmark FP32 and dynamic quantization on the same CPU using real preprocessed test images, with at least 15 warm-ups and 120 measured single-image runs.
8. Export FP32 ONNX models, calibrate static INT8 QDQ quantization using training-split images only, and compare FP32 ONNX vs static INT8 on the same held-out test images.
9. Repeat training with at least three random seeds if compute permits. Report mean and standard deviation; do not treat repeated inferences on one image as independent biological samples.
10. Validate predictions on locally photographed leaves and have an agronomist label them independently if feasible.

## Statistical reporting
Report confusion matrices, macro-F1, per-class precision/recall/F1, and 95% bootstrap confidence intervals over test images. For latency, report median and p95. State sample size and sampling unit. Do not claim statistical significance without an appropriate pre-registered test and assumptions.

## Failure conditions
- Dataset leakage or unbalanced class coverage.
- Poor recall for a disease class.
- Static quantization materially harms macro-F1 or fails to quantize key operators.
- Model fails under local lighting, camera, crop variety, or background shift.
- Incorrect predictions are interpreted as pesticide instructions.

## Ethics and safety
No pesticide advice. No automatic disease confirmation. No collection of personal data by default. Expert confirmation is required for field decisions.
