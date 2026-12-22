# AgroEdge — A0 poster content draft

**Status:** Layout/content draft only. Replace the clearly marked result panels after the Colab experiments. Do not submit this as a final results poster.

## Header
**AgroEdge: Offline AI-Assisted Crop-Leaf Screening and Targeted Scouting Planner**  
Alexandru Arhirii | Information Technology | Moldova

## 1. Problem
- Small farms may face limited connectivity and limited access to rapid preliminary crop-health screening.
- Uniform scouting can be time-consuming.
- A leaf image classifier may help prioritize which plants require closer human inspection.

## 2. Research question
Can compact image-classification models provide a useful offline preliminary screening signal, and what are the accuracy, model-size, and CPU-latency trade-offs after compression?

## 3. Hypotheses
- H1: Static INT8 quantization will reduce ONNX model size and CPU latency while keeping the absolute held-out macro-F1 drop at or below 0.03.
- H2: At least one of MobileNetV3-Small, ResNet18, and EfficientNet-B0 will offer a more favorable measured accuracy/latency/size trade-off.

## 4. Method
1. Dataset: PlantVillage, with source, license, revision, and exact class counts documented.
2. Preserve the upstream leaf-grouped test partition; create a group-aware validation split using leaf identifiers.
3. Train all three architectures with augmentation on the training split only.
4. Select models using validation data.
5. Evaluate once on the held-out test split.
6. Compare FP32, dynamic Linear-layer quantization, and ONNX Runtime static INT8 QDQ quantization.
7. Measure CPU latency on real preprocessed held-out leaf images, after warm-up and at least 120 timed runs.
8. Report class-wise metrics, confusion matrices, model sizes, latency, and limitations.

## 5. Results — populate only after running the notebook
- Dataset revision / access date: pending.
- Number of classes and images per split: pending.
- Best model and held-out macro-F1: pending.
- FP32 vs static INT8 macro-F1 and absolute drop: pending.
- FP32 vs static INT8 model size: pending.
- CPU median and p95 latency: pending.
- Confusion matrix and per-class recall: pending.

## 6. Economic applicability — local evidence required
Insert dated Moldovan orchard/vineyard treatment quotations, scouting labour costs, hardware costs if applicable, and a transparent scenario calculation. Separate actual quotations from hypothetical assumptions. Do not claim savings from classifier accuracy alone.

## 7. Responsible use and limitations
- Preliminary screening only; not a diagnosis.
- No pesticide or dosage recommendations.
- PlantVillage performance does not prove field performance in Moldova.
- Local validation requires independent samples and qualified expert labels.
- Report failure cases and uncertainty.

## 8. Conclusion
Write only after results are measured. State whether H1 and H2 were supported, partially supported, or not supported.

## Visual panels to generate from actual artifacts
- Training/validation loss curves for each model.
- Held-out confusion matrices.
- FP32 / dynamic INT8 / static INT8 macro-F1 comparison.
- Model-size comparison.
- CPU median/p95 latency comparison.

## References
Mohanty et al. (2016), PlantVillage dataset card, MobileNetV3, ResNet, EfficientNet, PyTorch, and ONNX Runtime quantization documentation. Full citations are maintained in [REFERENCES.md](REFERENCES.md).
