# MoldSEF abstract — AgroEdge (draft; complete after experiments)

**Author:** Alexandru Arhirii  
**School:** To be completed by the student  
**Category:** Information Technology  
**Keywords:** edge AI; crop-leaf image classification; model compression; offline inference

## Background and objective
Small farms may have limited connectivity and limited access to rapid preliminary plant-health screening. AgroEdge investigates an offline image-classification workflow as a preliminary scouting aid. The objective is to compare three convolutional neural network architectures and evaluate the trade-off between classification quality, CPU inference latency, and model size before and after compression.

## Hypotheses
H1: ONNX Runtime static post-training INT8 quantization will reduce model size and median CPU latency relative to FP32 while limiting the absolute held-out macro-F1 drop to 0.03 or less. Dynamic quantization of supported Linear layers is included as a separate baseline. H1 is a hypothesis, not a result.

H2: At least one of MobileNetV3-Small, ResNet18, and EfficientNet-B0 will provide a more favorable measured accuracy/latency/size trade-off on the selected CPU.

## Materials and methods
Complete this section after the actual run with the dataset name, source, license, exact revision, access date, class counts, image counts, hardware, operating system, Python/PyTorch/ONNX Runtime versions, split strategy, seed, preprocessing, training parameters, and experiment dates. The notebook preserves the PlantVillage leaf-grouped test partition and creates a group-aware validation split using leaf identifiers. Training augmentation is applied only to the training split. The three architectures are trained using the same split and comparable settings. Model selection uses validation data only. Final performance is measured on the held-out test set using accuracy, macro-F1, per-class precision/recall, and confusion matrices. FP32, dynamic quantization, and static INT8 ONNX models are benchmarked on preprocessed held-out leaf images after warm-up with at least 120 repeated single-image runs.

## Results
Insert only actual measurements: test count, macro-F1 and confidence interval, per-class recall, confusion matrices, FP32/dynamic/static INT8 artifact sizes, median and p95 CPU latency, quantization warnings, and hardware/software details. No results are claimed in this draft.

## Economic applicability
Insert dated local quotations/invoices, scouting labour, verified cost per hectare, area assumptions, and transparent net-saving calculation. Separate hypothetical scenarios from observed savings. Do not infer safe pesticide reduction from classifier output.

## Conclusion
Complete after analysis. State whether H1 and H2 were supported, partially supported, or not supported; explain domain shift to Moldovan crops and field conditions; and describe the need for agronomist confirmation.

## References
Dataset citation/license; architecture papers; PyTorch/torchvision; ONNX Runtime quantization documentation; relevant agronomy references. See [REFERENCES.md](REFERENCES.md).
