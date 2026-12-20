# MoldSEF abstract — AgroEdge (draft; complete after experiments)

**Author:** Alexandru Arhirii  
**School:** [School]  
**Category:** Information Technology  
**Keywords:** edge AI; crop-leaf image classification; model compression; offline inference

## Background and objective
Small farms may have limited connectivity and limited access to rapid plant-health screening. AgroEdge investigates an offline image-classification workflow as a preliminary scouting aid. The objective is to compare three convolutional neural network architectures and evaluate whether CPU dynamic quantization changes model size, inference latency, and classification quality.

## Hypothesis
Dynamic quantization of supported fully connected layers will reduce serialized model size and median CPU inference latency relative to FP32 while limiting macro-F1 loss to 0.03 or less. This is a hypothesis, not a result.

## Materials and methods
[Complete with dataset name, source, license, version, access date, class counts, image counts, hardware, OS, Python/PyTorch versions, split strategy, seed, preprocessing, training parameters, and exact experiment dates.] MobileNetV3-Small, ResNet18, and EfficientNet-B0 are trained using the same data split. Model selection uses validation data only. Final performance is measured on a held-out test set using accuracy, macro-F1, per-class precision/recall, and a confusion matrix. CPU inference is measured after warm-up with at least 120 repeated runs. State whether timing inputs are real images or synthetic tensors.

## Results
[Insert only actual measurements: test count, macro-F1 and confidence interval, per-class recall, confusion matrix, FP32/quantized artifact sizes, median and p95 latency.]

## Economic applicability
[Insert dated local quotations/invoices, scouting labour, verified cost per hectare, area assumptions, and transparent net-saving calculation. Separate hypothetical scenarios from observed savings.]

## Conclusion
[Complete after analysis. State whether the hypothesis was supported, limitations, domain shift to Moldovan crops/field conditions, and need for agronomist confirmation.]

## References
[Dataset citation/license; architecture papers; PyTorch/torchvision; relevant agronomy references.]
