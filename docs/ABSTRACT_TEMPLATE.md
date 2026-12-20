# AgroEdge — Two-Page Abstract Draft Template

**Author(s):** [Names]  
**Institution:** [School]  
**Category:** Information Technology  
**Keywords:** edge AI, plant disease screening, model compression, offline inference

## Background and objective
Small farms may have limited connectivity and limited access to rapid plant-health screening. This project investigates a lightweight offline image-classification workflow as a preliminary scouting aid. The objective is to compare three image-model architectures and measure the effect of CPU-oriented quantization on model size, latency, and classification quality.

## Hypothesis
Dynamic quantization will reduce model size and median CPU inference latency compared with the FP32 baseline while keeping the macro-F1 decrease at or below 0.03.

## Materials and methods
[Insert dataset name, license, version, class count, image count, split strategy, device, software versions, training parameters, and exact experiment dates.] Three architectures—MobileNetV3-Small, ResNet18, and EfficientNet-B0—are trained using the same split and evaluated using macro-F1, per-class recall, and confusion matrices. FP32 and dynamic-quantized versions are benchmarked on the same CPU after warm-up, using at least 120 measured runs.

## Results
[Insert only measured results. Include the test sample count, macro-F1 and confidence interval, confusion matrix, model sizes, median and p95 latency. Do not leave placeholders in the submitted abstract.]

## Economic applicability
[Insert verified local costs and a transparent scenario calculation. Distinguish modelled savings from savings measured in a real field trial. Do not claim a fixed pesticide reduction without evidence.]

## Conclusion
[Write after results are available. Include limitations, especially dataset-to-field domain shift and the need for agronomist confirmation.]

## References
[Add dataset, model architecture, framework, and relevant scientific references with access dates and licenses.]
