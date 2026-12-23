# Defense notes — use measured results only

## Three-minute pitch structure
1. Problem (25 s): explain the connectivity and scouting problem using a sourced local example.
2. Research question (25 s): can lightweight image models support offline preliminary screening?
3. Method (45 s): dataset, leakage controls, three architectures, held-out test, CPU benchmark.
4. Results (45 s): measured macro-F1, per-class recall, confusion matrix, model size, median/p95 latency, uncertainty.
5. Economic relevance (25 s): locally sourced costs; distinguish scenario estimates from observed savings.
6. Limitations and conclusion (15 s): domain shift, false negatives, agronomist confirmation.

## Questions to prepare
- Why these three architectures?
- How did you prevent train/test leakage?
- Why macro-F1 instead of accuracy alone?
- What exactly was quantized, and why is it not full INT8?
- Were latency tests run on real images and what hardware/runtime was used?
- How many independent plants/plots are represented? Why are repeated inferences not independent samples?
- How are false negatives and uncertain predictions handled?
- What is the source of every economic assumption?
- What evidence supports performance on Moldovan varieties and field conditions?
- What work did you personally design, implement, test, and interpret?

Never memorize unsupported numbers. If an experiment has not been run, say so and explain the planned method.

## Sprint review: three specific questions
- Why MobileNet shrank more than ResNet: dynamic quantization replaces supported Linear-layer weights with packed int8 weights; a larger share of MobileNetV3-Small's serialized parameters is in its classifier's Linear layers, while ResNet18 has a small final Linear head and most of its parameters in FP32 convolution layers. This explains the state-size difference (29.60% vs 0.13%), not a measured RAM or power saving.
- Why poor recall of the two tomato classes? The stored test metrics show 7 of 16 correct for each. Similar visible symptoms, the small frozen-backbone training set, class variation and dataset limitations are plausible causes, not proven causal findings. Inspect the confusion matrix and example images; improve via training/validation only rather than tuning to test labels.
- How calibration avoids test leakage: export the validation-selected FP32 checkpoint; use deterministic training-split images to estimate activation ranges, excluding all test examples. Keep held-out test data exclusively for one final evaluation and timing, not for calibration, model selection or threshold tuning.
- Why no p95 for the preliminary run? Only medians were saved; p95 requires raw samples. New benchmark scripts insist on ≥120 runs and save samples. Do not infer it from a median.
- Why not pruning now? Structured pruning changes network channels/architecture and potentially necessitates retraining. The current experiment isolates quantization; pruning is out of scope of the measured experiment.
