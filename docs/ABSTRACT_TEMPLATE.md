# AgroEdge: offline AI-assisted crop-leaf screening and scouting planner

Alexandru Arhirii | Orizont | Solo entry | Information Technology | Moldova
Supervisor: Azamat Jauysh
23 December 2026 — preliminary measured-results submission

## Research problem and objective
Crop scouting is time-consuming and may have limited connectivity. AgroEdge investigates whether compact convolutional networks can provide on-device screening signals, with a reproducible comparison of classification performance, model size and CPU latency. It is not a confirmed diagnosis or pesticide recommendation.

## Method
The December 22 preliminary experiment used PlantVillage RGB (fixed revision 9e97599868962bd0079b8db4b7f1efa9185fa1e7), seed 42, and all 38 classes. Training/validation/test partitions contained 1,824/456/608 images, with zero overlap of recorded leaf IDs. ImageNet backbones of MobileNetV3-Small, ResNet18 and EfficientNet-B0 were frozen and classifiers fitted for three epochs on Tesla T4; minimum validation loss selected the checkpoints. The held-out test set was used for macro-F1/accuracy; dynamic Linear-only INT8 was compared with FP32. CPU latency used 30 test images, one thread, after preprocessing.

## Results
MobileNetV3-Small: accuracy 90.625%, macro-F1 0.9026 (image-bootstrap 95% CI 0.8760–0.9231), FP32 median 9.295 ms. ResNet18: 86.349%, 0.8587, 74.907 ms; EfficientNet-B0: 89.967%, 0.8990, 34.524 ms. MobileNet dynamic quantization reduced serialized state size by 29.60% with unchanged macro-F1; median latency was 9.256 ms versus 9.295 ms FP32, too small a difference to assert reliable speedup. Tomato target spot and early blight each had 43.75% recall. The full-data 94% macro-F1 target was not achieved in this preliminary experiment. H2 is supported within the tested comparison; H1 (ONNX static INT8 QDQ size/latency reduction with ≤0.03 macro-F1 loss) is still untested.

## Practical and economic applicability
A Streamlit prototype supports local checkpoint inference, camera/upload/demo images, scouting records and a transparent economic calculator. Published Moldovan evidence includes a general spraying estimate of 500–800 MDL/ha (CCAR 2025), 37.28 MDL/h minimum wage (Government Decision 771/2025) and indicative 7,990 MDL laptop (Darwin). A hypothetical 10 ha operation at midpoint 650 MDL/ha, 8 additional scouting hours and 15% counterfactual area reduction has an operating difference of 676.76 MDL; a new laptop breaks even after 12 identical operations. These are assumptions and general proxies, not orchard invoices, independent field evidence or a treatment plan.

## Limitations and conclusion
The frozen-backbone subset provides a promising preliminary comparison, not local field accuracy. Bootstrap estimates are image-level and not group-aware. Timing N=30 does not meet the ≥120 requirement and p95 is unknown. Full fine-tuning, static INT8 benchmarking, external validation, and actual orchard cost verification are required. Structured pruning is outside the current tested scope so the compression comparison remains interpretable; it is not claimed. ChatGPT assisted code, analysis and document preparation; the student must review, reproduce and defend the work.

Sources: Mohanty et al. (2016), doi:10.3389/fpls.2016.01419; [local cost references](ROI_METHOD.md); [experimental evidence](PRELIMINARY_RESULTS.md); [AI disclosure](REFERENCES.md).
