# AgroEdge: Offline AI-assisted crop-leaf screening and scouting

**Author:** Alexandru Arhirii, Orizont, individual project  
**Supervisor:** Azamat Jauysh  
**Category:** Information Technology  
**Research status:** Preliminary experimental paper, 23 December 2026. Full-data and static INT8 results must be appended only after successful execution and verification.

## Abstract

AgroEdge investigates whether lightweight image classification can support preliminary plant-condition screening where internet connectivity is limited. Three ImageNet-pretrained neural networks (MobileNetV3-Small, ResNet18 and EfficientNet-B0) were evaluated on a class-balanced subset of 38 PlantVillage conditions, with recorded leaf groups separated between training, validation and test partitions. Each frozen backbone's classifier was fitted for three epochs. MobileNetV3-Small achieved 90.625% accuracy and 0.902596 macro-F1 on 608 held-out images, with a 95% image-level bootstrap interval of 0.8760–0.9231. Its dynamic Linear-only INT8 state dictionary was 29.60% smaller without a measured macro-F1 reduction; this did not establish a reliable latency speedup. A local scouting interface and a transparent hypothetical Moldovan economic model demonstrate potential practical utility without asserting field efficacy or savings. Full-data unfrozen fine-tuning, ONNX Runtime static INT8 quantization and longer CPU benchmarks are required to evaluate the principal compression hypothesis. Independent local field validation remains necessary.

**Keywords:** PlantVillage, edge AI, crop scouting, convolutional neural networks, quantization, macro-F1.

## 1. Research context and problem

Crop scouting is a recurring task requiring visual observations, positioning and expert interpretation. A locally executed image classifier could help organize observations in environments where connectivity is intermittent. However, a prediction is not a diagnosis: diseases, environmental stress, camera conditions and visually similar symptoms can be confounded. AgroEdge is designed as a screening and record-keeping prototype, with human verification rather than automatic treatment advice.

The study concerns the computational feasibility and observed classification trade-offs of small models. It does not purport to estimate prevalence, yield loss, field accuracy or the effectiveness of any treatment. PlantVillage is a controlled leaf-image dataset; performance on it cannot be assumed to generalize to real Moldovan orchards.

## 2. Objectives and hypotheses

1. Implement a reproducible, leaf-group-separated evaluation across the same 38 classes and three architectures.
2. Compare held-out accuracy, macro-F1, per-class recall, serialized model size, median and p95 single-image CPU latency.
3. Test whether compression retains predictive performance while reducing artifact size and latency.
4. Demonstrate offline inference, scouting records and transparent economic scenario calculations.
5. Identify failure modes, required local validation and limitations.

H1: ONNX Runtime static INT8 QDQ reduces model artifact size and median CPU latency relative to ONNX FP32, while absolute macro-F1 loss does not exceed 0.03. H1 requires actual paired evaluation; PyTorch dynamic Linear-only quantization is a distinct baseline and cannot establish H1.

H2: at least one of MobileNetV3-Small, ResNet18 and EfficientNet-B0 offers a better observed accuracy/latency/size trade-off for the tested CPU. Trade-offs depend on the dataset, hardware, implementation and test protocol.

## 3. Related work and design choices

Mohanty et al. (2016) demonstrated deep learning on leaf images using PlantVillage and discussed limits of transfer to external images [1]. MobileNetV3 uses efficiency-oriented architectural design [2]; ResNet uses residual connections to ease deeper network optimization [3]; EfficientNet balances scaling across architecture dimensions [4]. These represent three different design families rather than a single hand-picked comparator.

Transfer learning starts from ImageNet-pretrained representations. In the completed preliminary experiment only the final classifier was fitted; the full-data study is designed to unfreeze and fine-tune the networks with training-only augmentation. Dynamic quantization of Linear layers reduces the precision of supported weights/operations, while static QDQ uses representative training data to estimate activation ranges and embeds quantization/dequantization operators. Static graph conversion does not imply every operator is executed as INT8; runtime support and graph optimization matter.

## 4. Materials and methods

### 4.1 Dataset and group separation

PlantVillage RGB images, revision `9e97599868962bd0079b8db4b7f1efa9185fa1e7`, are recorded in the source manifest. The dataset is attributed to Mohanty et al. and the Hugging Face dataset card specifies CC BY-SA 3.0; license obligations should be rechecked before redistribution. The original split lists contain 43,596 training and 10,709 test rows. The preparation excludes 290 training rows with recorded groups also present in the test split. Within training, validation is separated using group identifiers. Unmapped filenames use a conservative label/identifier fallback; unrecognized biological duplicates remain a limitation.

Preliminary sampling used seed 42, 48 training, 12 validation and 16 test images per class (1,824 / 456 / 608). All 38 classes were represented. Recorded groups did not overlap across these sampled partitions. The exact manifest and SHA-256 evidence are stored in `results/preliminary/`.

### 4.2 Model fitting and held-out evaluation

The completed three-epoch run used ImageNet-pretrained frozen backbones on a Tesla T4 GPU (PyTorch 2.14.1+cu130). The final classifier was fitted; checkpoint selection used minimum validation loss. Test evaluation was performed on the held-out 608 images and produced a 38-by-38 confusion matrix for each model. Preprocessing resizes images to 224 by 224 pixels and applies ImageNet channel normalization.

The planned full-data pipeline preserves the official test partition, removes recorded train/test overlap, performs group-separated validation and applies flips, rotation and modest color jitter to training only. All network parameters are trainable; the notebook requests eight epochs per architecture, batch size 16 and seed 42, with checkpointing after complete epochs. These are protocol settings, not completed outcomes. Checkpoint selection must continue to use validation only.

### 4.3 Metrics and statistics

Accuracy is correct predictions divided by total test images. Class precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2 precision × recall/(precision+recall). Macro-F1 is the arithmetic mean across classes, giving rare conditions equal weight. Confusion matrices expose which labels are mistaken for one another. The 95% intervals use a 5,000-resample percentile bootstrap of individual reconstructed true/predicted pairs (seed 42). This is an image-level uncertainty estimate, not a group-aware interval or a statistical significance test.

### 4.4 Deployment benchmarking

The preliminary CPU benchmark used one thread and 30 preprocessed held-out images with timing restricted to model inference. FP32 and PyTorch dynamic INT8 were compared on corresponding data. Serialized state dictionary size was measured in bytes; it is not resident memory or energy consumption.

The final benchmark must retain at least 120 measured times per variant, after warm-ups, on the same CPU and held-out images, recording median (50th percentile) and nearest-rank p95 (95th percentile). The static ONNX comparison must use train-only calibration, QDQ conversion with per-channel INT8 weights and identical held-out evaluation. Compare ONNX FP32 against ONNX INT8 directly; cross-runtime differences can be confounded by framework and representation. H1's thresholds must not be changed after seeing results.

## 5. Measured preliminary results

| Architecture | FP32 accuracy | FP32 macro-F1 | 95% image-level CI | FP32 median ms | Dynamic INT8 median ms | Dynamic INT8 macro-F1 |
|---|---:|---:|---|---:|---:|---:|
| MobileNetV3-Small | 90.625% | 0.902596 | 0.8760–0.9231 | 9.295 | 9.256 | 0.902596 |
| ResNet18 | 86.349% | 0.858661 | 0.8262–0.8823 | 74.907 | 55.123 | 0.858661 |
| EfficientNet-B0 | 89.967% | 0.898964 | 0.8713–0.9191 | 34.524 | 35.240 | 0.898732 |

All three rows are preliminary (N=608 test images, N=30 timings). No preliminary p95 is available because raw timing samples were not retained.

| Architecture | FP32 state bytes | Dynamic INT8 state bytes |
|---|---:|---:|
| MobileNetV3-Small | 6,359,655 | 4,477,167 |
| ResNet18 | 44,862,539 | 44,806,119 |
| EfficientNet-B0 | 16,521,183 | 16,379,371 |

MobileNetV3-Small obtained 551/608 correct predictions, the highest observed macro-F1, fastest measured FP32 median and smallest state dictionary. However, MobileNet and EfficientNet confidence intervals overlap, so their point estimates do not establish statistically significant superiority. MobileNet's dynamic state decreased 29.60%; latency changed only 0.039 ms, insufficient evidence of a dependable speedup. ResNet18's measured latency improved, while EfficientNet-B0's measured latency slightly increased. Compression should be evaluated rather than presumed beneficial.

Two important MobileNet classes, Tomato Target Spot and Tomato Early Blight, each achieved only 43.75% recall (7/16). The prototype could miss relevant symptoms. These weak results support testing full-data fine-tuning with augmentation rather than relying only on mean scores. Report all classes, including failure classes, before any real-use claim.

H2 is supported descriptively by the preliminary MobileNet comparison, on this particular tested subset and hardware. H1 remains untested in this evidence snapshot. The macro-F1 target of 0.94 is not reached by any preliminary model. See the stored raw reports and confusion matrices; do not substitute proposed values for actual data.

## 6. Prototype and practical contribution

The Streamlit application supports a selected installed model, image upload/camera input, attributed sample leaves, model scores, a structured scouting record and local CSV export. The inference path transforms the image with the same preprocessing as training and does not require a cloud classification request once dependencies and weights exist. The app's predicted class and softmax score are not calibrated diagnostic certainty. An uncertain or ambiguous observation should be reviewed by a qualified expert. Economic inputs are kept separate from predicted conditions to avoid misrepresenting treatment changes as model outputs.

The project's contribution is the integration of reproducible architecture and compression comparisons, local execution, a transparent Moldovan cost model and observable limitations. It does not claim to invent the underlying neural networks.

## 7. Moldovan economic applicability

Published Moldovan CCAR estimates a generic spraying operation at 500–800 MDL/ha [5]. Government Decision 771/2025 establishes a minimum wage of 37.28 MDL/h from 1 January 2026 [6], used as a lower-bound labor proxy. A referenced Darwin catalogue entry provides a 7,990 MDL new laptop proxy [7]. These are not invoices, measured local costs or a tested device benchmark.

For a hypothetical 10 ha operation using 650 MDL/ha and eight additional scouting hours, the baseline is 6,500 MDL and additional labor costs 298.24 MDL. Under an assumed independently approved 15% reduction in cost/treated area, gross difference equals 975 MDL; net operating difference is 676.76 MDL. At 0% reduction, it is negative (−298.24 MDL). Laptop cost divided by positive operating difference gives 11.81 comparable operations, rounded up to 12. This is not calendar-time payback, a proven saving or a recommendation.

| Cost proxy (MDL/ha) | 0% reduction | 10% | 15% | 20% |
|---:|---:|---:|---:|---:|
| 500 | -298.24 | 201.76 | 451.76 | 701.76 |
| 650 | -298.24 | 351.76 | 676.76 | 1,001.76 |
| 800 | -298.24 | 501.76 | 901.76 | 1,301.76 |

Existing hardware may avoid incremental purchase cost, but energy, repairs, transport, expert labor and training are excluded from the base scenario. Plantix offers photo-based identification and OneSoil offers monitoring/scouting [8–9]; neither is a directly comparable controlled benchmark. AgroEdge's differentiation is inspectable local execution and research evidence, not guaranteed cheaper or more accurate operation. A dated local quotation and independent agronomist consultation are still needed.

## 8. Limitations, risks and external validation

The balanced preliminary test does not represent actual disease prevalence; controlled backgrounds and lighting differ from field photographs. Group matching is imperfect, the study has one seed, and the image bootstrap may understate uncertainty from correlated leaves. No independent Moldovan field dataset or agronomist ground truth, no real device energy measurement and no measured cost reduction have been collected. Model scores must not be interpreted as safety guarantees. The limited timing series does not support stable tail-latency estimates. Full-data fine-tuning and static INT8 results must be attached separately after execution.

Future independent field validation should prospectively collect consented, diverse orchard and vineyard images, record camera/crop/lighting metadata, obtain blinded agronomic labels, retain leaf/plot separation, and compare error rates with the PlantVillage results. Do not tune on the final external test set. Obtain actual service quotes and distinguish spraying labor, chemicals, machinery and transport; never reduce treatment on model output alone.

## 9. Conclusions

The preliminary experiment identifies MobileNetV3-Small as the best observed compromise among the three evaluated architectures. Linear-only dynamic quantization can shrink its serialized state dictionary without a measured F1 drop, but the latency benefit remains uncertain. The prototype and economic scenarios illustrate feasibility, not verified agronomic impact. H1 cannot be accepted or rejected until the paired static INT8 experiment is completed. The next stage is full-data fine-tuning, 120-run CPU benchmarks, static INT8 evaluation, regenerated deliverables and independent student verification. Any eventual paper revision must present actual outcomes, including negative findings.

## 10. Reproducibility, contribution and disclosure

Research evidence and code: https://github.com/alexandru222008-ai/agroedge . See `results/preliminary/` for the manifest, checksummed evidence, metrics and plots; `docs/RESEARCH_PLAN.md` for hypotheses; `docs/ROI_METHOD.md` for the full economic source chain; `docs/LOGBOOK_TEMPLATE.md` for dated records. The repository's Colab notebook implements the full-data plan and emits new artifacts separately from the original run.

ChatGPT assisted software development, analysis, documentation and drafting of this paper. The student must independently review, understand and verify the evidence and demonstrate code ownership to the supervisor. No claim is made that the student authored AI-assisted content unaided. The student and supervisor should confirm project dates, contribution record and current competition rules before final submission.

## References

[1] Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7:1419. https://doi.org/10.3389/fpls.2016.01419 ; dataset: https://huggingface.co/datasets/mohanty/PlantVillage  
[2] Howard et al. (2019). Searching for MobileNetV3. https://arxiv.org/abs/1905.02244  
[3] He et al. (2016). Deep residual learning for image recognition. https://doi.org/10.1109/CVPR.2016.90  
[4] Tan & Le (2019). EfficientNet. https://arxiv.org/abs/1905.11946  
[5] CCAR (2025). Riscuri fitosanitare în 2025: ce trebuie să știe fermierii despre protecția plantelor. https://ccar.gov.md/riscuri-fitosanitare-in-2025-ce-trebuie-sa-stie-fermierii-despre-protectia-plantelor/  
[6] Government of Moldova. Decision 771/2025, 17 December 2025. https://www.legis.md/cautare/downloadpdf/152064  
[7] Darwin Moldova, Intel Core i3 catalogue, as documented 23 December 2026. https://darwin.md/laptopuri/intel-core-i3  
[8] Plantix official product page. https://plantix.net/en/  
[9] OneSoil Mobile Monitoring Subscription. https://help.onesoil.ai/en/articles/14885036-mobile-monitoring-subscription  
[10] ONNX Runtime quantization documentation. https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html  
[11] Additional Moldova context and software references are listed in `docs/ROI_METHOD.md` and `docs/REFERENCES.md`.
