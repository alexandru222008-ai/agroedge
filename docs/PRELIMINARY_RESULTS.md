# AgroEdge — measured preliminary experiment (22 December 2026)

**Status:** Three pretrained classifiers fitted and tested in Google Colab on a real, class-balanced subset of PlantVillage. These are preliminary results, not the interrupted full-data experiment or field validation.

## Experimental design

- Dataset: PlantVillage RGB collection, Hugging Face revision `9e97599868962bd0079b8db4b7f1efa9185fa1e7`.
- All 38 categories; 1,824 training images (48/class), 456 validation images (12/class), 608 held-out test images (16/class). Seed 42.
- No shared recorded leaf-group identifiers across the three sampled partitions. The full-data preparation excluded 290 original training rows overlapping known test leaf groups.
- ImageNet-pretrained backbones frozen; only final classifier trained for 3 epochs. Selected checkpoint by minimum validation loss. T4 GPU; PyTorch 2.14.1+cu130.
- CPU inference benchmark: one CPU thread, 30 held-out images for median latency, all 608 for test scores. Timing excludes preprocessing. Dynamic INT8 applies to supported Linear layers only.

## Held-out results

| Model | Accuracy | Macro-F1 | FP32 median CPU latency | FP32 state size | Dynamic INT8 macro-F1 | Dynamic INT8 latency | Dynamic INT8 size |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Small | **90.625%** | **0.902596** | **9.295 ms** | 6,359,655 B | 0.902596 | 9.256 ms | 4,477,167 B |
| ResNet18 | 86.349% | 0.858661 | 74.907 ms | 44,862,539 B | 0.858661 | 55.123 ms | 44,806,119 B |
| EfficientNet-B0 | 89.967% | 0.898964 | 34.524 ms | 16,521,183 B | 0.898732 | 35.240 ms | 16,379,371 B |

MobileNetV3-Small gave the strongest measured trade-off in this comparison (551/608 correct), with about 29.60% smaller serialized weights after dynamic quantization and unchanged accuracy and macro-F1. Its measured latency difference (~0.41% lower) is too small to claim a reliable speedup without repeated benchmarks. ResNet18 saw lower measured latency; EfficientNet-B0 was slightly slower when quantized. The size comparison refers to serialized state dictionaries, not memory use or energy consumption.

## Evidence and reproduction

- [Machine-readable comparison table](../results/preliminary/comparison.csv)
- [Experiment configuration and counts](../results/preliminary/experiment.json)
- [MobileNetV3-Small test report](../results/preliminary/mobilenet_v3_small/test_metrics.json), [training history](../results/preliminary/mobilenet_v3_small/history.json), [benchmark](../results/preliminary/mobilenet_v3_small/benchmark.json)
- [ResNet18 test report](../results/preliminary/resnet18/test_metrics.json), [training history](../results/preliminary/resnet18/history.json), [benchmark](../results/preliminary/resnet18/benchmark.json)
- [EfficientNet-B0 test report](../results/preliminary/efficientnet_b0/test_metrics.json), [training history](../results/preliminary/efficientnet_b0/history.json), [benchmark](../results/preliminary/efficientnet_b0/benchmark.json)
- [Exact sampled manifest](../results/preliminary/manifest.json)
- [Archive and artifact SHA-256 checksums](../results/preliminary/artifact_checksums.json)
- [Experiment source](../agroedge/quick_test.py)

The source archive `AgroEdge_preliminary.zip` (retained by the project author) contains three trained FP32 checkpoints, dynamic INT8 weights, the sampled manifest, histories and reports. Its ZIP integrity, sample counts and group separation were checked; accuracy and macro-F1 were independently recalculated from each saved confusion matrix and matched the reported values. The model files themselves have not been independently loaded or rerun by the reviewer.

To reproduce, run the first two dataset steps of the Colab notebook, then from the repository directory:

```bash
python -u -m agroedge.quick_test
```

The exact [MobileNetV3-Small checkpoint](../artifacts/mobilenet_v3_small/best.pt) is committed; its Git blob hash matches the uploaded checkpoint. To use the other two models, extract the corresponding `<model_name>/best.pt` files from the original archive into `artifacts/<model_name>/best.pt`. Run `streamlit run app.py` and select the installed model.

## Remaining scientific work

The experiment is a balanced subset and does not estimate disease prevalence or performance in Moldovan fields. The full 8-epoch fine-tuning run was interrupted before completion; full-data validation and static ONNX INT8 are not completed. No economic savings, treatment efficacy, or local field claims have been measured. These preliminary results support further testing, not a deployment or diagnosis claim.

## 23 December 2026 — Secondary analysis (no new training)
Image-level 95% percentile bootstrap intervals (5,000 resamples, seed 42), reconstructed from stored true/predicted counts:
- MobileNetV3-Small: 0.8760–0.9231
- ResNet18: 0.8262–0.8823
- EfficientNet-B0: 0.8713–0.9191

These are not group-aware or field confidence intervals. See [bootstrap summary](../results/preliminary/bootstrap_summary.json), [loss curves](../results/preliminary/plots/loss_curves.png), [trade-offs](../results/preliminary/plots/model_tradeoffs.png), and confusion matrices for [MobileNet](../results/preliminary/plots/mobilenet_v3_small_confusion.png), [ResNet](../results/preliminary/plots/resnet18_confusion.png), and [EfficientNet](../results/preliminary/plots/efficientnet_b0_confusion.png). [Class ID key](../results/preliminary/plots/class_key.txt). The original timing sample values were not saved, so p95 cannot be reconstructed. Static INT8 remains unexecuted and no static bars are plotted.
The original test_metrics.json files are unchanged to preserve archive SHA-256 checksums. Derived files named test_metrics_with_bootstrap.json contain the reconstructed statistics. The original raw timing data are not available.
