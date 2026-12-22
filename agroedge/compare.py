"""Build a comparison table from completed evaluation and benchmark artifacts."""
import argparse
import csv
import json
from pathlib import Path

MODELS = ("mobilenet_v3_small", "resnet18", "efficientnet_b0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="artifacts")
    args = parser.parse_args()
    root = Path(args.artifacts)
    rows = []
    for name in MODELS:
        directory = root / name
        metrics_path = directory / "test_metrics.json"
        benchmark_path = directory / "benchmark.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        benchmark = json.loads(benchmark_path.read_text(encoding="utf-8")) if benchmark_path.exists() else {}
        test = benchmark.get("test_evaluation", {})
        latency = benchmark.get("latency_on_held_out_leaf_images", {})
        sizes = benchmark.get("state_dict_size_bytes", {})
        fp = test.get("fp32", {})
        quant = test.get("dynamic_int8", {})
        fp_latency = latency.get("fp32", {})
        quant_latency = latency.get("dynamic_int8", {})
        rows.append({
            "model": name,
            "test_count": metrics.get("test_count", fp.get("count", "")),
            "accuracy": metrics.get("accuracy", fp.get("accuracy", "")),
            "macro_f1": metrics.get("macro_f1", fp.get("macro_f1", "")),
            "dynamic_int8_macro_f1": quant.get("macro_f1", ""),
            "macro_f1_drop": test.get("macro_f1_drop", ""),
            "fp32_size_bytes": sizes.get("fp32", ""),
            "dynamic_int8_size_bytes": sizes.get("dynamic_int8", ""),
            "size_reduction_percent": benchmark.get("size_reduction_percent", ""),
            "fp32_median_ms_real_leaf": fp_latency.get("median_ms", ""),
            "dynamic_int8_median_ms_real_leaf": quant_latency.get("median_ms", ""),
            "quantization_method": benchmark.get("quantization_method", ""),
            "full_int8": benchmark.get("full_int8", ""),
        })
    root.mkdir(parents=True, exist_ok=True)
    output = root / "model_comparison.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output}; blank cells mean the corresponding experiment has not been run.")


if __name__ == "__main__":
    main()
