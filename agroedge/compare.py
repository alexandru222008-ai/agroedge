"""Build a comparison table from completed evaluation and benchmark artifacts."""
import argparse
import csv
import json
from pathlib import Path

MODELS = ("mobilenet_v3_small", "resnet18", "efficientnet_b0")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default="artifacts")
    args = parser.parse_args()
    root = Path(args.artifacts)
    rows = []
    for name in MODELS:
        directory = root / name
        metrics = read_json(directory / "test_metrics.json")
        dynamic = read_json(directory / "benchmark.json")
        static = read_json(directory / "static_int8_report.json")

        dtest = dynamic.get("test_evaluation", {})
        dlatency = dynamic.get("latency_on_held_out_leaf_images", {})
        dsizes = dynamic.get("state_dict_size_bytes", {})
        dfp, dq = dtest.get("fp32", {}), dtest.get("dynamic_int8", {})
        dfpl, dql = dlatency.get("fp32", {}), dlatency.get("dynamic_int8", {})

        stest = static.get("test_evaluation", {})
        slatency = static.get("latency_on_held_out_leaf_images", {})
        ssizes = static.get("model_size_bytes", {})
        sfp, sq = stest.get("fp32_onnx", {}), stest.get("static_int8_onnx", {})
        sfpl, sql = slatency.get("fp32_onnx", {}), slatency.get("static_int8_onnx", {})

        rows.append({
            "model": name,
            "test_count": metrics.get("test_count", dfp.get("count", "")),
            "pytorch_fp32_accuracy": metrics.get("accuracy", dfp.get("accuracy", "")),
            "pytorch_fp32_macro_f1": metrics.get("macro_f1", dfp.get("macro_f1", "")),
            "dynamic_int8_macro_f1": dq.get("macro_f1", ""),
            "dynamic_macro_f1_drop": dtest.get("macro_f1_drop", ""),
            "dynamic_fp32_size_bytes": dsizes.get("fp32", ""),
            "dynamic_int8_size_bytes": dsizes.get("dynamic_int8", ""),
            "dynamic_size_reduction_percent": dynamic.get("size_reduction_percent", ""),
            "dynamic_fp32_median_ms": dfpl.get("median_ms", ""),
            "dynamic_fp32_p95_ms": dfpl.get("p95_ms", ""),
            "dynamic_fp32_runs": dfpl.get("runs", ""),
            "dynamic_int8_median_ms": dql.get("median_ms", ""),
            "dynamic_int8_p95_ms": dql.get("p95_ms", ""),
            "dynamic_int8_runs": dql.get("runs", ""),
            "static_int8_fp32_onnx_macro_f1": sfp.get("macro_f1", ""),
            "static_int8_macro_f1": sq.get("macro_f1", ""),
            "static_macro_f1_drop": stest.get("macro_f1_drop", ""),
            "static_fp32_onnx_size_bytes": ssizes.get("fp32_onnx", ""),
            "static_int8_onnx_size_bytes": ssizes.get("static_int8_onnx", ""),
            "static_size_reduction_percent": static.get("size_reduction_percent", ""),
            "static_fp32_onnx_median_ms": sfpl.get("median_ms", ""),
            "static_fp32_onnx_p95_ms": sfpl.get("p95_ms", ""),
            "static_fp32_onnx_runs": sfpl.get("runs", ""),
            "static_int8_median_ms": sql.get("median_ms", ""),
            "static_int8_p95_ms": sql.get("p95_ms", ""),
            "static_int8_runs": sql.get("runs", ""),
            "static_quantization_method": static.get("method", ""),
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

