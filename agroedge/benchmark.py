"""Repeatable CPU latency and artifact-size comparison.

Dynamic quantization here targets supported Linear layers only. It is not full INT8
quantization; report this limitation with every result.
"""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from .models import build_model


def measure(model, x, runs):
    model.eval()
    with torch.inference_mode():
        for _ in range(15):
            model(x)
        samples = []
        for _ in range(runs):
            start = time.perf_counter()
            model(x)
            samples.append((time.perf_counter() - start) * 1000)
    ordered = sorted(samples)
    return {
        "runs": runs,
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "mean_ms": statistics.mean(samples),
    }


def state_dict_size(state_dict, destination):
    torch.save(state_dict, destination)
    return destination.stat().st_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--runs", type=int, default=120)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 100:
        raise SystemExit("Use at least 100 measured runs.")
    if args.threads < 1:
        raise SystemExit("--threads must be at least 1.")

    torch.set_num_threads(args.threads)
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint["model_name"], len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    sample = torch.randn(1, 3, 224, 224)

    fp32_metrics = measure(model, sample, args.runs)
    quantized = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    quantized_metrics = measure(quantized, sample, args.runs)

    output_dir = checkpoint_path.parent
    fp_size = state_dict_size(model.state_dict(), output_dir / "fp32_state_dict.pt")
    quant_size = state_dict_size(quantized.state_dict(), output_dir / "dynamic_int8_state_dict.pt")
    report = {
        "hardware": {
            "processor": platform.processor() or "Not reported by operating system",
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "device": "CPU",
        },
        "input": {"shape": [1, 3, 224, 224], "warmup_runs": 15},
        "fp32": fp32_metrics,
        "dynamic_int8": quantized_metrics,
        "state_dict_size_bytes": {"fp32": fp_size, "dynamic_int8": quant_size},
        "size_reduction_percent": (1 - quant_size / fp_size) * 100 if fp_size else None,
        "note": (
            "Dynamic quantization targets supported Linear layers only. "
            "These latency measurements use a synthetic tensor, not a real leaf image. "
            "Quantized latency and size depend on architecture and runtime support."
        ),
    }
    destination = output_dir / "benchmark.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
