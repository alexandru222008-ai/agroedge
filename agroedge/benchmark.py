"""CPU benchmark on held-out leaf images.

Dynamic quantization in this module affects supported Linear layers only. It is
not full-network INT8 quantization; the report states this limitation explicitly.
"""
import argparse
import json
import platform
import statistics
import math
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from .data import ManifestDataset
from .models import build_model


def evaluate(model, loader, labels):
    ys, ps = [], []
    model.eval()
    with torch.inference_mode():
        for x, y in loader:
            pred = model(x).argmax(1).tolist()
            ps.extend(pred)
            ys.extend(y.tolist())
    return {
        "accuracy": float(accuracy_score(ys, ps)),
        "macro_f1": float(f1_score(ys, ps, labels=labels, average="macro", zero_division=0)),
        "count": len(ys),
        "predictions": ps,
        "targets": ys,
    }


def measure_real_images(model, images, runs):
    model.eval()
    with torch.inference_mode():
        for x in images[:min(10, len(images))]:
            model(x.unsqueeze(0))
        samples = []
        for i in range(runs):
            x = images[i % len(images)].unsqueeze(0)
            start = time.perf_counter()
            model(x)
            samples.append((time.perf_counter() - start) * 1000)
    ordered = sorted(samples)
    return {
        "runs": runs,
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "mean_ms": statistics.mean(samples),
        "p95_method": "nearest rank",
        "samples_ms": samples,
    }


def state_dict_size(state_dict, destination):
    torch.save(state_dict, destination)
    return destination.stat().st_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True, help="Directory containing manifest.json")
    parser.add_argument("--runs", type=int, default=120)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.runs < 120:
        raise SystemExit("Use at least 120 measured runs.")
    if args.threads < 1 or args.batch_size < 1:
        raise SystemExit("threads and batch-size must be positive.")

    torch.set_num_threads(args.threads)
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    dataset = ManifestDataset(Path(args.split) / "manifest.json", "test", augment=False)
    if not len(dataset):
        raise SystemExit("Held-out test split is empty.")
    if dataset.classes != checkpoint["classes"]:
        raise SystemExit("Checkpoint and test manifest class orders differ.")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(checkpoint["model_name"], len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    fp32_result = evaluate(model, loader, list(range(len(checkpoint["classes"]))))
    quantized = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    quant_result = evaluate(quantized, loader, list(range(len(checkpoint["classes"]))))

    # Benchmark actual held-out leaf images, not randomly generated tensors.
    indices = [i * len(dataset) // min(args.runs, len(dataset)) for i in range(min(args.runs, len(dataset)))]
    images = [dataset[i][0] for i in indices]
    fp32_latency = measure_real_images(model, images, args.runs)
    quant_latency = measure_real_images(quantized, images, args.runs)

    output_dir = checkpoint_path.parent
    fp_size = state_dict_size(model.state_dict(), output_dir / "fp32_state_dict.pt")
    quant_size = state_dict_size(quantized.state_dict(), output_dir / "dynamic_int8_state_dict.pt")
    report = {
        "model": checkpoint["model_name"],
        "hardware": {
            "processor": platform.processor() or "Not reported by operating system",
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "device": "CPU",
        },
        "test_evaluation": {
            "fp32": {k: v for k, v in fp32_result.items() if k not in ("predictions", "targets")},
            "dynamic_int8": {k: v for k, v in quant_result.items() if k not in ("predictions", "targets")},
            "macro_f1_drop": fp32_result["macro_f1"] - quant_result["macro_f1"],
            "macro_f1_drop_absolute": abs(fp32_result["macro_f1"] - quant_result["macro_f1"]),
        },
        "latency_on_held_out_leaf_images": {
            "fp32": fp32_latency,
            "dynamic_int8": quant_latency,
            "test_image_count": len(images),
        },
        "state_dict_size_bytes": {"fp32": fp_size, "dynamic_int8": quant_size},
        "size_reduction_percent": (1 - quant_size / fp_size) * 100 if fp_size else None,
        "quantization_method": "PyTorch dynamic qint8 quantization of supported Linear layers only",
        "full_int8": False,
        "note": (
            "This is not full-network static INT8 quantization. Convolution layers are not "
            "quantized by this dynamic Linear-only method. Latency uses real held-out test "
            "images after preprocessing; results are hardware/runtime dependent."
        ),
    }
    destination = output_dir / "benchmark.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
