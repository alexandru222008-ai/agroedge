"""ONNX Runtime post-training static INT8 quantization and held-out evaluation.

This is an optional CPU deployment experiment. It calibrates on the training split
and reports accuracy, macro-F1, artifact size, and latency on the held-out test
split. It must be run; merely exporting this code is not an experimental result.
"""
import argparse
import json
import platform
import statistics
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset

from .data import ManifestDataset
from .models import build_model


class CalibrationReader:
    def __init__(self, dataset, batch_size=1, max_samples=500):
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        self.iterator = iter(self.loader)
        self.max_samples = max_samples
        self.seen = 0

    def get_next(self):
        if self.seen >= self.max_samples:
            return None
        try:
            images, _ = next(self.iterator)
        except StopIteration:
            return None
        self.seen += len(images)
        return {"input": images.numpy().astype(np.float32)}

    def rewind(self):
        self.iterator = iter(self.loader)
        self.seen = 0


def evaluate_session(session, dataset, classes):
    ys, ps = [], []
    for image, label in dataset:
        logits = session.run(None, {"input": image.unsqueeze(0).numpy().astype(np.float32)})[0]
        ps.append(int(np.argmax(logits, axis=1)[0]))
        ys.append(int(label))
    return {
        "accuracy": float(accuracy_score(ys, ps)),
        "macro_f1": float(f1_score(ys, ps, labels=list(range(len(classes))),
                                   average="macro", zero_division=0)),
        "count": len(ys),
    }


def measure_latency(session, dataset, runs):
    count = min(runs, len(dataset))
    indices = [i * len(dataset) // count for i in range(count)]
    images = [dataset[i][0].numpy().astype(np.float32) for i in indices]
    for image in images[:min(10, len(images))]:
        session.run(None, {"input": image[None, ...]})
    samples = []
    for i in range(runs):
        image = images[i % len(images)]
        start = time.perf_counter()
        session.run(None, {"input": image[None, ...]})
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", required=True, help="Directory containing manifest.json")
    parser.add_argument("--runs", type=int, default=120)
    parser.add_argument("--calibration-samples", type=int, default=500)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 120 or args.calibration_samples < 1 or args.threads < 1:
        raise SystemExit("runs must be >=120; calibration-samples and threads must be positive.")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    manifest = Path(args.split) / "manifest.json"
    train = ManifestDataset(manifest, "train", augment=False)
    test = ManifestDataset(manifest, "test", augment=False)
    if not len(train) or not len(test):
        raise SystemExit("Calibration and held-out test splits must both be non-empty.")
    if train.classes != checkpoint["classes"] or test.classes != checkpoint["classes"]:
        raise SystemExit("Checkpoint and manifest class orders differ.")

    model = build_model(checkpoint["model_name"], len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    output_dir = checkpoint_path.parent
    fp32_path = output_dir / "model_fp32.onnx"
    int8_path = output_dir / "model_static_int8.onnx"
    sample = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model, sample, str(fp32_path), input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False
    )

    from onnxruntime.quantization import (
        CalibrationMethod, QuantFormat, QuantType, quantize_static
    )
    # Seeded random calibration sample from TRAIN ONLY, rather than first 500
    # potentially class-ordered manifest rows.
    indexes = np.random.default_rng(42).choice(len(train), min(len(train), args.calibration_samples), replace=False).tolist()
    reader = CalibrationReader(Subset(train, indexes), batch_size=1, max_samples=args.calibration_samples)
    quantize_static(
        str(fp32_path), str(int8_path), reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    fp_session = ort.InferenceSession(str(fp32_path), sess_options=options, providers=["CPUExecutionProvider"])
    int8_session = ort.InferenceSession(str(int8_path), sess_options=options, providers=["CPUExecutionProvider"])
    fp_metrics = evaluate_session(fp_session, test, checkpoint["classes"])
    int8_metrics = evaluate_session(int8_session, test, checkpoint["classes"])
    fp_latency = measure_latency(fp_session, test, args.runs)
    int8_latency = measure_latency(int8_session, test, args.runs)
    fp_size = fp32_path.stat().st_size
    int8_size = int8_path.stat().st_size
    report = {
        "model": checkpoint["model_name"],
        "method": "ONNX Runtime static post-training quantization, QDQ, per-channel weights",
        "calibration": {"split": "train", "samples_requested": args.calibration_samples,
                        "samples_used": reader.seen, "sampling_seed": 42, "augmentation": False},
        "test_evaluation": {
            "fp32_onnx": fp_metrics,
            "static_int8_onnx": int8_metrics,
            "macro_f1_drop": fp_metrics["macro_f1"] - int8_metrics["macro_f1"],
            "macro_f1_drop_absolute": abs(fp_metrics["macro_f1"] - int8_metrics["macro_f1"]),
        },
        "latency_on_held_out_leaf_images": {
            "fp32_onnx": fp_latency,
            "static_int8_onnx": int8_latency,
        },
        "model_size_bytes": {"fp32_onnx": fp_size, "static_int8_onnx": int8_size},
        "size_reduction_percent": (1 - int8_size / fp_size) * 100 if fp_size else None,
        "hardware": {
            "processor": platform.processor() or "Not reported by operating system",
            "platform": platform.platform(),
            "onnxruntime_version": ort.__version__,
            "torch_version": torch.__version__,
            "threads": args.threads,
        },
        "test_count": len(test),
        "note": "Static INT8 is applied through ONNX Runtime QDQ quantization. Validate supported operator coverage and inspect quantization warnings for this architecture.",
    }
    (output_dir / "static_int8_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
