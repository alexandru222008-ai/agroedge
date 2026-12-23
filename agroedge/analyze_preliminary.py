"""Recompute image-bootstrap intervals and render plots from saved preliminary evidence.
No retraining or new latency measurements are performed.
Usage: python -m agroedge.analyze_preliminary
"""
from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from agroedge.metrics import bootstrap_macro_f1

MODELS = ("mobilenet_v3_small", "resnet18", "efficientnet_b0")
NAMES = ("MobileNetV3-Small", "ResNet18", "EfficientNet-B0")
ROOT = Path("results/preliminary")
OUT = ROOT / "plots"
OUT.mkdir(parents=True, exist_ok=True)

def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": False})
    rows = list(csv.DictReader((ROOT / "comparison.csv").open()))
    rows = {row["model"]: row for row in rows}
    summary = {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for model, name, ax in zip(MODELS, NAMES, axes):
        p = ROOT / model / "test_metrics.json"
        m = json.loads(p.read_text())
        cm = np.asarray(m["confusion_matrix"], dtype=int)
        assert cm.shape == (38, 38) and cm.sum() == m["test_count"] == 608
        # Joint true/predicted counts preserve exactly the empirical distribution;
        # the arbitrary order of expanded pairs has no statistical meaning.
        y, pred = np.indices(cm.shape)
        yt, yp = np.repeat(y.ravel(), cm.ravel()), np.repeat(pred.ravel(), cm.ravel())
        ci = bootstrap_macro_f1(yt, yp, n_bootstrap=5000, seed=42)
        assert abs(ci["estimate"] - m["macro_f1"]) < 1e-12
        ci["source"] = "Reconstructed true/predicted pairs from the Dec 22 saved confusion matrix; no new inference."
        m["macro_f1_bootstrap_95_ci"] = ci
        p.with_name("test_metrics_with_bootstrap.json").write_text(json.dumps(m, indent=2) + "\n")
        summary[model] = ci
        h = json.loads((ROOT / model / "history.json").read_text())
        ax.plot([r["epoch"] for r in h], [r["train_loss"] for r in h], "o-", color="#087f5b", label="Train")
        ax.plot([r["epoch"] for r in h], [r["val_loss"] for r in h], "s-", color="#e07a38", label="Validation")
        ax.set(title=name, xlabel="Epoch", ylabel="Cross-entropy loss", xticks=[1,2,3])
        ax.legend(frameon=False)
        f, a = plt.subplots(figsize=(10.5, 9))
        im = a.imshow(cm / cm.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap="YlGn")
        labels = [f"{i+1:02d}" for i in range(len(m["classes"]))]
        a.set(xticks=range(38), yticks=range(38), xticklabels=labels, yticklabels=labels,
              xlabel="Predicted class ID", ylabel="True class ID", title=f"{name} | preliminary row-normalized confusion matrix (N=608)")
        a.tick_params(axis="both", labelsize=7)
        f.colorbar(im, ax=a, label="Fraction of true class")
        save(f, model + "_confusion")
    fig.suptitle("Preliminary frozen-backbone training | 3 epochs", fontsize=14, fontweight="bold")
    save(fig, "loss_curves")
    (OUT / "class_key.txt").write_text("\n".join(f"{i+1:02d} {label}" for i,label in enumerate(m["classes"])) + "\n")
    (ROOT / "bootstrap_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    x=np.arange(3)
    for ax, (field, title, factor) in zip(axes, [
        ("macro_f1", "Held-out macro-F1 (%)", 100), ("median_ms", "CPU median latency (ms)\n30 images only", 1),
        ("size_bytes", "Serialized state (MB)", 1e-6)]):
        for j, (prefix, color, label) in enumerate([("fp32_", "#087f5b", "FP32"), ("dynamic_int8_", "#86b49d", "Dynamic INT8")]):
            vals=[float(rows[m][prefix+field])*factor for m in MODELS]
            bars=ax.bar(x+(j-.5)*.35, vals, width=.35, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x, ["MobileNetV3", "ResNet18", "EfficientNet"], rotation=20, ha="right")
        ax.set_ylim(0, max(ax.get_ylim()[1]*1.14, 105 if field=="macro_f1" else 0))
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Preliminary measured trade-offs | static INT8 not executed", fontsize=14, fontweight="bold")
    save(fig, "model_tradeoffs")

if __name__ == "__main__":
    main()
