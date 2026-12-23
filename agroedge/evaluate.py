import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from .data import ManifestDataset
from .models import build_model
from .metrics import bootstrap_macro_f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--bootstrap-resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive.")
    if args.bootstrap_resamples < 100:
        raise SystemExit("--bootstrap-resamples must be at least 100.")

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ds = ManifestDataset(Path(args.split) / "manifest.json", "test")
    if ds.classes != ck["classes"]:
        raise SystemExit("Checkpoint and test manifest class orders differ.")
    if not len(ds):
        raise SystemExit("Test split is empty.")
    model = build_model(ck["model_name"], len(ck["classes"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    ys, ps = [], []
    with torch.inference_mode():
        for x, y in loader:
            pred = model(x).argmax(1).tolist()
            ps.extend(pred)
            ys.extend(y.tolist())

    labels = list(range(len(ck["classes"])))
    report = classification_report(
        ys, ps, labels=labels, target_names=ck["classes"],
        zero_division=0, output_dict=True
    )
    ci = bootstrap_macro_f1(
        ys, ps, n_bootstrap=args.bootstrap_resamples, seed=args.seed
    )
    result = {
        "accuracy": accuracy_score(ys, ps),
        "macro_f1": f1_score(ys, ps, labels=labels, average="macro", zero_division=0),
        "macro_f1_bootstrap_95_ci": ci,
        "confusion_matrix": confusion_matrix(ys, ps, labels=labels).tolist(),
        "classification_report": report,
        "test_count": len(ys),
        "classes": ck["classes"],
        "bootstrap_warning": (
            "The interval resamples individual images, not plant/plot groups. "
            "It may understate uncertainty when observations are clustered."
        ),
        "seed": args.seed,
    }
    out = Path(args.checkpoint).parent / "test_metrics.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
