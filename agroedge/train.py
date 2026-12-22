import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .data import ManifestDataset
from .models import build_model, SUPPORTED


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True)
    p.add_argument("--model", choices=SUPPORTED, required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise SystemExit("epochs, batch size, and learning rate must be positive.")
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = Path(args.split) / "manifest.json"
    train = ManifestDataset(manifest, "train", augment=True)
    val = ManifestDataset(manifest, "val", augment=False)
    if train.classes != val.classes:
        raise SystemExit("Train and validation class orders differ.")
    if not len(train) or not len(val):
        raise SystemExit("Train/validation split is empty.")
    tl = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    vl = DataLoader(val, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = build_model(args.model, len(train.classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    out = Path("artifacts") / args.model
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = correct = 0
        loss_sum = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            z = model(x)
            loss = loss_fn(z, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (z.argmax(1) == y).sum().item()
            total += len(y)
        model.eval()
        vloss = 0.0
        vn = vc = 0
        with torch.inference_mode():
            for x, y in vl:
                x, y = x.to(device), y.to(device)
                z = model(x)
                vloss += loss_fn(z, y).item() * len(y)
                vc += (z.argmax(1) == y).sum().item()
                vn += len(y)
        row = {"epoch": epoch, "train_loss": loss_sum / total,
               "train_accuracy": correct / total, "val_loss": vloss / vn,
               "val_accuracy": vc / vn}
        history.append(row)
        print(row)
        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save({"model_name": args.model, "state_dict": model.cpu().state_dict(),
                        "classes": train.classes, "seed": args.seed}, out / "best.pt")
            model.to(device)
    (out / "classes.json").write_text(json.dumps(train.classes, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "training_config.json").write_text(json.dumps({
        "model": args.model, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "seed": args.seed, "device": str(device),
        "training_augmentation": ["horizontal_flip", "vertical_flip", "rotation_15deg", "mild_color_jitter"],
        "validation_augmentation": False
    }, indent=2), encoding="utf-8")
    print("Best validation loss:", best)


if __name__ == "__main__":
    main()
