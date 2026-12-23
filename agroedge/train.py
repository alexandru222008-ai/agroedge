import argparse, json, random, time, os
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
    p.add_argument("--output-dir", default="artifacts")
    p.add_argument("--workers", type=int, default=None, help="DataLoader workers; defaults to 2 on CUDA and 0 on CPU")
    p.add_argument("--no-amp", action="store_true", help="Disable GPU mixed-precision training")
    p.add_argument("--resume", action="store_true", help="Resume from last complete epoch in output directory")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise SystemExit("epochs, batch size, and learning rate must be positive.")
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == "cuda"
    workers = args.workers if args.workers is not None else min(2, os.cpu_count() or 1) if cuda else 0
    if workers < 0:
        raise SystemExit("workers must be nonnegative")
    use_amp = cuda and not args.no_amp
    # Tensor Cores on CUDA and overlapped CPU image decoding, with a fixed full split.
    loader_options = dict(num_workers=workers, pin_memory=cuda, persistent_workers=workers > 0)
    print(f"Device={device}, workers={workers}, AMP={use_amp}, batch size={args.batch_size}", flush=True)
    manifest = Path(args.split) / "manifest.json"
    train = ManifestDataset(manifest, "train", augment=True)
    val = ManifestDataset(manifest, "val", augment=False)
    if train.classes != val.classes:
        raise SystemExit("Train and validation class orders differ.")
    if not len(train) or not len(val):
        raise SystemExit("Train/validation split is empty.")
    tl = DataLoader(train, batch_size=args.batch_size, shuffle=True, **loader_options)
    vl = DataLoader(val, batch_size=args.batch_size, shuffle=False, **loader_options)
    model = build_model(args.model, len(train.classes)).to(device)
    if cuda:
        model = model.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
    # cuda.amp.GradScaler is also compatible with PyTorch 2.2.
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    out = Path(args.output_dir) / args.model
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    start_epoch = 1
    config = {"model": args.model, "seed": args.seed, "batch_size": args.batch_size,
              "learning_rate": args.lr, "classes": train.classes,
              "amp": use_amp, "workers": workers, "channels_last": cuda,
              "manifest_sha256": __import__("hashlib").sha256(manifest.read_bytes()).hexdigest()}
    resume_path = out / "last_training_state.pt"
    if args.resume and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        if state["config"] != config:
            raise SystemExit("Resume configuration/dataset differs; use a new output directory.")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        best, history = state["best"], state["history"]
        start_epoch = state["epoch"] + 1
        print("Resuming at epoch", start_epoch, flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_start = time.monotonic()
        total = 0
        correct = torch.zeros((), device=device, dtype=torch.int64)
        loss_sum = torch.zeros((), device=device)
        for step, (x, y) in enumerate(tl, 1):
            x = x.to(device, non_blocking=cuda)
            if cuda:
                x = x.contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=cuda)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                z = model(x)
                loss = loss_fn(z, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            # Retain counters on the device to avoid synchronizing CUDA every batch.
            loss_sum += loss.detach() * len(y)
            correct += (z.detach().argmax(1) == y).sum()
            total += len(y)
            if step % 200 == 0 or step == len(tl):
                print(f"epoch {epoch}/{args.epochs} step {step}/{len(tl)} "
                      f"elapsed {time.monotonic()-epoch_start:.1f}s", flush=True)
        model.eval()
        vloss = torch.zeros((), device=device)
        vc = torch.zeros((), device=device, dtype=torch.int64)
        vn = 0
        with torch.inference_mode():
            for x, y in vl:
                x = x.to(device, non_blocking=cuda)
                if cuda:
                    x = x.contiguous(memory_format=torch.channels_last)
                y = y.to(device, non_blocking=cuda)
                # Validation uses FP32 to preserve the original validation metric protocol.
                z = model(x)
                vloss += loss_fn(z, y) * len(y)
                vc += (z.argmax(1) == y).sum()
                vn += len(y)
        row = {"epoch": epoch, "train_loss": loss_sum.item() / total,
               "train_accuracy": correct.item() / total, "val_loss": vloss.item() / vn,
               "val_accuracy": vc.item() / vn, "epoch_seconds": time.monotonic()-epoch_start}
        history.append(row)
        print(row)
        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save({"model_name": args.model, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "classes": train.classes, "seed": args.seed}, out / "best.pt")
        # Save after each completed epoch; atomic replacement avoids a truncated resume checkpoint.
        temp = out / "last_training_state.tmp"
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "best": best, "history": history, "config": config, "scaler": scaler.state_dict()}, temp)
        temp.replace(resume_path)
        (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "classes.json").write_text(json.dumps(train.classes, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "training_config.json").write_text(json.dumps({
        "model": args.model, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "seed": args.seed, "device": str(device),
        "training_precision": "CUDA AMP float16" if use_amp else "FP32",
        "validation_precision": "FP32", "num_workers": workers, "pin_memory": cuda,
        "channels_last": cuda, "cudnn_benchmark": cuda,
        "note": "CUDA kernel selection can be nondeterministic despite the recorded seed.",
        "training_augmentation": ["horizontal_flip", "vertical_flip", "rotation_15deg", "mild_color_jitter"],
        "validation_augmentation": False
    }, indent=2), encoding="utf-8")
    print("Best validation loss:", best)


if __name__ == "__main__":
    main()

