import argparse, json, random
from pathlib import Path
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def split_counts(n, train_fraction=0.70, val_fraction=0.15):
    """Return non-empty train/validation/test counts for a class."""
    if n < 3:
        raise ValueError("Each class needs at least 3 valid images for train/val/test.")
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1 or train_fraction + val_fraction >= 1:
        raise ValueError("train and val fractions must be positive and sum to less than 1.")
    n_train = max(1, int(n * train_fraction))
    n_val = max(1, int(n * val_fraction))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1
    return n_train, n_val, n - n_train - n_val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train", type=float, default=.70)
    p.add_argument("--val", type=float, default=.15)
    args = p.parse_args()
    try:
        split_counts(3, args.train, args.val)
    except ValueError as exc:
        raise SystemExit(str(exc))
    source, out = Path(args.input), Path(args.output)
    if not source.is_dir():
        raise SystemExit(f"Input directory does not exist: {source}")
    rng = random.Random(args.seed)
    classes = sorted(x.name for x in source.iterdir() if x.is_dir())
    if len(classes) < 2:
        raise SystemExit("Expected at least two class folders inside input directory.")
    manifest = {"seed": args.seed, "classes": classes, "splits": {"train": [], "val": [], "test": []}}
    for label in classes:
        paths = [x for x in (source / label).rglob("*") if x.suffix.lower() in EXTS]
        valid = []
        for f in paths:
            try:
                with Image.open(f) as im:
                    im.verify()
                valid.append(str(f.resolve()))
            except Exception:
                print("Skipping unreadable image:", f)
        if len(valid) < 3:
            raise SystemExit(
                f"Class '{label}' has only {len(valid)} valid images; at least 3 are required."
            )
        rng.shuffle(valid)
        n_train, n_val, _ = split_counts(len(valid), args.train, args.val)
        boundaries = (n_train, n_train + n_val)
        for split, subset in (
            ("train", valid[:boundaries[0]]),
            ("val", valid[boundaries[0]:boundaries[1]]),
            ("test", valid[boundaries[1]:]),
        ):
            manifest["splits"][split].extend(
                {"path": path, "label": label} for path in subset
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Wrote", out / "manifest.json")
    for split, rows in manifest["splits"].items():
        print(split, len(rows))


if __name__ == "__main__":
    main()
