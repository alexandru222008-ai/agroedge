import argparse, json, random
from pathlib import Path
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train", type=float, default=.70)
    p.add_argument("--val", type=float, default=.15)
    args = p.parse_args()
    if not 0 < args.train < 1 or not 0 < args.val < 1 or args.train + args.val >= 1:
        raise SystemExit("train and val fractions must be positive and sum to less than 1")
    source, out = Path(args.input), Path(args.output)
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
                with Image.open(f) as im: im.verify()
                valid.append(str(f.resolve()))
            except Exception:
                print("Skipping unreadable image:", f)
        rng.shuffle(valid)
        n = len(valid)
        if n < 10:
            print(f"WARNING: class {label} has only {n} valid images.")
        a, b = int(n * args.train), int(n * (args.train + args.val))
        for split, subset in (("train", valid[:a]), ("val", valid[a:b]), ("test", valid[b:])):
            manifest["splits"][split].extend({"path": s, "label": label} for s in subset)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Wrote", out / "manifest.json")
    for split, rows in manifest["splits"].items():
        print(split, len(rows))
if __name__ == "__main__": main()
