"""Manifest-backed datasets with training-only augmentation."""
import json
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ManifestDataset(Dataset):
    def __init__(self, manifest_path, split, image_size=224, augment=False):
        with open(manifest_path, encoding="utf-8") as f:
            obj = json.load(f)
        if split not in obj.get("splits", {}):
            raise ValueError(f"Unknown split '{split}'.")
        self.rows = obj["splits"][split]
        self.classes = obj["classes"]
        self.to_idx = {c: i for i, c in enumerate(self.classes)}
        steps = [transforms.Resize((image_size, image_size))]
        if augment:
            if split != "train":
                raise ValueError("Augmentation is permitted only for the training split.")
            steps.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.15),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10, hue=0.02),
            ])
        steps.extend([
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])
        ])
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(row["path"]) as source:
            image = source.convert("RGB")
        if row["label"] not in self.to_idx:
            raise ValueError(f"Unknown class label in manifest: {row['label']}")
        return self.transform(image), self.to_idx[row["label"]]
