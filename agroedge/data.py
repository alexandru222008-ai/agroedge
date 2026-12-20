import json
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ManifestDataset(Dataset):
    def __init__(self, manifest_path, split, image_size=224):
        with open(manifest_path, encoding="utf-8") as f:
            obj = json.load(f)
        if split not in obj.get("splits", {}):
            raise ValueError(f"Unknown split '{split}'.")
        self.rows = obj["splits"][split]
        self.classes = obj["classes"]
        self.to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(row["path"]) as source:
            image = source.convert("RGB")
        if row["label"] not in self.to_idx:
            raise ValueError(f"Unknown class label in manifest: {row['label']}")
        return self.transform(image), self.to_idx[row["label"]]
