import json
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class ManifestDataset(Dataset):
    def __init__(self, manifest_path, split, image_size=224):
        obj = json.loads(open(manifest_path, encoding="utf-8").read())
        self.rows = obj["splits"][split]
        self.classes = obj["classes"]
        self.to_idx = {c:i for i,c in enumerate(self.classes)}
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406], [.229,.224,.225])
        ])
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows[idx]
        image = Image.open(row["path"]).convert("RGB")
        return self.transform(image), self.to_idx[row["label"]]
