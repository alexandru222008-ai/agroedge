"""CPU inference helpers for AgroEdge checkpoints."""
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from .models import build_model

IMAGE_SIZE = 224
_PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def load_checkpoint(checkpoint_path):
    """Load a locally-created AgroEdge checkpoint and return (model, classes)."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    # Checkpoints must come from a trusted local training run. PyTorch checkpoints
    # can contain pickled objects; never load files from an untrusted source.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    required = {"model_name", "state_dict", "classes"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {sorted(missing)}")
    classes = checkpoint["classes"]
    if not isinstance(classes, list) or len(classes) < 2 or not all(isinstance(x, str) for x in classes):
        raise ValueError("Checkpoint classes must be a list of at least two class names.")
    model = build_model(checkpoint["model_name"], len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, classes

@torch.inference_mode()
def predict_image(model, classes, image, top_k=3):
    """Return the top class scores. Scores are not calibrated probabilities."""
    if not hasattr(image, "convert"):
        raise TypeError("image must be a PIL image.")
    if len(classes) < 2:
        raise ValueError("At least two classes are required.")
    tensor = _PREPROCESS(image.convert("RGB")).unsqueeze(0)
    scores = torch.softmax(model(tensor), dim=1)[0]
    count = min(max(1, int(top_k)), len(classes))
    values, indices = torch.topk(scores, count)
    return [{"label": classes[i], "score": float(v)} for v, i in zip(values.tolist(), indices.tolist())]
