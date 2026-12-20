from PIL import Image
import torch
from agroedge.inference import predict_image

class FixedModel(torch.nn.Module):
    def forward(self, x):
        return torch.tensor([[0.1, 2.0, 0.5]], dtype=torch.float32)

def test_predict_image_returns_sorted_known_classes():
    image = Image.new("RGB", (32, 32), color="green")
    result = predict_image(FixedModel(), ["healthy", "class_a", "class_b"], image, top_k=2)
    assert [row["label"] for row in result] == ["class_a", "class_b"]
    assert result[0]["score"] > result[1]["score"]
    assert all(0.0 <= row["score"] <= 1.0 for row in result)

def test_predict_image_limits_top_k_to_class_count():
    image = Image.new("RGB", (32, 32), color="green")
    result = predict_image(FixedModel(), ["healthy", "class_a", "class_b"], image, top_k=10)
    assert len(result) == 3
