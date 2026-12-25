"""Pack the trained model for the web page: one 34 MB file that runs in a browser.

    python training/export.py

The page's model takes a 224x224 photo as plain bytes. Scaling the colours is
part of the model, so the page can't get it wrong. The large weight tables are
stored as 8-bit numbers, which makes the file a third of the size.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

import pets
from model import BreedNet

WEB_MODEL = pets.ROOT / "web" / "model"


class ForTheWeb(nn.Module):
    """Photo bytes in; a score and an evidence map for every breed out."""

    def __init__(self, model: BreedNet):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(pets.MEAN).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(pets.STD).view(1, 3, 1, 1) * 255)

    def forward(self, photo: torch.Tensor):
        x = photo.permute(0, 3, 1, 2).float()
        scores, maps = self.model.explain((x - self.mean) / self.std)
        # Evidence for a breed compared with the average breed.
        return scores, maps - maps.mean(1, keepdim=True)


def main() -> None:
    model = BreedNet()
    model.load_state_dict(torch.load(pets.MODELS / "breeds.pt", map_location="cpu", weights_only=True))
    page = ForTheWeb(model).eval()
    WEB_MODEL.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, pets.SIZE, pets.SIZE, 3, dtype=torch.uint8)
    with tempfile.TemporaryDirectory() as folder:
        full = Path(folder) / "full.onnx"
        torch.onnx.export(page, (example,), str(full), input_names=["photo"], output_names=["scores", "maps"], opset_version=17, dynamo=False)
        # The last layer is small and decides the answer, so it stays exact.
        last = [n.name for n in onnx.load(full).graph.node if n.op_type == "MatMul" and "features" not in n.name]
        quantize_dynamic(full, WEB_MODEL / "breeds.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"], per_channel=True, nodes_to_exclude=last)
    names, cats = pets.breeds()
    test = json.loads((pets.RESULTS / "test.json").read_text())
    before = json.loads((pets.RESULTS / "first_version.json").read_text())["per_breed"]
    (WEB_MODEL / "breeds.json").write_text(
        json.dumps(
            {
                "temperature": test["temperature"],
                "limit": test["not_sure_below"],
                "breeds": [{"name": n, "cat": c, "right": test["per_breed"][n], "before": before[n]} for n, c in zip(names, cats)],
            }
        )
    )
    print(f"{(WEB_MODEL / 'breeds.onnx').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
