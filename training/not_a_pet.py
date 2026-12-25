"""What does the model say about photos with no cat or dog in them?

Shows it 600 photos of flowers and counts how often it says "not sure" instead
of naming a breed. The page uses the same limit.

    python training/not_a_pet.py
"""

from __future__ import annotations

import json
import random
import tarfile
import urllib.request

import numpy as np
import torch
from PIL import Image

import pets
from evaluate import softmax
from model import BreedNet

SOURCE = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"


class Files(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return pets.to_input(Image.open(self.files[i]).convert("RGB"))


@torch.no_grad()
def main() -> None:
    folder = pets.DATA / "flower_photos"
    if not folder.exists():
        archive, _ = urllib.request.urlretrieve(SOURCE)
        with tarfile.open(archive) as tar:
            tar.extractall(pets.DATA, filter="data")
    files = sorted(str(f) for f in folder.glob("*/*.jpg"))
    files = random.Random(0).sample(files, 600)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BreedNet()
    model.load_state_dict(torch.load(pets.MODELS / "breeds.pt", weights_only=True))
    model.eval().to(device)
    test = json.loads((pets.RESULTS / "test.json").read_text())
    batches = torch.utils.data.DataLoader(Files(files), batch_size=32, num_workers=2)
    sure = np.concatenate([softmax(model(x.to(device)).cpu().numpy(), test["temperature"]).max(1) for x in batches])
    report = {"flower_photos": len(files), "said_not_sure": round(float((sure < test["not_sure_below"]).mean()), 3)}
    (pets.RESULTS / "not_a_pet.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
