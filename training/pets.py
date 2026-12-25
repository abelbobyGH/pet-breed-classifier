"""The Oxford-IIIT Pet photos: where they are, how they are split and prepared."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SIZE = 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # what ImageNet models expect


def download() -> None:
    """Get the photos (about 800 MB) unless they are already in data/."""
    if not (DATA / "oxford-iiit-pet" / "images").exists():
        from torchvision.datasets import OxfordIIITPet

        OxfordIIITPet(DATA, download=True)


def read_list(name: str) -> tuple[list[str], np.ndarray]:
    """Photo names and breed numbers (0 to 36) from the dataset's own lists."""
    lines = (DATA / "oxford-iiit-pet" / "annotations" / f"{name}.txt").read_text().split("\n")
    rows = [line.split() for line in lines if line.strip()]
    return [r[0] for r in rows], np.array([int(r[1]) - 1 for r in rows])


def breeds() -> tuple[list[str], list[bool]]:
    """Readable breed names in number order, and whether each one is a cat."""
    names, labels = read_list("trainval")
    first = {int(label): name for name, label in reversed(list(zip(names, labels)))}
    files = [first[i].rsplit("_", 1)[0] for i in range(37)]
    # The dataset starts cat file names with a capital letter and dogs with a small one.
    readable = [f.replace("_", " ").title().replace("Shorthaired", "Shorthaired Pointer") for f in files]
    return readable, [f[0].isupper() for f in files]


def split() -> dict[str, tuple[list[str], np.ndarray]]:
    """The official test photos, and the rest divided into 85% train and 15% validation.

    The division is fixed and takes the same share of every breed, so a
    validation photo is never trained on.
    """
    names, labels = read_list("trainval")
    order = np.random.default_rng(0).permutation(len(names))
    held_out = set()
    for breed in range(37):
        mine = [i for i in order if labels[i] == breed]
        held_out.update(mine[: round(len(mine) * 0.15)])
    train = [i for i in range(len(names)) if i not in held_out]
    val = sorted(held_out)
    return {
        "train": ([names[i] for i in train], labels[train]),
        "val": ([names[i] for i in val], labels[val]),
        "test": read_list("test"),
    }


def photo(name: str) -> Image.Image:
    return Image.open(DATA / "oxford-iiit-pet" / "images" / f"{name}.jpg").convert("RGB")


# The whole photo is squeezed into a square, so nothing is cut off and the
# heatmap covers the full picture. The web page does exactly the same.
to_input = v2.Compose(
    [
        v2.Resize((SIZE, SIZE), antialias=True),
        v2.PILToTensor(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ]
)

to_training_input = v2.Compose(
    [
        v2.RandomResizedCrop(SIZE, scale=(0.4, 1.0), ratio=(0.6, 1.67), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.TrivialAugmentWide(),
        v2.PILToTensor(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
        v2.RandomErasing(0.2),
    ]
)


class Photos(torch.utils.data.Dataset):
    def __init__(self, names, labels, transform=to_input):
        self.names, self.labels, self.transform = names, labels, transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.transform(photo(self.names[i])), int(self.labels[i])


def loader(names, labels, training=False, batch=64):
    return torch.utils.data.DataLoader(
        Photos(names, labels, to_training_input if training else to_input),
        batch_size=16 if training else batch,
        shuffle=training,
        drop_last=training,
        num_workers=6,
        pin_memory=True,
        persistent_workers=training,
    )
