"""Prepare the page's sample photos, with their answers worked out in advance.

The page can then show them at once, without downloading the model first. None
of them was used in training.

    python training/samples.py
"""

from __future__ import annotations

import json

import numpy as np
import onnxruntime as ort
from PIL import Image

import pets

PETS = ["Bengal_31", "keeshond_20", "Bombay_30", "Sphynx_21", "samoyed_19", "Ragdoll_35", "american_pit_bull_terrier_42"]
FLOWER = "sunflowers/5923085671_f81dd1cf6f"


def main() -> None:
    session = ort.InferenceSession(pets.ROOT / "web/model/breeds.onnx", providers=["CPUExecutionProvider"])
    names, _ = pets.breeds()
    tests, labels = pets.read_list("test")
    out = pets.ROOT / "web" / "samples"
    out.mkdir(exist_ok=True)
    rows = []
    for item in [*PETS, FLOWER]:
        flower = item == FLOWER
        photo = Image.open(pets.DATA / "flower_photos" / f"{item}.jpg").convert("RGB") if flower else pets.photo(item)
        file = item.split("/")[-1].lower() + ".jpg"
        photo.save(out / file, quality=88, optimize=True)
        scores, maps = session.run(None, {"photo": np.asarray(photo.resize((pets.SIZE, pets.SIZE), Image.BILINEAR))[None]})
        best = np.argsort(-scores[0])[:3]
        rows.append(
            {
                "file": file,
                "size": photo.size,
                "breed": None if flower else names[labels[tests.index(item)]],
                "scores": [round(float(s), 3) for s in scores[0]],
                "maps": {int(i): [round(float(v), 3) for v in maps[0, i].ravel()] for i in best},
            }
        )
        print(rows[-1]["breed"], "->", names[best[0]])
    (pets.ROOT / "web/model/samples.json").write_text(json.dumps(rows, separators=(",", ":")))


if __name__ == "__main__":
    main()
