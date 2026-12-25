"""Check that the small browser model still agrees with the full one, on every test photo.

    python training/check_export.py      (about 2 minutes)
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import onnxruntime as ort
from PIL import Image

import pets


def main() -> None:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(pets.ROOT / "web/model/breeds.onnx", options, providers=["CPUExecutionProvider"])
    saved = np.load(pets.MODELS / "test_scores.npz")

    def run(name):
        photo = np.asarray(pets.photo(str(name)).resize((pets.SIZE, pets.SIZE), Image.BILINEAR))
        scores, maps = session.run(None, {"photo": photo[None]})
        return scores[0], maps[0]

    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(run, saved["names"]))
    scores = np.stack([a[0] for a in answers])
    guess, full, labels = scores.argmax(1), saved["scores"].argmax(1), saved["labels"]
    report = {
        "accuracy": round(float((guess == labels).mean()), 4),
        "full_model_accuracy": round(float((full == labels).mean()), 4),
        "same_answer_as_full_model": round(float((guess == full).mean()), 4),
    }
    (pets.RESULTS / "browser_model.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
