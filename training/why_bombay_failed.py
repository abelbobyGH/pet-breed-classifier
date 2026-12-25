"""Find out why the first version of this project never recognised a Bombay cat.

The first version was a MobileNetV2 trained in Keras. This keeps everything in
that network except its last layer, and trains new last layers on top:

    1. on all the training photos
    2. on the same photos with every Bombay left out

If the network couldn't see what makes a Bombay, (1) would fail too.

    pip install tensorflow
    python training/why_bombay_failed.py path/to/oxford_iiit_pet_classifier.keras
"""

from __future__ import annotations

import json
import sys

import numpy as np
import tensorflow as tf
import torch
from PIL import Image
from torch import nn

import pets


def features(model, names) -> np.ndarray:
    """What the network passes to its last layer, for every photo."""
    body = tf.keras.Model(model.input, model.get_layer("global_avg_pool").output)

    def prepared(name):
        photo = np.asarray(pets.photo(name).resize((224, 224), Image.BILINEAR), np.float32)
        return photo / 127.5 - 1

    parts = []
    for i in range(0, len(names), 64):
        parts.append(body.predict_on_batch(np.stack([prepared(n) for n in names[i : i + 64]])))
    return np.concatenate(parts)


def new_last_layer(x, y, epochs=5) -> nn.Linear:
    torch.manual_seed(0)
    layer = nn.Linear(x.shape[1], 37)
    optimiser = torch.optim.Adam(layer.parameters(), 1e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(32):
            optimiser.zero_grad()
            nn.functional.cross_entropy(layer(nn.functional.dropout(x[batch], 0.2)), y[batch]).backward()
            optimiser.step()
    return layer


def main() -> None:
    model = tf.keras.models.load_model(sys.argv[1])
    bombay = pets.breeds()[0].index("Bombay")
    parts = pets.split()
    (x, y), (test_x, test_y) = [
        (torch.tensor(features(model, names)), torch.tensor(labels)) for names, labels in (parts["train"], parts["test"])
    ]

    def score(guess) -> dict:
        right = guess == test_y
        return {"accuracy": round(right.float().mean().item(), 3), "bombay_found": round(right[test_y == bombay].float().mean().item(), 3)}

    weights, bias = (torch.tensor(w) for w in model.layers[-1].get_weights())
    others = y != bombay
    report = {
        "first_version": score((test_x @ weights + bias).argmax(1)),
        "new_last_layer": score(new_last_layer(x, y)(test_x).argmax(1)),
        "new_last_layer_trained_without_any_bombay": score(new_last_layer(x[others], y[others])(test_x).argmax(1)),
    }
    (pets.RESULTS / "why_bombay_failed.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
