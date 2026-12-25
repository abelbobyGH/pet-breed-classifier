import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))

import evaluate
import pets
from model import BreedNet

needs_photos = pytest.mark.skipif(not (pets.DATA / "oxford-iiit-pet").exists(), reason="the photos are not downloaded")


def test_the_evidence_adds_up_to_the_score():
    """The page says the map shows where a score came from, so the squares must sum to it."""
    torch.manual_seed(0)
    model = BreedNet().eval()
    nn_head = model.head
    torch.nn.init.normal_(nn_head.weight)  # an untrained layer is close to 0, which would hide a mistake
    photo = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        plain = model(photo)
        explained, maps = model.explain(photo)
        constant = nn_head.weight @ model.norm.bias + nn_head.bias
    assert torch.allclose(plain, explained, atol=1e-3)
    assert torch.allclose(maps.sum((2, 3)) + constant, plain, atol=1e-3)


@needs_photos
def test_no_photo_is_in_two_parts():
    parts = {name: set(files) for name, (files, _) in pets.split().items()}
    assert not parts["train"] & parts["val"]
    assert not parts["train"] & parts["test"]
    assert not parts["val"] & parts["test"]


@needs_photos
def test_every_breed_is_in_every_part():
    # The first version of this project behaved as if it had never seen a Bombay.
    for files, labels in pets.split().values():
        assert len(np.unique(labels)) == 37
        assert np.bincount(labels).min() >= 10


def test_the_safe_limit_keeps_answers_right_often_enough():
    sure = np.array([0.99, 0.95, 0.9, 0.6, 0.5])
    right = np.array([1, 1, 1, 0, 1])
    assert evaluate.lowest_safe_limit(sure, right) == 0.9


def test_temperature_fixes_an_underconfident_model():
    labels = np.arange(100) % 4
    scores = np.eye(4)[labels] * 1.0  # always right, but barely ahead
    assert evaluate.fit_temperature(scores, labels) < 0.5


def test_the_page_model_gives_the_answers_saved_for_the_samples():
    ort = pytest.importorskip("onnxruntime")
    from PIL import Image

    session = ort.InferenceSession(ROOT / "web/model/breeds.onnx", providers=["CPUExecutionProvider"])
    breeds = json.loads((ROOT / "web/model/breeds.json").read_text())["breeds"]
    samples = json.loads((ROOT / "web/model/samples.json").read_text())
    assert len(breeds) == 37 and len(samples) == 8
    for sample in samples:
        photo = Image.open(ROOT / "web/samples" / sample["file"]).convert("RGB").resize((224, 224), Image.BILINEAR)
        scores = session.run(["scores"], {"photo": np.asarray(photo)[None]})[0][0]
        assert scores.argmax() == np.argmax(sample["scores"]), sample["file"]
