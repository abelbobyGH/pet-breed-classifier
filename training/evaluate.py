"""Test the trained model on the 3,669 test photos, which it never saw in training.

    python training/evaluate.py

Anything that is chosen (temperature, "not sure" limit) is chosen on the
validation photos, and only then measured on the test photos.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image

import pets
from model import BreedNet

GRID = 7
WANTED = 0.98  # when the model does name a breed, it should be right this often


@torch.no_grad()
def run(model, names, labels, device):
    """Scores for every photo, and the evidence map for the breed it chose."""
    scores, maps = [], []
    for x, _ in pets.loader(names, labels):
        with torch.autocast(device, enabled=device == "cuda"):
            s, m = model.explain(x.to(device))
        # Evidence for this breed compared with the average breed.
        m = m.float() - m.float().mean(1, keepdim=True)
        s = s.float()
        maps.append(m[torch.arange(len(s)), s.argmax(1)].cpu().numpy())
        scores.append(s.cpu().numpy())
    return np.concatenate(scores), np.concatenate(maps)


def softmax(scores, temperature=1.0):
    z = scores / temperature
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def fit_temperature(scores, labels) -> float:
    """The number to divide scores by so that confidence matches how often it is right."""
    options = np.linspace(0.3, 2.5, 221)
    loss = [-np.log(softmax(scores, t)[np.arange(len(labels)), labels] + 1e-12).mean() for t in options]
    return float(options[int(np.argmin(loss))])


def calibration_error(sure, right) -> float:
    """Average gap between how sure the model is and how often it is right."""
    group = np.minimum((sure * 10).astype(int), 9)
    return float(sum(abs(sure[group == g].mean() - right[group == g].mean()) * (group == g).mean() for g in np.unique(group)))


def lowest_safe_limit(sure, right) -> float:
    """The lowest confidence at which the answers above it are right often enough."""
    order = np.argsort(-sure)
    good = np.cumsum(right[order]) / np.arange(1, len(order) + 1) >= WANTED
    return float(sure[order][np.flatnonzero(good)[-1]])


def on_the_animal(names, maps) -> dict:
    """Uses the dataset's hand-drawn outlines, which the model never sees."""
    share, area, hottest = [], [], []
    for name, m in zip(names, maps):
        outline = np.array(Image.open(pets.DATA / "oxford-iiit-pet" / "annotations" / "trimaps" / f"{name}.png"))
        animal = Image.fromarray((outline != 2).astype(np.uint8) * 255).resize((GRID, GRID), Image.BOX)
        animal = np.asarray(animal) / 255
        warm = np.maximum(m, 0)
        share.append((warm * animal).sum() / warm.sum())
        area.append(animal.mean())
        hottest.append(animal.flat[m.argmax()] > 0.5)
    return {
        "evidence_on_animal": round(float(np.mean(share)), 3),
        "photo_covered_by_animal": round(float(np.mean(area)), 3),
        "strongest_square_on_animal": round(float(np.mean(hottest)), 3),
    }


@torch.no_grad()
def cover_test(model, names, labels, maps, device, squares=10) -> dict:
    """Hide 10 of the 49 squares. Hiding the ones the map calls important should hurt more."""
    chooser = np.random.default_rng(0)
    right = {"important": 0, "random": 0}
    start = 0
    for x, y in pets.loader(names, labels):
        for kind in right:
            hidden = torch.ones(len(x), 1, GRID, GRID)
            for i in range(len(x)):
                flat = maps[start + i].ravel()
                pick = np.argsort(-flat)[:squares] if kind == "important" else chooser.permutation(GRID * GRID)[:squares]
                hidden[i, 0].view(-1)[torch.as_tensor(pick.copy())] = 0
            covered = x * torch.nn.functional.interpolate(hidden, size=pets.SIZE, mode="nearest")
            with torch.autocast(device, enabled=device == "cuda"):
                right[kind] += int((model(covered.to(device)).argmax(1).cpu() == y).sum())
        start += len(x)
    return {f"accuracy_hiding_{k}_squares": round(v / len(names), 3) for k, v in right.items()}


def fingerprint(name: str) -> np.ndarray:
    """A tiny grey copy of the photo, for spotting the same picture twice."""
    small = np.asarray(pets.photo(name).convert("L").resize((17, 16), Image.BOX), dtype=int)
    return np.packbits(small[:, 1:] > small[:, :-1])


def repeated_photos(train, test) -> list[int]:
    """Test photos that are nearly identical to a training photo."""
    known = np.stack([fingerprint(n) for n in train])
    ones = np.array([bin(i).count("1") for i in range(256)])
    return [i for i, n in enumerate(test) if ones[known ^ fingerprint(n)].sum(1).min() <= 12]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BreedNet()
    model.load_state_dict(torch.load(pets.MODELS / "breeds.pt", weights_only=True))
    model.eval().to(device)
    breeds, cat = pets.breeds()
    cat = np.array(cat)
    parts = pets.split()

    val_scores, _ = run(model, *parts["val"], device)
    val_labels = parts["val"][1]
    temperature = fit_temperature(val_scores, val_labels)
    val_sure = softmax(val_scores, temperature)
    limit = lowest_safe_limit(val_sure.max(1), val_sure.argmax(1) == val_labels)

    names, labels = parts["test"]
    scores, maps = run(model, names, labels, device)
    chance = softmax(scores, temperature)
    guess, sure = chance.argmax(1), chance.max(1)
    right = guess == labels
    named = sure >= limit

    per_breed = {b: round(float(right[labels == i].mean()), 3) for i, b in enumerate(breeds)}
    mixed = np.zeros((37, 37), int)
    np.add.at(mixed, (labels, guess), 1)
    np.savetxt(pets.RESULTS / "confusion_matrix.csv", mixed, fmt="%d", delimiter=",", header=",".join(breeds), comments="")
    np.fill_diagonal(mixed, 0)
    worst = [(breeds[i], breeds[j], int(mixed[i, j])) for i, j in zip(*np.unravel_index(np.argsort(-mixed, None)[:8], mixed.shape))]
    repeats = repeated_photos(parts["train"][0], names)
    fresh = np.ones(len(names), bool)
    fresh[repeats] = False

    report = {
        "test_photos": len(names),
        "accuracy": round(float(right.mean()), 4),
        "accuracy_cats": round(float(right[cat[labels]].mean()), 4),
        "accuracy_dogs": round(float(right[~cat[labels]].mean()), 4),
        "right_in_top_3": round(float((np.argsort(-chance, 1)[:, :3] == labels[:, None]).any(1).mean()), 4),
        "cat_or_dog_right": round(float((cat[guess] == cat[labels]).mean()), 4),
        "validation_accuracy": round(float((val_scores.argmax(1) == val_labels).mean()), 4),
        "test_photos_also_in_training": len(repeats),
        "accuracy_without_them": round(float(right[fresh].mean()), 4),
        "temperature": round(temperature, 3),
        "confidence_gap_before": round(calibration_error(softmax(scores).max(1), right), 4),
        "confidence_gap_after": round(calibration_error(sure, right), 4),
        "not_sure_below": round(limit, 3),
        "breed_named": round(float(named.mean()), 4),
        "accuracy_when_named": round(float(right[named].mean()), 4),
        **on_the_animal(names, maps),
        **cover_test(model, names, labels, maps, device),
        "per_breed": dict(sorted(per_breed.items(), key=lambda kv: kv[1])),
        "most_common_mistakes": [{"breed": a, "called": b, "photos": c} for a, b, c in worst],
    }
    (pets.RESULTS / "test.json").write_text(json.dumps(report, indent=1))
    np.savez_compressed(pets.MODELS / "test_scores.npz", names=np.array(names), labels=labels, scores=scores.astype(np.float32), maps=maps.astype(np.float32))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
