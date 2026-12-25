"""Fine-tune the breed model. Takes about 6 minutes on a laptop RTX 3050 (4 GB).

    python training/train.py
"""

from __future__ import annotations

import json
import math
import time

import torch
from torch import nn

import pets
from model import BreedNet

EPOCHS = 12
PIECES = 2  # each step of 32 photos is done in two halves, to fit in 4 GB
RATE = 1e-4  # for the pretrained part; the new last layer learns 10 times faster


@torch.no_grad()
def scores_for(model: nn.Module, batches, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    scores, labels = [], []
    for x, y in batches:
        scores.append(model(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
    return torch.cat(scores), torch.cat(labels)


def main() -> None:
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pets.download()
    parts = pets.split()
    train, val = pets.loader(*parts["train"], training=True), pets.loader(*parts["val"])

    model = BreedNet(pretrained=True).to(device, memory_format=torch.channels_last)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.995))
    new = list(model.head.parameters())
    old = [p for name, p in model.named_parameters() if not name.startswith("head")]
    optimiser = torch.optim.AdamW([{"params": old, "lr": RATE}, {"params": new, "lr": RATE * 10}], weight_decay=0.05)
    per_epoch = len(train) // PIECES
    steps, warm_up = EPOCHS * per_epoch, per_epoch
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser,
        lambda s: min((s + 1) / warm_up, 0.5 * (1 + math.cos(math.pi * max(0, s - warm_up) / (steps - warm_up)))),
    )
    loss_of = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(device)
    log = []
    for epoch in range(1, EPOCHS + 1):
        start, total = time.time(), 0.0
        model.train()
        for i, (x, y) in enumerate(train, 1):
            x, y = x.to(device, non_blocking=True, memory_format=torch.channels_last), y.to(device, non_blocking=True)
            with torch.autocast(device, torch.float16 if device == "cuda" else torch.bfloat16):
                loss = loss_of(model(x), y)
            scaler.scale(loss / PIECES).backward()
            total += loss.item()
            if i % PIECES:
                continue
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
            optimiser.zero_grad()
            schedule.step()
            average.update_parameters(model)
        scores, labels = scores_for(average.module, val, device)
        right = (scores.argmax(1) == labels).float().mean().item()
        log.append({"epoch": epoch, "training_loss": round(total / len(train), 4), "validation_accuracy": round(right, 4)})
        print(f"Epoch {epoch}: loss {log[-1]['training_loss']:.3f}, validation {right:.1%}, {time.time() - start:.0f} s", flush=True)

    # The averaged weights from the last epoch are kept. Picking the best epoch
    # instead would make the validation score look better than it is.
    pets.MODELS.mkdir(exist_ok=True)
    pets.RESULTS.mkdir(exist_ok=True)
    torch.save(average.module.state_dict(), pets.MODELS / "breeds.pt")
    (pets.RESULTS / "training.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
