"""ConvNeXt-Tiny with a 37-breed last layer that can show its evidence."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import convnext_tiny


class BreedNet(nn.Module):
    """Gives a score per breed and, for each breed, a 7x7 map of where the score came from.

    The last steps of this network are an average over the 7x7 grid, a
    normalisation and one linear layer. That lets each score be divided exactly
    between the 49 squares: a breed's map adds up to its score (less a constant).
    Nothing is estimated, unlike Grad-CAM on most networks.
    """

    def __init__(self, pretrained: bool = False):
        super().__init__()
        net = convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None, stochastic_depth_prob=0.1)
        self.features = net.features
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.norm.load_state_dict(net.classifier[0].state_dict())
        self.head = nn.Linear(768, 37)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.features(x).mean((2, 3))))

    def explain(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores (n, 37) and evidence maps (n, 37, 7, 7)."""
        grid = self.features(x)
        average = grid.mean((2, 3))
        centre = average.mean(1, keepdim=True)
        spread = ((average - centre) ** 2).mean(1, keepdim=True).add(self.norm.eps).sqrt()
        squares = grid.flatten(2).transpose(1, 2)  # n, 49, 768
        scaled = (squares - centre[:, None]) / spread[:, None]
        maps = (scaled * self.norm.weight) @ self.head.weight.T / squares.shape[1]
        constant = self.head.weight @ self.norm.bias + self.head.bias
        scores = maps.sum(1) + constant
        n, _, h, w = grid.shape
        return scores, maps.transpose(1, 2).reshape(n, 37, h, w)
