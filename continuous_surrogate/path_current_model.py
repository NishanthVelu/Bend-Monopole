from __future__ import annotations

import torch
from torch import nn


class PathCurrentCNN(nn.Module):
    """1-D residual CNN mapping geometry-conditioned path features to Re/Im current."""
    def __init__(self, in_channels: int = 8, width: int = 96, depth: int = 6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, width, kernel_size=7, padding=3),
            nn.GELU(),
        )
        blocks = []
        for _ in range(depth):
            blocks.append(nn.Sequential(
                nn.Conv1d(width, width, kernel_size=5, padding=2),
                nn.GroupNorm(8, width),
                nn.GELU(),
                nn.Conv1d(width, width, kernel_size=3, padding=1),
                nn.GroupNorm(8, width),
            ))
        self.blocks = nn.ModuleList(blocks)
        self.activation = nn.GELU()
        self.head = nn.Sequential(
            nn.Conv1d(width, width // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(width // 2, 2, kernel_size=1),
        )

    def forward(self, x):
        z = self.stem(x)
        for block in self.blocks:
            z = self.activation(z + block(z))
        return self.head(z)
