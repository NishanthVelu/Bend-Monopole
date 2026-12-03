from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8 if width % 8 == 0 else 4, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8 if width % 8 == 0 else 4, width),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class ContinuousGeometrySurrogate(nn.Module):
    """Geometry/frequency-conditioned surrogate for current maps and input impedance.

    Input channels are rebuilt from the stored geometry mask, feed mask and
    normalized spatial coordinates plus continuous physical conditioning.
    The physical conditioning scales are fixed (not fitted to dataset extrema)
    so values outside the training envelope remain representable. This does
    NOT make out-of-distribution predictions reliable by itself.
    """

    def __init__(self, width: int = 64, depth: int = 5):
        super().__init__()
        self.width = width
        self.depth = depth
        self.stem = nn.Sequential(
            nn.Conv2d(7, width, 5, padding=2),
            nn.GroupNorm(8 if width % 8 == 0 else 4, width),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*(ResidualBlock(width) for _ in range(depth)))
        self.current_head = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, 2, 1),
        )
        self.impedance_head = nn.Sequential(
            nn.Linear(width + 3, 256), nn.GELU(), nn.LayerNorm(256),
            nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 2),
        )

    @staticmethod
    def condition(parameters_mm: torch.Tensor, frequencies_hz: torch.Tensor) -> torch.Tensor:
        v = parameters_mm[:, 0:1] / 100.0
        h = parameters_mm[:, 1:2] / 50.0
        logf = torch.log10(frequencies_hz.clamp_min(1.0) / 1.0e9)
        return torch.cat((v, h, logf[:, None]), dim=1)

    def forward(
        self,
        geometry_channels: torch.Tensor,
        parameters_mm: torch.Tensor,
        frequencies_hz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep only geometry/feed masks and spatial coordinates from the old
        # seven-channel input. Rebuild continuous parameter channels here.
        base = geometry_channels[:, :4]
        cond = self.condition(parameters_mm, frequencies_hz)
        cond_map = cond[:, :, None, None].expand(-1, -1, base.shape[-2], base.shape[-1])
        x = torch.cat((base, cond_map), dim=1)
        z = self.blocks(self.stem(x))
        current = self.current_head(z)
        pooled = F.adaptive_avg_pool2d(z, 1).flatten(1)
        impedance = self.impedance_head(torch.cat((pooled, cond), dim=1))
        return current, impedance
