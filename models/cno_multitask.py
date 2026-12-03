"""Multi-task spectral neural operator: current field + direct complex impedance."""
from __future__ import annotations
import torch
from torch import nn
from models.cno import SpectralConv2d

class CNO2dMultiTask(nn.Module):
    """Shares the CNO trunk; predicts a 2-channel current field and (R, X) in ohms."""
    def __init__(self, in_channels=6, width=24, modes=12, depth=4, out_channels=2):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        self.modes = modes
        self.depth = depth
        self.lift = nn.Conv2d(in_channels, width, 1)
        self.spec = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(depth)])
        self.local = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(depth)])
        self.norm = nn.ModuleList([nn.GroupNorm(4, width) for _ in range(depth)])
        self.act = nn.GELU()
        self.project = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, out_channels, 1))
        self.impedance_head = nn.Sequential(
            nn.Linear(width + 2, width), nn.GELU(), nn.Linear(width, width // 2), nn.GELU(), nn.Linear(width // 2, 2)
        )

    def encode(self, x):
        h = self.lift(x)
        for spectral, local, norm in zip(self.spec, self.local, self.norm):
            h = self.act(norm(spectral(h) + local(h)) + h)
        return h

    def forward(self, x):
        h = self.encode(x)
        current = self.project(h)
        pooled = h.mean(dim=(-2, -1))
        # Geometry lengths are represented in input channels 4 and 5 in this dataset.
        geom = x[:, 4:6, 0, 0] if x.shape[1] >= 6 else torch.zeros(x.shape[0], 2, device=x.device, dtype=x.dtype)
        impedance_norm = self.impedance_head(torch.cat([pooled, geom], dim=1))
        return current, impedance_norm
