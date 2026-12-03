from __future__ import annotations

import torch
from torch import nn


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / max(1, in_channels * out_channels)
        self.weight_pos = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes, modes, dtype=torch.cfloat))
        self.weight_neg = nn.Parameter(scale * torch.randn(in_channels, out_channels, modes, modes, dtype=torch.cfloat))

    @staticmethod
    def compl_mul(x, w):
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x):
        b, _, nx, ny = x.shape
        xf = torch.fft.rfft2(x, norm="ortho")
        out = torch.zeros(b, self.weight_pos.shape[1], nx, ny // 2 + 1,
                          device=x.device, dtype=torch.cfloat)
        mx = min(self.modes, nx // 2)
        my = min(self.modes, ny // 2 + 1)
        if mx and my:
            out[:, :, :mx, :my] = self.compl_mul(xf[:, :, :mx, :my], self.weight_pos[:, :, :mx, :my])
            out[:, :, -mx:, :my] = self.compl_mul(xf[:, :, -mx:, :my], self.weight_neg[:, :, :mx, :my])
        return torch.fft.irfft2(out, s=(nx, ny), norm="ortho")


class FrequencyConditionedCNO(nn.Module):
    """Experimental Fourier neural operator for 7-channel geometry/frequency inputs."""
    def __init__(self, in_channels=7, out_channels=2, width=32, modes=16, depth=4):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.width, self.modes, self.depth = width, modes, depth
        self.lift = nn.Conv2d(in_channels, width, 1)
        self.spectral = nn.ModuleList(SpectralConv2d(width, width, modes) for _ in range(depth))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(depth))
        self.norm = nn.ModuleList(nn.GroupNorm(4, width) for _ in range(depth))
        self.act = nn.GELU()
        self.project = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(),
                                     nn.Conv2d(width, out_channels, 1))

    def forward(self, x):
        x = self.lift(x)
        for spec, local, norm in zip(self.spectral, self.local, self.norm):
            x = self.act(norm(spec(x) + local(x)) + x)
        return self.project(x)
