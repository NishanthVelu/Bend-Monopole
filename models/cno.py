"""Compact 2-D Fourier Neural Operator used as a CNO-style surrogate baseline."""
import torch
from torch import nn

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes_x=12, modes_y=12):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.modes_x, self.modes_y = modes_x, modes_y
        scale = 1.0 / max(1, in_channels*out_channels)
        self.weight_pos = nn.Parameter(scale*torch.randn(in_channels,out_channels,modes_x,modes_y,dtype=torch.cfloat))
        self.weight_neg = nn.Parameter(scale*torch.randn(in_channels,out_channels,modes_x,modes_y,dtype=torch.cfloat))
    def compl_mul(self, a, w):
        return torch.einsum('bixy,ioxy->boxy', a, w)
    def forward(self, x):
        b, _, nx, ny = x.shape
        xf = torch.fft.rfft2(x, norm='ortho')
        out = torch.zeros(b,self.out_channels,nx,ny//2+1,device=x.device,dtype=torch.cfloat)
        mx, my = min(self.modes_x,nx//2), min(self.modes_y,ny//2+1)
        out[:,:,:mx,:my] = self.compl_mul(xf[:,:,:mx,:my],self.weight_pos[:,:,:mx,:my])
        if mx:
            out[:,:,-mx:,:my] = self.compl_mul(xf[:,:,-mx:,:my],self.weight_neg[:,:,:mx,:my])
        return torch.fft.irfft2(out,s=(nx,ny),norm='ortho')

class CNO2d(nn.Module):
    """Small spectral neural operator. This is a baseline surrogate, not a validated physics model."""
    def __init__(self, in_channels=6, out_channels=2, width=24, modes=12, depth=4):
        super().__init__()
        self.lift = nn.Conv2d(in_channels,width,1)
        self.spec = nn.ModuleList([SpectralConv2d(width,width,modes,modes) for _ in range(depth)])
        self.local = nn.ModuleList([nn.Conv2d(width,width,1) for _ in range(depth)])
        self.norm = nn.ModuleList([nn.GroupNorm(4,width) for _ in range(depth)])
        self.act = nn.GELU()
        self.project = nn.Sequential(nn.Conv2d(width,width,1),nn.GELU(),nn.Conv2d(width,out_channels,1))
    def forward(self,x):
        x=self.lift(x)
        for s,l,n in zip(self.spec,self.local,self.norm): x=self.act(n(s(x)+l(x))+x)
        return self.project(x)
