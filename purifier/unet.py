"""Compact time-conditioned UNet (noise predictor) for the diffusion purifier.
Kept small (configurable base width) so training/inference fit in ~2 GB VRAM."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / max(half, 1))
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, c_in), c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(t_dim, c_out)
        self.norm2 = nn.GroupNorm(min(8, c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(t)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, base=32, t_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        # down
        self.d1 = ResBlock(base, base, t_dim)
        self.down1 = nn.Conv2d(base, base, 3, stride=2, padding=1)
        self.d2 = ResBlock(base, 2 * base, t_dim)
        self.down2 = nn.Conv2d(2 * base, 2 * base, 3, stride=2, padding=1)
        # mid
        self.mid = ResBlock(2 * base, 2 * base, t_dim)
        # up
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.u2 = ResBlock(4 * base, base, t_dim)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.u1 = ResBlock(2 * base, base, t_dim)
        self.out = nn.Sequential(nn.GroupNorm(min(8, base), base), nn.SiLU(),
                                 nn.Conv2d(base, in_ch, 3, padding=1))

    def forward(self, x, t):
        temb = self.t_mlp(timestep_embedding(t, self.t_dim))
        h0 = self.in_conv(x)
        h1 = self.d1(h0, temb)
        h2 = self.d2(self.down1(h1), temb)
        hm = self.mid(self.down2(h2), temb)
        u = self.u2(torch.cat([self.up2(hm), h2], dim=1), temb)
        u = self.u1(torch.cat([self.up1(u), h1], dim=1), temb)
        return self.out(u)
