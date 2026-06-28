"""Selective State Space (S6 / Mamba-style) block in pure PyTorch.

No custom CUDA kernels (so it runs anywhere, including 2 GB GPUs and CPU). The
selective scan is an explicit sequential recurrence; the input-dependent (Delta, B, C)
structure is faithful to Mamba so the B/C-vs-Delta sensitivity probe (hypothesis H1)
is a real experiment rather than a mock.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    def __init__(self, d_inner, d_state=8, dt_rank=None):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank or max(1, d_inner // 16)

        # x_proj produces input-dependent dt (low-rank), B, and C
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        # A is parameterized as -exp(A_log) for stability (negative real eigenvalues)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))

        # --- sensitivity probe (set externally for H1); no effect when target is None ---
        self.probe_target = None   # one of {"B","C","delta",None}
        self.probe_noise = 0.0

    def _maybe_probe(self, name, tensor):
        if self.probe_target == name and self.probe_noise > 0:
            tensor = tensor + self.probe_noise * torch.randn_like(tensor)
        return tensor

    def forward(self, x):
        # x: (batch, length, d_inner)
        b, l, d = x.shape
        A = -torch.exp(self.A_log)                                  # (d_inner, d_state)
        x_dbl = self.x_proj(x)                                      # (b, l, dt_rank + 2N)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))                        # (b, l, d_inner)

        delta = self._maybe_probe("delta", delta)
        B = self._maybe_probe("B", B)
        C = self._maybe_probe("C", C)

        # discretize (zero-order-hold approximation)
        dA = torch.exp(delta.unsqueeze(-1) * A)                     # (b, l, d_inner, N)
        dB = delta.unsqueeze(-1) * B.unsqueeze(2)                   # (b, l, d_inner, N)
        dBx = dB * x.unsqueeze(-1)                                  # (b, l, d_inner, N)

        h = torch.zeros(b, d, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(l):
            h = dA[:, t] * h + dBx[:, t]                            # (b, d_inner, N)
            y_t = torch.einsum("bdn,bn->bd", h, C[:, t])           # (b, d_inner)
            ys.append(y_t)
        y = torch.stack(ys, dim=1)                                 # (b, l, d_inner)
        y = y + x * self.D
        return y


class MambaBlock(nn.Module):
    """Norm -> in_proj (x, gate) -> depthwise conv -> SiLU -> selective scan
    -> gate -> out_proj, with residual. Bidirectional option for vision (Vim-style)."""
    def __init__(self, d_model, d_state=8, expand=2, conv_kernel=3, bidirectional=True):
        super().__init__()
        self.bidirectional = bidirectional
        d_inner = expand * d_model
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv = nn.Conv1d(d_inner, d_inner, conv_kernel, padding=conv_kernel // 2, groups=d_inner)
        self.ssm_fwd = SelectiveSSM(d_inner, d_state)
        self.ssm_bwd = SelectiveSSM(d_inner, d_state) if bidirectional else None
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):
        res = x
        x = self.norm(x)
        xz = self.in_proj(x)
        xin, z = xz.chunk(2, dim=-1)                                # (b, l, d_inner) each
        xin = self.conv(xin.transpose(1, 2)).transpose(1, 2)       # depthwise local mixing
        xin = F.silu(xin)
        y = self.ssm_fwd(xin)
        if self.bidirectional:
            y = y + torch.flip(self.ssm_bwd(torch.flip(xin, dims=[1])), dims=[1])
        y = y * F.silu(z)                                          # gating
        return res + self.out_proj(y)

    def set_probe(self, target, noise):
        self.ssm_fwd.probe_target, self.ssm_fwd.probe_noise = target, noise
        if self.ssm_bwd is not None:
            self.ssm_bwd.probe_target, self.ssm_bwd.probe_noise = target, noise
