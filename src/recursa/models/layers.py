"""Building blocks shared by every architecture.

Blocks are post-norm (``x = norm(x + f(x))``) like HRM and TRM. The sequence
mixer is pluggable:

* ``attention`` - bidirectional multi-head self-attention.
* ``mlp``       - an MLP-Mixer style token-mixing MLP over the sequence axis.
                  TRM found this works better than attention on small, fixed
                  grids such as 9x9 Sudoku.
* ``ssd``       - a bidirectional Mamba-2 state-space-duality (SSD) mixer,
                  computed in its quadratic "attention-like" dual form, which
                  is exact and cheap for short grids.
* ``hybrid``    - SSD and attention alternate across layers, in the spirit of
                  the Mamba-2/attention hybrid TRM (Wang & Reid, 2026).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, learnable: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if learnable else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out * self.weight if self.weight is not None else out


class SwiGLU(nn.Module):
    def __init__(self, dim: int, ratio: float = 4.0, out_dim: int | None = None):
        super().__init__()
        hidden = max(8, round(ratio * dim * 2 / 3 / 8) * 8)
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, out_dim or dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.record: list[torch.Tensor] | None = None  # set to a list to capture attention maps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        q, k, v = self.qkv(x).view(b, l, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        attn = scores.softmax(dim=-1)
        if self.record is not None:
            self.record.append(attn.detach().mean(dim=0))  # (heads, l, l), batch-averaged
        y = (attn @ v).transpose(1, 2).reshape(b, l, d)
        return self.out(y)


class TokenMixingMLP(nn.Module):
    """MLP across the sequence axis (each channel mixes information between cells)."""

    def __init__(self, seq_len: int, ratio: float = 2.0):
        super().__init__()
        self.mlp = SwiGLU(seq_len, ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x.transpose(1, 2)).transpose(1, 2)


class SSDMixer(nn.Module):
    """Bidirectional Mamba-2 SSD layer in its quadratic (dual) form.

    For one direction and head ``h`` the selective state-space recurrence
    ``h_t = exp(a_t) h_{t-1} + B_t x_t,  y_t = C_t^T h_t`` with scalar decay
    ``a_t = -exp(A_log) * dt_t`` unrolls to ``y = (L * C B^T) x`` where
    ``L[t, s] = exp(sum_{r=s+1..t} a_r)`` for ``s <= t`` (Dao & Gu, 2024).
    We evaluate that matrix directly; running it on the reversed sequence as
    well gives a non-causal mixer suited to grids.
    """

    def __init__(self, dim: int, state: int = 16, head_dim: int = 32, expand: int = 2):
        super().__init__()
        inner = expand * dim
        self.inner, self.state = inner, state
        self.n_heads, self.head_dim = inner // head_dim, head_dim
        self.in_proj = nn.Linear(dim, 2 * inner + 2 * state + self.n_heads, bias=False)
        conv_ch = inner + 2 * state
        self.conv = nn.Conv1d(conv_ch, conv_ch, kernel_size=3, padding=1, groups=conv_ch)
        dt = torch.exp(torch.rand(self.n_heads) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        self.A_log = nn.Parameter(torch.log(torch.empty(self.n_heads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.n_heads))
        self.norm = RMSNorm(inner)
        self.out_proj = nn.Linear(inner, dim, bias=False)

    @staticmethod
    def _scan(x_dt: torch.Tensor, a: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
        # x_dt: (b, l, h, p)  a: (b, l, h)  cb: (b, l, l) -> (b, l, h, p)
        l = a.shape[1]
        cum = torch.cumsum(a, dim=1).transpose(1, 2)  # (b, h, l)
        seg = cum.unsqueeze(-1) - cum.unsqueeze(-2)  # (b, h, t, s) = sum_{s<r<=t} a_r
        causal = torch.ones(l, l, dtype=torch.bool, device=a.device).tril()
        decay = torch.where(causal, torch.exp(seg.clamp(max=0.0)), torch.zeros_like(seg))
        mix = decay * cb.unsqueeze(1)  # (b, h, t, s)
        return torch.einsum("bhts,bshp->bthp", mix, x_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        z, xbc, dt = torch.split(
            self.in_proj(x), [self.inner, self.inner + 2 * self.state, self.n_heads], dim=-1
        )
        xbc = F.silu(self.conv(xbc.transpose(1, 2)).transpose(1, 2))
        xs, B, C = torch.split(xbc, [self.inner, self.state, self.state], dim=-1)
        dt = F.softplus(dt + self.dt_bias)  # (b, l, h)
        a = -torch.exp(self.A_log) * dt
        x_dt = xs.view(b, l, self.n_heads, self.head_dim) * dt.unsqueeze(-1)
        cb = C @ B.transpose(1, 2)  # (b, l, l)
        fwd = self._scan(x_dt, a, cb)
        bwd = self._scan(x_dt.flip(1), a.flip(1), cb.flip(1).flip(2)).flip(1)
        diag = torch.diagonal(cb, dim1=1, dim2=2).view(b, l, 1, 1) * x_dt  # counted twice
        y = fwd + bwd - diag + self.D.view(1, 1, -1, 1) * xs.view(b, l, self.n_heads, -1)
        y = y.reshape(b, l, self.inner) * F.silu(z)
        return self.out_proj(self.norm(y))


def make_mixer(kind: str, dim: int, seq_len: int, cfg, layer_idx: int) -> nn.Module:
    if kind == "hybrid":
        kind = "ssd" if layer_idx % 2 == 0 else "attention"
    if kind == "attention":
        return SelfAttention(dim, cfg.n_heads)
    if kind == "mlp":
        return TokenMixingMLP(seq_len, ratio=cfg.mlp_ratio / 2)
    if kind == "ssd":
        return SSDMixer(dim, cfg.ssd_state, cfg.ssd_head_dim, cfg.ssd_expand)
    raise ValueError(f"unknown mixer {kind!r}")


class Block(nn.Module):
    def __init__(self, dim: int, seq_len: int, cfg, layer_idx: int):
        super().__init__()
        self.mixer = make_mixer(cfg.mixer, dim, seq_len, cfg, layer_idx)
        self.mlp = SwiGLU(dim, cfg.mlp_ratio)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.mixer(x))
        return self.norm2(x + self.mlp(x))


class ReasoningNet(nn.Module):
    """A small stack of blocks applied to ``hidden + injection``."""

    def __init__(self, dim: int, seq_len: int, cfg, n_layers: int | None = None):
        super().__init__()
        self.layers = nn.ModuleList(
            Block(dim, seq_len, cfg, i) for i in range(n_layers or cfg.n_layers)
        )

    def forward(self, hidden: torch.Tensor, injection: torch.Tensor | None = None) -> torch.Tensor:
        if injection is not None:
            hidden = hidden + injection
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden
