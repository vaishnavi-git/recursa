"""Recursive reasoning architectures behind one interface.

Every model is driven one *supervision step* at a time::

    carry = model.initial_carry(batch_size, device)
    for _ in range(n_sup):
        carry, logits, halt_logit = model.step(carry, tokens)

``carry`` is detached between steps, so each step is its own optimisation
problem (deep supervision). Models differ in what happens inside a step:

* :class:`TinyRecursiveModel` (TRM, Jolicoeur-Martineau 2025): one tiny net.
  ``n`` latent updates ``z <- net(z, x + y)`` then an answer update
  ``y <- net(y, z)``; repeated ``T`` times, only the last time with gradients.
* :class:`HierarchicalReasoningModel` (HRM, Wang et al. 2025): a fast
  low-level net and a slow high-level net, one-step gradient approximation.
* :class:`LoopedTransformer`: a weight-tied net applied ``k`` times with full
  backpropagation through every pass (Universal-Transformer style).
* :class:`PlainTransformer`: no recursion at all; a single deep pass.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from recursa.config import ModelConfig
from recursa.models.layers import ReasoningNet
from recursa.tasks.base import TaskSpec

Carry = tuple[torch.Tensor, ...]


class ReasoningModel(nn.Module):
    arch = "base"
    carry_size = 1

    def __init__(self, cfg: ModelConfig, spec: TaskSpec):
        super().__init__()
        self.cfg, self.spec = cfg, spec
        d = cfg.d_model
        self.embed_scale = math.sqrt(d)
        self.token_embed = nn.Embedding(spec.vocab_size, d)
        self.pos_embed = nn.Parameter(torch.zeros(spec.seq_len, d))
        self.head = nn.Linear(d, spec.vocab_size, bias=False)
        self.halt_head = nn.Linear(d, 1)
        self.carry_init = nn.ParameterList(
            nn.Parameter(torch.randn(d) * 0.5, requires_grad=False) for _ in range(self.carry_size)
        )
        nn.init.normal_(self.token_embed.weight, std=1 / math.sqrt(d))
        nn.init.normal_(self.pos_embed, std=1 / math.sqrt(d))
        nn.init.zeros_(self.halt_head.weight)
        nn.init.constant_(self.halt_head.bias, -5.0)  # start out "never halt", as in TRM

    # ------------------------------------------------------------ helpers
    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        return (self.token_embed(tokens) + self.pos_embed) * self.embed_scale

    def initial_carry(self, batch_size: int, device: torch.device | str) -> Carry:
        l, d = self.spec.seq_len, self.cfg.d_model
        return tuple(
            p.detach().to(device).view(1, 1, d).expand(batch_size, l, d).contiguous()
            for p in self.carry_init
        )

    def readout(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.head(y), self.halt_head(y.mean(dim=1)).squeeze(-1)

    def step(self, carry: Carry, tokens: torch.Tensor):
        raise NotImplementedError

    def forward(self, tokens: torch.Tensor, n_steps: int = 1):
        """Run ``n_steps`` supervision steps; returns per-step logits and halt logits."""
        carry = self.initial_carry(tokens.shape[0], tokens.device)
        all_logits, all_halts = [], []
        for _ in range(n_steps):
            carry, logits, halt = self.step(carry, tokens)
            all_logits.append(logits)
            all_halts.append(halt)
        return torch.stack(all_logits, dim=1), torch.stack(all_halts, dim=1)

    def recursion_depth(self) -> int:
        """Network layers applied per supervision step (for compute comparisons)."""
        return self.cfg.n_layers


class TinyRecursiveModel(ReasoningModel):
    arch = "trm"
    carry_size = 2  # (y: answer embedding, z: latent reasoning state)

    def __init__(self, cfg: ModelConfig, spec: TaskSpec):
        super().__init__(cfg, spec)
        self.net = ReasoningNet(cfg.d_model, spec.seq_len, cfg)

    def latent_recursion(self, x, y, z):
        for _ in range(self.cfg.n_latent):
            z = self.net(z, x + y)
        y = self.net(y, z)
        return y, z

    def step(self, carry, tokens):
        x = self.embed(tokens)
        y, z = carry
        if self.cfg.n_recursions > 1:
            with torch.no_grad():
                for _ in range(self.cfg.n_recursions - 1):
                    y, z = self.latent_recursion(x, y, z)
        y, z = self.latent_recursion(x, y, z)
        logits, halt = self.readout(y)
        return (y.detach(), z.detach()), logits, halt

    def recursion_depth(self):
        return self.cfg.n_layers * self.cfg.n_recursions * (self.cfg.n_latent + 1)


class HierarchicalReasoningModel(ReasoningModel):
    arch = "hrm"
    carry_size = 2  # (z_high, z_low)

    def __init__(self, cfg: ModelConfig, spec: TaskSpec):
        super().__init__(cfg, spec)
        self.low = ReasoningNet(cfg.d_model, spec.seq_len, cfg)
        self.high = ReasoningNet(cfg.d_model, spec.seq_len, cfg)

    def step(self, carry, tokens):
        x = self.embed(tokens)
        z_h, z_l = carry
        total = self.cfg.h_cycles * self.cfg.l_cycles
        with torch.no_grad():
            for i in range(total - 1):
                z_l = self.low(z_l, z_h + x)
                if (i + 1) % self.cfg.l_cycles == 0:
                    z_h = self.high(z_h, z_l)
        # one-step gradient: only the final low and high updates are differentiated
        z_l = self.low(z_l, z_h + x)
        z_h = self.high(z_h, z_l)
        logits, halt = self.readout(z_h)
        return (z_h.detach(), z_l.detach()), logits, halt

    def recursion_depth(self):
        return self.cfg.n_layers * (self.cfg.h_cycles * self.cfg.l_cycles + self.cfg.h_cycles)


class LoopedTransformer(ReasoningModel):
    arch = "looped"

    def __init__(self, cfg: ModelConfig, spec: TaskSpec):
        super().__init__(cfg, spec)
        self.net = ReasoningNet(cfg.d_model, spec.seq_len, cfg)

    def step(self, carry, tokens):
        x = self.embed(tokens)
        (y,) = carry
        for _ in range(self.cfg.loops):
            y = self.net(y, x)
        logits, halt = self.readout(y)
        return (y.detach(),), logits, halt

    def recursion_depth(self):
        return self.cfg.n_layers * self.cfg.loops


class PlainTransformer(ReasoningModel):
    arch = "transformer"

    def __init__(self, cfg: ModelConfig, spec: TaskSpec):
        super().__init__(cfg, spec)
        self.net = ReasoningNet(cfg.d_model, spec.seq_len, cfg)

    def step(self, carry, tokens):
        y = self.net(self.embed(tokens))
        logits, halt = self.readout(y)
        return (y.detach(),), logits, halt


ARCHITECTURES: dict[str, type[ReasoningModel]] = {
    cls.arch: cls
    for cls in (TinyRecursiveModel, HierarchicalReasoningModel, LoopedTransformer, PlainTransformer)
}


def build_model(cfg: ModelConfig, spec: TaskSpec) -> ReasoningModel:
    try:
        return ARCHITECTURES[cfg.arch](cfg, spec)
    except KeyError:
        raise ValueError(f"unknown architecture {cfg.arch!r}") from None


def count_parameters(model: nn.Module) -> int:
    """Trainable weights (excludes the fixed initial-state vectors)."""
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("carry_init"))
