"""Losses used for deep supervision."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def stablemax_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy under the stablemax normaliser ``s(x) = x+1 if x>=0 else 1/(1-x)``.

    Stablemax (Prieto et al., 2025, "Grokking at the edge of numerical
    stability") avoids the softmax collapse that slows generalisation on small
    algorithmic datasets; HRM and TRM use it for Sudoku.
    """
    logits = logits.float()
    s = torch.where(logits >= 0, logits + 1, 1 / (1 - logits.clamp(max=0)))
    log_probs = torch.log(s) - torch.log(s.sum(dim=-1, keepdim=True))
    return -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def token_loss(logits: torch.Tensor, targets: torch.Tensor, kind: str) -> torch.Tensor:
    """Per-sample mean token loss, shape ``(batch,)``."""
    if kind == "stablemax":
        per_token = stablemax_cross_entropy(logits, targets)
    elif kind == "softmax":
        per_token = F.cross_entropy(
            logits.float().flatten(0, 1), targets.flatten(), reduction="none"
        ).view_as(targets)
    else:
        raise ValueError(f"unknown loss {kind!r}")
    return per_token.mean(dim=-1)


def halt_loss(halt_logits: torch.Tensor, solved: torch.Tensor) -> torch.Tensor:
    """BCE teaching the halt head to predict whether the current answer is fully correct."""
    return F.binary_cross_entropy_with_logits(halt_logits.float(), solved.float(), reduction="none")
