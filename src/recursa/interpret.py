"""Interpretability: what do the attention layers look at?

For Sudoku the rules are known, so attention can be scored against them:
the share of each cell's attention that lands on its *peers* (the other
cells in its row, column and box), compared with the share uniform attention
would give. Trained models put roughly twice the uniform share on peers,
which means they rediscover the constraint graph from examples alone.
"""

from __future__ import annotations

import numpy as np
import torch

from recursa.models import ReasoningModel
from recursa.models.layers import SelfAttention
from recursa.tasks import SudokuTask, Task


def attention_layers(model: ReasoningModel) -> dict[str, SelfAttention]:
    return {
        name.removesuffix(".mixer"): m
        for name, m in model.named_modules()
        if isinstance(m, SelfAttention)
    }


@torch.no_grad()
def attention_maps(
    model: ReasoningModel, tokens: torch.Tensor, n_steps: int
) -> dict[str, np.ndarray]:
    """Mean attention per layer over every call in ``n_steps`` steps: ``name -> (heads, l, l)``."""
    layers = attention_layers(model)
    if not layers:
        raise ValueError("this model has no attention layers (mixer is mlp or ssd)")
    for layer in layers.values():
        layer.record = []
    try:
        model(tokens, n_steps)
        return {
            name: torch.stack(layer.record).mean(dim=0).float().cpu().numpy()
            for name, layer in layers.items()
        }
    finally:
        for layer in layers.values():
            layer.record = None


def peer_mask(task: Task) -> np.ndarray | None:
    """``(l, l)`` mask of Sudoku peers (same row, column or box, excluding the cell)."""
    if not isinstance(task, SudokuTask):
        return None
    n = task.size
    r, c = np.divmod(np.arange(n * n), n)
    b = (r // task.box_rows) * (n // task.box_cols) + c // task.box_cols
    mask = (r[:, None] == r) | (c[:, None] == c) | (b[:, None] == b)
    np.fill_diagonal(mask, False)
    return mask


def peer_mass(task: Task, maps: dict[str, np.ndarray]) -> tuple[dict[str, list[float]], float]:
    """Per layer and head: mean share of attention on peers; plus the uniform baseline."""
    mask = peer_mask(task)
    if mask is None:
        return {}, float("nan")
    uniform = float(mask.sum(axis=1).mean() / mask.shape[1])
    scores = {
        name: [round(float((head * mask).sum(axis=1).mean()), 4) for head in heads]
        for name, heads in maps.items()
    }
    return scores, round(uniform, 4)
