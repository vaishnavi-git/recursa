"""Evaluation: accuracy after every supervision step, plus halting behaviour.

The per-step curve is the interesting part of recursive models: it shows how
much an extra step of "thinking" buys, and whether the model keeps improving
when run for more steps than it was trained with (test-time compute scaling).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from recursa.models import ReasoningModel
from recursa.tasks import Task


@dataclass
class EvalResult:
    n_puzzles: int
    n_steps: int
    cell_accuracy: list[float] = field(default_factory=list)  # per step, on masked cells
    exact_accuracy: list[float] = field(default_factory=list)  # per step, whole grid correct
    halt_rate: list[float] = field(default_factory=list)  # per step, P(halt head fires)
    halted_accuracy: float = 0.0  # accuracy when stopping at the first halt (or last step)
    mean_halt_step: float = 0.0
    valid_rate: float = 0.0  # final answers that satisfy every rule of the puzzle

    @property
    def final_exact(self) -> float:
        return self.exact_accuracy[-1] if self.exact_accuracy else 0.0

    def to_dict(self) -> dict:
        out = asdict(self)
        out["final_exact"] = self.final_exact
        out["final_cell"] = self.cell_accuracy[-1] if self.cell_accuracy else 0.0
        return out


@torch.no_grad()
def predict_steps(
    model: ReasoningModel, tokens: torch.Tensor, n_steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predictions and confidences ``(b, steps, l)`` and halt probabilities ``(b, steps)``."""
    logits, halts = model(tokens, n_steps)
    probs = logits.float().softmax(dim=-1)
    conf, pred = probs.max(dim=-1)
    return pred.cpu().numpy(), conf.cpu().numpy(), torch.sigmoid(halts).cpu().numpy()


@torch.no_grad()
def evaluate(
    model: ReasoningModel,
    task: Task,
    inputs: np.ndarray,
    labels: np.ndarray,
    n_steps: int,
    device: torch.device,
    batch_size: int = 256,
    check_rules: bool = True,
) -> EvalResult:
    model.eval()
    n = len(inputs)
    cell_hits = np.zeros(n_steps)
    cell_total = 0
    exact_hits = np.zeros(n_steps)
    halt_hits = np.zeros(n_steps)
    halted_correct, halt_steps, valid = 0, 0, 0
    for start in range(0, n, batch_size):
        x = inputs[start : start + batch_size]
        y = labels[start : start + batch_size]
        pred, _, halt_p = predict_steps(model, torch.from_numpy(x).to(device), n_steps)
        mask = task.loss_mask(x)
        correct = pred == y[:, None, :]
        cell_hits += (correct & mask[:, None, :]).sum(axis=(0, 2))
        cell_total += int(mask.sum())
        solved = correct.all(axis=2)  # (b, steps)
        exact_hits += solved.sum(axis=0)
        fired = halt_p > 0.5
        halt_hits += fired.sum(axis=0)
        first = np.where(fired.any(axis=1), fired.argmax(axis=1), n_steps - 1)
        halted_correct += int(solved[np.arange(len(x)), first].sum())
        halt_steps += int((first + 1).sum())
        if check_rules:
            valid += sum(task.is_valid(x[i], pred[i, -1]) for i in range(len(x)))
    model.train()
    return EvalResult(
        n_puzzles=n,
        n_steps=n_steps,
        cell_accuracy=(cell_hits / max(cell_total, 1)).round(5).tolist(),
        exact_accuracy=(exact_hits / n).round(5).tolist(),
        halt_rate=(halt_hits / n).round(5).tolist(),
        halted_accuracy=round(halted_correct / n, 5),
        mean_halt_step=round(halt_steps / n, 3),
        valid_rate=round(valid / n, 5) if check_rules else float("nan"),
    )
