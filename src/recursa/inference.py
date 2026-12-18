"""Step-by-step inference with full traces, used by the CLI and the web app."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from recursa.checkpoint import load_checkpoint
from recursa.config import ExperimentConfig
from recursa.models import ReasoningModel
from recursa.tasks import Task

MAX_STEPS = 64


@dataclass
class StepTrace:
    step: int
    prediction: list[int]
    confidence: list[float]
    halt_prob: float
    changed: int  # cells that differ from the previous step's answer
    valid: bool  # satisfies every rule of the puzzle


@dataclass
class SolveTrace:
    steps: list[StepTrace] = field(default_factory=list)
    halted_at: int | None = None  # first step whose halt probability exceeded 0.5

    @property
    def final(self) -> list[int]:
        return self.steps[-1].prediction if self.steps else []

    @property
    def solved(self) -> bool:
        return bool(self.steps) and self.steps[-1].valid

    def to_dict(self) -> dict:
        return {
            "steps": [asdict(s) for s in self.steps],
            "halted_at": self.halted_at,
            "final": self.final,
            "solved": self.solved,
        }


class Solver:
    """Wraps a trained model; thread-safe so the API can share one instance."""

    def __init__(self, model: ReasoningModel, cfg: ExperimentConfig, task: Task, meta: dict):
        self.model, self.cfg, self.task, self.meta = model, cfg, task, meta
        self.device = next(model.parameters()).device
        self._lock = threading.Lock()

    @classmethod
    def from_dir(cls, run_dir: str | Path, device: str = "cpu") -> Solver:
        return cls(*load_checkpoint(run_dir, device))

    @property
    def default_steps(self) -> int:
        return self.cfg.train.n_sup

    @torch.no_grad()
    def iter_steps(
        self, inputs: np.ndarray, max_steps: int | None = None, stop_on_halt: bool = False
    ) -> Iterator[StepTrace]:
        x = np.asarray(inputs, dtype=np.int64).reshape(-1)
        self.task.validate_inputs(x)
        n_steps = max(1, min(MAX_STEPS, max_steps or self.default_steps))
        tokens = torch.from_numpy(x).unsqueeze(0).to(self.device)
        with self._lock:
            carry = self.model.initial_carry(1, self.device)
            previous = x
            for i in range(n_steps):
                carry, logits, halt = self.model.step(carry, tokens)
                probs = logits[0].float().softmax(dim=-1)
                conf, pred = probs.max(dim=-1)
                pred_np = pred.cpu().numpy()
                halt_p = float(torch.sigmoid(halt[0]))
                yield StepTrace(
                    step=i + 1,
                    prediction=pred_np.tolist(),
                    confidence=[round(float(c), 4) for c in conf.cpu()],
                    halt_prob=round(halt_p, 4),
                    changed=int((pred_np != previous).sum()),
                    valid=bool(self.task.is_valid(x, pred_np)),
                )
                previous = pred_np
                if stop_on_halt and halt_p > 0.5:
                    break

    def solve(
        self, inputs: np.ndarray, max_steps: int | None = None, stop_on_halt: bool = False
    ) -> SolveTrace:
        trace = SolveTrace()
        for step in self.iter_steps(inputs, max_steps, stop_on_halt):
            trace.steps.append(step)
            if trace.halted_at is None and step.halt_prob > 0.5:
                trace.halted_at = step.step
        return trace

    def attention(self, inputs: np.ndarray, max_steps: int | None = None) -> dict:
        from recursa.interpret import attention_maps

        x = np.asarray(inputs, dtype=np.int64).reshape(-1)
        self.task.validate_inputs(x)
        n_steps = max(1, min(MAX_STEPS, max_steps or self.default_steps))
        with self._lock:
            return attention_maps(
                self.model, torch.from_numpy(x).unsqueeze(0).to(self.device), n_steps
            )

    def describe(self) -> dict:
        m = self.cfg.model
        return {
            "task": self.task.name,
            "arch": m.arch,
            "mixer": m.mixer,
            "parameters": self.meta.get("parameters"),
            "recursion_depth": self.meta.get("recursion_depth"),
            "trained_sup_steps": self.cfg.train.n_sup,
            "difficulty": self.cfg.data.difficulty,
            "train_steps": self.meta.get("train_steps"),
            "train_seconds": self.meta.get("train_seconds"),
        }
