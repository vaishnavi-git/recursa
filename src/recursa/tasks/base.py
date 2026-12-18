"""Common interface for grid reasoning tasks.

A task turns a puzzle into a pair of flat integer sequences of the same length:
``inputs`` (what the model sees) and ``labels`` (the full solution). Every task
also knows how to check a candidate answer, solve a puzzle classically, and
apply label-preserving augmentations, which is how the recursive models get
away with a small number of base puzzles.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    """Static facts about a task that models and the UI need."""

    name: str
    rows: int
    cols: int
    vocab_size: int
    token_names: tuple[str, ...]

    @property
    def seq_len(self) -> int:
        return self.rows * self.cols


class Task(ABC):
    """A family of grid puzzles with a unique answer per puzzle."""

    spec: TaskSpec

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def seq_len(self) -> int:
        return self.spec.seq_len

    @property
    def vocab_size(self) -> int:
        return self.spec.vocab_size

    @abstractmethod
    def generate(
        self, n: int, seed: int, difficulty: str = "medium", workers: int = 1
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate ``n`` puzzles. Returns ``(inputs, labels)`` of shape ``(n, seq_len)``."""

    @abstractmethod
    def augment(
        self, inputs: np.ndarray, labels: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply a random label-preserving transform to a batch of puzzles."""

    @abstractmethod
    def is_valid(self, inputs: np.ndarray, prediction: np.ndarray) -> bool:
        """True if ``prediction`` is a correct, complete answer for ``inputs``."""

    @abstractmethod
    def solve_classical(self, inputs: np.ndarray) -> np.ndarray | None:
        """Solve one puzzle with a classical algorithm (``None`` if unsolvable)."""

    def loss_mask(self, inputs: np.ndarray) -> np.ndarray:
        """Cells that count for 'cell accuracy'. Defaults to every cell."""
        return np.ones_like(inputs, dtype=bool)

    def validate_inputs(self, inputs: np.ndarray) -> None:
        """Raise ``ValueError`` if ``inputs`` is not a well-formed puzzle."""
        arr = np.asarray(inputs)
        if arr.shape != (self.seq_len,):
            raise ValueError(f"expected {self.seq_len} cells, got shape {arr.shape}")
        if arr.min() < 0 or arr.max() >= self.vocab_size:
            raise ValueError(f"cell values must be in [0, {self.vocab_size})")

    def describe(self) -> dict:
        return {
            "name": self.spec.name,
            "rows": self.spec.rows,
            "cols": self.spec.cols,
            "vocab_size": self.spec.vocab_size,
            "token_names": list(self.spec.token_names),
        }
