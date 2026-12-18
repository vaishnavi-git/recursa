"""Dataset generation, caching and batching."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from recursa.config import DataConfig
from recursa.tasks import Task, get_task

TEST_SEED_OFFSET = 1_000_000  # keeps test puzzles disjoint from the training seed stream


@dataclass
class PuzzleSplit:
    inputs: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.inputs)


def _cache_path(cfg: DataConfig, split: str, n: int, seed: int) -> Path:
    key = json.dumps([cfg.task, cfg.difficulty, split, n, seed], sort_keys=True)
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    return Path(cfg.cache_dir) / f"{cfg.task}-{cfg.difficulty}-{split}-{n}-{digest}.npz"


def load_split(cfg: DataConfig, split: str) -> PuzzleSplit:
    """Generate (or load from cache) the train or test split described by ``cfg``."""
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    n = cfg.train_size if split == "train" else cfg.test_size
    seed = cfg.seed if split == "train" else cfg.seed + TEST_SEED_OFFSET
    path = _cache_path(cfg, split, n, seed)
    if path.exists():
        with np.load(path) as f:
            return PuzzleSplit(f["inputs"], f["labels"])
    task = get_task(cfg.task)
    workers = cfg.workers or os.cpu_count() or 1
    inputs, labels = task.generate(n, seed=seed, difficulty=cfg.difficulty, workers=workers)
    if split == "test":
        inputs, labels = _drop_overlap(inputs, labels, load_split(cfg, "train").inputs)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, inputs=inputs, labels=labels)
    return PuzzleSplit(inputs, labels)


def _drop_overlap(inputs, labels, train_inputs):
    seen = {row.tobytes() for row in train_inputs}
    keep = np.array([row.tobytes() not in seen for row in inputs], dtype=bool)
    return inputs[keep], labels[keep]


class BatchSampler:
    """Infinite stream of random, optionally augmented training batches."""

    def __init__(self, task: Task, split: PuzzleSplit, batch_size: int, augment: bool, seed: int):
        self.task, self.split = task, split
        self.batch_size, self.augment = batch_size, augment
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            idx = self.rng.integers(0, len(self.split), size=self.batch_size)
            x, y = self.split.inputs[idx], self.split.labels[idx]
            if self.augment:
                x, y = self.task.augment(x, y, self.rng)
            yield (
                torch.from_numpy(np.ascontiguousarray(x)),
                torch.from_numpy(np.ascontiguousarray(y)),
            )
