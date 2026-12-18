"""Experiment configuration (YAML on disk, validated with pydantic)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(_Strict):
    arch: Literal["trm", "hrm", "looped", "transformer"] = "trm"
    d_model: int = Field(128, ge=16)
    n_layers: int = Field(2, ge=1)
    n_heads: int = Field(4, ge=1)
    mlp_ratio: float = Field(4.0, gt=0)
    mixer: Literal["attention", "mlp", "ssd", "hybrid"] = "attention"
    # TRM: n latent updates per recursion, T recursions per supervision step
    n_latent: int = Field(6, ge=1)
    n_recursions: int = Field(3, ge=1)
    # HRM: high-level cycles x low-level cycles per supervision step
    h_cycles: int = Field(2, ge=1)
    l_cycles: int = Field(2, ge=1)
    # Looped transformer: weight-tied passes per supervision step (full backprop)
    loops: int = Field(4, ge=1)
    # Mamba-2 style SSD mixer
    ssd_state: int = Field(16, ge=1)
    ssd_head_dim: int = Field(32, ge=4)
    ssd_expand: int = Field(2, ge=1)

    @model_validator(mode="after")
    def _check_heads(self) -> ModelConfig:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model * self.ssd_expand) % self.ssd_head_dim:
            raise ValueError("d_model * ssd_expand must be divisible by ssd_head_dim")
        return self


class DataConfig(_Strict):
    task: str = "sudoku6"
    difficulty: Literal["easy", "medium", "hard"] = "hard"
    train_size: int = Field(1000, ge=1)
    test_size: int = Field(500, ge=1)
    seed: int = 0
    augment: bool = True
    workers: int = Field(0, ge=0, description="generator processes; 0 = all cores")
    cache_dir: str = "data"


class TrainConfig(_Strict):
    steps: int = Field(5000, ge=1, description="optimizer updates")
    batch_size: int = Field(128, ge=1)
    lr: float = Field(1e-3, gt=0)
    weight_decay: float = Field(0.1, ge=0)
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_steps: int = Field(200, ge=0)
    min_lr_ratio: float = Field(0.1, ge=0, le=1)
    n_sup: int = Field(8, ge=1, description="deep-supervision steps per batch")
    act: bool = Field(True, description="stop a sample's supervision once its halt head fires")
    loss: Literal["softmax", "stablemax"] = "stablemax"
    halt_loss_weight: float = Field(0.5, ge=0)
    ema_decay: float = Field(0.999, ge=0, lt=1)
    grad_clip: float = Field(1.0, gt=0)
    eval_every: int = Field(500, ge=1)
    eval_size: int = Field(256, ge=1, description="test puzzles used for periodic evals")
    log_every: int = Field(25, ge=1)
    device: str = "auto"
    seed: int = 0
    tensorboard: bool = True


class ExperimentConfig(_Strict):
    name: str = "experiment"
    model: ModelConfig = ModelConfig()
    data: DataConfig = DataConfig()
    train: TrainConfig = TrainConfig()
    out_dir: str = "runs"

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name


def _set_dotted(tree: dict[str, Any], key: str, raw: str) -> None:
    parts = key.split(".")
    node = tree
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = yaml.safe_load(raw)


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None
) -> ExperimentConfig:
    """Load a YAML config and apply ``key.sub=value`` overrides."""
    tree: dict[str, Any] = {}
    if path is not None:
        tree = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key=value")
        key, raw = item.split("=", 1)
        _set_dotted(tree, key.strip(), raw)
    return ExperimentConfig.model_validate(tree)
