"""Checkpoint directories: ``model.safetensors`` + ``config.json`` (+ metrics, eval)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from recursa.config import ExperimentConfig
from recursa.models import ReasoningModel, build_model, count_parameters
from recursa.tasks import Task, get_task

WEIGHTS = "model.safetensors"
CONFIG = "config.json"
EVAL = "eval.json"
METRICS = "metrics.jsonl"


def save_checkpoint(
    model: ReasoningModel, cfg: ExperimentConfig, run_dir: Path, extra: dict | None = None
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(run_dir / WEIGHTS))
    meta = {
        "config": cfg.model_dump(),
        "task": cfg.data.task,
        "arch": cfg.model.arch,
        "parameters": count_parameters(model),
        "recursion_depth": model.recursion_depth(),
        **(extra or {}),
    }
    (run_dir / CONFIG).write_text(json.dumps(meta, indent=2))


def load_checkpoint(
    run_dir: str | Path, device: str | torch.device = "cpu"
) -> tuple[ReasoningModel, ExperimentConfig, Task, dict]:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / CONFIG).read_text())
    cfg = ExperimentConfig.model_validate(meta["config"])
    task = get_task(cfg.data.task)
    model = build_model(cfg.model, task.spec)
    model.load_state_dict(load_file(str(run_dir / WEIGHTS)))
    model.to(device).eval()
    return model, cfg, task, meta


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def read_metrics(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / METRICS
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
