"""ONNX export with the recursion unrolled for a fixed number of supervision steps."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from recursa.checkpoint import load_checkpoint
from recursa.data import load_split
from recursa.models import ReasoningModel


class UnrolledSolver(nn.Module):
    """``tokens (b, l) -> logits (b, steps, l, vocab), halt_prob (b, steps)``."""

    def __init__(self, model: ReasoningModel, steps: int):
        super().__init__()
        self.model, self.steps = model, steps

    def forward(self, tokens: torch.Tensor):
        logits, halts = self.model(tokens, self.steps)
        return logits, torch.sigmoid(halts)


def _export(module: nn.Module, example: torch.Tensor, path: Path) -> None:
    kwargs = dict(
        input_names=["tokens"],
        output_names=["logits", "halt_prob"],
        opset_version=18,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:  # TorchScript-based exporter: supports dynamic_axes directly
            torch.onnx.export(
                module,
                (example,),
                str(path),
                dynamic_axes={
                    "tokens": {0: "batch"},
                    "logits": {0: "batch"},
                    "halt_prob": {0: "batch"},
                },
                dynamo=False,
                **kwargs,
            )
        except Exception:  # newer torch releases: torch.export-based exporter
            batch = torch.export.Dim("batch", min=1, max=4096)
            torch.onnx.export(
                module, (example,), str(path), dynamic_shapes=({0: batch},), dynamo=True, **kwargs
            )


def export_onnx(
    run_dir: str | Path, steps: int | None = None, output: str | Path | None = None
) -> tuple[Path, float]:
    """Export a checkpoint and return ``(path, max abs logit difference vs PyTorch)``."""
    import onnxruntime as ort

    run_dir = Path(run_dir)
    model, cfg, _task, _ = load_checkpoint(run_dir, "cpu")
    steps = steps or cfg.train.n_sup
    path = Path(output) if output else run_dir / f"model-{steps}steps.onnx"
    module = UnrolledSolver(model, steps).eval()
    split = load_split(cfg.data.model_copy(update={"test_size": 8}), "test")
    example = torch.from_numpy(split.inputs[:4])
    _export(module, example, path)

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref_logits, ref_halt = module(example)
    onnx_logits, onnx_halt = session.run(None, {"tokens": example.numpy()})
    diff = max(
        float(np.abs(onnx_logits - ref_logits.numpy()).max()),
        float(np.abs(onnx_halt - ref_halt.numpy()).max()),
    )
    return path, diff


class OnnxSolver:
    """Minimal ONNX Runtime inference: final-step predictions for a batch of puzzles."""

    def __init__(self, path: str | Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def predict(self, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits, halt = self.session.run(None, {"tokens": np.asarray(tokens, dtype=np.int64)})
        return logits[:, -1].argmax(-1), halt
