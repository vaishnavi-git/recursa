"""Inference throughput: PyTorch (CPU) vs ONNX Runtime (CPU) vs classical search.

Usage: python scripts/benchmark_inference.py models/sudoku6-trm [--n 256] [--steps 8]
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import torch

from recursa.checkpoint import load_checkpoint
from recursa.data import load_split
from recursa.export import OnnxSolver, export_onnx


def timed(fn, repeats: int = 3) -> float:
    fn()  # warm-up
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--steps", type=int, default=0)
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, cfg, task, _ = load_checkpoint(args.run_dir, "cpu")
    steps = args.steps or cfg.train.n_sup
    split = load_split(cfg.data.model_copy(update={"test_size": args.n}), "test")
    x = split.inputs[: args.n]
    tokens = torch.from_numpy(x)

    with torch.no_grad():
        t_torch = timed(lambda: model(tokens, steps))
        preds = model(tokens, steps)[0][:, -1].argmax(-1).numpy()
    acc = float((preds == split.labels[: args.n]).all(axis=1).mean())

    with tempfile.TemporaryDirectory() as tmp:
        path, diff = export_onnx(args.run_dir, steps, Path(tmp) / "m.onnx")
        onnx = OnnxSolver(path)
        t_onnx = timed(lambda: onnx.predict(x))
        onnx_preds, _ = onnx.predict(x)
    agree = float((onnx_preds == preds).all(axis=1).mean())

    t_classical = timed(lambda: [task.solve_classical(p) for p in x], repeats=1)

    n = len(x)
    print(f"{args.run_dir.name}: {n} {task.name} puzzles, {steps} supervision steps, batch {n}")
    print("| engine | ms / puzzle | puzzles / s | exact acc |")
    print("|---|---:|---:|---:|")
    for name, t in [("PyTorch CPU", t_torch), ("ONNX Runtime CPU", t_onnx)]:
        print(f"| {name} | {t * 1000 / n:.2f} | {n / t:,.0f} | {acc:.3f} |")
    ms = t_classical * 1000 / n
    print(f"| classical backtracking | {ms:.2f} | {n / t_classical:,.0f} | 1.000 |")
    print(f"ONNX vs PyTorch: max logit diff {diff:.1e}, same answers on {agree:.1%} of puzzles")


if __name__ == "__main__":
    main()
