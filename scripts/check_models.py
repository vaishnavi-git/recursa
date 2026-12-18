"""Load every shipped model and check it still solves fresh puzzles.

Guards against a refactor silently breaking compatibility with the weights in
``models/``. Thresholds sit well below the measured accuracy (see eval.json).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from recursa.inference import Solver

ROOT = Path(__file__).resolve().parents[1] / "models"
N_PUZZLES = 20


def main() -> int:
    failures = 0
    for run_dir in sorted(p for p in ROOT.iterdir() if (p / "model.safetensors").exists()):
        solver = Solver.from_dir(run_dir)
        task, cfg = solver.task, solver.cfg
        inputs, labels = task.generate(N_PUZZLES, seed=424242, difficulty=cfg.data.difficulty)
        solved = sum(
            np.array_equal(solver.solve(x).final, y) for x, y in zip(inputs, labels, strict=True)
        )
        reference = solver.meta.get("expected_min_solved", 0.0)
        ok = solved / N_PUZZLES >= reference
        failures += not ok
        status = "ok " if ok else "BAD"
        print(f"{status} {run_dir.name:24s} solved {solved}/{N_PUZZLES} (min {reference:.0%})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
