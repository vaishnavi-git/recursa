"""Copy finished runs into models/ (the folder the server and Docker image ship).

Usage: python scripts/promote.py runs/sudoku6-trm [runs/... ...]

Only the files the app needs are copied (no TensorBoard events). The model's
config.json gets ``expected_min_solved``, a floor used by check_models.py: 75%
of the measured test exact accuracy, so CI notices if a code change breaks the
shipped weights without flaking on sampling noise.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

FILES = ("model.safetensors", "config.json", "eval.json", "metrics.jsonl")
DEST = Path(__file__).resolve().parents[1] / "models"


def promote(run_dir: Path) -> None:
    report = json.loads((run_dir / "eval.json").read_text())
    k = report["trained_sup_steps"] - 1
    exact = report["test"]["exact_accuracy"][k]
    out = DEST / run_dir.name
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(run_dir / name, out / name)
    meta = json.loads((out / "config.json").read_text())
    meta["expected_min_solved"] = round(0.75 * exact, 2)
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(f"{run_dir.name}: exact {exact:.3f} -> {out}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        promote(Path(arg))
