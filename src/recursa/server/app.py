"""FastAPI app: REST API + the single-page UI in ``static/``."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from recursa import __version__
from recursa.checkpoint import CONFIG, EVAL, WEIGHTS, read_json, read_metrics
from recursa.inference import MAX_STEPS, Solver
from recursa.interpret import peer_mass
from recursa.tasks import SudokuTask, available_tasks, get_task

STATIC = Path(__file__).parent / "static"
MAX_CURVE_POINTS = 300


class PuzzleRequest(BaseModel):
    task: str = "sudoku6"
    difficulty: Literal["easy", "medium", "hard"] = "hard"
    seed: int | None = Field(None, ge=0, le=2**31 - 1)


class SolveRequest(BaseModel):
    model_id: str
    inputs: list[int] = Field(..., min_length=1, max_length=4096)
    max_steps: int | None = Field(None, ge=1, le=MAX_STEPS)
    stop_on_halt: bool = False


class AttentionRequest(BaseModel):
    model_id: str
    inputs: list[int] = Field(..., min_length=1, max_length=4096)
    max_steps: int | None = Field(None, ge=1, le=MAX_STEPS)


class ClassicalRequest(BaseModel):
    task: str
    inputs: list[int] = Field(..., min_length=1, max_length=4096)


class ModelRegistry:
    """Discovers checkpoint folders and loads each model once, on first use."""

    def __init__(self, root: Path, device: str = "cpu"):
        self.root, self.device = Path(root), device
        self._solvers: dict[str, Solver] = {}
        self._lock = threading.Lock()

    def ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(
            d.name for d in self.root.iterdir() if (d / CONFIG).exists() and (d / WEIGHTS).exists()
        )

    def get(self, model_id: str) -> Solver:
        if model_id not in self.ids():
            raise HTTPException(404, f"unknown model {model_id!r}")
        with self._lock:
            if model_id not in self._solvers:
                self._solvers[model_id] = Solver.from_dir(self.root / model_id, self.device)
            return self._solvers[model_id]

    def summary(self, model_id: str) -> dict:
        d = self.root / model_id
        meta = read_json(d / CONFIG, {})
        report = read_json(d / EVAL, {})
        m = meta.get("config", {}).get("model", {})
        info = {
            "id": model_id,
            "task": meta.get("task"),
            "arch": m.get("arch"),
            "mixer": m.get("mixer"),
            "parameters": meta.get("parameters"),
            "recursion_depth": meta.get("recursion_depth"),
            "difficulty": meta.get("config", {}).get("data", {}).get("difficulty"),
            "trained_sup_steps": meta.get("config", {}).get("train", {}).get("n_sup"),
        }
        if report:
            test, k = report["test"], report["trained_sup_steps"] - 1
            info.update(
                exact_accuracy=test["exact_accuracy"][k],
                cell_accuracy=test["cell_accuracy"][k],
                halted_accuracy=test["halted_accuracy"],
                train_seconds=report.get("train_seconds"),
                test_size=test["n_puzzles"],
            )
        return info


def model_detail(registry: ModelRegistry, model_id: str) -> dict:
    d = registry.root / model_id
    metrics = read_metrics(d)
    return {
        **registry.summary(model_id),
        "config": read_json(d / CONFIG, {}).get("config"),
        "eval": read_json(d / EVAL, {}),
        "train_curve": _subsample(metrics, ("loss", "train_cell_acc", "train_exact")),
        "eval_curve": _subsample(metrics, ("eval_cell_acc", "eval_exact")),
    }


def _subsample(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    rows = [r for r in rows if all(k in r for k in keys)]
    stride = max(1, len(rows) // MAX_CURVE_POINTS)
    return [{k: r[k] for k in ("step", *keys)} for r in rows[::stride]]


def create_app(models_dir: str | Path = "models", device: str = "cpu") -> FastAPI:
    registry = ModelRegistry(Path(models_dir), device)
    app = FastAPI(
        title="Recursa",
        version=__version__,
        description="Tiny recursive reasoning models: solve puzzles and inspect every step.",
    )
    app.state.registry = registry

    def check_inputs(task, inputs: list[int]) -> np.ndarray:
        arr = np.asarray(inputs, dtype=np.int64)
        try:
            task.validate_inputs(arr)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return arr

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "models": len(registry.ids())}

    @app.get("/api/tasks")
    def tasks():
        return [get_task(name).describe() for name in available_tasks()]

    @app.get("/api/models")
    def models():
        return [registry.summary(i) for i in registry.ids()]

    @app.get("/api/models/{model_id}")
    def get_model_detail(model_id: str):
        if model_id not in registry.ids():
            raise HTTPException(404, f"unknown model {model_id!r}")
        return model_detail(registry, model_id)

    @app.post("/api/puzzles")
    def new_puzzle(req: PuzzleRequest):
        try:
            task = get_task(req.task)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        seed = req.seed if req.seed is not None else int(time.time_ns() % 2**31)
        inputs, labels = task.generate(1, seed=seed, difficulty=req.difficulty)
        return {
            "task": task.name,
            "seed": seed,
            "difficulty": req.difficulty,
            "inputs": inputs[0].tolist(),
            "solution": labels[0].tolist(),
        }

    @app.post("/api/classical")
    def classical(req: ClassicalRequest):
        try:
            task = get_task(req.task)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        x = check_inputs(task, req.inputs)
        start = time.perf_counter()
        solution = task.solve_classical(x)
        ms = (time.perf_counter() - start) * 1000
        out = {"solution": None if solution is None else solution.tolist(), "ms": round(ms, 3)}
        if isinstance(task, SudokuTask):
            out["unique"] = task.count_solutions(x) == 1
        return out

    @app.post("/api/solve")
    def solve(req: SolveRequest):
        solver = registry.get(req.model_id)
        x = check_inputs(solver.task, req.inputs)
        start = time.perf_counter()
        trace = solver.solve(x, req.max_steps, req.stop_on_halt)
        out = trace.to_dict()
        out["ms"] = round((time.perf_counter() - start) * 1000, 2)
        return out

    @app.post("/api/attention")
    def attention(req: AttentionRequest):
        """Head-averaged attention per layer, and how much of it follows the puzzle's rules."""
        solver = registry.get(req.model_id)
        x = check_inputs(solver.task, req.inputs)
        try:
            maps = solver.attention(x, req.max_steps)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        scores, uniform = peer_mass(solver.task, maps)
        return {
            "layers": [
                {
                    "name": name,
                    "mean": np.round(m.mean(axis=0), 4).tolist(),
                    "peer_mass": scores.get(name),
                }
                for name, m in maps.items()
            ],
            "uniform_peer_mass": None if np.isnan(uniform) else uniform,
        }

    @app.post("/api/solve/stream")
    def solve_stream(req: SolveRequest):
        """Newline-delimited JSON: one line per supervision step, then a summary line."""
        solver = registry.get(req.model_id)
        x = check_inputs(solver.task, req.inputs)

        def lines():
            last = None
            for step in solver.iter_steps(x, req.max_steps, req.stop_on_halt):
                last = step
                yield json.dumps({"type": "step", **step.__dict__}) + "\n"
            yield json.dumps({"type": "done", "solved": bool(last and last.valid)}) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
