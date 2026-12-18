"""Command line interface: ``recursa --help``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console()


@app.command()
def train(
    config: Path = typer.Argument(..., exists=True, help="YAML experiment config"),
    set_: list[str] = typer.Option([], "--set", "-s", help="override, e.g. train.steps=200"),
) -> None:
    """Train a model with deep supervision and save the best checkpoint."""
    from recursa.config import load_config
    from recursa.training.trainer import Trainer

    cfg = load_config(config, set_)
    Trainer(cfg).train()


@app.command("eval")
def evaluate_cmd(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    steps: int = typer.Option(0, help="supervision steps (0 = 2x the trained number)"),
    n: int = typer.Option(500, "--n", "-n", help="test puzzles"),
    difficulty: str = typer.Option("", help="override test difficulty"),
    device: str = typer.Option("auto"),
    output: Path | None = typer.Option(None, help="write the result as JSON"),
) -> None:
    """Accuracy after every supervision step (test-time compute curve)."""
    from recursa.checkpoint import load_checkpoint
    from recursa.data import load_split
    from recursa.evaluation import evaluate
    from recursa.utils import resolve_device

    dev = resolve_device(device)
    model, cfg, task, _ = load_checkpoint(run_dir, dev)
    data_cfg = cfg.data.model_copy(
        update={"test_size": n, **({"difficulty": difficulty} if difficulty else {})}
    )
    split = load_split(data_cfg, "test")
    steps = steps or cfg.train.n_sup * 2
    result = evaluate(model, task, split.inputs, split.labels, steps, dev)
    table = Table(title=f"{run_dir.name} on {len(split)} {data_cfg.difficulty} {task.name} puzzles")
    for col in ("step", "cell acc", "exact acc", "halt rate"):
        table.add_column(col, justify="right")
    for i in range(steps):
        marker = " *" if i + 1 == cfg.train.n_sup else ""
        table.add_row(
            f"{i + 1}{marker}",
            f"{result.cell_accuracy[i]:.3f}",
            f"{result.exact_accuracy[i]:.3f}",
            f"{result.halt_rate[i]:.3f}",
        )
    console.print(table)
    console.print(
        f"halted accuracy {result.halted_accuracy:.3f} at mean step {result.mean_halt_step:.2f}; "
        f"rule-valid answers {result.valid_rate:.3f}   (* = steps used in training)"
    )
    if output:
        output.write_text(json.dumps(result.to_dict(), indent=2))


@app.command()
def generate(
    task: str = typer.Option("sudoku9"),
    difficulty: str = typer.Option("hard"),
    n: int = typer.Option(3, "--n", "-n", min=1),
    seed: int = typer.Option(0),
) -> None:
    """Print freshly generated puzzles and their solutions."""
    from recursa.tasks import get_task

    t = get_task(task)
    inputs, labels = t.generate(n, seed=seed, difficulty=difficulty)
    for x, y in zip(inputs, labels, strict=True):
        console.print(_render(t, x), "\n", _render(t, y), "\n")


@app.command()
def solve(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    puzzle: str = typer.Option("", help="puzzle as a string of cells (Sudoku: '.' or 0 = blank)"),
    seed: int = typer.Option(0, help="generate a puzzle with this seed if none is given"),
    steps: int = typer.Option(0),
    device: str = typer.Option("cpu"),
) -> None:
    """Watch a model refine its answer step by step."""
    from recursa.inference import Solver

    solver = Solver.from_dir(run_dir, device)
    t = solver.task
    if puzzle:
        x = t.from_string(puzzle) if hasattr(t, "from_string") else np.array(json.loads(puzzle))
    else:
        x = t.generate(1, seed=seed, difficulty=solver.cfg.data.difficulty)[0][0]
    console.print(f"[bold]puzzle[/bold]\n{_render(t, x)}\n")
    trace = solver.solve(x, max_steps=steps or None)
    for s in trace.steps:
        console.print(
            f"step {s.step:>2}  changed {s.changed:>3}  confidence {np.mean(s.confidence):.3f}  "
            f"halt p {s.halt_prob:.2f}  "
            + ("[green]valid[/green]" if s.valid else "[red]invalid[/red]")
        )
    console.print(f"\n[bold]answer[/bold] ({'solved' if trace.solved else 'not solved'})")
    console.print(_render(t, np.array(trace.final)))


@app.command()
def baseline(
    task: str = typer.Option("sudoku6"),
    difficulty: str = typer.Option("hard"),
    train_size: int = typer.Option(1000),
    test_size: int = typer.Option(200),
    model: str = typer.Option("hgb", help="hgb | rf | logreg"),
) -> None:
    """Classical solver and scikit-learn per-cell classifiers, for comparison."""
    from recursa.baselines.sklearn_baseline import run_baselines

    report = run_baselines(task, difficulty, train_size, test_size, model)
    table = Table(title=f"baselines on {task} ({difficulty})")
    for col in ("method", "cell acc", "exact acc", "ms / puzzle"):
        table.add_column(col, justify="right")
    for row in report["rows"]:
        table.add_row(
            row["method"], f"{row['cell_acc']:.3f}", f"{row['exact_acc']:.3f}", f"{row['ms']:.2f}"
        )
    console.print(table)


@app.command()
def attention(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    n: int = typer.Option(64, "--n", "-n", help="puzzles to average over"),
    device: str = typer.Option("cpu"),
) -> None:
    """Score attention heads against the Sudoku rules (share of attention on row/col/box peers)."""
    import torch

    from recursa.checkpoint import load_checkpoint
    from recursa.interpret import attention_maps, peer_mass

    model, cfg, task, _ = load_checkpoint(run_dir, device)
    x, _ = task.generate(n, seed=2024, difficulty=cfg.data.difficulty)
    maps = attention_maps(model, torch.from_numpy(x).to(device), cfg.train.n_sup)
    scores, uniform = peer_mass(task, maps)
    if not scores:
        console.print("peer scores are defined for Sudoku tasks only")
        return
    table = Table(
        title=f"{run_dir.name}: attention on row/column/box peers (uniform = {uniform:.2f})"
    )
    table.add_column("layer")
    for h in range(len(next(iter(scores.values())))):
        table.add_column(f"head {h}", justify="right")
    for name, heads in scores.items():
        table.add_row(name, *[f"{v:.2f}" for v in heads])
    console.print(table)


@app.command()
def export(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    steps: int = typer.Option(0, help="unrolled supervision steps (0 = trained number)"),
    output: Path | None = typer.Option(None),
) -> None:
    """Export to ONNX (recursion unrolled) and check parity with ONNX Runtime."""
    from recursa.export import export_onnx

    path, max_diff = export_onnx(run_dir, steps or None, output)
    console.print(f"wrote {path}  (max |torch - onnxruntime| logit diff {max_diff:.2e})")


@app.command()
def serve(
    models: Path = typer.Option(Path("models"), help="folder of checkpoint directories"),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """Start the web app and REST API."""
    import uvicorn

    from recursa.server.app import create_app

    uvicorn.run(create_app(models), host=host, port=port)


@app.command()
def compare(run_dirs: list[Path] = typer.Argument(..., exists=True, file_okay=False)) -> None:
    """Markdown table comparing finished runs (reads each run's eval.json)."""
    from recursa.checkpoint import read_json

    cols = "run|arch|mixer|params|depth/step|cell acc|exact @N|exact @2N|halted acc|train time"
    print("| " + " | ".join(cols.split("|")) + " |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for d in run_dirs:
        meta, report = read_json(d / "config.json", {}), read_json(d / "eval.json", {})
        if not meta or not report:
            continue
        test, k = report["test"], report["trained_sup_steps"] - 1
        m = meta["config"]["model"]
        print(
            f"| {d.name} | {m['arch']} | {m['mixer']} | {meta['parameters'] / 1e3:.0f}K | "
            f"{meta['recursion_depth']} | {test['cell_accuracy'][k]:.3f} | "
            f"{test['exact_accuracy'][k]:.3f} | {test['final_exact']:.3f} | "
            f"{test['halted_accuracy']:.3f} | {report['train_seconds'] / 60:.0f} min |"
        )


def _render(task, cells) -> str:
    names = task.spec.token_names
    grid = np.asarray(cells).reshape(task.spec.rows, task.spec.cols)
    if task.describe().get("kind") == "maze":
        glyph = {"wall": "█", "open": " ", "start": "S", "goal": "G", "path": "·", "pad": "?"}
        return "\n".join("".join(glyph[names[v]] for v in row) for row in grid)
    return "\n".join(" ".join(names[v] for v in row) for row in grid)


if __name__ == "__main__":
    app()
