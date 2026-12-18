import json
import shutil

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from recursa.cli import app as cli_app
from recursa.inference import Solver
from recursa.server.app import create_app
from recursa.tasks import get_task


@pytest.fixture(scope="module")
def models_dir(smoke_run, tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    shutil.copytree(smoke_run, root / "smoke-trm")
    (root / "not-a-model").mkdir()
    return root


@pytest.fixture(scope="module")
def client(models_dir):
    return TestClient(create_app(models_dir))


def puzzle(seed=0):
    x, y = get_task("sudoku4").generate(1, seed=seed, difficulty="easy")
    return x[0].tolist(), y[0].tolist()


def test_solver_trace(smoke_run):
    solver = Solver.from_dir(smoke_run)
    x, _ = puzzle()
    trace = solver.solve(np.array(x), max_steps=5)
    assert [s.step for s in trace.steps] == [1, 2, 3, 4, 5]
    assert len(trace.final) == 16
    assert all(0 <= c <= 1 for s in trace.steps for c in s.confidence)
    assert trace.steps[0].changed >= 0
    with pytest.raises(ValueError):
        solver.solve(np.zeros(5, dtype=np.int64))


def test_health_tasks_models(client):
    assert client.get("/api/health").json()["models"] == 1
    tasks = {t["name"]: t for t in client.get("/api/tasks").json()}
    assert tasks["sudoku9"]["box_rows"] == 3 and tasks["maze11"]["kind"] == "maze"
    models = client.get("/api/models").json()
    assert [m["id"] for m in models] == ["smoke-trm"]
    assert models[0]["task"] == "sudoku4" and "exact_accuracy" in models[0]


def test_model_detail_and_404(client):
    detail = client.get("/api/models/smoke-trm").json()
    assert detail["config"]["model"]["arch"] == "trm"
    assert detail["train_curve"] and "loss" in detail["train_curve"][0]
    assert client.get("/api/models/nope").status_code == 404
    assert (
        client.post("/api/solve", json={"model_id": "nope", "inputs": [0] * 16}).status_code == 404
    )


def test_puzzle_and_classical(client):
    p = client.post(
        "/api/puzzles", json={"task": "sudoku6", "difficulty": "hard", "seed": 7}
    ).json()
    assert len(p["inputs"]) == 36 and p["seed"] == 7
    again = client.post(
        "/api/puzzles", json={"task": "sudoku6", "difficulty": "hard", "seed": 7}
    ).json()
    assert again["inputs"] == p["inputs"]
    c = client.post("/api/classical", json={"task": "sudoku6", "inputs": p["inputs"]}).json()
    assert c["solution"] == p["solution"] and c["unique"] is True
    maze = client.post("/api/puzzles", json={"task": "maze9", "difficulty": "easy"}).json()
    mc = client.post("/api/classical", json={"task": "maze9", "inputs": maze["inputs"]}).json()
    assert mc["solution"] == maze["solution"]
    assert client.post("/api/puzzles", json={"task": "go"}).status_code == 422
    assert (
        client.post("/api/classical", json={"task": "sudoku4", "inputs": [0] * 3}).status_code
        == 422
    )


def test_solve_and_stream(client):
    x, _ = puzzle(1)
    r = client.post("/api/solve", json={"model_id": "smoke-trm", "inputs": x, "max_steps": 4})
    assert r.status_code == 200
    body = r.json()
    assert len(body["steps"]) == 4 and isinstance(body["solved"], bool)
    with client.stream(
        "POST", "/api/solve/stream", json={"model_id": "smoke-trm", "inputs": x, "max_steps": 3}
    ) as s:
        lines = [json.loads(line) for line in s.iter_lines() if line]
    assert [m["type"] for m in lines] == ["step", "step", "step", "done"]
    bad = client.post("/api/solve", json={"model_id": "smoke-trm", "inputs": [99] * 16})
    assert bad.status_code == 422
    too_many = client.post(
        "/api/solve", json={"model_id": "smoke-trm", "inputs": x, "max_steps": 999}
    )
    assert too_many.status_code == 422


def test_index_and_static(client):
    page = client.get("/")
    assert page.status_code == 200 and "Recursa" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_empty_models_dir(tmp_path):
    c = TestClient(create_app(tmp_path / "missing"))
    assert c.get("/api/models").json() == []


def test_onnx_export_matches_torch(smoke_run, tmp_path):
    pytest.importorskip("onnxruntime")
    from recursa.export import OnnxSolver, export_onnx

    path, diff = export_onnx(smoke_run, steps=3, output=tmp_path / "m.onnx")
    assert path.exists() and diff < 1e-3
    preds, halt = OnnxSolver(path).predict(np.array([puzzle(2)[0], puzzle(3)[0]]))
    assert preds.shape == (2, 16) and halt.shape == (2, 3)


def test_cli_commands(smoke_run):
    runner = CliRunner()
    r = runner.invoke(cli_app, ["generate", "--task", "sudoku4", "-n", "1"])
    assert r.exit_code == 0 and len(r.output.strip()) > 0
    r = runner.invoke(cli_app, ["compare", str(smoke_run)])
    assert r.exit_code == 0 and "smoke" in r.output
    r = runner.invoke(cli_app, ["solve", str(smoke_run), "--steps", "2"])
    assert r.exit_code == 0 and "step  2" in r.output
    r = runner.invoke(cli_app, ["generate", "--task", "maze9", "-n", "1"])
    assert r.exit_code == 0 and "S" in r.output


def test_attention_endpoint(client):
    x, _ = puzzle(4)
    r = client.post("/api/attention", json={"model_id": "smoke-trm", "inputs": x, "max_steps": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["uniform_peer_mass"] > 0
    layer = body["layers"][0]
    assert len(layer["mean"]) == 16 and len(layer["mean"][0]) == 16
    assert abs(sum(layer["mean"][3]) - 1) < 1e-2  # each row is a distribution
    assert len(layer["peer_mass"]) == 2  # one score per head
