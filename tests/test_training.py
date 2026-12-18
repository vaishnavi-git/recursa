import json
import math

import numpy as np
import pytest
import torch

from recursa.checkpoint import load_checkpoint, read_metrics
from recursa.config import load_config
from recursa.data import load_split
from recursa.training.losses import halt_loss, stablemax_cross_entropy, token_loss
from recursa.training.trainer import _lr_lambda

from .conftest import ROOT


def test_stablemax_is_a_proper_distribution():
    logits = torch.randn(5, 7) * 3
    targets = torch.randint(0, 7, (5,))
    nll = stablemax_cross_entropy(logits, targets)
    assert (nll > 0).all() and torch.isfinite(nll).all()
    s = torch.where(logits >= 0, logits + 1, 1 / (1 - logits))
    probs = s / s.sum(-1, keepdim=True)
    assert torch.allclose(nll, -probs.gather(1, targets[:, None]).squeeze(1).log(), atol=1e-6)


def test_token_and_halt_losses():
    logits = torch.zeros(2, 4, 3, requires_grad=True)
    targets = torch.zeros(2, 4, dtype=torch.long)
    for kind in ("softmax", "stablemax"):
        loss = token_loss(logits, targets, kind)
        assert loss.shape == (2,)
        assert torch.allclose(loss, torch.full((2,), math.log(3)), atol=1e-5)
    with pytest.raises(ValueError):
        token_loss(logits, targets, "hinge")
    h = halt_loss(torch.tensor([10.0, -10.0]), torch.tensor([True, False]))
    assert (h < 1e-3).all()


def test_lr_schedule_warms_up_then_decays():
    cfg = load_config(
        None, ["train.steps=100", "train.warmup_steps=10", "train.min_lr_ratio=0.1"]
    ).train
    f = _lr_lambda(cfg)
    assert f(0) < f(9) <= 1.0
    assert f(10) == pytest.approx(1.0)
    assert f(100) == pytest.approx(0.1)


def test_config_overrides_and_errors(tmp_path):
    cfg = load_config(ROOT / "configs" / "sudoku6_trm.yaml", ["train.steps=7", "model.mixer=mlp"])
    assert cfg.train.steps == 7 and cfg.model.mixer == "mlp" and cfg.data.task == "sudoku6"
    with pytest.raises(ValueError):
        load_config(None, ["train.stepz=1"])
    with pytest.raises(ValueError):
        load_config(None, ["no-equals-sign"])


def test_every_shipped_config_is_valid():
    for path in (ROOT / "configs").glob("*.yaml"):
        load_config(path)


def test_data_cache_and_disjoint_splits(tmp_path):
    cfg = load_config(
        None,
        [
            f"data.cache_dir={tmp_path}",
            "data.task=sudoku4",
            "data.train_size=40",
            "data.test_size=20",
            "data.workers=1",
        ],
    ).data
    train, test = load_split(cfg, "train"), load_split(cfg, "test")
    assert len(list(tmp_path.glob("*.npz"))) == 2
    train_rows = {r.tobytes() for r in train.inputs}
    assert not any(r.tobytes() in train_rows for r in test.inputs)
    again = load_split(cfg, "train")
    assert np.array_equal(again.inputs, train.inputs)


def test_smoke_training_writes_artifacts(smoke_run):
    for name in ("model.safetensors", "config.json", "eval.json", "metrics.jsonl"):
        assert (smoke_run / name).exists(), name
    report = json.loads((smoke_run / "eval.json").read_text())
    test = report["test"]
    assert len(test["exact_accuracy"]) == 2 * report["trained_sup_steps"]
    assert 0 <= test["final_exact"] <= 1
    metrics = read_metrics(smoke_run)
    assert any("eval_exact" in m for m in metrics) and any("loss" in m for m in metrics)
    _model, _cfg, task, meta = load_checkpoint(smoke_run)
    assert meta["parameters"] > 0 and task.name == "sudoku4"


@pytest.mark.slow
def test_training_actually_learns(tmp_path):
    """A few hundred steps on 4x4 Sudoku should beat chance by a wide margin."""
    from recursa.training.trainer import Trainer

    cfg = load_config(
        ROOT / "configs" / "smoke.yaml",
        [
            f"out_dir={tmp_path}",
            f"data.cache_dir={tmp_path / 'data'}",
            "train.steps=300",
            "train.eval_every=300",
            "model.d_model=64",
            "model.n_layers=2",
            "data.train_size=256",
            "data.test_size=64",
            "train.n_sup=4",
            "train.lr=2e-3",
            "train.warmup_steps=20",
        ],
    )
    report = Trainer(cfg, progress=False).train()
    assert report["test"]["cell_accuracy"][3] > 0.5  # chance is 0.25
