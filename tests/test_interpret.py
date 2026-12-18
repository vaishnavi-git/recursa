import numpy as np
import pytest
import torch

from recursa.config import ModelConfig
from recursa.interpret import attention_layers, attention_maps, peer_mask, peer_mass
from recursa.models import build_model
from recursa.tasks import get_task


def test_peer_mask_counts():
    mask = peer_mask(get_task("sudoku9"))
    assert mask.shape == (81, 81)
    assert (mask.sum(axis=1) == 20).all()  # 8 in row + 8 in column + 4 more in the box
    assert not mask.diagonal().any()
    assert peer_mask(get_task("maze9")) is None


def test_attention_maps_shapes_and_cleanup():
    task = get_task("sudoku4")
    cfg = ModelConfig(d_model=32, n_heads=2, n_layers=2, n_latent=2, n_recursions=2)
    model = build_model(cfg, task.spec).eval()
    maps = attention_maps(model, torch.zeros(3, 16, dtype=torch.long), n_steps=2)
    assert set(maps) == {"net.layers.0", "net.layers.1"}
    for heads in maps.values():
        assert heads.shape == (2, 16, 16)
        assert np.allclose(heads.sum(axis=-1), 1, atol=1e-4)
    assert all(layer.record is None for layer in attention_layers(model).values())


def test_peer_mass_of_a_perfect_head():
    task = get_task("sudoku4")
    mask = peer_mask(task).astype(float)
    perfect = mask / mask.sum(axis=1, keepdims=True)
    scores, uniform = peer_mass(task, {"layer": perfect[None]})
    assert scores["layer"] == [1.0]
    assert uniform == pytest.approx(7 / 16)


def test_models_without_attention_are_rejected():
    task = get_task("sudoku4")
    model = build_model(ModelConfig(d_model=32, n_heads=2, mixer="mlp"), task.spec)
    with pytest.raises(ValueError):
        attention_maps(model, torch.zeros(1, 16, dtype=torch.long), 1)
