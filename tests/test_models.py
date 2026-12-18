import pytest
import torch

from recursa.config import ModelConfig
from recursa.models import ARCHITECTURES, build_model, count_parameters
from recursa.models.layers import SSDMixer
from recursa.tasks import get_task

SPEC = get_task("sudoku4").spec


def small(**kw) -> ModelConfig:
    base = dict(
        d_model=32,
        n_heads=2,
        n_layers=1,
        n_latent=2,
        n_recursions=2,
        loops=2,
        ssd_head_dim=16,
        ssd_state=8,
    )
    base.update(kw)
    return ModelConfig(**base)


@pytest.mark.parametrize("arch", sorted(ARCHITECTURES))
@pytest.mark.parametrize("mixer", ["attention", "mlp", "ssd", "hybrid"])
def test_shapes_and_backward(arch, mixer):
    model = build_model(small(arch=arch, mixer=mixer, n_layers=2), SPEC)
    tokens = torch.randint(0, SPEC.vocab_size, (3, SPEC.seq_len))
    logits, halts = model(tokens, n_steps=3)
    assert logits.shape == (3, 3, SPEC.seq_len, SPEC.vocab_size)
    assert halts.shape == (3, 3)
    carry = model.initial_carry(3, "cpu")
    new_carry, step_logits, halt = model.step(carry, tokens)
    assert all(not c.requires_grad for c in new_carry), "carry must be detached between steps"
    (step_logits.sum() + halt.sum()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_halt_head_starts_conservative():
    model = build_model(small(), SPEC)
    _, halts = model(torch.zeros(2, SPEC.seq_len, dtype=torch.long), n_steps=1)
    assert torch.sigmoid(halts).max() < 0.01


def test_trm_backprops_only_through_last_recursion():
    """Extra no-grad recursions must not add parameters to the autograd graph."""
    torch.manual_seed(0)
    tokens = torch.randint(0, SPEC.vocab_size, (2, SPEC.seq_len))
    grads = []
    for t in (1, 3):
        torch.manual_seed(0)
        model = build_model(small(n_recursions=t), SPEC)
        carry = model.initial_carry(2, "cpu")
        _, logits, _ = model.step(carry, tokens)
        assert logits.grad_fn is not None
        logits.sum().backward()
        grads.append(sum(int(p.grad is not None) for p in model.parameters()))
    assert grads[0] == grads[1]


def test_recursion_depth_counts():
    assert (
        build_model(
            small(arch="trm", n_layers=2, n_latent=6, n_recursions=3), SPEC
        ).recursion_depth()
        == 42
    )
    assert build_model(small(arch="looped", n_layers=2, loops=4), SPEC).recursion_depth() == 8
    assert build_model(small(arch="transformer", n_layers=8), SPEC).recursion_depth() == 8


def test_hrm_has_two_networks():
    trm = build_model(small(arch="trm"), SPEC)
    hrm = build_model(small(arch="hrm"), SPEC)
    assert count_parameters(hrm) > count_parameters(trm)


def _naive_ssd(x_dt, a, cb):
    """Sequential selective-scan reference for SSDMixer._scan (one direction)."""
    b, l, _h, _p = x_dt.shape
    out = torch.zeros_like(x_dt)
    for t in range(l):
        for s in range(t + 1):
            decay = torch.exp(a[:, s + 1 : t + 1].sum(dim=1))  # (b, h)
            out[:, t] += (cb[:, t, s].view(b, 1, 1) * decay.unsqueeze(-1)) * x_dt[:, s]
    return out


def test_ssd_dual_form_matches_recurrence():
    torch.manual_seed(0)
    b, l, h, p = 2, 7, 3, 4
    x_dt = torch.randn(b, l, h, p)
    a = -torch.rand(b, l, h)
    cb = torch.randn(b, l, l)
    assert torch.allclose(SSDMixer._scan(x_dt, a, cb), _naive_ssd(x_dt, a, cb), atol=1e-5)


def test_ssd_mixer_is_bidirectional():
    torch.manual_seed(0)
    mixer = SSDMixer(dim=16, state=4, head_dim=8, expand=2).eval()
    x = torch.randn(1, 10, 16)
    base = mixer(x)
    x2 = x.clone()
    x2[:, -1] += 1.0  # perturb the last position
    changed = (mixer(x2) - base).abs().sum(dim=-1)[0]
    assert changed[0] > 0, "first position must see the future (non-causal)"


def test_config_validation():
    with pytest.raises(ValueError):
        ModelConfig(d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        build_model(ModelConfig.model_construct(**{**small().model_dump(), "arch": "rnn"}), SPEC)
