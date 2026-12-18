from __future__ import annotations

from pathlib import Path

import pytest

from recursa.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def smoke_run(tmp_path_factory) -> Path:
    """Train the tiny smoke config once per test session and return its run dir."""
    from recursa.training.trainer import Trainer

    tmp = tmp_path_factory.mktemp("smoke")
    cfg = load_config(
        ROOT / "configs" / "smoke.yaml",
        [f"out_dir={tmp / 'runs'}", f"data.cache_dir={tmp / 'data'}"],
    )
    Trainer(cfg, progress=False).train()
    return cfg.run_dir
