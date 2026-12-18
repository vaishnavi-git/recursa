import numpy as np
import pytest

pytest.importorskip("sklearn")

from recursa.baselines.sklearn_baseline import cell_features, run_baselines
from recursa.tasks import SudokuTask


def test_cell_features_find_naked_and_hidden_singles():
    task = SudokuTask(4)
    grid = np.array([[1, 2, 3, 0], [3, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]).ravel()
    feats, idx = cell_features(task, grid)
    assert list(idx) == [i for i in range(16) if grid[i] == 0]
    first = feats[0]  # cell 3 can only be a 4
    assert first[:4].tolist() == [0, 0, 0, 1] and first[4] == 1
    assert feats.shape[1] == 4 + 1 + 3 * 4


def test_run_baselines_small(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = run_baselines("sudoku4", "easy", train_size=40, test_size=10, kind="logreg")
    rows = {r["method"]: r for r in report["rows"]}
    assert rows["classical backtracking"]["exact_acc"] == 1.0
    assert 0 <= rows["logreg iterative"]["cell_acc"] <= 1
    with pytest.raises(ValueError):
        run_baselines("maze9", "easy", 10, 5, "logreg")
