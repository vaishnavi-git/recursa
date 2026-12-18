"""Non-recursive baselines for Sudoku.

* ``classical``: exact backtracking search (the upper bound, and a speed reference).
* ``<model> one-shot``: a scikit-learn classifier predicts every blank cell at
  once from hand-made constraint features (candidates left, hidden singles).
* ``<model> iterative``: the same classifier, but it commits only its most
  confident cells, recomputes the features and repeats - a hand-built form of
  iterative refinement that is a useful contrast to learned recursion.
"""

from __future__ import annotations

import time

import numpy as np

from recursa.config import DataConfig
from recursa.data import load_split
from recursa.tasks import SudokuTask, get_task


def cell_features(task: SudokuTask, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Features for every blank cell: candidate bits, candidate count, hidden singles."""
    n, br, bc = task.size, task.box_rows, task.box_cols
    g = grid.reshape(n, n)
    digits = np.arange(1, n + 1)
    row_has = (g[:, :, None] == digits).any(axis=1)  # (n, n): row r has digit d
    col_has = (g[:, :, None] == digits).any(axis=0)
    box_has = np.zeros((n, n), dtype=bool)
    box_id = np.zeros((n, n), dtype=np.int64)
    for b, (r0, c0) in enumerate((r, c) for r in range(0, n, br) for c in range(0, n, bc)):
        block = g[r0 : r0 + br, c0 : c0 + bc]
        box_has[b] = (block.ravel()[:, None] == digits).any(axis=0)
        box_id[r0 : r0 + br, c0 : c0 + bc] = b
    blank = g == 0
    cand = blank[:, :, None] & ~row_has[:, None, :] & ~col_has[None, :, :] & ~box_has[box_id]
    row_count = cand.sum(axis=1, keepdims=True)  # places left for digit d in the row
    col_count = cand.sum(axis=0, keepdims=True)
    box_count = np.zeros((n, n), dtype=np.int64)
    np.add.at(box_count, box_id.ravel(), cand.reshape(n * n, n))
    hidden_row = cand & (row_count == 1)
    hidden_col = cand & (col_count == 1)
    hidden_box = cand & (box_count[box_id] == 1)
    feats = np.concatenate(
        [cand, cand.sum(-1, keepdims=True), hidden_row, hidden_col, hidden_box], axis=-1
    ).reshape(n * n, -1)
    idx = np.flatnonzero(blank.ravel())
    return feats[idx].astype(np.float32), idx


def _make_model(kind: str):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=0
        )
    if kind == "logreg":
        return LogisticRegression(max_iter=2000)
    raise ValueError("model must be hgb, rf or logreg")


def iterative_fill(task: SudokuTask, clf, grid: np.ndarray, sure: float = 0.98) -> np.ndarray:
    g = grid.copy()
    while (g == 0).any():
        feats, idx = cell_features(task, g)
        proba = clf.predict_proba(feats)
        best = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        commit = np.flatnonzero(conf >= sure)
        if commit.size == 0:
            commit = np.array([conf.argmax()])
        g[idx[commit]] = clf.classes_[best[commit]]
    return g


def run_baselines(task_name: str, difficulty: str, train_size: int, test_size: int, kind: str):
    task = get_task(task_name)
    if not isinstance(task, SudokuTask):
        raise ValueError("the scikit-learn baselines are defined for Sudoku tasks")
    cfg = DataConfig(
        task=task_name, difficulty=difficulty, train_size=train_size, test_size=test_size
    )
    train, test = load_split(cfg, "train"), load_split(cfg, "test")

    feats, targets = [], []
    for x, y in zip(train.inputs, train.labels, strict=True):
        f, idx = cell_features(task, x)
        feats.append(f)
        targets.append(y[idx])
    clf = _make_model(kind).fit(np.concatenate(feats), np.concatenate(targets))

    rows = []

    def score(name: str, solve):
        start = time.perf_counter()
        preds = np.stack([solve(x) for x in test.inputs])
        ms = (time.perf_counter() - start) * 1000 / len(test)
        mask = test.inputs == 0
        cell = float(((preds == test.labels) & mask).sum() / mask.sum())
        exact = float((preds == test.labels).all(axis=1).mean())
        rows.append({"method": name, "cell_acc": cell, "exact_acc": exact, "ms": ms})

    def one_shot(x):
        out = x.copy()
        f, idx = cell_features(task, x)
        out[idx] = clf.predict(f)
        return out

    score("classical backtracking", task.solve_classical)
    score(f"{kind} one-shot", one_shot)
    score(f"{kind} iterative", lambda x: iterative_fill(task, clf, x))
    return {"task": task_name, "difficulty": difficulty, "rows": rows}
