import numpy as np
import pytest

from recursa.tasks import MazeTask, SudokuTask, get_task
from recursa.tasks.maze import OPEN, PATH, WALL


@pytest.mark.parametrize("size,difficulty", [(4, "hard"), (6, "hard"), (9, "medium")])
def test_sudoku_puzzles_are_unique_and_labels_valid(size, difficulty):
    task = SudokuTask(size)
    inputs, labels = task.generate(8, seed=3, difficulty=difficulty)
    assert inputs.shape == labels.shape == (8, size * size)
    for x, y in zip(inputs, labels, strict=True):
        assert task.count_solutions(x) == 1
        assert task.is_valid(x, y)
        assert np.array_equal(task.solve_classical(x), y)
        assert (x == 0).any()


def test_sudoku_generation_is_deterministic():
    task = SudokuTask(6)
    a = task.generate(4, seed=11, difficulty="hard")
    b = task.generate(4, seed=11, difficulty="hard")
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_harder_sudoku_has_fewer_clues():
    task = SudokuTask(9)
    easy, _ = task.generate(6, seed=0, difficulty="easy")
    hard, _ = task.generate(6, seed=0, difficulty="hard")
    assert (hard == 0).sum() > (easy == 0).sum()


@pytest.mark.parametrize("size", [4, 6, 9])
def test_sudoku_augmentation_preserves_validity(size):
    task = SudokuTask(size)
    inputs, labels = task.generate(6, seed=5, difficulty="medium")
    ax, ay = task.augment(inputs, labels, np.random.default_rng(0))
    assert not np.array_equal(ax, inputs)
    for x, y in zip(ax, ay, strict=True):
        assert task.is_valid(x, y)
        assert task.count_solutions(x) == 1
    assert np.array_equal((ax == 0).sum(axis=1), (inputs == 0).sum(axis=1))


def test_sudoku_rejects_broken_answers():
    task = SudokuTask(4)
    x, y = (a[0] for a in task.generate(1, seed=1, difficulty="hard"))
    blanks = np.flatnonzero(x == 0)
    bad = y.copy()
    bad[blanks[0]], bad[blanks[1]] = bad[blanks[1]], bad[blanks[0]]
    if not np.array_equal(bad, y):
        assert not task.is_valid(x, bad)
    changed_given = y.copy()
    given = np.flatnonzero(x != 0)[0]
    changed_given[given] = changed_given[given] % 4 + 1
    assert not task.is_valid(x, changed_given)
    assert not task.is_valid(x, np.zeros_like(y))


def test_sudoku_string_round_trip():
    task = SudokuTask(9)
    x, _ = task.generate(1, seed=2, difficulty="hard")
    assert np.array_equal(task.from_string(task.to_string(x[0])), x[0])
    with pytest.raises(ValueError):
        task.from_string("123")
    with pytest.raises(ValueError):
        task.from_string("x" * 81)


def test_unsolvable_sudoku_returns_none():
    task = SudokuTask(4)
    grid = np.zeros(16, dtype=np.int64)
    grid[0] = grid[1] = 1  # two 1s in the first row
    assert task.solve_classical(grid) is None


@pytest.mark.parametrize("difficulty", ["easy", "medium", "hard"])
def test_maze_labels_are_unique_shortest_paths(difficulty):
    task = MazeTask(11)
    inputs, labels = task.generate(10, seed=4, difficulty=difficulty)
    for x, y in zip(inputs, labels, strict=True):
        assert task.is_valid(x, y)
        assert np.array_equal(task.solve_classical(x), y)
        assert (y == PATH).sum() >= 1


def test_maze_augmentation_and_broken_paths():
    task = MazeTask(9)
    inputs, labels = task.generate(6, seed=8, difficulty="hard")
    ax, ay = task.augment(inputs, labels, np.random.default_rng(1))
    assert all(task.is_valid(x, y) for x, y in zip(ax, ay, strict=True))
    x, y = inputs[0], labels[0].copy()
    path_cell = np.flatnonzero(y == PATH)[0]
    y[path_cell] = OPEN  # gap in the path
    assert not task.is_valid(x, y)
    y = labels[0].copy()
    y[np.flatnonzero(x == WALL)[0]] = PATH  # path through a wall
    assert not task.is_valid(x, y)


def test_task_registry_and_validation():
    assert get_task("Sudoku9").seq_len == 81
    assert get_task("maze15").seq_len == 225
    with pytest.raises(ValueError):
        get_task("chess")
    with pytest.raises(ValueError):
        MazeTask(10)
    with pytest.raises(ValueError):
        get_task("maze1001")
    with pytest.raises(ValueError):
        get_task("sudoku16")
    with pytest.raises(ValueError):
        SudokuTask(6).generate(1, seed=0, difficulty="impossible")
    with pytest.raises(ValueError):
        SudokuTask(4).validate_inputs(np.zeros(15, dtype=np.int64))
    with pytest.raises(ValueError):
        SudokuTask(4).validate_inputs(np.full(16, 9))
