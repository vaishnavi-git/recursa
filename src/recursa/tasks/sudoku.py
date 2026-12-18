"""Sudoku of any box shape (4x4, 6x6, 9x9, ...).

Tokens: ``0`` is a blank cell and ``1..N`` are digits. Puzzles are generated
from a random full grid by removing clues one at a time while the solution
stays unique, so every puzzle has exactly one answer. The augmentations are
the classic Sudoku symmetries (digit relabelling, band/stack shuffles, row and
column shuffles inside a band/stack, and transposition for square boxes),
which is the same trick TRM uses to train on 1K base puzzles.
"""

from __future__ import annotations

import random
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from recursa.tasks.base import Task, TaskSpec

# Fraction of cells the generator tries to blank out. "hard" keeps removing
# clues until no single clue can be removed without losing uniqueness.
DIFFICULTY_BLANK_FRACTION = {"easy": 0.45, "medium": 0.6, "hard": 1.0}

BOX_SHAPES = {4: (2, 2), 6: (2, 3), 8: (2, 4), 9: (3, 3)}


class SudokuSearch:
    """Bitmask backtracking search with the minimum-remaining-values heuristic."""

    def __init__(self, size: int, box_rows: int, box_cols: int):
        if size % box_rows or size % box_cols or box_rows * box_cols != size:
            raise ValueError(f"box {box_rows}x{box_cols} does not tile a {size}x{size} grid")
        self.size = size
        self.full = (1 << size) - 1
        per_band = size // box_cols
        self.box_of = [
            (r // box_rows) * per_band + (c // box_cols) for r in range(size) for c in range(size)
        ]

    def solutions(
        self, cells: list[int], limit: int = 2, rnd: random.Random | None = None
    ) -> list[list[int]]:
        """Return up to ``limit`` solutions of ``cells`` (0 = blank)."""
        n = self.size
        full = self.full
        box_of = self.box_of
        rows = [0] * n
        cols = [0] * n
        boxes = [0] * n
        cells = list(cells)
        empties: list[int] = []
        for i, v in enumerate(cells):
            if v:
                bit = 1 << (v - 1)
                r, c, b = i // n, i % n, box_of[i]
                if rows[r] & bit or cols[c] & bit or boxes[b] & bit:
                    return []
                rows[r] |= bit
                cols[c] |= bit
                boxes[b] |= bit
            else:
                empties.append(i)
        found: list[list[int]] = []

        def recurse() -> bool:
            if not empties:
                found.append(cells.copy())
                return len(found) >= limit
            best_idx, best_cnt, best_mask = -1, n + 1, 0
            for idx, i in enumerate(empties):
                m = full & ~(rows[i // n] | cols[i % n] | boxes[box_of[i]])
                cnt = m.bit_count()
                if cnt < best_cnt:
                    best_idx, best_cnt, best_mask = idx, cnt, m
                    if cnt <= 1:
                        break
            if best_cnt == 0:
                return False
            i = empties[best_idx]
            last = empties.pop()
            if best_idx < len(empties):
                empties[best_idx] = last
            r, c, b = i // n, i % n, box_of[i]
            digits = [d for d in range(n) if best_mask >> d & 1]
            if rnd is not None:
                rnd.shuffle(digits)
            for d in digits:
                bit = 1 << d
                rows[r] |= bit
                cols[c] |= bit
                boxes[b] |= bit
                cells[i] = d + 1
                if recurse():
                    return True
                rows[r] ^= bit
                cols[c] ^= bit
                boxes[b] ^= bit
            cells[i] = 0
            if best_idx < len(empties):
                empties.append(empties[best_idx])
                empties[best_idx] = i
            else:
                empties.append(i)
            return False

        recurse()
        return found


def _make_puzzle(args: tuple[int, int, int, int, float]) -> tuple[list[int], list[int]]:
    seed, size, box_rows, box_cols, blank_fraction = args
    rnd = random.Random(seed)
    search = SudokuSearch(size, box_rows, box_cols)
    solution = search.solutions([0] * size * size, limit=1, rnd=rnd)[0]
    puzzle = solution.copy()
    order = list(range(size * size))
    rnd.shuffle(order)
    target = round(blank_fraction * size * size)
    blanks = 0
    for i in order:
        if blanks >= target:
            break
        value, puzzle[i] = puzzle[i], 0
        if len(search.solutions(puzzle, limit=2)) == 1:
            blanks += 1
        else:
            puzzle[i] = value
    return puzzle, solution


class SudokuTask(Task):
    def __init__(self, size: int = 9, box_rows: int | None = None, box_cols: int | None = None):
        if box_rows is None or box_cols is None:
            if size not in BOX_SHAPES:
                raise ValueError(f"no default box shape for size {size}")
            box_rows, box_cols = BOX_SHAPES[size]
        self.size = size
        self.box_rows = box_rows
        self.box_cols = box_cols
        self.search = SudokuSearch(size, box_rows, box_cols)
        names = (".", *[str(d) if d < 10 else chr(ord("A") + d - 10) for d in range(1, size + 1)])
        self.spec = TaskSpec(f"sudoku{size}", size, size, size + 1, names)

    # ----------------------------------------------------------------- data
    def generate(self, n, seed, difficulty="medium", workers=1):
        if difficulty not in DIFFICULTY_BLANK_FRACTION:
            raise ValueError(f"difficulty must be one of {sorted(DIFFICULTY_BLANK_FRACTION)}")
        frac = DIFFICULTY_BLANK_FRACTION[difficulty]
        jobs = [
            (seed * 1_000_003 + i, self.size, self.box_rows, self.box_cols, frac) for i in range(n)
        ]
        results = None
        if workers > 1 and n >= 32:
            try:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    chunk = max(1, n // (workers * 8))
                    results = list(pool.map(_make_puzzle, jobs, chunksize=chunk))
            except (BrokenProcessPool, OSError):
                results = None  # e.g. interactive sessions that cannot spawn; go serial
        if results is None:
            results = [_make_puzzle(j) for j in jobs]
        inputs = np.array([p for p, _ in results], dtype=np.int64)
        labels = np.array([s for _, s in results], dtype=np.int64)
        return inputs, labels

    def _random_permutation(self, rng: np.random.Generator) -> np.ndarray:
        """Flat index map for one random symmetry of the grid."""
        n, br, bc = self.size, self.box_rows, self.box_cols
        bands = rng.permutation(n // br)
        row_order = np.concatenate([b * br + rng.permutation(br) for b in bands])
        stacks = rng.permutation(n // bc)
        col_order = np.concatenate([s * bc + rng.permutation(bc) for s in stacks])
        grid = np.arange(n * n).reshape(n, n)[row_order][:, col_order]
        if br == bc and rng.random() < 0.5:
            grid = grid.T
        return grid.reshape(-1)

    def augment(self, inputs, labels, rng):
        inputs = np.asarray(inputs)
        labels = np.asarray(labels)
        out_x = np.empty_like(inputs)
        out_y = np.empty_like(labels)
        for k in range(inputs.shape[0]):
            index = self._random_permutation(rng)
            relabel = np.concatenate([[0], rng.permutation(self.size) + 1])
            out_x[k] = relabel[inputs[k][index]]
            out_y[k] = relabel[labels[k][index]]
        return out_x, out_y

    # ------------------------------------------------------------- checking
    def loss_mask(self, inputs):
        return np.asarray(inputs) == 0

    def is_valid(self, inputs, prediction):
        n = self.size
        x = np.asarray(inputs).reshape(n, n)
        p = np.asarray(prediction).reshape(n, n)
        if p.min() < 1 or p.max() > n:
            return False
        given = x != 0
        if not np.array_equal(p[given], x[given]):
            return False
        target = np.arange(1, n + 1)
        for i in range(n):
            if not np.array_equal(np.sort(p[i]), target):
                return False
            if not np.array_equal(np.sort(p[:, i]), target):
                return False
        br, bc = self.box_rows, self.box_cols
        for r0 in range(0, n, br):
            for c0 in range(0, n, bc):
                if not np.array_equal(np.sort(p[r0 : r0 + br, c0 : c0 + bc].ravel()), target):
                    return False
        return True

    def solve_classical(self, inputs):
        sols = self.search.solutions([int(v) for v in np.asarray(inputs).ravel()], limit=1)
        return np.array(sols[0], dtype=np.int64) if sols else None

    def count_solutions(self, inputs, limit: int = 2) -> int:
        return len(self.search.solutions([int(v) for v in np.asarray(inputs).ravel()], limit))

    def describe(self):
        info = super().describe()
        info.update(kind="sudoku", box_rows=self.box_rows, box_cols=self.box_cols)
        return info

    # ------------------------------------------------------------ text form
    def to_string(self, cells) -> str:
        names = self.spec.token_names
        rows = np.asarray(cells).reshape(self.size, self.size)
        return "\n".join("".join(names[int(v)] for v in row) for row in rows)

    def from_string(self, text: str) -> np.ndarray:
        lookup = {name: i for i, name in enumerate(self.spec.token_names)}
        lookup.update({"0": 0, "_": 0})
        chars = [ch for ch in text if not ch.isspace()]
        if len(chars) != self.seq_len:
            raise ValueError(f"expected {self.seq_len} cells, got {len(chars)}")
        try:
            return np.array([lookup[ch.upper()] for ch in chars], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"unknown cell symbol {exc.args[0]!r}") from None
