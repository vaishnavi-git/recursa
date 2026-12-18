"""Shortest-path mazes.

Tokens: ``1`` wall, ``2`` open, ``3`` start, ``4`` goal and ``5`` path (only in
labels and predictions). ``0`` is reserved. A maze starts as a perfect maze
(random depth-first carving), then some walls are knocked out to create loops,
which makes finding the *shortest* route a real search problem. Puzzles whose
shortest path is not unique are rejected so every label is unambiguous.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from recursa.tasks.base import Task, TaskSpec

PAD, WALL, OPEN, START, GOAL, PATH = range(6)
LOOP_FRACTION = {"easy": 0.0, "medium": 0.04, "hard": 0.10}
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def bfs(grid: np.ndarray, start: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Distances from ``start`` and number of shortest paths (capped at 2)."""
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int64)
    count = np.zeros((h, w), dtype=np.int64)
    dist[start] = 0
    count[start] = 1
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] != WALL:
                if dist[nr, nc] == -1:
                    dist[nr, nc] = dist[r, c] + 1
                    count[nr, nc] = count[r, c]
                    queue.append((nr, nc))
                elif dist[nr, nc] == dist[r, c] + 1:
                    count[nr, nc] = min(2, count[nr, nc] + count[r, c])
    return dist, count


def _carve(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    grid = np.full((h, w), WALL, dtype=np.int64)
    cells_r, cells_c = (h - 1) // 2, (w - 1) // 2
    seen = np.zeros((cells_r, cells_c), dtype=bool)
    stack = [(int(rng.integers(cells_r)), int(rng.integers(cells_c)))]
    seen[stack[0]] = True
    grid[2 * stack[0][0] + 1, 2 * stack[0][1] + 1] = OPEN
    while stack:
        r, c = stack[-1]
        options = [
            (r + dr, c + dc)
            for dr, dc in _DIRS
            if 0 <= r + dr < cells_r and 0 <= c + dc < cells_c and not seen[r + dr, c + dc]
        ]
        if not options:
            stack.pop()
            continue
        nr, nc = options[int(rng.integers(len(options)))]
        seen[nr, nc] = True
        grid[2 * nr + 1, 2 * nc + 1] = OPEN
        grid[r + nr + 1, c + nc + 1] = OPEN  # the wall between the two cells
        stack.append((nr, nc))
    return grid


def _make_maze(size: int, loop_fraction: float, rng: np.random.Generator):
    for _ in range(50):
        grid = _carve(size, size, rng)
        interior = [
            (r, c)
            for r in range(1, size - 1)
            for c in range(1, size - 1)
            if grid[r, c] == WALL and (r % 2) != (c % 2)
        ]
        n_loops = round(loop_fraction * len(interior))
        if n_loops:
            for idx in rng.choice(len(interior), size=n_loops, replace=False):
                grid[interior[idx]] = OPEN
        open_cells = np.argwhere(grid == OPEN)
        start = tuple(int(v) for v in open_cells[int(rng.integers(len(open_cells)))])
        dist, _ = bfs(grid, start)
        far = np.argwhere(dist >= max(2, int(dist.max() * 0.75)))
        goal = tuple(int(v) for v in far[int(rng.integers(len(far)))])
        _, count = bfs(grid, start)
        if count[goal] != 1:
            continue
        grid[start] = START
        grid[goal] = GOAL
        solution = grid.copy()
        path = _trace_path(grid, start, goal)
        for cell in path[1:-1]:
            solution[cell] = PATH
        return grid.reshape(-1), solution.reshape(-1)
    raise RuntimeError("could not generate a maze with a unique shortest path")


def _trace_path(grid: np.ndarray, start, goal) -> list[tuple[int, int]]:
    """One shortest path from start to goal (walks back along decreasing distance)."""
    dist, _ = bfs(grid, start)
    if dist[goal] < 0:
        return []
    path = [goal]
    h, w = grid.shape
    while path[-1] != start:
        r, c = path[-1]
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and dist[nr, nc] == dist[r, c] - 1:
                path.append((nr, nc))
                break
    return path[::-1]


class MazeTask(Task):
    def __init__(self, size: int = 11):
        if size < 5 or size % 2 == 0:
            raise ValueError("maze size must be an odd number >= 5")
        self.size = size
        self.spec = TaskSpec(
            f"maze{size}", size, size, 6, ("pad", "wall", "open", "start", "goal", "path")
        )

    def generate(self, n, seed, difficulty="medium", workers=1):
        if difficulty not in LOOP_FRACTION:
            raise ValueError(f"difficulty must be one of {sorted(LOOP_FRACTION)}")
        rng = np.random.default_rng(seed)
        pairs = [_make_maze(self.size, LOOP_FRACTION[difficulty], rng) for _ in range(n)]
        return (
            np.stack([p[0] for p in pairs]).astype(np.int64),
            np.stack([p[1] for p in pairs]).astype(np.int64),
        )

    def augment(self, inputs, labels, rng):
        s = self.size
        x = np.asarray(inputs).reshape(-1, s, s)
        y = np.asarray(labels).reshape(-1, s, s)
        out_x, out_y = np.empty_like(x), np.empty_like(y)
        for k in range(x.shape[0]):
            rot, flip = int(rng.integers(4)), bool(rng.integers(2))
            a, b = np.rot90(x[k], rot), np.rot90(y[k], rot)
            if flip:
                a, b = a[:, ::-1], b[:, ::-1]
            out_x[k], out_y[k] = a, b
        return out_x.reshape(len(x), -1), out_y.reshape(len(y), -1)

    def _endpoints(self, grid: np.ndarray):
        starts, goals = np.argwhere(grid == START), np.argwhere(grid == GOAL)
        if len(starts) != 1 or len(goals) != 1:
            return None
        return tuple(int(v) for v in starts[0]), tuple(int(v) for v in goals[0])

    def loss_mask(self, inputs):
        return np.asarray(inputs) == OPEN

    def is_valid(self, inputs, prediction):
        s = self.size
        x = np.asarray(inputs).reshape(s, s)
        p = np.asarray(prediction).reshape(s, s)
        ends = self._endpoints(x)
        if ends is None:
            return False
        fixed = x != OPEN
        if not np.array_equal(p[fixed], x[fixed]):
            return False
        if not np.isin(p[~fixed], (OPEN, PATH)).all():
            return False
        start, goal = ends
        dist, _ = bfs(x, start)
        on_path = (p == PATH) | (p == START) | (p == GOAL)
        if dist[goal] < 0 or int(on_path.sum()) != dist[goal] + 1:
            return False
        # walk the marked cells from start; a valid answer is a simple chain to goal
        prev, cur, steps = None, start, 0
        while cur != goal:
            nxt = [
                (cur[0] + dr, cur[1] + dc)
                for dr, dc in _DIRS
                if 0 <= cur[0] + dr < s
                and 0 <= cur[1] + dc < s
                and on_path[cur[0] + dr, cur[1] + dc]
                and (cur[0] + dr, cur[1] + dc) != prev
            ]
            if len(nxt) != 1:
                return False
            prev, cur, steps = cur, nxt[0], steps + 1
        return steps == dist[goal]

    def solve_classical(self, inputs):
        s = self.size
        grid = np.asarray(inputs).reshape(s, s).copy()
        ends = self._endpoints(grid)
        if ends is None:
            return None
        path = _trace_path(grid, *ends)
        if not path:
            return None
        for cell in path[1:-1]:
            grid[cell] = PATH
        return grid.reshape(-1)

    def describe(self):
        info = super().describe()
        info.update(kind="maze")
        return info
