"""Task registry: ``get_task("sudoku9")``, ``get_task("maze11")``."""

from __future__ import annotations

import re
from functools import lru_cache

from recursa.tasks.base import Task, TaskSpec
from recursa.tasks.maze import MazeTask
from recursa.tasks.sudoku import SudokuTask

__all__ = ["MazeTask", "SudokuTask", "Task", "TaskSpec", "available_tasks", "get_task"]

_PATTERNS = {
    re.compile(r"sudoku(\d+)"): lambda m: SudokuTask(int(m.group(1))),
    re.compile(r"maze(\d+)"): lambda m: MazeTask(int(m.group(1))),
}


@lru_cache(maxsize=32)
def get_task(name: str) -> Task:
    for pattern, factory in _PATTERNS.items():
        match = pattern.fullmatch(name.strip().lower())
        if match:
            return factory(match)
    raise ValueError(f"unknown task {name!r}; try one of {available_tasks()}")


def available_tasks() -> list[str]:
    return ["sudoku4", "sudoku6", "sudoku9", "maze9", "maze11", "maze15"]
