"""Python-обёртки над вычислительным ядром: разрешимость, проверка ORDER, оптимальное решение."""
from dataclasses import dataclass
from typing import List

import numpy as np

from .config import BIG, MAX_CELLS, TILE_SCORE
from .kernels import astar_nb, is_solvable_nb, simulate_nb
from .model import Move, Problem

SOLVED, NODE_LIMIT, NOT_FOUND, TOO_LARGE = 0, 1, 2, 3


@dataclass
class Stats:
    counts: List[int]       # число ходов по направлениям U D L R
    cost: int
    P: int
    F: int


@dataclass
class CheckResult:
    code: int               # 0 - корректно; 1, 2, 3 - см. kernels.simulation
    bad_move: int           # номер ошибочного хода с 0 (или -1)
    counts: List[int]
    final: List[int]


def is_solvable(prob: Problem) -> bool:
    return bool(is_solvable_nb(np.array(prob.board, np.int64), prob.N, prob.M))


def check_order(prob: Problem) -> CheckResult:
    tiles = np.array([t for t, _ in prob.order], np.int64)
    dirs = np.array([d for _, d in prob.order], np.int64)
    code, k, counts, final = simulate_nb(np.array(prob.board, np.int64), prob.N, prob.M, tiles, dirs)
    return CheckResult(int(code), int(k), counts.tolist(), final.tolist())


def placed_tiles(board: List[int]) -> int:
    """P - число фишек на своих местах."""
    return sum(1 for i, v in enumerate(board) if v == i + 1)


def cost_of(cost: List[int], counts: List[int]) -> int:
    return sum(c * k for c, k in zip(cost, counts))


def move_stats(prob: Problem, moves: List[Move]) -> Stats:
    """Статистика полного решения (P = N*M - 1)."""
    counts = [0, 0, 0, 0]
    for _, d in moves:
        counts[d] += 1
    total = cost_of(prob.cost, counts)
    return Stats(counts, total, prob.tiles, TILE_SCORE * prob.tiles - total)


def solve_optimal(prob: Problem, max_nodes: int):
    """Оптимальное решение: (код, ходы, раскрыто узлов).
    Минимизируется стоимость, при равной стоимости - число ходов."""
    if prob.cells > MAX_CELLS:
        return TOO_LARGE, [], 0
    W = np.array([c * BIG + 1 for c in prob.cost], np.int64)
    code, pt, pd, expanded = astar_nb(np.array(prob.board, np.int64), prob.N, prob.M, W, max_nodes)
    return int(code), list(zip(pt.tolist(), pd.tolist())), int(expanded)
