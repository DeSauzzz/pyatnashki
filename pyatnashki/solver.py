"""Проверка разрешимости и ORDER, поиск решения и расчёт стоимости."""
from dataclasses import dataclass
from typing import List

from .config import TILE_SCORE
from .model import Move, Problem
from .search import DIRECTIONS, NODE_LIMIT, NOT_FOUND, SOLVED, shortest_path


@dataclass
class Stats:
    counts: List[int]       # число ходов по направлениям U D L R
    cost: int
    P: int
    F: int


@dataclass
class CheckResult:
    code: int               # 0 — корректно, 1 — нет фишки, 2 — выход за поле, 3 — клетка занята
    bad_move: int           # номер ошибочного хода с 0 (или -1)
    counts: List[int]
    final: List[int]


def is_solvable(prob: Problem) -> bool:
    board = prob.board
    if prob.N == 1 or prob.M == 1:
        return all(tile == i for i, tile in enumerate(filter(None, board), 1))

    # При ходе меняются и чётность перестановки, и цвет пустой клетки.
    n = prob.cells
    seen = bytearray(n)
    parity = n
    for i in range(n):
        if not seen[i]:
            parity -= 1
            cell = i
            while not seen[cell]:
                seen[cell] = 1
                cell = board[cell] - 1 if board[cell] else n - 1
    row, col = divmod(board.index(0), prob.M)
    distance = (prob.N - 1 - row) + (prob.M - 1 - col)
    return parity % 2 == distance % 2


def check_order(prob: Problem) -> CheckResult:
    board = prob.board.copy()
    positions = [0] * prob.cells
    for i, tile in enumerate(board):
        positions[tile] = i
    blank = positions[0]
    counts = [0] * 4
    for k, (tile, direction) in enumerate(prob.order):
        if not 1 <= tile < prob.cells:
            return CheckResult(1, k, counts, board)
        pos = positions[tile]
        row, col = divmod(pos, prob.M)
        dr, dc = DIRECTIONS[direction]
        row, col = row + dr, col + dc
        if not (0 <= row < prob.N and 0 <= col < prob.M):
            return CheckResult(2, k, counts, board)
        if row * prob.M + col != blank:
            return CheckResult(3, k, counts, board)
        board[blank], board[pos] = tile, 0
        positions[tile] = blank
        blank = pos
        counts[direction] += 1
    return CheckResult(0, -1, counts, board)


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


def solve_optimal(prob: Problem, max_nodes: int, *, ida_workers=1):
    """Возвращает (код, ходы, раскрытые узлы)."""
    if not is_solvable(prob):
        return NOT_FOUND, [], 0
    return shortest_path(prob.board, prob.N, prob.M, prob.cost, max_nodes,
                         ida_workers=ida_workers)
