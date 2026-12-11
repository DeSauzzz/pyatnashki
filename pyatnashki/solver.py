"""Проверка разрешимости и поиск решения."""
from sys import maxsize
from typing import List

from .config import DEFAULT_PDB
from .model import Problem
from .search import NODE_LIMIT, NOT_FOUND, SEED_WEIGHTS, SOLVED, cost_bound, direct_path, shortest_path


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


def check_order(prob: Problem):
    from .validator import validate_order

    return validate_order(prob)


def cost_of(cost: List[int], counts: List[int]) -> int:
    return sum(c * k for c, k in zip(cost, counts))


def solve_optimal(prob: Problem, max_nodes: int, *, ida_workers=1, pdb=DEFAULT_PDB):
    """Возвращает (код, ходы, раскрытые узлы)."""
    if not is_solvable(prob):
        return NOT_FOUND, [], 0
    return shortest_path(prob.board, prob.N, prob.M, prob.cost, max_nodes,
                         ida_workers=ida_workers, pdb=pdb)


def solve_constructive(prob: Problem, *, compare_strategies=False):
    """Возвращает полный путь для достижимого поля без доказательства оптимальности."""
    if not is_solvable(prob):
        return NOT_FOUND, []
    direct = direct_path(prob.board, prob.board.index(0), prob.N, prob.M, 2)
    if direct is not None:
        return direct[0], direct[1]

    from .constructive import construct_moves

    return SOLVED, construct_moves(prob.board, prob.N, prob.M, prob.cost, compare_strategies=compare_strategies)


def solve_best_effort(prob, max_nodes, *, ida_workers=1, pdb=DEFAULT_PDB):
    """К результату поиска добавляет нижнюю границу стоимости при остановке."""
    costs = tuple(prob.cost)
    if (prob.N != 4 or prob.M != 4 or costs[0] + costs[1] == costs[2] + costs[3]
            or not 0 < max_nodes <= maxsize
            or cost_bound(4, 4, max_nodes, costs) > maxsize // max(SEED_WEIGHTS)):
        return (*solve_optimal(prob, max_nodes, ida_workers=ida_workers, pdb=pdb), None)
    if not is_solvable(prob):
        return NOT_FOUND, [], 0, None
    direct = direct_path(prob.board, prob.board.index(0), 4, 4, max_nodes)
    if direct is not None:
        return (*direct, None)

    from .search_numba import search_bounded_4x4

    return search_bounded_4x4(prob.board, costs, max_nodes)
