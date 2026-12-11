"""Точные маршруты для серии полей 3 × 3."""
from functools import lru_cache
from math import gcd
from sys import maxsize

import numpy as np
from numba import njit

from .perimeter import _build_perimeter
from .search import DIRECTIONS, SOLVED, _slide, _tile_at
from .search_numba import _pack

STATE_COUNT = 181_440


@lru_cache(maxsize=4)
def _policy(vertical, horizontal):
    # Смещение пустой клетки фиксирует разность противоположных ходов.
    # Симметричные приведённые тарифы сохраняют порядок стоимости путей.
    return _build_perimeter((vertical, vertical, horizontal, horizontal),
                            STATE_COUNT, np.uint64(0x087654321), 3)


@njit(cache=True)
def _path(policy, state, blank):
    moves = []
    for _ in range(policy[state][1]):
        direction = policy[state][2]
        dr, dc = DIRECTIONS[direction]
        dest = blank - (3 * dr + dc)
        tile = _tile_at(state, dest, 4, np.uint64(15))
        moves.append((int(tile), direction))
        state = _slide(state, tile, dest, blank, 4)
        blank = dest
    return moves


def solve_batch_3x3(board, costs, max_nodes):
    """Возвращает решение проверенного поля или передаёт его общему A*."""
    vertical, horizontal = costs[0] + costs[1], costs[2] + costs[3]
    divisor = gcd(vertical, horizontal) or 1
    vertical, horizontal = vertical // divisor, horizontal // divisor
    if max_nodes < STATE_COUNT or max(vertical, horizontal) > maxsize // STATE_COUNT:
        return None
    policy = _policy(vertical, horizontal)
    return SOLVED, _path(policy, _pack(board, 4), board.index(0)), 0
