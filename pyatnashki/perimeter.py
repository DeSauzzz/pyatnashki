"""Точные пути к цели, построенные обратным поиском."""
from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from numba import njit

from .search import DIRECTIONS


def perimeter_size(max_nodes):
    return min(20_000, max_nodes // 8)


@njit(cache=True)
def _build_perimeter(costs, limit, goal=np.uint64(0x0FEDCBA987654321), side=4):
    queue = [(0, 0, goal, side * side - 1)]
    pending = {goal: (0, 0, -1)}
    settled = {np.uint64(0): (0, 0, -1)}
    settled.pop(np.uint64(0))
    while queue:
        cost, steps, state, blank = heappop(queue)
        known_cost, known_steps, forward = pending.get(state, (-1, -1, -1))
        if (cost, steps) != (known_cost, known_steps):
            continue
        settled[state] = (known_cost, known_steps, forward)
        del pending[state]
        if len(settled) == limit:
            break
        row, col = divmod(blank, side)
        for direction, (dr, dc) in enumerate(DIRECTIONS):
            r, c = row - dr, col - dc
            if not (0 <= r < side and 0 <= c < side):
                continue
            dest = r * side + c
            tile = (state >> (4 * dest)) & np.uint64(15)
            neighbor = state ^ ((tile << (4 * blank)) | (tile << (4 * dest)))
            if neighbor in settled:
                continue
            # Обратный переход оценивается тарифом хода из соседа к цели.
            candidate = (cost + costs[direction ^ 1], steps + 1)
            neighbor_cost, neighbor_steps, _ = pending.get(neighbor, (-1, -1, -1))
            if neighbor_cost < 0 or candidate < (neighbor_cost, neighbor_steps):
                pending[neighbor] = (candidate[0], candidate[1], direction ^ 1)
                heappush(queue, (candidate[0], candidate[1], neighbor, dest))
    return settled


build_perimeter = lru_cache(maxsize=4)(_build_perimeter)
