"""Точные пути к цели для небольшого обратного поиска на поле 4 × 4."""
from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from numba import njit

from .search import DIRECTIONS


def perimeter_size(max_nodes):
    return min(20_000, max_nodes // 8)


@lru_cache(maxsize=1)
@njit(cache=True)
def build_perimeter(costs, limit):
    goal = np.uint64(0x0FEDCBA987654321)
    queue = [(0, 0, goal, 15)]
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
        row, col = divmod(blank, 4)
        for direction, (dr, dc) in enumerate(DIRECTIONS):
            r, c = row - dr, col - dc
            if not (0 <= r < 4 and 0 <= c < 4):
                continue
            dest = r * 4 + c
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
