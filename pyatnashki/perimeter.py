"""Точные пути к цели, построенные обратным поиском."""
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from math import gcd
from weakref import WeakValueDictionary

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


@njit(cache=True)
def _rescale(table, source, target):
    return {state: (cost // source * target, steps, direction)
            for state, (cost, steps, direction) in table.items()}


@dataclass
class _CachedPerimeter:
    table: object
    scale: int


# Индекс тарифов не удерживает таблицы, вытесненные из основного кэша.
_recent_profiles = WeakValueDictionary()


@lru_cache(maxsize=4)
def _cached_perimeter(costs, limit):
    scale = gcd(*costs) or 1
    profile = costs if scale == 1 else tuple(cost // scale for cost in costs)
    key = profile, limit
    previous = _recent_profiles.get(key)
    if previous is None:
        table = _build_perimeter(costs, limit)
    else:
        # Общий множитель сохраняет порядок Дейкстры, включая равные метки.
        table = _rescale(previous.table, previous.scale, scale)
    entry = _CachedPerimeter(table, scale)
    _recent_profiles[key] = entry
    return entry


def build_perimeter(costs, limit):
    return _cached_perimeter(costs, limit).table


build_perimeter.cache_clear = _cached_perimeter.cache_clear
build_perimeter.cache_info = _cached_perimeter.cache_info
