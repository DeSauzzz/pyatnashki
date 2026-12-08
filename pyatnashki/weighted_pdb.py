"""Общая аддитивная PDB по числу вертикальных и горизонтальных сдвигов."""
from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from numba import njit

from .ida_pdb import _neighbors

_PATTERNS = ((1, 2, 5, 6), (3, 4, 7, 8), (9, 10, 13, 14), (11, 12, 15))
_INF = np.iinfo(np.int32).max


@njit(cache=True)
def _build_frontier(goal, tile_count, neighbors):
    size = 1 << (4 * tile_count)
    minimum_horizontal = np.full(16 * size, _INF, dtype=np.int32)
    placement_horizontal = np.full(size, _INF, dtype=np.int32)
    heads = np.full(size, -1, dtype=np.int32)
    labels = []
    queue = [(0, 0, goal)]
    nibble_ones = (size - 1) // 15
    while queue:
        vertical, horizontal, key = heappop(queue)
        # Очередь извлекает метки с меньшим числом вертикальных ходов
        # раньше. Среди них оставляем только рекорды по горизонтали.
        if horizontal >= minimum_horizontal[key]:
            continue
        minimum_horizontal[key] = horizontal
        placement = key >> 4
        if horizontal < placement_horizontal[placement]:
            # Поиск проходит с позицией пустой клетки, а таблица хранит
            # лучшую оценку по всем её возможным позициям.
            placement_horizontal[placement] = horizontal
            labels.append((vertical, horizontal, np.int64(heads[placement])))
            heads[placement] = len(labels) - 1

        blank = key & 15
        for direction in range(4):
            dest = np.int64(neighbors[blank, direction])
            if dest < 0:
                continue
            diff = placement ^ (dest * nibble_ones)
            match = (~(diff | (diff >> 1) | (diff >> 2) | (diff >> 3))) & nibble_ones
            successor = ((key & ~15) | dest) ^ ((blank ^ dest) * (match << 4))
            next_horizontal = horizontal + int(match != 0 and direction >= 2)
            if next_horizontal < minimum_horizontal[successor]:
                next_vertical = vertical + int(match != 0 and direction < 2)
                heappush(queue, (next_vertical, next_horizontal, successor))

    records = np.empty((len(labels), 3), dtype=np.int32)
    for i, (vertical, horizontal, successor) in enumerate(labels):
        records[i, 0], records[i, 1], records[i, 2] = vertical, horizontal, successor
    return heads, records


@lru_cache(maxsize=1)
def _frontiers():
    neighbors = _neighbors()
    tables = []
    for pattern in _PATTERNS:
        goal = 15
        for slot, tile in enumerate(pattern, 1):
            goal |= (tile - 1) << (4 * slot)
        tables.append(_build_frontier(goal, len(pattern), neighbors))
    return tables


@njit(cache=True)
def _evaluate(out, heads, records, vertical, horizontal):
    for state in range(len(heads)):
        index = heads[state]
        value = np.iinfo(np.int64).max
        while index >= 0:
            value = min(value, records[index, 0] * vertical + records[index, 1] * horizontal)
            index = records[index, 2]
        out[state] = value


@lru_cache(maxsize=2)
def weighted_tables(vertical, horizontal):
    tables = np.zeros((4, 1 << 16), dtype=np.int64)
    for i, (heads, records) in enumerate(_frontiers()):
        _evaluate(tables[i], heads, records, vertical, horizontal)
    return tables


@lru_cache(maxsize=1)
def _shifts():
    shifts = np.zeros(16, dtype=np.int8)
    for group, pattern in enumerate(_PATTERNS):
        for slot, tile in enumerate(pattern):
            shifts[tile] = 16 * group + 4 * slot
    return shifts


def prepare_weighted_pdb(board, costs):
    tables = weighted_tables(costs[0] + costs[1], costs[2] + costs[3])
    shifts = _shifts()
    start = np.uint64(sum(cell << int(shifts[tile]) for cell, tile in enumerate(board) if tile))
    return (tables, shifts), start
