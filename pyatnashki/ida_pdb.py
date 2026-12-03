"""IDA* с аддитивными базами шаблонов для поля 4 × 4."""
from functools import lru_cache

import numpy as np
from numba import njit

from .search import NODE_LIMIT, NOT_FOUND, SOLVED
from .search_numba import search_compiled

PATTERNS = ((1, 2, 5, 6), (3, 4, 7, 8), (9, 10, 13, 14), (11, 12, 15))
# Максимальное расстояние до цели на разрешимом поле 4 × 4.
MAX_DEPTH = 80
ASTAR_PROBE_STATES = 65_536
GOAL = np.uint64(0x0FEDCBA987654321)


@njit(cache=True)
def _pattern_database(goal_key, tile_count, neighbors):
    # Младшая тетрада задаёт пустую клетку, остальные — позиции фишек шаблона.
    size = 1 << (4 * (tile_count + 1))
    distances = np.full(size, 255, dtype=np.uint8)
    # При 0–1 BFS расстояние вершины может улучшиться не более одного раза
    # после её добавления в очередь. Поэтому всего добавлений не более 2*size.
    queue = np.empty(2 * size, dtype=np.int32)
    queue_mask = len(queue) - 1
    head = tail = 0
    queue[tail] = goal_key
    tail += 1
    distances[goal_key] = 0
    while head != tail:
        key = queue[head]
        head = (head + 1) & queue_mask
        blank = key & 15
        for dest in neighbors[blank]:
            if dest == -1:
                continue
            successor = (key & ~15) | dest
            cost = 0
            for slot in range(1, tile_count + 1):
                shift = 4 * slot
                if ((key >> shift) & 15) == dest:
                    successor ^= (dest ^ blank) << shift
                    cost = 1
                    break
            distance = int(distances[key]) + cost
            if distance < distances[successor]:
                distances[successor] = distance
                if cost:
                    queue[tail] = successor
                    tail = (tail + 1) & queue_mask
                else:
                    head = (head - 1) & queue_mask
                    queue[head] = successor
    return distances


@lru_cache(maxsize=1)
def _prepare():
    neighbors = np.full((16, 4), -1, dtype=np.int8)
    for cell in range(16):
        row, col = divmod(cell, 4)
        # Индекс соответствует направлению фишки U, D, L, R.
        for direction, (r, c) in enumerate(((row + 1, col), (row - 1, col),
                                          (row, col + 1), (row, col - 1))):
            if 0 <= r < 4 and 0 <= c < 4:
                neighbors[cell, direction] = 4 * r + c

    groups = np.zeros(16, dtype=np.int8)
    shifts = np.zeros(16, dtype=np.int8)
    tables = []
    for group, tiles in enumerate(PATTERNS):
        goal_key = 15
        for slot, tile in enumerate(tiles, 1):
            groups[tile] = group
            shifts[tile] = 4 * slot
            goal_key |= (tile - 1) << int(shifts[tile])
        tables.append(_pattern_database(goal_key, len(tiles), neighbors))
    return tuple(tables), neighbors, groups, shifts


@njit(inline="always")
def _project_move(state, blank, dest, keys, new_keys, tables, groups, shifts):
    tile = (state >> (4 * dest)) & np.uint64(15)
    group = groups[tile]
    delta = blank ^ dest
    h = 0
    for p in range(4):
        key = keys[p] ^ delta
        if p == group:
            key ^= delta << int(shifts[tile])
        new_keys[p] = key
        h += int(tables[p][key])
    successor = state ^ ((tile << (4 * dest)) | (tile << (4 * blank)))
    return successor, tile, h


@njit(cache=True)
def _ida(start, start_blank, start_keys, tables, neighbors, groups, shifts, max_nodes):
    states = np.empty(MAX_DEPTH + 1, dtype=np.uint64)
    keys = np.empty((MAX_DEPTH + 1, 4), dtype=np.int32)
    blanks = np.empty(MAX_DEPTH + 1, dtype=np.int8)
    next_direction = np.empty(MAX_DEPTH + 1, dtype=np.int8)
    directions = np.empty(MAX_DEPTH, dtype=np.int8)
    tiles = np.empty(MAX_DEPTH, dtype=np.int8)

    bound = 0
    for group in range(4):
        bound += int(tables[group][start_keys[group]])
    # Чётность длины определяется цветами начальной и конечной пустых клеток.
    parity = (start_blank // 4 + start_blank % 4) & 1
    bound += (bound ^ parity) & 1
    expanded = 0
    if start == GOAL:
        return SOLVED, tiles[:0], directions[:0], expanded
    while bound <= MAX_DEPTH:
        if expanded >= max_nodes:
            break
        expanded += 1
        depth = 0
        states[0], blanks[0], next_direction[0] = start, start_blank, 0
        for group in range(4):
            keys[0, group] = start_keys[group]
        while depth >= 0:
            direction = next_direction[depth]
            if direction == 4 or depth == bound:
                depth -= 1
                continue
            next_direction[depth] += 1
            blank = blanks[depth]
            dest = neighbors[blank, direction]
            if dest < 0 or (depth and dest == blanks[depth - 1]):
                continue

            successor, tile, h = _project_move(
                states[depth], blank, dest, keys[depth], keys[depth + 1],
                tables, groups, shifts,
            )
            if depth + 1 + h > bound:
                continue

            tiles[depth], directions[depth] = tile, direction
            if successor == GOAL:
                return SOLVED, tiles[:depth + 1], directions[:depth + 1], expanded
            if expanded >= max_nodes:
                return NODE_LIMIT, tiles[:0], directions[:0], expanded
            expanded += 1
            depth += 1
            states[depth], blanks[depth], next_direction[depth] = successor, dest, 0

        # Пороги другой чётности не могут дать решение.
        bound += 2
    return NODE_LIMIT if expanded >= max_nodes else NOT_FOUND, tiles[:0], directions[:0], expanded


def _pack_start(board, blank, groups, shifts):
    state = np.uint64(sum(tile << (4 * i) for i, tile in enumerate(board)))
    keys = np.full(4, blank, dtype=np.int32)
    for i, tile in enumerate(board):
        if tile:
            keys[groups[tile]] |= i << int(shifts[tile])
    return state, keys


def search_ida(board, blank, max_nodes):
    tables, neighbors, groups, shifts = _prepare()
    state, keys = _pack_start(board, blank, groups, shifts)
    code, tiles, directions, expanded = _ida(
        state, blank, keys, tables, neighbors, groups, shifts, max_nodes
    )
    return code, list(zip(tiles.tolist(), directions.tolist())), expanded


def search_hybrid(board, blank, costs, max_nodes, *, ida_workers=1):
    """Завершает лёгкие задачи через A*, тяжёлые передаёт в IDA*."""
    probe_limit = min(max_nodes, ASTAR_PROBE_STATES)
    code, moves, expanded = search_compiled(board, blank, 4, 4, costs, probe_limit)
    if code != NODE_LIMIT or probe_limit == max_nodes:
        return code, moves, expanded

    if ida_workers > 1:
        from .ida_parallel import search_parallel

        code, moves, ida_expanded = search_parallel(board, blank, max_nodes, ida_workers)
    else:
        code, moves, ida_expanded = search_ida(board, blank, max_nodes)
    expanded += ida_expanded
    if code == SOLVED:
        return code, moves, expanded

    code, moves, astar_expanded = search_compiled(board, blank, 4, 4, costs, max_nodes)
    return code, moves, expanded + astar_expanded
