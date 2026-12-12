"""IDA* с аддитивными базами шаблонов для поля 4 × 4."""
from functools import lru_cache

import numpy as np
from numba import njit

from . import pdb78
from .config import DEFAULT_PDB
from .native_search import active_native
from .pdb_cache import PDBCacheError, cache_path, read_table, write_table
from .search import NODE_LIMIT, NOT_FOUND, SOLVED
from .search_numba import search_compiled

PATTERNS = ((1, 2, 3, 5, 6, 7), (4, 8, 11, 12, 14, 15), (9, 10, 13))
TABLE_SIZES = tuple(1 << (4 * len(pattern)) for pattern in PATTERNS)
PATTERN_COUNT = len(PATTERNS)
# В каждой ориентации храним ключи трёх таблиц и сумму их оценок.
CHANNEL_SIZE = PATTERN_COUNT + 1
PROJECTION_SIZE = 2 * CHANNEL_SIZE
# Максимальное расстояние до цели на разрешимом поле 4 × 4.
MAX_DEPTH = 80
ASTAR_PROBE_STATES = 8_192
_TRANSPOSITION_MIN_BUDGET = 131_072
GOAL = np.uint64(0x0FEDCBA987654321)
NO_SHAPE_OFFSETS = np.empty((0, 0), dtype=np.int32)


@njit(cache=True)
def _pattern_database(goal_key, tile_count, neighbors):
    # Младшая тетрада задаёт пустую клетку, остальные — позиции фишек шаблона.
    size = 1 << (4 * (tile_count + 1))
    distances = np.full(size, 255, dtype=np.uint8)
    # Вершина может попасть в дек дважды. Считаем только ключи,
    # в которых позиции пустой клетки и фишек шаблона различны.
    valid = 1
    for i in range(tile_count + 1):
        valid *= 16 - i
    capacity = 1
    while capacity <= 2 * valid:
        capacity *= 2
    queue = np.empty(capacity, dtype=np.int32)
    queue_mask = capacity - 1
    nibble_ones = ((size >> 4) - 1) // 15
    head, tail = 0, 1
    queue[head] = goal_key
    distances[goal_key] = 0
    while head != tail:
        key = queue[head]
        head = (head + 1) & queue_mask
        blank = key & 15
        positions = key >> 4
        base = int(distances[key])
        for dest in neighbors[blank]:
            if dest == -1:
                continue
            successor = (key & ~15) | dest
            diff = positions ^ (dest * nibble_ones)
            nonzero = diff | (diff >> 1) | (diff >> 2) | (diff >> 3)
            # Младший бит каждой совпавшей тетрады обозначает фишку в dest.
            match = (~nonzero) & nibble_ones
            cost = int(match != 0)
            successor ^= (dest ^ blank) * (match << 4)
            distance = base + cost
            if distance < distances[successor]:
                distances[successor] = distance
                if cost:
                    queue[tail] = successor
                    tail = (tail + 1) & queue_mask
                else:
                    head = (head - 1) & queue_mask
                    queue[head] = successor
    return distances


def _neighbors():
    neighbors = np.full((16, 4), -1, dtype=np.int8)
    for cell in range(16):
        row, col = divmod(cell, 4)
        # Индекс соответствует направлению фишки U, D, L, R.
        for direction, (r, c) in enumerate(((row + 1, col), (row - 1, col),
                                          (row, col + 1), (row, col - 1))):
            if 0 <= r < 4 and 0 <= c < 4:
                neighbors[cell, direction] = 4 * r + c

    return neighbors


def _transpose(cell):
    return (cell % 4) * 4 + cell // 4


def _build_tables(neighbors):
    entries = np.empty(sum(TABLE_SIZES), np.uint8)
    offset = 0
    for pattern, size in zip(PATTERNS, TABLE_SIZES):
        goal = 15
        for slot, tile in enumerate(pattern, 1):
            goal |= (tile - 1) << (4 * slot)
        distances = _pattern_database(goal, len(pattern), neighbors)
        # Свободная клетка остаётся в графе BFS. В итоговом ключе берём
        # минимум по всем её позициям для одной расстановки фишек шаблона.
        np.min(distances.reshape(-1, 16), axis=1, out=entries[offset:offset + size])
        offset += size
        del distances
    return entries


@lru_cache(maxsize=1)
def _load_663(path):
    entries = read_table(path, sum(TABLE_SIZES))
    if entries is None:
        raise PDBCacheError(path)
    return _prepare_663(entries, _neighbors())


def _prepare_663(entries, neighbors):
    tables = tuple(np.split(entries, np.cumsum(TABLE_SIZES)[:-1]))
    groups, shifts = _pattern_mapping(PATTERNS)
    return tables, neighbors, groups, shifts


@lru_cache(maxsize=1)
def _prepare():
    path = cache_path()
    try:
        return _load_663(path)
    except PDBCacheError:
        neighbors = _neighbors()
        entries = _build_tables(neighbors)
        write_table(path, entries)
        return _prepare_663(entries, neighbors)


def cached_unit_pdb():
    """Возвращает готовую PDB 6–6–3 без запуска её построения."""
    try:
        prepared = _prepare() if _prepare.cache_info().currsize else _load_663(cache_path())
    except PDBCacheError:
        return None
    tables, _, groups, shifts = prepared
    return tables, groups[0], shifts[0]


@lru_cache(maxsize=1)
def reflected_unit_mapping():
    groups, shifts = _pattern_mapping(PATTERNS)
    return groups[1], shifts[1]


def _pattern_mapping(patterns):
    groups = np.zeros((2, 16), dtype=np.int8)
    shifts = np.zeros_like(groups)
    for group, tiles in enumerate(patterns):
        for slot, tile in enumerate(tiles):
            reflected = _transpose(tile - 1) + 1
            groups[0, tile] = groups[1, reflected] = group
            shifts[0, tile] = shifts[1, reflected] = 4 * slot
    return groups, shifts


@lru_cache(maxsize=1)
def _prepare_78():
    tables, offsets = pdb78.load_tables()
    groups, shifts = _pattern_mapping(pdb78.PATTERNS)
    return tables, offsets, _neighbors(), groups, shifts


@njit(inline="always")
def _estimate(keys):
    return max(keys[len(keys) // 2 - 1], keys[-1])


@njit(inline="always")
def _project_move(state, blank, dest, keys, new_keys, tables, offsets, groups, shifts, remaining):
    # Длина кортежа постоянна в каждой специализации Numba.
    if len(tables) == 2:
        return pdb78.project_move(state, blank, dest, keys, new_keys, tables, offsets,
                                  groups, shifts, remaining)
    tile = (state >> (4 * dest)) & np.uint64(15)
    delta = blank ^ dest
    reflected_delta = ((delta & 3) << 2) | (delta >> 2)
    for channel in range(2):
        offset = channel * CHANNEL_SIZE
        group = groups[channel, tile]
        old = keys[offset + group]
        displacement = delta if channel == 0 else reflected_delta
        new = old ^ (displacement << shifts[channel, tile])
        h = keys[offset + PATTERN_COUNT] - np.int32(tables[group][old]) + np.int32(tables[group][new])
        if h > remaining:
            return state, tile, h
        for g in range(PATTERN_COUNT):
            new_keys[offset + g] = keys[offset + g]
        new_keys[offset + group] = new
        new_keys[offset + PATTERN_COUNT] = h
    successor = state ^ ((tile << (4 * dest)) | (tile << (4 * blank)))
    return successor, tile, max(new_keys[CHANNEL_SIZE - 1], new_keys[PROJECTION_SIZE - 1])


@njit(inline="always")
def _transposition_slot(state, previous, mask):
    key = state ^ (state >> 32) ^ np.uint64(previous)
    key *= np.uint64(0xbf58476d1ce4e5b9)
    return np.int64((key ^ (key >> 31)) & np.uint64(mask))


@njit(cache=True)
def _ida(start, start_blank, start_keys, tables, offsets, neighbors, groups, shifts, max_nodes, cache=None):
    states = np.empty(MAX_DEPTH + 1, dtype=np.uint64)
    keys = np.empty((MAX_DEPTH + 1, len(start_keys)), dtype=np.int32)
    blanks = np.empty(MAX_DEPTH + 1, dtype=np.int8)
    next_direction = np.empty(MAX_DEPTH + 1, dtype=np.int8)
    directions = np.empty(MAX_DEPTH, dtype=np.int8)
    tiles = np.empty(MAX_DEPTH, dtype=np.int8)
    if cache is not None:
        bits, min_remaining = cache
        mask = (1 << bits) - 1
        cached_states = np.zeros(mask + 1, dtype=np.uint64)
        cached_bounds = np.zeros(mask + 1, dtype=np.uint16)
        frame_slots = np.empty(MAX_DEPTH + 1, dtype=np.int32)

    bound = _estimate(start_keys)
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
        keys[0] = start_keys
        while depth >= 0:
            direction = next_direction[depth]
            if direction == 4 or depth == bound:
                if cache is not None and depth:
                    slot = frame_slots[depth]
                    if slot >= 0:
                        # Сохраняем только исчерпанные ветви. Четыре младших
                        # бита задают запрещённый обратный ход через позицию пустой клетки.
                        previous = blanks[depth - 1]
                        label = ((bound - depth) << 4) | previous
                        old = cached_bounds[slot]
                        if cached_states[slot] != states[depth] or (old & 15) != previous or old < label:
                            cached_states[slot] = states[depth]
                            cached_bounds[slot] = label
                depth -= 1
                continue
            next_direction[depth] += 1
            blank = blanks[depth]
            dest = neighbors[blank, direction]
            if dest < 0 or (depth and dest == blanks[depth - 1]):
                continue

            successor, tile, h = _project_move(
                states[depth], blank, dest, keys[depth], keys[depth + 1],
                tables, offsets, groups, shifts, bound - depth - 1,
            )
            if depth + 1 + h > bound:
                continue

            tiles[depth], directions[depth] = tile, direction
            if successor == GOAL:
                return SOLVED, tiles[:depth + 1], directions[:depth + 1], expanded
            if cache is not None:
                remaining = bound - depth - 1
                slot = -1
                if remaining >= min_remaining:
                    slot = _transposition_slot(successor, blank, mask)
                    known = cached_bounds[slot]
                    if (known >> 4) >= remaining and (known & 15) == blank and cached_states[slot] == successor:
                        continue
                frame_slots[depth + 1] = slot
            if expanded >= max_nodes:
                return NODE_LIMIT, tiles[:0], directions[:0], expanded
            expanded += 1
            depth += 1
            states[depth], blanks[depth], next_direction[depth] = successor, dest, 0

        # Пороги другой чётности не могут дать решение.
        bound += 2
    return NODE_LIMIT if expanded >= max_nodes else NOT_FOUND, tiles[:0], directions[:0], expanded


def _pack_keys(board, groups, shifts, tables):
    keys = np.zeros(PROJECTION_SIZE, dtype=np.int32)
    for i, tile in enumerate(board):
        if tile:
            keys[groups[0, tile]] |= i << int(shifts[0, tile])
            keys[CHANNEL_SIZE + groups[1, tile]] |= _transpose(i) << int(shifts[1, tile])
    for offset in (0, CHANNEL_SIZE):
        keys[offset + PATTERN_COUNT] = sum(int(table[keys[offset + g]]) for g, table in enumerate(tables))
    return keys


def _prepare_search(board, pdb):
    state = np.uint64(sum(tile << (4 * i) for i, tile in enumerate(board)))
    if pdb == "7-8":
        tables, offsets, neighbors, groups, shifts = _prepare_78()
        keys = pdb78.pack_keys(board, groups, shifts, tables, offsets)
    else:
        tables, neighbors, groups, shifts = _prepare()
        offsets = NO_SHAPE_OFFSETS
        keys = _pack_keys(board, groups, shifts, tables)
    return state, keys, tables, offsets, neighbors, groups, shifts


def search_ida(board, blank, max_nodes, *, pdb=DEFAULT_PDB):
    state, keys, tables, offsets, neighbors, groups, shifts = _prepare_search(board, pdb)
    backend = active_native()
    if backend is not None and pdb != "7-8":
        result = backend.ida(state, blank, keys, tables, groups, shifts, max_nodes)
        if result is not None:
            return result
    cache = None
    if max_nodes >= _TRANSPOSITION_MIN_BUDGET:
        cache = (14, 4) if pdb == "7-8" else (17, 6)
    code, tiles, directions, expanded = _ida(
        state, blank, keys, tables, offsets, neighbors, groups, shifts, max_nodes, cache
    )
    return code, list(zip(tiles.tolist(), directions.tolist())), expanded


def search_hybrid(board, blank, costs, max_nodes, *, ida_workers=1, pdb=DEFAULT_PDB):
    """Завершает лёгкие задачи через A*, тяжёлые передаёт в IDA*."""
    probe_limit = min(max_nodes, ASTAR_PROBE_STATES)
    code, moves, expanded = search_compiled(board, blank, 4, 4, costs, probe_limit)
    if code != NODE_LIMIT or probe_limit == max_nodes:
        return code, moves, expanded

    if ida_workers > 1:
        from .ida_parallel import search_parallel

        code, moves, ida_expanded = search_parallel(board, blank, max_nodes, ida_workers, pdb=pdb)
    else:
        code, moves, ida_expanded = search_ida(board, blank, max_nodes, pdb=pdb)
    expanded += ida_expanded
    if code == SOLVED:
        return code, moves, expanded

    code, moves, astar_expanded = search_compiled(board, blank, 4, 4, costs, max_nodes)
    return code, moves, expanded + astar_expanded
