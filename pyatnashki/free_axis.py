"""Поиск по стоимости и длине на поле 4 × 4 с бесплатной осью."""
from functools import lru_cache
from heapq import heappop, heappush

import numpy as np
from numba import njit

from .ida_pdb import GOAL as GOAL_BOARD, cached_unit_pdb
from .search import (NODE_LIMIT, NOT_FOUND, SOLVED, _estimate_line, _reconstruct, _slide, _tile_at,
                     _unit_pdb_distance, _unit_pdb_key)
from .search_numba import _conflict_table_4x4, _pack, _walking_args

MASK = np.uint64(15)
# Целевое поле с пустой клеткой в начале последней строки.
GOAL = np.uint64(0xFED0CBA987654321)
_STEP_LIMIT = 150_000
_REVERSE_LIMIT = 2_048


@njit(inline="always")
def _canonical(state, blank):
    while blank % 4:
        origin = blank - 1
        state = _slide(state, _tile_at(state, origin, 4, MASK), origin, blank, 4)
        blank = origin
    return state


@njit(inline="always")
def _detours(state, line, conflicts):
    row = (state >> (16 * line)) & np.uint64(65535)
    return (np.int64(conflicts[0, row]) >> (2 * line)) & 3


@njit(cache=True)
def _search_components(start, blank, row_id, distances, transitions, max_nodes, conflicts, vertical):
    root = _canonical(start, blank)
    root_blank = blank - blank % 4
    remaining = vertical
    for line in range(4):
        remaining += 2 * _detours(root, line, conflicts)
    heap = [(max(np.int64(distances[row_id]), remaining), 0, root, root_blank, row_id, remaining)]
    best = {root: (0, np.uint64(0), -1)}
    expanded = 0
    edges = []
    while heap:
        _, neg_depth, state, first_cell, projection, remaining = heappop(heap)
        depth = -neg_depth
        known_depth, _, _ = best[state]
        if depth != known_depth:
            continue
        if state == GOAL:
            while state != root:
                _, parent, choice = best[state]
                edges.append(choice)
                state = parent
            edges.reverse()
            return SOLVED, edges, expanded
        expanded += 1

        # Четыре положения пустой клетки в строке образуют одну вершину.
        # Перечисляем платные выходы из всех её положений.
        working = state
        for column in range(4):
            source = first_cell + column
            if column:
                tile = _tile_at(working, source, 4, MASK)
                working = _slide(working, tile, source, source - 1, 4)
            for direction in range(2):
                dest = source + (4 if direction == 0 else -4)
                if not 0 <= dest < 16:
                    continue
                tile = _tile_at(working, dest, 4, MASK)
                moved = _slide(working, tile, dest, source, 4)
                candidate = _canonical(moved, dest)
                known_depth, _, _ = best.get(candidate, (-1, np.uint64(0), -1))
                if 0 <= known_depth <= depth + 1:
                    continue
                if known_depth < 0 and len(best) >= max_nodes:
                    return NODE_LIMIT, edges, expanded

                goal_line = (np.int64(tile) - 1) // 4
                next_projection = np.int64(transitions[projection, 4 * direction + goal_line])
                before, after = dest // 4, source // 4
                next_remaining = remaining + abs(goal_line - after) - abs(goal_line - before)
                if goal_line == before or goal_line == after:
                    next_remaining += 2 * (_detours(candidate, goal_line, conflicts) -
                                           _detours(working, goal_line, conflicts))
                estimate = max(np.int64(distances[next_projection]), next_remaining)
                best[candidate] = (depth + 1, state, 2 * column + direction)
                heappush(heap, (depth + 1 + estimate, -depth - 1, candidate, dest - column,
                                 next_projection, next_remaining))
    return NOT_FOUND, edges, expanded


def _transpose(cell):
    return (cell % 4) * 4 + cell // 4


def _orient(board, transpose):
    if not transpose:
        return list(board)
    transposed = [0] * 16
    for cell, tile in enumerate(board):
        if tile:
            transposed[_transpose(cell)] = _transpose(tile - 1) + 1
    return transposed


def _restore(moves, transpose):
    return [(_transpose(tile - 1) + 1, direction ^ 2) for tile, direction in moves] if transpose else moves


def search_free_axis(board, costs, max_nodes):
    """Доказывает минимум стоимости по числу перемещений вдоль платной оси."""
    transpose = costs[0] + costs[1] == 0
    board = _orient(board, transpose)
    blank = board.index(0)
    (distances, transitions), ids = _walking_args(board)
    vertical = sum(abs(cell // 4 - (tile - 1) // 4) for cell, tile in enumerate(board) if tile)
    code, edges, expanded = _search_components(_pack(board, 4), blank, ids[0], distances, transitions,
                                               max_nodes, _conflict_table_4x4(), vertical)
    if code != SOLVED:
        return code, [], expanded

    # Между платными ходами сдвигаем пустую клетку напрямую к нужной
    # позиции. Для фиксированной цепочки это кратчайший бесплатный путь.
    moves = []
    for edge in [*edges, -1]:
        column, direction = divmod(edge, 2) if edge >= 0 else (3, -1)
        target = blank // 4 * 4 + column
        while blank != target:
            dest = blank + (1 if target > blank else -1)
            moves.append((board[dest], 2 if dest > blank else 3))
            board[blank], board[dest] = board[dest], 0
            blank = dest
        if direction >= 0:
            dest = blank + (4 if direction == 0 else -4)
            moves.append((board[dest], direction))
            board[blank], board[dest] = board[dest], 0
            blank = dest
    return SOLVED, _restore(moves, transpose), expanded


@lru_cache(maxsize=4)
@njit(cache=True)
def _reverse_labels(limit):
    """Точные расстояния в платных сдвигах и радиус полностью найденных слоёв."""
    labels = {GOAL: 0}
    queue = [(GOAL, 12)]
    position = 0
    while position < len(queue):
        component, row = queue[position]
        position += 1
        distance = labels[component]
        for column in range(4):
            blank = row + column
            if column:
                tile = _tile_at(component, blank, 4, MASK)
                component = _slide(component, tile, blank, blank - 1, 4)
            for dest in (blank + 4, blank - 4):
                if not 0 <= dest < 16:
                    continue
                tile = _tile_at(component, dest, 4, MASK)
                successor = _canonical(_slide(component, tile, dest, blank, 4), dest)
                if successor in labels:
                    continue
                if len(queue) >= limit:
                    return labels, distance
                labels[successor] = distance + 1
                queue.append((successor, dest - column))
    return labels, labels[queue[-1][0]]


@njit(cache=True)
def _search_steps(start, blank, paid, max_steps, limit, reverse, radius, ids, distances, transitions,
                  conflicts, unit_pdb):
    horizontal = 0
    for cell in range(16):
        tile = np.int64(_tile_at(start, cell, 4, MASK))
        if tile:
            horizontal += abs(cell % 4 - (tile - 1) % 4)
    for col in range(4):
        horizontal += 2 * _estimate_line(start, 4, 4, 4, MASK, 1, col, conflicts)
    estimate = paid + max(horizontal, np.int64(distances[ids[1]]))
    key = 0
    if unit_pdb is not None:
        key = _unit_pdb_key(start, unit_pdb)
        estimate = max(estimate, np.int64(_unit_pdb_distance(key, unit_pdb)))
    heap = [(estimate, 0, start, blank, paid, horizontal, ids[0], ids[1], key)]
    best = {start: (paid, 0, -1, -1)}
    no_moves = _reconstruct(best, start, blank, 4, MASK)
    expanded = 0
    while heap:
        priority, neg_depth, state, blank, paid, horizontal, row_id, col_id, key = heappop(heap)
        depth = -neg_depth
        known_paid, known_depth, previous, _ = best[state]
        if (known_paid, known_depth) != (paid, depth):
            continue
        if priority >= max_steps:
            break
        if state == GOAL_BOARD:
            return SOLVED, _reconstruct(best, state, blank, 4, MASK), expanded
        expanded += 1
        destinations = (blank + 4 if blank < 12 else -1, blank - 4 if blank >= 4 else -1,
                        blank + 1 if blank % 4 < 3 else -1, blank - 1 if blank % 4 else -1)
        for direction, dest in enumerate(destinations):
            if dest < 0 or dest == previous:
                continue
            vertical = direction < 2
            next_paid = paid - int(vertical)
            if next_paid < 0:
                continue
            tile = _tile_at(state, dest, 4, MASK)
            goal = np.int64(tile) - 1
            next_row, next_col = row_id, col_id
            if vertical:
                next_row = np.int64(transitions[row_id, 4 * direction + goal // 4])
                if distances[next_row] > next_paid:
                    continue
            else:
                next_col = np.int64(transitions[col_id, 4 * (direction - 2) + goal % 4])
            successor = _slide(state, tile, dest, blank, 4)
            known_paid, known_depth, _, _ = best.get(successor, (-1, 0, -1, -1))
            # Префикс с меньшим числом платных ходов вытесняет более дорогой:
            # его продолжение от того же поля иначе опровергло бы минимум цены.
            if (known_paid, -known_depth) >= (next_paid, -depth - 1):
                continue
            next_horizontal = horizontal
            if vertical:
                distance = reverse.get(_canonical(successor, dest), -1)
                if (distance >= 0 and distance != next_paid) or (distance < 0 and next_paid <= radius):
                    continue
            else:
                target, before, after = goal % 4, dest % 4, blank % 4
                next_horizontal += abs(target - after) - abs(target - before)
                if target == before or target == after:
                    next_horizontal += 2 * (_estimate_line(successor, 4, 4, 4, MASK, 1, target, conflicts)
                                            - _estimate_line(state, 4, 4, 4, MASK, 1, target, conflicts))
            estimate = depth + 1 + next_paid + max(next_horizontal, np.int64(distances[next_col]))
            next_key = key
            if unit_pdb is not None and estimate < max_steps:
                _, groups, shifts = unit_pdb
                next_key ^= (blank ^ dest) << (24 * int(groups[tile]) + int(shifts[tile]))
                estimate = max(estimate, depth + 1 + np.int64(_unit_pdb_distance(next_key, unit_pdb)))
            if estimate >= max_steps:
                continue
            if known_paid < 0 and len(best) >= limit:
                return NODE_LIMIT, no_moves, expanded
            best[successor] = (next_paid, depth + 1, blank, direction)
            heappush(heap, (estimate, -depth - 1, successor, dest, next_paid, next_horizontal,
                            next_row, next_col, next_key))
    return NOT_FOUND, no_moves, expanded


def prove_free_axis_steps(board, costs, moves, max_nodes):
    """Минимизирует длину пути, стоимость которого уже доказана."""
    limit = min(max_nodes, _STEP_LIMIT)
    if limit < 2:
        return NODE_LIMIT, [], 0
    transpose = costs[0] + costs[1] == 0
    # Разность противоположных ходов фиксируют начало и конец пути.
    # При положительной сумме тарифов минимум стоимости задаёт их число.
    paid = sum((direction >= 2) == transpose for _, direction in moves)
    board = _orient(board, transpose)
    walking, ids = _walking_args(board)
    reverse_limit = min(_REVERSE_LIMIT, max(1, limit // 64))
    reverse, radius = _reverse_labels(reverse_limit)
    code, path, expanded = _search_steps(_pack(board, 4), board.index(0), paid, len(moves), limit - reverse_limit,
                                         reverse, radius, ids, *walking, _conflict_table_4x4(), cached_unit_pdb())
    if code == NOT_FOUND:
        return SOLVED, moves, expanded
    return code, _restore(path, transpose), expanded
