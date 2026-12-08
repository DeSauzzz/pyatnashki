"""A* по компонентам, связанным бесплатными сдвигами на поле 4 × 4."""
from heapq import heappop, heappush

import numpy as np
from numba import njit

from .search import NODE_LIMIT, NOT_FOUND, SOLVED, _slide, _tile_at
from .search_numba import _conflict_table_4x4, _pack, _walking_args

MASK = np.uint64(15)
# Целевое поле с пустой клеткой в начале последней строки.
GOAL = np.uint64(0xFED0CBA987654321)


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


def search_free_axis(board, costs, max_nodes):
    """Доказывает минимум стоимости по числу перемещений вдоль платной оси."""
    transpose = costs[0] + costs[1] == 0
    if transpose:
        transposed = [0] * 16
        for cell, tile in enumerate(board):
            if tile:
                transposed[_transpose(cell)] = _transpose(tile - 1) + 1
        board = transposed
    else:
        board = list(board)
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
    if transpose:
        moves = [(_transpose(tile - 1) + 1, direction ^ 2) for tile, direction in moves]
    return SOLVED, moves, expanded
