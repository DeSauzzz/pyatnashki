"""Предварительный поиск допустимого пути на взвешенном поле 4 × 4."""
from heapq import heappop, heappush

import numpy as np
from numba import njit

from .search import DIRECTIONS, _estimate_line, _slide, _tile_at

_GOAL = np.uint64(0x0FEDCBA987654321)
_MASK = np.uint64(15)
_WIDTH = 128
_MAX_DEPTH = 112
_FOLLOW_UP = 10


@njit(inline="always")
def _estimate(blank, row_projection, col_projection, vertical, horizontal, distances, costs, pair_costs):
    steps_v = max(vertical, np.int64(distances[row_projection]))
    steps_h = max(horizontal, np.int64(distances[col_projection]))
    row, col = divmod(blank, 4)
    # Длины по осям и смещение пустой клетки задают число прямых
    # и обратных ходов в нижней оценке, даже при разных тарифах.
    displacement_cost = (row - 3) * (costs[1] - costs[0]) + (col - 3) * (costs[3] - costs[2])
    return (steps_v * pair_costs[0] + steps_h * pair_costs[1] + displacement_cost) // 2, steps_v + steps_h


@njit(cache=True)
def _search_beam(start, blank, costs, ids, distances, edges, conflicts, layers):
    parents = np.empty((layers, _WIDTH), np.int32)
    directions = np.empty((layers, _WIDTH), np.int8)
    tiles = np.empty((layers, _WIDTH), np.int8)
    vertical = horizontal = 0
    for cell in range(16):
        tile = _tile_at(start, cell, 4, _MASK)
        if tile:
            target = np.int64(tile) - 1
            vertical += abs(cell // 4 - target // 4)
            horizontal += abs(cell % 4 - target % 4)
    for line in range(4):
        vertical += 2 * _estimate_line(start, 4, 4, 4, _MASK, 0, line, conflicts)
        horizontal += 2 * _estimate_line(start, 4, 4, 4, _MASK, 1, line, conflicts)

    pair_costs = (costs[0] + costs[1], costs[2] + costs[3])
    front = [(start, blank, 0, -1, ids[0], ids[1], vertical, horizontal)]
    visited = {start: 0}
    # Начальный элемент задаёт тип очереди для Numba.
    choices = [(0, 0, 0, start, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    incumbent = (np.iinfo(np.int64).max, np.iinfo(np.int64).max)
    last_tile = last_direction = last_parent = -1
    expanded = 0
    stop = layers
    for depth in range(1, layers + 1):
        if depth > stop or not front:
            break
        choices.clear()
        for index, (state, blank, cost, previous, row_id, col_id, vertical, horizontal) in enumerate(front):
            expanded += 1
            row, col = divmod(blank, 4)
            for direction, (dr, dc) in enumerate(DIRECTIONS):
                new_row, new_col = row - dr, col - dc
                if not (0 <= new_row < 4 and 0 <= new_col < 4):
                    continue
                dest = new_row * 4 + new_col
                if dest == previous:
                    continue
                tile = _tile_at(state, dest, 4, _MASK)
                successor = _slide(state, tile, dest, blank, 4)
                next_cost = cost + costs[direction]
                if successor == _GOAL:
                    if (next_cost, depth) < incumbent:
                        incumbent = next_cost, depth
                        last_tile, last_direction, last_parent = np.int64(tile), direction, index
                        stop = min(stop, depth + _FOLLOW_UP)
                    continue
                known = visited.get(successor, -1)
                if 0 <= known <= next_cost:
                    continue

                axis = direction // 2
                target = np.int64(tile) - 1
                target_line = target // 4 if axis == 0 else target % 4
                before, after = (new_row, row) if axis == 0 else (new_col, col)
                delta = abs(target_line - after) - abs(target_line - before)
                if target_line == before or target_line == after:
                    delta += 2 * (_estimate_line(successor, 4, 4, 4, _MASK, axis, target_line, conflicts) -
                                  _estimate_line(state, 4, 4, 4, _MASK, axis, target_line, conflicts))
                next_row, next_col = row_id, col_id
                next_vertical, next_horizontal = vertical, horizontal
                edge = 4 * (direction & 1) + target_line
                if axis == 0:
                    next_row = np.int64(edges[row_id, edge])
                    next_vertical += delta
                else:
                    next_col = np.int64(edges[col_id, edge])
                    next_horizontal += delta
                h_cost, h_steps = _estimate(dest, next_row, next_col, next_vertical, next_horizontal,
                                            distances, costs, pair_costs)
                if (next_cost + h_cost, depth + h_steps) >= incumbent:
                    continue
                heappush(choices, (next_cost + 2 * h_cost, h_steps, next_cost, successor, dest, blank,
                                   next_row, next_col, next_vertical, next_horizontal, index,
                                   np.int64(tile), direction))

        front = front[:0]
        while choices and len(front) < _WIDTH:
            (priority, h_steps, cost, successor, dest, blank, row_id, col_id,
             vertical, horizontal, index, tile, direction) = heappop(choices)
            known = visited.get(successor, -1)
            if 0 <= known <= cost:
                continue
            if (cost + (priority - cost) // 2, depth + h_steps) >= incumbent:
                continue
            pos = len(front)
            front.append((successor, dest, cost, blank, row_id, col_id, vertical, horizontal))
            visited[successor] = cost
            parents[depth - 1, pos] = index
            tiles[depth - 1, pos] = tile
            directions[depth - 1, pos] = direction

    moves = []
    if last_parent >= 0:
        moves.append((last_tile, last_direction))
        for depth in range(incumbent[1] - 2, -1, -1):
            moves.append((np.int64(tiles[depth, last_parent]), np.int64(directions[depth, last_parent])))
            last_parent = parents[depth, last_parent]
        moves.reverse()
    return moves, expanded


def beam_path(start, blank, costs, walking, ids, conflicts, max_nodes):
    layers = min(_MAX_DEPTH, (max_nodes - 1) // _WIDTH)
    if layers < 1:
        return [], 0
    distances, edges = walking
    return _search_beam(start, blank, costs, ids, distances, edges, conflicts, layers)
