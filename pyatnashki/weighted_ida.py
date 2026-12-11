"""Ограниченный IDA* для взвешенных полей 4 × 4 с положительными суммами тарифов."""
from math import gcd
from sys import maxsize

import numpy as np
from numba import njit

from .ida_pdb import GOAL, _neighbors, cached_unit_pdb, reflected_unit_mapping
from .perimeter import build_perimeter, perimeter_size
from .search import (NODE_LIMIT, NOT_FOUND, SOLVED, _WALK_INDEX_BITS, _append_tail, _directional_cost, _fixed_cost_steps,
                     _pdb_slide, _pdb_start_cost, _slide, _tile_at, _unit_pdb_distance, _unit_pdb_key)
from .search_numba import _pack, _walking_args
from .weighted_pdb import prepare_weighted_pdb

_MAX_DEPTH = 256
_TT_LIMIT = 1 << 18
_EXPANSION_LIMIT = 2_000_000
_MASK = np.uint64(15)


@njit(inline="always")
def _estimate(blank, ids, distances, axis_costs, costs, projection_cost, keys, unit, reflected):
    vertical = np.int64(distances[ids[0]])
    horizontal = np.int64(distances[ids[1]])
    walking_steps = vertical + horizontal
    steps = walking_steps
    if unit is not None:
        steps = max(steps, np.int64(_unit_pdb_distance(keys[0], unit)),
                    np.int64(_unit_pdb_distance(keys[1], reflected)))
    # Учитываем удвоенную цену. Поправка за направление зависит от пустой клетки.
    cost = axis_costs[0] * vertical + axis_costs[1] * horizontal
    cost += (steps - walking_steps) * min(axis_costs)
    return _directional_cost(max(projection_cost, cost), blank, costs), steps


@njit(cache=True)
def _contour(start, blank, ids, costs, walking, neighbors, perimeter, weighted, start_key, unit, reflected,
             keys, paid, lengths, stamps, stamp, pairs, bound, cost_cap, check_length, node_limit):
    # Хеш определяет позицию в таблице. При совпадении сравниваем поле целиком.
    cache_mask = len(keys) - 1
    states = np.empty(_MAX_DEPTH + 1, dtype=np.uint64)
    pdb_keys = np.empty(_MAX_DEPTH + 1, dtype=np.uint64)
    axis_ids = np.empty((_MAX_DEPTH + 1, 2), dtype=np.int64)
    unit_keys = np.zeros((_MAX_DEPTH + 1, 2), dtype=np.int64)
    directions = np.empty(_MAX_DEPTH + 1, dtype=np.int8)
    blanks = np.empty(_MAX_DEPTH + 1, dtype=np.int8)
    prices = np.empty(_MAX_DEPTH + 1, dtype=np.int64)
    projection_costs = np.empty(_MAX_DEPTH + 1, dtype=np.int64)
    path_directions = np.empty(_MAX_DEPTH + 1, dtype=np.int8)
    path_tiles = np.empty(_MAX_DEPTH + 1, dtype=np.int8)
    distances, transitions = walking
    axis_costs = (costs[0] + costs[1], costs[2] + costs[3])

    states[0], pdb_keys[0], blanks[0], prices[0], directions[0] = start, start_key, blank, 0, -1
    projection_costs[0] = _pdb_start_cost(weighted, start_key)
    axis_ids[0, 0], axis_ids[0, 1] = ids
    if unit is not None:
        _, groups, shifts = unit
        _, ref_groups, ref_shifts = reflected
        unit_keys[0, 0] = _unit_pdb_key(start, unit)
        unit_keys[0, 1] = _unit_pdb_key(start, reflected, reflected=True)

    moves = []
    expanded = depth = 0
    next_bound = maxsize
    while depth >= 0:
        state, cell, cost = states[depth], np.int64(blanks[depth]), prices[depth]
        if directions[depth] < 0:
            if expanded >= node_limit:
                return NODE_LIMIT, moves, expanded, next_bound
            tail_cost, tail_steps, _ = perimeter.get(state, (-1, -1, -1))
            if tail_cost >= 0:
                remaining_cost, remaining_steps = tail_cost, tail_steps
            else:
                remaining_cost, remaining_steps = _estimate(
                    cell, (axis_ids[depth, 0], axis_ids[depth, 1]), distances, axis_costs, costs,
                    projection_costs[depth], (unit_keys[depth, 0], unit_keys[depth, 1]), unit, reflected,
                )
            estimate = cost + remaining_cost
            if check_length:
                if estimate > cost_cap or (tail_cost >= 0 and estimate != cost_cap):
                    depth -= 1
                    continue
                if tail_cost < 0:
                    projection = axis_ids[depth, 0] | (axis_ids[depth, 1] << _WALK_INDEX_BITS)
                    remaining_steps = _fixed_cost_steps(projection, distances, cell, costs, cost_cap - cost,
                                                        pairs, remaining_steps)
                    if remaining_steps < 0:
                        depth -= 1
                        continue
                estimate = depth + remaining_steps
            if estimate > bound:
                next_bound = min(next_bound, estimate)
                depth -= 1
                continue
            if state == GOAL or tail_cost >= 0:
                for i in range(1, depth + 1):
                    moves.append((np.uint64(path_tiles[i]), np.int64(path_directions[i])))
                _append_tail(perimeter, state, cell, 4, _MASK, moves)
                return SOLVED, moves, expanded, cost + max(0, tail_cost)

            mixed = (state ^ (state >> 32)) * np.uint64(0xbf58476d1ce4e5b9)
            slot = np.int64((mixed >> 16) & np.uint64(cache_mask))
            if stamps[slot] == stamp and keys[slot] == state and (paid[slot], lengths[slot]) <= (cost, depth):
                depth -= 1
                continue
            if depth == _MAX_DEPTH:
                return NODE_LIMIT, moves, expanded, next_bound
            keys[slot], paid[slot], lengths[slot], stamps[slot] = state, cost, depth, stamp
            expanded += 1
            directions[depth] = 0

        direction = directions[depth]
        if direction == 4:
            depth -= 1
            continue
        directions[depth] += 1
        dest = np.int64(neighbors[cell, direction])
        if dest < 0 or (depth and dest == blanks[depth - 1]):
            continue
        tile = _tile_at(state, dest, 4, _MASK)
        goal = np.int64(tile) - 1
        child = depth + 1
        states[child] = _slide(state, tile, dest, cell, 4)
        pdb_keys[child], projection_costs[child] = _pdb_slide(
            weighted, pdb_keys[depth], projection_costs[depth], tile, dest, cell,
        )
        if unit is not None:
            delta = cell ^ dest
            ref_delta = (delta % 4) * 4 + delta // 4
            shift = 24 * int(groups[tile]) + int(shifts[tile])
            ref_shift = 24 * int(ref_groups[tile]) + int(ref_shifts[tile])
            unit_keys[child, 0] = unit_keys[depth, 0] ^ (delta << shift)
            unit_keys[child, 1] = unit_keys[depth, 1] ^ (ref_delta << ref_shift)
        axis = direction // 2
        target = goal // 4 if axis == 0 else goal % 4
        axis_ids[child, axis] = transitions[axis_ids[depth, axis], 4 * (direction % 2) + target]
        axis_ids[child, axis ^ 1] = axis_ids[depth, axis ^ 1]
        path_tiles[child], path_directions[child] = tile, direction
        blanks[child], prices[child], directions[child] = dest, cost + costs[direction], -1
        depth = child
    return NOT_FOUND, moves, expanded, next_bound


def search_weighted_ida(board, costs, max_nodes, moves, lower_cost):
    """Уточняет решение после A* в пределах бюджета раскрытий и памяти."""
    reverse_limit = perimeter_size(max_nodes)
    if not reverse_limit:
        return NODE_LIMIT, moves, 0, lower_cost

    a, b = costs[0] + costs[1], costs[2] + costs[3]
    divisor = gcd(a, b)
    a, b = a // divisor, b // divisor
    if max(a, b) >= 1 << 31:
        return NODE_LIMIT, moves, 0, lower_cost
    pairs = (a, b, divisor, pow(a, -1, b))

    start, blank = _pack(board, 4), board.index(0)
    walking, ids = _walking_args(board)
    perimeter = build_perimeter(costs, reverse_limit)
    weighted = prepare_weighted_pdb(board, costs)
    unit = cached_unit_pdb()
    reflected = (unit[0], *reflected_unit_mapping()) if unit is not None else None
    neighbors = _neighbors()

    # Один поиск пользуется одной таблицей. Метки предыдущего контура
    # отделены номером прохода, а коллизии заменяют запись целиком.
    capacity = 1 << (min(int(max_nodes), _TT_LIMIT).bit_length() - 1)
    keys = np.empty(capacity, dtype=np.uint64)
    paid = np.empty(capacity, dtype=np.int64)
    lengths = np.empty(capacity, dtype=np.int32)
    stamps = np.zeros(capacity, dtype=np.int32)
    tables = (walking, neighbors, perimeter, *weighted, unit, reflected, keys, paid, lengths, stamps)
    budget = min(_EXPANSION_LIMIT, 4 * max_nodes)
    total, stamp = 0, 1
    cost = sum(costs[direction] for _, direction in moves) if moves else maxsize
    limit = lower_cost
    # После исчерпания контура его наименьшая превышенная оценка
    # служит нижней границей для следующего контура.
    while limit < cost:
        code, path, expanded, value = _contour(start, blank, ids, costs, *tables, stamp, pairs, limit, cost,
                                               False, budget - total)
        total += expanded
        stamp += 1
        if code == NODE_LIMIT:
            return code, moves, total, limit
        if code == SOLVED:
            moves, cost = path, value
            break
        limit = value
    if not moves:
        return NODE_LIMIT, moves, total, lower_cost

    # При фиксированной стоимости IDA* перебирает границы числа ходов.
    limit = 0
    while limit < len(moves):
        code, path, expanded, value = _contour(start, blank, ids, costs, *tables, stamp, pairs, limit, cost,
                                               True, budget - total)
        total += expanded
        stamp += 1
        if code == NODE_LIMIT:
            return code, moves, total, cost
        if code == SOLVED:
            return code, path, total, cost
        limit = value
    return SOLVED, moves, total, cost
