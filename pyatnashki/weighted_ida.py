"""Ограниченный IDA* для взвешенных полей 4 × 4 с положительными суммами тарифов."""
from math import gcd
from sys import maxsize

import numpy as np
from numba import njit

from .ida_pdb import GOAL, _neighbors, cached_unit_pdb, reflected_unit_mapping
from .native_search import active_native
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


@njit(inline="always")
def _allocate_frames():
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
    return (states, pdb_keys, axis_ids, unit_keys, directions, blanks, prices, projection_costs,
            path_directions, path_tiles)


@njit(cache=True)
def _contour(start, blank, ids, costs, walking, neighbors, perimeter, weighted, start_key, unit, reflected,
             keys, paid, lengths, stamps, stamp, pairs, bound, cost_cap, check_length, node_limit,
             proofs=None, root=None, frames=None):
    # Хеш определяет позицию в таблице. При совпадении сравниваем поле целиком.
    cache_mask = len(keys) - 1
    (states, pdb_keys, axis_ids, unit_keys, directions, blanks, prices, projection_costs,
     path_directions, path_tiles) = _allocate_frames() if frames is None else frames
    if proofs is not None:
        proof_keys, proof_previous, proof_bounds = proofs
        proof_mask = len(proof_keys) - 1
        proof_slots = np.empty(_MAX_DEPTH + 1, dtype=np.int64)
        branch_bounds = np.empty(_MAX_DEPTH + 1, dtype=np.int64)
    distances, transitions = walking
    axis_costs = (costs[0] + costs[1], costs[2] + costs[3])

    states[0], pdb_keys[0], blanks[0], prices[0], directions[0] = start, start_key, blank, 0, -1
    if root is None:
        prefix_cost = prefix_steps = 0
        projection_costs[0] = _pdb_start_cost(weighted, start_key)
    else:
        prefix_cost, prefix_steps, projection, _ = root
        projection_costs[0] = projection
    axis_ids[0, 0], axis_ids[0, 1] = ids
    if unit is not None:
        _, groups, shifts = unit
        _, ref_groups, ref_shifts = reflected
        if root is None:
            unit_keys[0, 0] = _unit_pdb_key(start, unit)
            unit_keys[0, 1] = _unit_pdb_key(start, reflected, reflected=True)
        else:
            unit_keys[0, 0], unit_keys[0, 1] = root[3]

    moves = []
    expanded = depth = 0
    next_bound = maxsize
    while depth >= 0:
        state, cell, cost = states[depth], np.int64(blanks[depth]), prices[depth]
        if directions[depth] < 0:
            if expanded >= node_limit:
                return NODE_LIMIT, moves, expanded, next_bound
            if proofs is not None:
                previous = np.int64(blanks[depth - 1]) if depth else -1
                mixed = (state ^ (state >> 32) ^ np.uint64(previous + 1)) * np.uint64(0x9E3779B97F4A7C15)
                proof_slot = np.int64((mixed >> 16) & np.uint64(proof_mask))
                proof_slots[depth] = proof_slot
                remaining = proof_bounds[proof_slot]
                if (remaining > max(0, bound - cost) and proof_keys[proof_slot] == state
                        and proof_previous[proof_slot] == previous):
                    estimate = cost + min(remaining, maxsize - cost)
                    next_bound = min(next_bound, estimate)
                    _merge_bound(branch_bounds, depth, estimate)
                    depth -= 1
                    continue
                branch_bounds[depth] = maxsize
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
                if proofs is not None:
                    _merge_bound(branch_bounds, depth, estimate)
                depth -= 1
                continue
            if state == GOAL or tail_cost >= 0:
                for i in range(1, depth + 1):
                    moves.append((np.uint64(path_tiles[i]), np.int64(path_directions[i])))
                _append_tail(perimeter, state, cell, 4, _MASK, moves)
                return SOLVED, moves, expanded, cost + max(0, tail_cost)

            mixed = (state ^ (state >> 32)) * np.uint64(0xbf58476d1ce4e5b9)
            slot = np.int64((mixed >> 16) & np.uint64(cache_mask))
            label = prefix_cost + cost, prefix_steps + depth
            if stamps[slot] == stamp and keys[slot] == state and (paid[slot], lengths[slot]) <= label:
                if proofs is not None:
                    # Повтор передал работу другой ветви этого же прохода.
                    # Из такого отсечения нельзя получить независимую метку.
                    _merge_bound(branch_bounds, depth, -1)
                depth -= 1
                continue
            if depth == _MAX_DEPTH:
                return NODE_LIMIT, moves, expanded, next_bound
            keys[slot], paid[slot], lengths[slot], stamps[slot] = state, label[0], label[1], stamp
            expanded += 1
            directions[depth] = 0

        direction = directions[depth]
        if direction == 4:
            if proofs is not None:
                estimate = branch_bounds[depth]
                if bound < estimate < maxsize:
                    proof_slot = proof_slots[depth]
                    proof_keys[proof_slot] = state
                    proof_previous[proof_slot] = blanks[depth - 1] if depth else -1
                    proof_bounds[proof_slot] = estimate - cost
                _merge_bound(branch_bounds, depth, estimate)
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


@njit(inline="always")
def _merge_bound(bounds, depth, value):
    # -1 отмечает ветвь, для которой часть продолжений проверяется в другом месте.
    if depth and bounds[depth - 1] >= 0:
        bounds[depth - 1] = min(bounds[depth - 1], value)


def search_weighted_ida(board, costs, max_nodes, moves, lower_cost, *, use_proofs=True, progress=None):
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
    seed_cost = sum(costs[direction] for _, direction in moves) if moves else maxsize
    if not use_proofs or lower_cost >= seed_cost:
        return _search_limits(start, blank, ids, costs, tables, pairs, budget, moves, seed_cost, lower_cost,
                              progress=progress)

    slots = max(16, capacity // 2)
    proofs = (np.empty(slots, dtype=np.uint64), np.empty(slots, dtype=np.int8), np.zeros(slots, dtype=np.int64))
    trial = _search_limits(start, blank, ids, costs, tables, pairs, budget, moves, seed_cost, lower_cost, proofs,
                           progress)
    if trial[0] == SOLVED:
        return trial

    # При исчерпании лимита пробуем прежний порядок обхода с его полным бюджетом.
    stamps.fill(0)
    baseline = _search_limits(start, blank, ids, costs, tables, pairs, budget, moves, seed_cost, lower_cost,
                              progress=progress)
    best = _best_route(costs, trial, baseline)
    return best[0], best[1], trial[2] + baseline[2], max(trial[3], baseline[3])


def _best_route(costs, first, second):
    def rank(result):
        code, path, _, _ = result
        cost = sum(costs[direction] for _, direction in path) if path else maxsize
        return cost, len(path), code

    return min(first, second, key=rank)


def _search_limits(start, blank, ids, costs, tables, pairs, budget, moves, cost, lower_cost, proofs=None,
                   progress=None):
    backend = active_native()
    native = None
    if backend is not None:
        walking, _, perimeter, weighted, start_key, unit, reflected, *workspace = tables
        native = backend.weighted_ida(costs, walking, perimeter, weighted, unit, reflected, workspace,
                                      pairs, _MAX_DEPTH, proofs=proofs)

    def contour(stamp, bound, cost_cap, check_length, remaining):
        if native is not None:
            result = native.contour(start, start_key, blank, ids, stamp, bound, cost_cap, check_length, remaining)
            if result is not None:
                return result
        args = (start, blank, ids, costs, *tables, stamp, pairs, bound, cost_cap, check_length, remaining)
        return _contour(*args) if check_length else _contour(*args, proofs)

    total, stamp = 0, 1
    limit = lower_cost
    # После исчерпания контура его наименьшая превышенная оценка
    # служит нижней границей для следующего контура.
    while limit < cost:
        code, path, expanded, value = contour(stamp, limit, cost, False, budget - total)
        total += expanded
        stamp += 1
        if code == NODE_LIMIT:
            return code, moves, total, limit
        if code == SOLVED:
            moves, cost = path, value
            if progress is not None:
                progress(moves, total, cost)
            break
        limit = value
    if not moves:
        return NODE_LIMIT, moves, total, lower_cost

    # При фиксированной стоимости IDA* перебирает границы числа ходов.
    limit = 0
    while limit < len(moves):
        code, path, expanded, value = contour(stamp, limit, cost, True, budget - total)
        total += expanded
        stamp += 1
        if code == NODE_LIMIT:
            return code, moves, total, cost
        if code == SOLVED:
            return code, path, total, cost
        limit = value
    return SOLVED, moves, total, cost
