"""Продолжение взвешенного A* итерациями IDA* по незавершённым ветвям."""
from functools import lru_cache
from math import gcd
from sys import maxsize

import numpy as np
from numba import njit, typeof, types
from numba.typed import List

from .compact import allocate_storage
from .ida_pdb import _neighbors
from .native_search import active_native
from .search import NODE_LIMIT, NOT_FOUND, SOLVED, _reconstruct
from .weighted_ida import _EXPANSION_LIMIT, _MAX_DEPTH, _TT_LIMIT, _allocate_frames, _contour

_INT, _UINT = types.int64, types.uint64
_PAIR = types.UniTuple(_INT, 2)
_ROOT = types.Tuple((_INT, _INT, _UINT, _INT, _INT, _INT, _PAIR, _UINT, _INT, _PAIR))


@lru_cache(maxsize=1)
def _storage_type():
    return typeof(allocate_storage(1))


def prepare_frontier():
    return List.empty_list(_ROOT), List.empty_list(_storage_type())


@njit(cache=True)
def _pack_roots(roots):
    packed = np.empty((len(roots), 12), np.uint64)
    for i, (priority, steps, state, blank, cost, depth, ids, key, projection, unit_keys) in enumerate(roots):
        row, col = ids
        unit, reflected = unit_keys
        packed[i, 0], packed[i, 1], packed[i, 2] = priority, steps, state
        packed[i, 3], packed[i, 4], packed[i, 5] = blank, cost, depth
        packed[i, 6], packed[i, 7], packed[i, 8] = row, col, key
        packed[i, 9], packed[i, 10], packed[i, 11] = projection, unit, reflected
    return packed


@njit(cache=True)
def _prefix(best, state, blank):
    return _reconstruct(best, state, blank, 4, np.uint64(15))


@njit(cache=True)
def _forest_contour(roots, best, costs, walking, neighbors, perimeter, weighted, unit, reflected,
                    keys, paid, lengths, stamps, stamp, pairs, limit, cost_cap, check_length, budget):
    total = 0
    next_bound = maxsize
    path = [(np.uint64(0), np.int64(0))]
    path.pop()
    frames = _allocate_frames()
    if stamp == 1:
        roots.sort()
    for priority, steps, state, blank, cost, depth, ids, key, projection, unit_keys in roots:
        if check_length:
            if priority > cost_cap:
                break
            lower, prefix = steps, depth
        else:
            lower, prefix = priority, cost
        if lower > limit:
            next_bound = min(next_bound, lower)
            if not check_length:
                break
            continue
        code, suffix, expanded, value = _contour(
            state, blank, ids, costs, walking, neighbors, perimeter, weighted, key, unit, reflected,
            keys, paid, lengths, stamps, stamp, pairs, limit - prefix, cost_cap - cost, check_length,
            budget - total, root=(cost, depth, projection, unit_keys), frames=frames,
        )
        total += expanded
        if code == NODE_LIMIT:
            return code, path, total, next_bound
        if code == SOLVED:
            path = _reconstruct(best, state, blank, 4, np.uint64(15))
            path.extend(suffix)
            return code, path, total, cost + value
        if value < maxsize:
            next_bound = min(next_bound, value + prefix)
    return NOT_FOUND, path, total, next_bound


def continue_frontier(frontier, max_nodes, moves, lower_cost, progress=None):
    roots, best, costs, walking, perimeter, weighted, unit, reflected = frontier
    a, b = costs[0] + costs[1], costs[2] + costs[3]
    divisor = gcd(a, b)
    a, b = a // divisor, b // divisor
    if max(a, b) >= 1 << 31:
        return NODE_LIMIT, moves, 0, lower_cost
    pairs = a, b, divisor, pow(a, -1, b)
    size = 1 << (min(int(max_nodes), _TT_LIMIT).bit_length() - 1)
    workspace = (np.empty(size, np.uint64), np.empty(size, np.int64),
                 np.empty(size, np.int32), np.zeros(size, np.int32))
    tables = (roots, best, costs, walking, _neighbors(), perimeter, weighted, unit, reflected, *workspace)
    backend = active_native()
    native = None
    if backend is not None:
        native = backend.weighted_ida(costs, walking, perimeter, weighted, unit, reflected, workspace,
                                      pairs, _MAX_DEPTH, prefix_limit=max_nodes)
    packed = None
    if native is not None:
        try:
            packed = _pack_roots(roots)
        except MemoryError:
            native = None

    def contour(stamp, limit, cost_cap, check_length, remaining):
        nonlocal native
        if native is not None:
            result = native.forest(packed, stamp, limit, cost_cap, check_length, remaining)
            if result is not None:
                code, suffix, expanded, value, winner = result
                if code == SOLVED:
                    root = packed[winner]
                    path = _prefix(best, root[2], int(root[3]))
                    path.extend(suffix)
                    suffix = path
                return code, suffix, expanded, value
            if stamp != 1:
                roots.sort()
            native = None
        return _forest_contour(*tables, stamp, pairs, limit, cost_cap, check_length, remaining)

    budget = min(_EXPANSION_LIMIT, 4 * max_nodes)
    cost = sum(costs[direction] for _, direction in moves) if moves else maxsize
    total, stamp, limit = 0, 1, lower_cost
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
