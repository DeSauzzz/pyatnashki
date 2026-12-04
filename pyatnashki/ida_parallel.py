"""Параллельный обход поддеревьев одного порога IDA*."""
import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from .ida_pdb import (GOAL, MAX_DEPTH, PROJECTION_SIZE, _estimate, _pack_start,
                      _prepare, _project_move, search_ida)
from .search import NODE_LIMIT, NOT_FOUND, SOLVED

SPLIT = 4
MAX_FRONTIER = 4 * 3 ** (SPLIT - 1)
MAX_PREFIXES = (MAX_FRONTIER - 2) // 2
BATCH_SIZE = 8


@njit(cache=True, nogil=True)
def _scan(state, blank, previous, start_keys, tables, neighbors, groups, shifts, bound, budget):
    states = np.empty(MAX_DEPTH + 1, np.uint64)
    keys = np.empty((MAX_DEPTH + 1, PROJECTION_SIZE), np.int32)
    blanks = np.empty(MAX_DEPTH + 1, np.int8)
    next_direction = np.empty(MAX_DEPTH + 1, np.int8)
    moves = np.empty((MAX_DEPTH, 2), np.int8)
    if state == GOAL:
        return SOLVED, moves[:0], 0
    if budget <= 0:
        return NODE_LIMIT, moves[:0], 0
    depth, expanded = 0, 1
    states[0], blanks[0], next_direction[0] = state, blank, 0
    for i in range(PROJECTION_SIZE):
        keys[0, i] = start_keys[i]
    while depth >= 0:
        direction = next_direction[depth]
        if direction == 4 or depth == bound:
            depth -= 1
            continue
        next_direction[depth] += 1
        blank = blanks[depth]
        dest = neighbors[blank, direction]
        back = blanks[depth - 1] if depth else previous
        if dest < 0 or dest == back:
            continue
        successor, tile, h = _project_move(
            states[depth], blank, dest, keys[depth], keys[depth + 1],
            tables, groups, shifts, bound - depth - 1,
        )
        if depth + 1 + h > bound:
            continue
        moves[depth, 0], moves[depth, 1] = tile, direction
        if successor == GOAL:
            return SOLVED, moves[:depth + 1], expanded
        if expanded >= budget:
            return NODE_LIMIT, moves[:0], expanded
        expanded += 1
        depth += 1
        states[depth], blanks[depth], next_direction[depth] = successor, dest, 0
    return NOT_FOUND, moves[:0], expanded


@njit(cache=True)
def _frontier(start, blank, start_keys, tables, neighbors, groups, shifts):
    states = np.empty((2, MAX_FRONTIER), np.uint64)
    keys = np.empty((2, MAX_FRONTIER, PROJECTION_SIZE), np.int32)
    blanks = np.empty((2, MAX_FRONTIER), np.int8)
    previous = np.empty((2, MAX_FRONTIER), np.int8)
    prefixes = np.empty((2, MAX_FRONTIER, SPLIT, 2), np.int8)
    estimates = np.zeros((2, MAX_FRONTIER), np.int16)
    inner_estimates = np.empty(MAX_PREFIXES, np.int16)
    a, size, inner_size = 0, 1, 0
    states[a, 0], blanks[a, 0], previous[a, 0] = start, blank, -1
    for j in range(PROJECTION_SIZE):
        keys[a, 0, j] = start_keys[j]
    estimates[a, 0] = _estimate(start_keys)
    for depth in range(SPLIT):
        b, count = 1 - a, 0
        for i in range(size):
            if states[a, i] == GOAL:
                return (states[a, :0], keys[a, :0], blanks[a, :0], previous[a, :0],
                        prefixes[a, :0], estimates[a, :0], inner_estimates[:0])
            inner_estimates[inner_size] = estimates[a, i]
            inner_size += 1
            blank = blanks[a, i]
            for direction in range(4):
                dest = neighbors[blank, direction]
                if dest < 0 or dest == previous[a, i]:
                    continue
                state, tile, h = _project_move(
                    states[a, i], blank, dest, keys[a, i], keys[b, count],
                    tables, groups, shifts, MAX_DEPTH,
                )
                states[b, count], blanks[b, count], previous[b, count] = state, dest, blank
                estimates[b, count] = max(estimates[a, i], depth + 1 + h)
                for j in range(depth):
                    prefixes[b, count, j, 0] = prefixes[a, i, j, 0]
                    prefixes[b, count, j, 1] = prefixes[a, i, j, 1]
                prefixes[b, count, depth, 0], prefixes[b, count, depth, 1] = tile, direction
                count += 1
        a, size = b, count
    return (states[a, :size], keys[a, :size], blanks[a, :size],
            previous[a, :size], prefixes[a, :size], estimates[a, :size], inner_estimates[:inner_size])


@njit(cache=True, parallel=True)
def _scan_batch(active, states, keys, blanks, previous, tables, neighbors,
                groups, shifts, bound, budget, workers):
    codes = np.full(workers, NOT_FOUND, np.int8)
    sums = np.zeros(workers, np.int64)
    indices = np.full(workers, -1, np.int64)
    lengths = np.zeros(workers, np.int64)
    moves = np.empty((workers, MAX_DEPTH, 2), np.int8)
    for worker in prange(workers):
        quota = budget // workers + int(worker < budget % workers)
        expanded = 0
        for j in range(worker, len(active), workers):
            i = active[j]
            code, path, count = _scan(
                states[i], blanks[i], previous[i], keys[i], tables,
                neighbors, groups, shifts, bound - SPLIT, quota - expanded,
            )
            expanded += count
            if code == SOLVED:
                codes[worker], indices[worker], lengths[worker] = code, i, len(path)
                moves[worker, :len(path)] = path
                break
            if code == NODE_LIMIT:
                codes[worker] = code
                break
        sums[worker] = expanded
    return codes, sums, indices, lengths, moves


def search_parallel(board, blank, max_nodes, workers):
    previous_threads = get_num_threads()
    set_num_threads(workers)
    try:
        return _solve_parallel(board, blank, max_nodes, workers)
    finally:
        set_num_threads(previous_threads)


def _solve_parallel(board, blank, max_nodes, workers):
    tables, neighbors, groups, shifts = _prepare()
    state, start_keys = _pack_start(board, groups, shifts, tables)
    states, keys, blanks, previous, prefixes, estimates, inner = _frontier(
        state, blank, start_keys, tables, neighbors, groups, shifts
    )
    if not len(states):
        return search_ida(board, blank, max_nodes)
    parity = (blank // 4 + blank % 4) & 1
    bound = int(inner[0])
    bound += (bound ^ parity) & 1
    expanded = 0
    batch_size = max(BATCH_SIZE, workers)
    for bound in range(bound, MAX_DEPTH + 1, 2):
        prefix_count = int(np.count_nonzero(inner <= bound))
        if prefix_count > max_nodes - expanded:
            return NODE_LIMIT, [], max_nodes
        expanded += prefix_count
        # Каждая запись содержит максимальную оценку вдоль её префикса.
        active = np.flatnonzero(estimates <= bound)
        if not len(active):
            continue
        # Следующий пакет запускается после завершения текущего.
        for offset in range(0, len(active), batch_size):
            batch = active[offset:offset + batch_size]
            codes, counts, indices, lengths, tails = _scan_batch(
                batch, states, keys, blanks, previous, tables, neighbors, groups, shifts,
                bound, max_nodes - expanded, min(workers, len(batch))
            )
            expanded += int(counts.sum())
            found = np.flatnonzero(codes == SOLVED)
            if len(found):
                k = found[indices[found].argmin()]
                moves = prefixes[indices[k]].tolist() + tails[k, :lengths[k]].tolist()
                return SOLVED, [tuple(row) for row in moves], expanded
            if NODE_LIMIT in codes:
                # Порог мог завершиться с неравномерным расходом квот.
                code, tail, extra = _scan(
                    state, blank, -1, start_keys, tables, neighbors,
                    groups, shifts, bound, max_nodes - expanded,
                )
                expanded += extra
                if code != NOT_FOUND:
                    return code, [tuple(row) for row in tail.tolist()], expanded
                break
    return NOT_FOUND, [], expanded
