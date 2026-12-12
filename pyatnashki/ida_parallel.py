"""Параллельный обход поддеревьев одного порога IDA*."""
import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from .config import DEFAULT_PDB
from .ida_pdb import GOAL, MAX_DEPTH, _estimate, _prepare_search, _project_move, search_ida
from .search import NODE_LIMIT, NOT_FOUND, SOLVED

SPLIT = 4
MAX_FRONTIER = 4 * 3 ** (SPLIT - 1)
MAX_PREFIXES = (MAX_FRONTIER - 2) // 2
BATCH_SIZE = 8


UNVISITED = -2
EXHAUSTED = -1


def _stacks(size, key_count):
    shape = size, MAX_DEPTH + 1
    return (
        np.empty(shape, np.uint64),
        np.empty((*shape, key_count), np.int32),
        np.empty(shape, np.int8),
        np.empty(shape, np.int8),
        np.empty((size, MAX_DEPTH, 2), np.int8),
        np.empty(size, np.int8),
    )


@njit(cache=True)
def _scan(i, states, keys, blanks, previous, tables, offsets, neighbors, groups, shifts, bound, budget, stacks):
    state_stack, key_stack, blank_stack, direction_stack, move_stack, depths = stacks
    path_states = state_stack[i]
    path_keys = key_stack[i]
    path_blanks = blank_stack[i]
    directions = direction_stack[i]
    moves = move_stack[i]
    depth = depths[i]
    expanded = 0
    if depth == UNVISITED:
        if states[i] == GOAL:
            return SOLVED, moves[:0], 0
        if budget <= 0:
            return NODE_LIMIT, moves[:0], 0
        depth, expanded = 0, 1
        path_states[0], path_blanks[0], directions[0] = states[i], blanks[i], 0
        path_keys[0] = keys[i]
    while depth >= 0:
        direction = directions[depth]
        if direction == 4 or depth == bound:
            depth -= 1
            continue
        directions[depth] += 1
        blank = path_blanks[depth]
        dest = neighbors[blank, direction]
        back = path_blanks[depth - 1] if depth else previous[i]
        if dest < 0 or dest == back:
            continue
        successor, tile, h = _project_move(
            path_states[depth], blank, dest, path_keys[depth], path_keys[depth + 1],
            tables, offsets, groups, shifts, bound - depth - 1,
        )
        if depth + 1 + h > bound:
            continue
        moves[depth, 0], moves[depth, 1] = tile, direction
        if successor == GOAL:
            return SOLVED, moves[:depth + 1], expanded
        if expanded >= budget:
            # Этот переход ещё не раскрыт. При возобновлении проверим его первым.
            directions[depth] = direction
            depths[i] = depth
            return NODE_LIMIT, moves[:0], expanded
        expanded += 1
        depth += 1
        path_states[depth], path_blanks[depth], directions[depth] = successor, dest, 0
    depths[i] = EXHAUSTED
    return NOT_FOUND, moves[:0], expanded


@njit(cache=True)
def _frontier(start, blank, start_keys, tables, offsets, neighbors, groups, shifts):
    states = np.empty((2, MAX_FRONTIER), np.uint64)
    keys = np.empty((2, MAX_FRONTIER, len(start_keys)), np.int32)
    blanks = np.empty((2, MAX_FRONTIER), np.int8)
    previous = np.empty((2, MAX_FRONTIER), np.int8)
    prefixes = np.empty((2, MAX_FRONTIER, SPLIT, 2), np.int8)
    estimates = np.zeros((2, MAX_FRONTIER), np.int16)
    inner_estimates = np.empty(MAX_PREFIXES, np.int16)
    a, size, inner_size = 0, 1, 0
    states[a, 0], blanks[a, 0], previous[a, 0] = start, blank, -1
    keys[a, 0] = start_keys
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
                    tables, offsets, groups, shifts, MAX_DEPTH,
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
def _scan_batch(active, states, keys, blanks, previous, tables, offsets, neighbors,
                groups, shifts, bound, budget, workers, stacks):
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
                i, states, keys, blanks, previous, tables, offsets, neighbors, groups, shifts,
                bound - SPLIT, quota - expanded, stacks,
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


@njit(cache=True)
def _finish_threshold(active, states, keys, blanks, previous, tables, offsets, neighbors,
                      groups, shifts, bound, budget, stacks):
    expanded = 0
    for i in active:
        if stacks[-1][i] == EXHAUSTED:
            continue
        code, path, count = _scan(
            i, states, keys, blanks, previous, tables, offsets, neighbors, groups, shifts,
            bound - SPLIT, budget - expanded, stacks,
        )
        expanded += count
        if code != NOT_FOUND:
            return code, i, path, expanded
    return NOT_FOUND, -1, stacks[-2][0, :0], expanded



def search_parallel(board, blank, max_nodes, workers, *, pdb=DEFAULT_PDB):
    previous_threads = get_num_threads()
    set_num_threads(workers)
    try:
        return _solve_parallel(board, blank, max_nodes, workers, pdb)
    finally:
        set_num_threads(previous_threads)


def _solve_parallel(board, blank, max_nodes, workers, pdb):
    state, start_keys, tables, offsets, neighbors, groups, shifts = _prepare_search(board, pdb)
    states, keys, blanks, previous, prefixes, estimates, inner = _frontier(
        state, blank, start_keys, tables, offsets, neighbors, groups, shifts
    )
    if not len(states):
        return search_ida(board, blank, max_nodes, pdb=pdb)
    stacks = _stacks(len(states), keys.shape[1])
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
        stacks[-1].fill(UNVISITED)
        # Следующий пакет запускается после завершения текущего.
        for offset in range(0, len(active), batch_size):
            batch = active[offset:offset + batch_size]
            codes, counts, indices, lengths, tails = _scan_batch(
                batch, states, keys, blanks, previous, tables, offsets, neighbors, groups, shifts,
                bound, max_nodes - expanded, min(workers, len(batch)), stacks
            )
            expanded += int(counts.sum())
            found = np.flatnonzero(codes == SOLVED)
            if len(found):
                k = found[indices[found].argmin()]
                moves = prefixes[indices[k]].tolist() + tails[k, :lengths[k]].tolist()
                return SOLVED, [tuple(row) for row in moves], expanded
            if NODE_LIMIT in codes:
                # Перераспределяем оставшуюся квоту, продолжая незавершённые поддеревья.
                code, i, path, extra = _finish_threshold(
                    active[offset:], states, keys, blanks, previous, tables, offsets, neighbors, groups, shifts,
                    bound, max_nodes - expanded, stacks,
                )
                expanded += extra
                if code == SOLVED:
                    moves = prefixes[i].tolist() + path.tolist()
                    return SOLVED, [tuple(row) for row in moves], expanded
                if code == NODE_LIMIT:
                    return NODE_LIMIT, [], expanded
                break
    return NOT_FOUND, [], expanded
