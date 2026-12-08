"""Перепоиск участков готового ORDER между двумя состояниями поля 4 × 4."""
from heapq import heappop, heappush

import numpy as np
from numba import njit

from .ida_pdb import _neighbors
from .search import _reconstruct, _slide, _tile_at
from .search_numba import _pack

_MASK = np.uint64(15)
_NEIGHBORS = _neighbors()
_SEGMENT_LENGTHS = (12, 16, 20, 24, 28, 32)
_MAX_ATTEMPTS = 5
_NODE_BUDGET = 1400


@njit(inline="always")
def _manhattan(cell, target):
    return abs(cell // 4 - target // 4) + abs(cell % 4 - target % 4)


@njit(inline="always")
def _estimate(start, goal, costs):
    targets = np.empty(16, np.int8)
    for cell in range(16):
        targets[_tile_at(goal, cell, 4, _MASK)] = cell
    cost = steps = 0
    for cell in range(16):
        tile = _tile_at(start, cell, 4, _MASK)
        if tile:
            target = np.int64(targets[tile])
            dr, dc = target // 4 - cell // 4, target % 4 - cell % 4
            cost += abs(dr) * costs[int(dr > 0)] + abs(dc) * costs[2 + int(dc > 0)]
            steps += abs(dr) + abs(dc)
    return cost, steps, targets


@njit(cache=True)
def _cheaper_path(start, blank, goal, costs, cutoff, limit):
    cost, steps, targets = _estimate(start, goal, costs)
    pair_costs = (costs[0] + costs[1], costs[2] + costs[3])
    best = {start: (0, 0, -1, -1)}
    if (cost, steps) >= cutoff:
        return False, _reconstruct(best, start, blank, 4, _MASK)
    queue = [(cost, steps, 0, 0, start, blank)]
    expanded = 0
    while queue and expanded < limit:
        f_cost, f_steps, neg_depth, cost, state, blank = heappop(queue)
        depth = -neg_depth
        seen_cost, seen_depth, previous, _ = best[state]
        if (cost, depth) != (seen_cost, seen_depth):
            continue
        if state == goal:
            return True, _reconstruct(best, state, blank, 4, _MASK)
        expanded += 1
        for direction in range(4):
            dest = np.int64(_NEIGHBORS[blank, direction])
            if dest < 0 or dest == previous:
                continue
            tile = _tile_at(state, dest, 4, _MASK)
            target = targets[tile]
            away = _manhattan(blank, target) > _manhattan(dest, target)
            next_cost = f_cost + pair_costs[direction // 2] * away
            next_steps = f_steps + 2 * away
            if (next_cost, next_steps) >= cutoff:
                continue
            successor = _slide(state, tile, dest, blank, 4)
            label = cost + costs[direction], depth + 1
            if successor in best:
                old_cost, old_depth, _, _ = best[successor]
                if label >= (old_cost, old_depth):
                    continue
            best[successor] = (label[0], label[1], blank, direction)
            heappush(queue, (next_cost, next_steps, -label[1], label[0], successor, dest))
    return False, _reconstruct(best, start, blank, 4, _MASK)


@njit(cache=True)
def _candidates(state, blank, costs, moves):
    states = np.empty(len(moves) + 1, np.uint64)
    blanks = np.empty(len(states), np.int8)
    prefix_cost = np.zeros(len(states), np.int64)
    states[0], blanks[0] = state, blank
    for i, move in enumerate(moves):
        tile, direction = move >> 2, move & 3
        dest = np.int64(_NEIGHBORS[blank, direction])
        state = _slide(state, np.uint64(tile), dest, blank, 4)
        blank = dest
        states[i + 1], blanks[i + 1] = state, blank
        prefix_cost[i + 1] = prefix_cost[i] + costs[direction]

    options = []
    for start in range(len(moves)):
        for length in _SEGMENT_LENGTHS:
            end = start + length
            if end > len(moves):
                break
            lo_row = lo_col = 3
            hi_row = hi_col = 0
            for cell in blanks[start:end + 1]:
                row, col = divmod(cell, 4)
                lo_row, hi_row = min(lo_row, row), max(hi_row, row)
                lo_col, hi_col = min(lo_col, col), max(hi_col, col)
            if hi_row - lo_row <= 2 and hi_col - lo_col <= 2:
                continue
            cost = prefix_cost[end] - prefix_cost[start]
            lower, _, _ = _estimate(states[start], states[end], costs)
            gap = cost - lower
            if gap > 0:
                # Сортируем по выигрышу на ход без переполнения gap * 32.
                whole, remainder = divmod(gap, length)
                priority = -32 * whole + (-32 * remainder) // length
                options.append((priority, lower, start, end, cost))
    options.sort()
    return states, blanks, options


def refine_order_segments(board, costs, moves, max_nodes):
    """Пробует до пяти замен и возвращает лучший из допустимых маршрутов."""
    if len(moves) < _SEGMENT_LENGTHS[0]:
        return moves
    encoded = np.fromiter(((tile << 2) | direction for tile, direction in moves), np.int32, count=len(moves))
    states, blanks, options = _candidates(_pack(board, 4), board.index(0), costs, encoded)
    limit = min(max_nodes, _NODE_BUDGET)
    tried = []
    best = moves
    best_gain = (0, 0)
    for _, _, start, end, cost in options:
        if any(abs(start - a) < 5 and abs(end - b) < 5 for a, b in tried):
            continue
        tried.append((start, end))
        length = end - start
        found, replacement = _cheaper_path(states[start], int(blanks[start]), states[end], costs, (cost, length), limit)
        if found:
            gain = cost - sum(costs[direction] for _, direction in replacement), length - len(replacement)
            if gain > best_gain:
                best_gain = gain
                best = moves[:start] + replacement + moves[end:]
        if len(tried) == _MAX_ATTEMPTS:
            break
    return best
