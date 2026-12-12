"""Перепоиск участков готового ORDER между двумя состояниями поля 4 × 4."""
from bisect import bisect_right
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


def _find_replacements(states, blanks, candidates, costs, limit, tried):
    replacements = []
    stop = len(tried) + _MAX_ATTEMPTS
    for _, _, start, end, cost in candidates:
        if any(abs(start - a) < 5 and abs(end - b) < 5 for a, b in tried):
            continue
        tried.append((start, end))
        length = end - start
        found, replacement = _cheaper_path(states[start], int(blanks[start]), states[end], costs, (cost, length), limit)
        if found:
            gain = cost - sum(costs[direction] for _, direction in replacement), length - len(replacement)
            if gain > (0, 0):
                replacements.append((start, end, gain, replacement))
        if len(tried) == stop:
            break
    return replacements


def _combine_replacements(moves, first, extra):
    # Крайние состояния сохраняются, поэтому выигрыши непересекающихся замен складываются.
    ordered = sorted(first + extra, key=lambda replacement: replacement[1])
    ends = [end for _, end, _, _ in ordered]
    plans = [((0, 0), [])]
    for i, replacement in enumerate(ordered):
        start, _, gain, _ = replacement
        earlier_gain, earlier_picks = plans[bisect_right(ends, start, 0, i)]
        combined = earlier_gain[0] + gain[0], earlier_gain[1] + gain[1]
        best_so_far = plans[-1]
        if combined > best_so_far[0]:
            best_so_far = combined, earlier_picks + [replacement]
        plans.append(best_so_far)

    best_single = max(first, key=lambda replacement: replacement[2])
    best_gain, chosen = plans[-1]
    if best_gain == best_single[2]:
        chosen = [best_single]
    out = []
    cursor = 0
    for start, end, _, replacement in chosen:
        out.extend(moves[cursor:start])
        out.extend(replacement)
        cursor = end
    out.extend(moves[cursor:])
    return out


def refine_order_segments(board, costs, moves, max_nodes):
    """Ищет более дешёвые участки и применяет совместимые замены."""
    if len(moves) < _SEGMENT_LENGTHS[0]:
        return moves
    encoded = np.fromiter(((tile << 2) | direction for tile, direction in moves), np.int32, count=len(moves))
    states, blanks, options = _candidates(_pack(board, 4), board.index(0), costs, encoded)
    limit = min(max_nodes, _NODE_BUDGET)
    tried = []
    first = _find_replacements(states, blanks, options, costs, limit, tried)
    if not first:
        return moves

    # Среди совместимых участков сначала пробуем те, где меньше оценка остаточной стоимости.
    candidates = [option for option in options
                  if any(option[3] <= start or option[2] >= end for start, end, _, _ in first)]
    candidates.sort(key=lambda option: (option[1], option[0], option[2], option[3]))
    extra = _find_replacements(states, blanks, candidates, costs, limit, tried)
    return _combine_replacements(moves, first, extra)
