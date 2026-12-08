"""Replace local parts of a complete sliding-puzzle route."""

from functools import lru_cache

import numpy as np
from numba import njit

from .constructive import (
    _adjacent, _append_codes, _permutation_rank, _w_heap_pop, _w_heap_update,
    _w_inf, _w_inf_steps, _w_tail,
)


def shorten_route(board, rows, cols, codes, vertical, horizontal):
    """Minimize cost, then length, within a set of small local windows.

    Weights are proportional to U+D and L+R. The difference between up
    and down counts and the difference between left and right counts
    are fixed for paths with identical endpoints. Consequently the axis
    weights preserve comparison under the original directional prices.
    """
    for height, width in ((3, 3), (2, 4), (4, 2)):
        if rows >= height and cols >= width and codes.size >= 4:
            tables = _window_tables(height, width, vertical, horizontal)
            codes, _ = _shorten_segments_dp(
                board, cols, codes, height, width, tables, vertical, horizontal
            )
    return codes


@njit(cache=True)
def _build_window_bfs(height, width, blank_symbol):
    """Full local permutation PDB with an arbitrary goal position of blank."""
    size = height * width
    capacity = 1
    for i in range(2, size + 1):
        capacity *= i
    steps = np.full(capacity, -1, dtype=np.int32)
    policy = np.full(capacity, -1, dtype=np.int8)
    queue = np.empty(capacity, dtype=np.uint64)
    encoded = np.uint64(0)
    for i in range(size):
        encoded |= np.uint64(i) << np.uint64(4 * i)
    queue[0] = encoded
    steps[0] = 0
    head, tail = 0, 1
    state = np.empty(size, dtype=np.int32)
    while head < tail:
        encoded = queue[head]
        head += 1
        blank = -1
        for i in range(size):
            state[i] = int((encoded >> np.uint64(4 * i)) & np.uint64(15))
            if state[i] == blank_symbol:
                blank = i
        key = _permutation_rank(state)
        for direction in range(4):
            source = _adjacent(blank, direction, height, width)
            if source < 0:
                continue
            tile = int(state[source])
            state[blank], state[source] = tile, blank_symbol
            nxt = _permutation_rank(state)
            state[blank], state[source] = blank_symbol, tile
            if steps[nxt] < 0:
                steps[nxt] = steps[key] + 1
                policy[nxt] = blank
                change = np.uint64(tile ^ blank_symbol)
                queue[tail] = (encoded ^ (change << np.uint64(4 * blank))
                               ^ (change << np.uint64(4 * source)))
                tail += 1
    cost = steps.astype(np.int64)
    cost[steps < 0] = _w_inf
    steps[steps < 0] = _w_inf_steps
    return cost, steps, policy



@njit(cache=True)
def _build_window_weighted(height, width, blank_symbol, vertical, horizontal):
    size = height * width
    capacity = 1
    for i in range(2, size + 1):
        capacity *= i
    cost = np.full(capacity, _w_inf, dtype=np.int64)
    steps = np.full(capacity, _w_inf_steps, dtype=np.int32)
    policy = np.full(capacity, -1, dtype=np.int8)
    encoded_state = np.empty(capacity, dtype=np.uint64)
    heap = np.empty(capacity, dtype=np.int32)
    where = np.full(capacity, -1, dtype=np.int32)
    encoded = np.uint64(0)
    for i in range(size):
        encoded |= np.uint64(i) << np.uint64(4 * i)
    encoded_state[0] = encoded
    cost[0], steps[0] = 0, 0
    count = _w_heap_update(0, heap, where, 0, cost, steps)
    state = np.empty(size, dtype=np.int32)
    while count:
        key, count = _w_heap_pop(heap, where, count, cost, steps)
        encoded = encoded_state[key]
        blank = -1
        for i in range(size):
            state[i] = int((encoded >> np.uint64(4 * i)) & np.uint64(15))
            if state[i] == blank_symbol:
                blank = i
        for direction in range(4):
            source = _adjacent(blank, direction, height, width)
            if source < 0:
                continue
            tile = int(state[source])
            state[blank], state[source] = tile, blank_symbol
            nxt = _permutation_rank(state)
            state[blank], state[source] = blank_symbol, tile
            if where[nxt] == -2:
                continue
            g = cost[key] + (vertical if direction < 2 else horizontal)
            n = int(steps[key]) + 1
            if g < cost[nxt] or (g == cost[nxt] and n < steps[nxt]):
                cost[nxt], steps[nxt], policy[nxt] = g, n, blank
                change = np.uint64(tile ^ blank_symbol)
                encoded_state[nxt] = (encoded ^ (change << np.uint64(4 * blank))
                                      ^ (change << np.uint64(4 * source)))
                count = _w_heap_update(nxt, heap, where, count, cost, steps)
    return cost, steps, policy



@lru_cache(maxsize=16)
def _window_table(height, width, blank_symbol, vertical, horizontal):
    if blank_symbol == height * width - 1:
        return _w_tail(height, width, vertical, horizontal)
    if vertical == horizontal:
        table = _build_window_bfs(height, width, blank_symbol)
    else:
        table = _build_window_weighted(height, width, blank_symbol, vertical, horizontal)
    for array in table:
        array.flags.writeable = False
    return table



def _window_tables(height, width, vertical, horizontal):
    # Reflections preserve the axis weights. There are four goal-blank
    # classes in 3x3: corner, either kind of edge midpoint, and centre.
    result = []
    for blank in range(height * width):
        r, c = divmod(blank, width)
        canonical = max(r, height - 1 - r) * width + max(c, width - 1 - c)
        result.append(_window_table(height, width, canonical, vertical, horizontal))
    return tuple(result)



@njit(cache=True)
def _reflect_cell(cell, height, width, flip_r, flip_c):
    r, c = cell // width, cell % width
    if flip_r:
        r = height - 1 - r
    if flip_c:
        c = width - 1 - c
    return r * width + c



@njit(cache=True)
def _segment_plan(blank, rows, cols, codes, height, width, tables,
                  vertical, horizontal):
    """Shortest path through original trajectory boundaries, not field states.

    An edge replaces at most 128 moves inside one fixed local window. Its
    endpoints are the complete original field states at those boundaries.
    Only costs and predecessor indices are retained; no field snapshots.
    """
    length = codes.size
    cost = np.empty(length + 1, dtype=np.int64)
    steps = np.empty(length + 1, dtype=np.int64)
    parent = np.empty(length + 1, dtype=np.int32)
    windows = np.full(length + 1, -1, dtype=np.int32)
    offsets = (cols, -cols, 1, -1)  # blank motion, opposite to tile motion
    cost[0], steps[0], parent[0] = 0, 0, -1
    for j in range(length):
        direction = int(codes[j]) & 3
        cost[j + 1] = cost[j] + (vertical if direction < 2 else horizontal)
        steps[j + 1], parent[j + 1] = j + 1, j
    original_cost = cost[length]
    size = height * width
    state = np.empty(size, dtype=np.int32)

    for index in range(length):
        direction = int(codes[index]) & 3
        carried_cost = cost[index] + (vertical if direction < 2 else horizontal)
        carried_steps = steps[index] + 1
        if (carried_cost < cost[index + 1]
                or (carried_cost == cost[index + 1] and carried_steps < steps[index + 1])):
            cost[index + 1], steps[index + 1] = carried_cost, carried_steps
            parent[index + 1], windows[index + 1] = index, -1

        scan = blank
        min_r = max_r = blank // cols
        min_c = max_c = blank % cols
        end = index
        while end < length and end - index < 128:
            source = scan + offsets[int(codes[end]) & 3]
            r, c = source // cols, source % cols
            nr0, nr1 = min(min_r, r), max(max_r, r)
            nc0, nc1 = min(min_c, c), max(max_c, c)
            if nr1 - nr0 >= height or nc1 - nc0 >= width:
                break
            min_r, max_r, min_c, max_c = nr0, nr1, nc0, nc1
            scan = source
            end += 1
        if end - index < 2:
            blank += offsets[direction]
            continue

        top, left = min(min_r, rows - height), min(min_c, cols - width)
        local_blank = (blank // cols - top) * width + blank % cols - left
        flip_r = local_blank // width < height - 1 - local_blank // width
        flip_c = local_blank % width < width - 1 - local_blank % width
        symbol = _reflect_cell(local_blank, height, width, flip_r, flip_c)
        z = symbol
        for k in range(size):
            state[k] = k
        distance, tail_steps, _ = tables[local_blank]
        old_cost, lower_cost, lower_steps = np.int64(0), np.int64(0), 0
        scan = blank
        for j in range(index, end):
            d = int(codes[j]) & 3
            source = scan + offsets[d]
            local_source = (source // cols - top) * width + source % cols - left
            src = _reflect_cell(local_source, height, width, flip_r, flip_c)
            tile = int(state[src])
            dr = abs(z // width - tile // width) - abs(src // width - tile // width)
            dc = abs(z % width - tile % width) - abs(src % width - tile % width)
            lower_cost += vertical * dr + horizontal * dc
            lower_steps += dr + dc
            state[z], state[src] = tile, symbol
            z, scan = src, source
            old_cost += vertical if d < 2 else horizontal
            span = j + 1 - index
            # The original fragment already attains both lower bounds.
            if old_cost == lower_cost and span == lower_steps:
                continue
            optimistic_cost = cost[index] + lower_cost
            optimistic_steps = steps[index] + lower_steps
            if (optimistic_cost > cost[j + 1]
                    or (optimistic_cost == cost[j + 1] and optimistic_steps >= steps[j + 1])):
                continue
            key = _permutation_rank(state)
            if (distance[key] == old_cost and tail_steps[key] >= span):
                continue
            value, n = cost[index] + distance[key], steps[index] + tail_steps[key]
            if value < cost[j + 1] or (value == cost[j + 1] and n < steps[j + 1]):
                cost[j + 1], steps[j + 1] = value, n
                parent[j + 1], windows[j + 1] = index, top * cols + left
        blank += offsets[direction]

    improved = cost[length] < original_cost or steps[length] < length
    # Reverse the selected predecessor chain in place for forward emission.
    node, following = length, -1
    while node >= 0:
        previous = int(parent[node])
        parent[node] = following
        following, node = node, previous
    return parent, windows, improved



@njit(cache=True)
def _segment_path(start, target, start_blank, target_blank, height, width, tables):
    """Exact forward path for the endpoints selected by the segment planner."""
    size = height * width
    state = np.empty(size, dtype=np.int32)
    flip_r = target_blank // width < height - 1 - target_blank // width
    flip_c = target_blank % width < width - 1 - target_blank % width
    for i in range(size):
        for j in range(size):
            if start[i] == target[j]:
                a = _reflect_cell(i, height, width, flip_r, flip_c)
                state[a] = _reflect_cell(j, height, width, flip_r, flip_c)
                break
    key = _permutation_rank(state)
    _, steps, policy = tables[target_blank]
    replacement = np.empty(int(steps[key]), dtype=np.int32)
    z = _reflect_cell(start_blank, height, width, flip_r, flip_c)
    local_blank = start_blank
    for j in range(replacement.size):
        src = int(policy[key])
        original_source = _reflect_cell(src, height, width, flip_r, flip_c)
        tile = int(start[original_source])
        if original_source == local_blank + width:
            direction = 0
        elif original_source == local_blank - width:
            direction = 1
        elif original_source == local_blank + 1:
            direction = 2
        else:
            direction = 3
        replacement[j] = (tile << 2) | direction
        start[local_blank], start[original_source] = tile, 0
        local_blank = original_source
        state[z], state[src] = state[src], state[z]
        z = src
        key = _permutation_rank(state)
    return replacement



@njit(cache=True)
def _shorten_segments_dp(initial, cols, codes, height, width, tables,
                          vertical, horizontal):
    """Choose compatible exact replacements by dynamic programming."""
    blank = 0
    for p in range(initial.size):
        if initial[p] == 0:
            blank = p
            break
    rows = initial.size // cols
    parent, windows, improved = _segment_plan(
        blank, rows, cols, codes, height, width, tables, vertical, horizontal)
    if not improved:
        return codes, 0
    board = initial.copy()
    out = np.empty(max(64, codes.size), dtype=np.int32)
    count, index, changes = 0, 0, 0
    size = height * width
    cells = np.empty(size, dtype=np.int32)
    start = np.empty(size, dtype=np.int32)
    target = np.empty(size, dtype=np.int32)
    offsets = (cols, -cols, 1, -1)
    while index < codes.size:
        end = int(parent[index])
        anchor = int(windows[end])
        if anchor >= 0:
            top, left = anchor // cols, anchor % cols
            start_blank = (blank // cols - top) * width + blank % cols - left
            for k in range(size):
                cells[k] = anchor + (k // width) * cols + k % width
                start[k] = board[cells[k]]
        # Keep the original trajectory for the next selected boundary.
        for j in range(index, end):
            source = blank + offsets[int(codes[j]) & 3]
            board[blank], board[source] = board[source], 0
            blank = source
        if anchor < 0:
            out, count = _append_codes(out, count, codes[index:end])
        else:
            target_blank = -1
            for k in range(size):
                target[k] = board[cells[k]]
                if target[k] == 0:
                    target_blank = k
            replacement = _segment_path(
                start, target, start_blank, target_blank, height, width, tables)
            out, count = _append_codes(out, count, replacement)
            changes += 1
        index = end
    return out[:count].copy(), changes
