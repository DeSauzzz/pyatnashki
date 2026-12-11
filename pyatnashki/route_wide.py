"""Bounded endpoint-to-endpoint search for non-overlapping 4x4 fragments."""
from heapq import heappop, heappush

import numpy as np
from numba import njit

from .constructive import _adjacent, _move


@njit(cache=True)
def _cheaper_window_path(goal, blank, goal_blank, vertical, horizontal, budget, cutoff_cost, cutoff_steps):
    """Search the exact local permutation, using Manhattan bounds on cost and length."""
    state = np.uint64(0)
    target = np.uint64(0)
    for i in range(16):
        state |= np.uint64(i) << np.uint64(4 * i)
        target |= np.uint64(goal[i]) << np.uint64(4 * i)
    destination = np.empty(16, np.int32)
    for i in range(16):
        destination[goal[i]] = i
    h, length = np.int64(0), 0
    for i in range(16):
        if i != blank:
            r, c = divmod(i, 4)
            tr, tc = divmod(destination[i], 4)
            h += vertical * abs(r - tr) + horizontal * abs(c - tc)
            length += abs(r - tr) + abs(c - tc)
    estimate = (h, length)
    empty = np.empty(0, np.int32)
    if estimate >= (cutoff_cost, cutoff_steps):
        return False, empty
    best = {state: (np.int64(0), np.int64(0), np.uint64(0), -1)}
    queue = [(h, length, np.int64(0), np.int64(0), state, blank)]
    nodes = 0
    while queue and nodes < budget:
        f, fs, g, n, current, z = heappop(queue)
        if best[current][:2] != (g, n):
            continue
        if current == target and z == goal_blank:
            path = np.empty(n, np.int32)
            for i in range(n - 1, -1, -1):
                _, _, parent, source = best[current]
                path[i] = source
                current = parent
            return True, path
        nodes += 1
        for direction in range(4):
            source = _adjacent(z, direction, 4, 4)
            if source < 0:
                continue
            shift = np.uint64(4 * source)
            tile = (current >> shift) & np.uint64(15)
            tr, tc = divmod(int(destination[int(tile)]), 4)
            r, c = divmod(z, 4)
            sr, sc = divmod(source, 4)
            farther = abs(r - tr) + abs(c - tc) > abs(sr - tr) + abs(sc - tc)
            weight = vertical if direction < 2 else horizontal
            next_f, next_fs = f + 2 * weight * farther, fs + 2 * farther
            if (next_f, next_fs) >= (cutoff_cost, cutoff_steps):
                continue
            change = tile ^ np.uint64(blank)
            neighbor = current ^ (change << shift) ^ (change << np.uint64(4 * z))
            label = (g + weight, n + 1)
            if neighbor in best and best[neighbor][:2] <= label:
                continue
            best[neighbor] = (label[0], label[1], current, source)
            heappush(queue, (next_f, next_fs, label[0], label[1], neighbor, source))
    return False, empty


@njit(cache=True)
def polish_wider(initial, rows, cols, codes, vertical, horizontal):
    """Replace disjoint route fragments with cheaper paths in a 4x4 window."""
    if min(rows, cols) < 4 or codes.size < 10:
        return codes
    offsets = (cols, -cols, 1, -1)
    blanks = np.empty(codes.size + 1, np.int32)
    blanks[0] = np.argmin(initial)
    for i, code in enumerate(codes):
        blanks[i + 1] = blanks[i] + offsets[code & 3]
    board = initial.copy()
    positions = np.empty(board.size, np.int32)
    for cell in range(board.size):
        positions[board[cell]] = cell
    result = np.empty(codes.size, np.int32)
    count, tried = 0, 0
    max_attempts = max(1, codes.size // 12)
    labels = np.arange(16, dtype=np.int32)
    i = 0
    while i < codes.size:
        z = int(blanks[i])
        if i % 4 == 0 and tried < max_attempts:
            end = i
            r0, c0 = divmod(z, cols)
            r1, c1 = r0, c0
            old = np.int64(0)
            for j in range(i, min(i + 48, codes.size)):
                r, c = divmod(int(blanks[j + 1]), cols)
                if max(r1, r) - min(r0, r) >= 4 or max(c1, c) - min(c0, c) >= 4:
                    break
                r0, r1, c0, c1 = min(r0, r), max(r1, r), min(c0, c), max(c1, c)
                end = j + 1
                old += vertical if (codes[j] & 3) < 2 else horizontal
            wider_window = (r1 - r0 >= 2 and c1 - c0 >= 2) or r1 - r0 == 3 or c1 - c0 == 3
            if end - i >= 10 and wider_window:
                top, left = min(r0, rows - 4), min(c0, cols - 4)
                start_blank = (z // cols - top) * 4 + z % cols - left
                goal = labels.copy()
                local_blank = start_blank
                for j in range(i, end):
                    b = int(blanks[j + 1])
                    dest = (b // cols - top) * 4 + b % cols - left
                    goal[local_blank], goal[dest] = goal[dest], goal[local_blank]
                    local_blank = dest
                tried += 1
                found, path = _cheaper_window_path(
                    goal, start_blank, local_blank, vertical, horizontal, 384, old, end - i)
                if found:
                    for dest in path:
                        new = (top + dest // 4) * cols + left + dest % 4
                        z, result, count = _move(board, positions, z, new, cols, result, count)
                    i = end
                    continue
        new = int(blanks[i + 1])
        _, result, count = _move(board, positions, z, new, cols, result, count)
        i += 1
    return result[:count]
