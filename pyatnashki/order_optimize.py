"""Улучшение допустимых путей, построенных решателем."""
from functools import lru_cache
from heapq import heappop, heappush
from math import gcd

import numpy as np
from numba import njit

from .search import DIRECTIONS

_SHAPES = ((2, 3), (3, 2))
_CELLS = 6
_PERMUTATIONS = 720
_LOOKAHEAD = 24
_INF = np.int64(1 << 62)


@njit(inline="always")
def _fingerprint(tile, cell, size):
    key = np.uint64(tile * size + cell + 1)
    key = (key ^ (key >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    key = (key ^ (key >> 27)) * np.uint64(0x94D049BB133111EB)
    return key ^ (key >> 31)


@njit(cache=True)
def _erase_cycles(board, cols, moves):
    positions = np.empty(len(board), dtype=np.int32)
    offsets = (-cols, cols, -1, 1)
    digest = np.uint64(0)
    for cell, tile in enumerate(board):
        positions[tile] = cell
        if tile:
            digest ^= _fingerprint(tile, cell, len(board))

    stack = np.empty(len(moves), dtype=np.int32)
    hashes = np.empty(len(moves) + 1, dtype=np.uint64)
    previous = np.empty(len(hashes), dtype=np.int64)
    hashes[0], previous[0] = digest, -1
    indices = {digest: 0}
    stamps = np.zeros(len(board), dtype=np.int64)
    endpoints = np.empty(len(board), dtype=np.int32)
    tick = length = 0

    for move in moves:
        tile, direction = move >> 2, move & 3
        old = positions[tile]
        new = old + offsets[direction]
        positions[tile] = new
        digest ^= _fingerprint(tile, old, len(board)) ^ _fingerprint(tile, new, len(board))
        stack[length] = move

        last = indices[digest] if digest in indices else -1
        same = last
        while same >= 0:
            # Отпечаток только находит кандидатов. Сравнение позиций
            # затронутых фишек исключает ошибочное удаление при коллизии.
            tick += 1
            for i in range(length, same - 1, -1):
                code = stack[i]
                tile = code >> 2
                if stamps[tile] != tick:
                    stamps[tile] = tick
                    endpoints[tile] = positions[tile]
                positions[tile] -= offsets[code & 3]
            identical = True
            for i in range(same, length + 1):
                tile = stack[i] >> 2
                if positions[tile] != endpoints[tile]:
                    identical = False
                    break
            if identical:
                break
            for i in range(same, length + 1):
                code = stack[i]
                positions[code >> 2] += offsets[code & 3]
            same = previous[same]

        if same >= 0:
            for i in range(length, same, -1):
                if previous[i] < 0:
                    indices.pop(hashes[i])
                else:
                    indices[hashes[i]] = previous[i]
            length = same
        else:
            length += 1
            hashes[length], previous[length] = digest, last
            indices[digest] = length
    return stack[:length]


@njit(inline="always")
def _rank(permutation):
    rank = 0
    seen = 0
    for i in range(_CELLS):
        tile = permutation[i]
        less = 0
        for k in range(tile):
            less += (seen >> k) & 1
        rank = rank * (_CELLS - i) + tile - less
        seen |= 1 << tile
    return rank


@njit(inline="always")
def _neighbor(blank, direction, height, width):
    dr, dc = DIRECTIONS[direction]
    row, col = blank // width - dr, blank % width - dc
    if 0 <= row < height and 0 <= col < width:
        return row * width + col
    return -1


@njit(cache=True)
def _build_policies(weights):
    shape = (2, _CELLS, _PERMUTATIONS)
    costs = np.full(shape, _INF, dtype=np.int64)
    steps = np.zeros(shape, dtype=np.int16)
    policy = np.full(shape, -1, dtype=np.int8)
    for axis, (height, width) in enumerate(_SHAPES):
        for goal_blank in range(_CELLS):
            target = (0, 1, 2, 3, 4, 5)
            queue = [(0, 0, 0, goal_blank, target)]
            costs[axis, goal_blank, 0] = 0
            while queue:
                cost, length, rank, blank, state = heappop(queue)
                if (cost, length) != (costs[axis, goal_blank, rank], steps[axis, goal_blank, rank]):
                    continue
                buffer = np.array(state, dtype=np.int64)
                for direction in range(4):
                    dest = _neighbor(blank, direction, height, width)
                    if dest < 0:
                        continue
                    buffer[blank], buffer[dest] = buffer[dest], buffer[blank]
                    next_rank = _rank(buffer)
                    next_cost, next_steps = cost + weights[direction // 2], length + 1
                    if (next_cost, next_steps) < (costs[axis, goal_blank, next_rank],
                                                  steps[axis, goal_blank, next_rank]):
                        costs[axis, goal_blank, next_rank] = next_cost
                        steps[axis, goal_blank, next_rank] = next_steps
                        policy[axis, goal_blank, next_rank] = direction ^ 1
                        packed = (buffer[0], buffer[1], buffer[2], buffer[3], buffer[4], buffer[5])
                        heappush(queue, (next_cost, next_steps, next_rank, dest, packed))
                    buffer[blank], buffer[dest] = buffer[dest], buffer[blank]
    return costs, steps, policy


@lru_cache(maxsize=8)
def _policies(weights):
    return _build_policies(weights)


def _comparison_weights(vertical, horizontal, bound=_PERMUTATIONS + _LOOKAHEAD):
    if not vertical or not horizontal:
        return int(bool(vertical)), int(bool(horizontal))
    divisor = gcd(vertical, horizontal)
    vertical, horizontal = vertical // divisor, horizontal // divisor
    if max(vertical, horizontal) <= bound:
        return vertical, horizontal

    # В сравнении разность числа ходов ограничена размером графа окна
    # и длиной исходного участка. Заменяем отношение тарифов эквивалентным
    # между соседними дробями с допустимым знаменателем.
    n, d = min(vertical, horizontal), max(vertical, horizontal)
    low_n, low_d, high_n, high_d = 0, 1, 1, 1
    while low_d + high_d <= bound:
        mid_n, mid_d = low_n + high_n, low_d + high_d
        value = mid_n * d - mid_d * n
        if value < 0:
            low_n, low_d = mid_n, mid_d
        elif value > 0:
            high_n, high_d = mid_n, mid_d
        else:
            return (mid_n, mid_d) if vertical < horizontal else (mid_d, mid_n)
    ratio = low_n + high_n, low_d + high_d
    return ratio if vertical < horizontal else ratio[::-1]


@njit(inline="always")
def _window(moves, start, blank, rows, cols, height, width, offsets):
    lo_row = hi_row = blank // cols
    lo_col = hi_col = blank % cols
    end = start
    while end < min(len(moves), start + _LOOKAHEAD):
        dest = blank + offsets[moves[end] & 3]
        row, col = dest // cols, dest % cols
        new_lo_r, new_hi_r = min(lo_row, row), max(hi_row, row)
        new_lo_c, new_hi_c = min(lo_col, col), max(hi_col, col)
        if new_hi_r - new_lo_r >= height or new_hi_c - new_lo_c >= width:
            break
        lo_row, hi_row = new_lo_r, new_hi_r
        lo_col, hi_col = new_lo_c, new_hi_c
        blank = dest
        end += 1
    origin = min(lo_row, rows - height) * cols + min(lo_col, cols - width)
    return end, origin


@njit(cache=True)
def _shorten_windows(board, rows, cols, moves, weights, tables):
    distances, steps, policy = tables
    offsets = (cols, -cols, 1, -1)
    board = board.copy()
    out = np.empty(len(moves), dtype=np.int32)
    start = length = 0
    blank = np.where(board == 0)[0][0]
    endpoint = np.empty(_CELLS, dtype=np.int64)
    relative = np.empty_like(endpoint)
    best_relative = np.empty_like(endpoint)
    while start < len(moves):
        best_end = start + 1
        best_length = 1
        best_axis = -1
        best_origin = best_goal = 0
        best_saved_cost = best_saved_steps = 0
        for axis, (height, width) in enumerate(_SHAPES):
            if rows < height or cols < width:
                continue
            end, origin = _window(moves, start, blank, rows, cols, height, width, offsets)
            if end - start < 3:
                continue
            for i in range(_CELLS):
                endpoint[i] = i
            pos = blank - origin
            pos = pos // cols * width + pos % cols
            old_cost = 0
            for i in range(start, end):
                direction = moves[i] & 3
                dest = _neighbor(pos, direction, height, width)
                endpoint[pos], endpoint[dest] = endpoint[dest], endpoint[pos]
                pos = dest
                old_cost += weights[direction // 2]
            for i in range(_CELLS):
                relative[endpoint[i]] = i
            rank = _rank(relative)
            saved = old_cost - distances[axis, pos, rank], end - start - steps[axis, pos, rank]
            if saved > (best_saved_cost, best_saved_steps):
                best_saved_cost, best_saved_steps = saved
                best_axis, best_origin, best_end, best_goal = axis, origin, end, pos
                best_length = steps[axis, pos, rank]
                best_relative[:] = relative

        if length + best_length > len(out):
            bigger = np.empty(max(2 * len(out), length + best_length), dtype=np.int32)
            bigger[:length] = out
            out = bigger
        if best_axis < 0:
            code = moves[start]
            dest = blank + offsets[code & 3]
            out[length] = code
            length += 1
            board[blank], board[dest] = board[dest], 0
            blank = dest
        else:
            height, width = _SHAPES[best_axis]
            pos = blank - best_origin
            pos = pos // cols * width + pos % cols
            rank = _rank(best_relative)
            while rank or pos != best_goal:
                direction = policy[best_axis, best_goal, rank]
                dest = blank + offsets[direction]
                next_pos = _neighbor(pos, direction, height, width)
                out[length] = (board[dest] << 2) | direction
                length += 1
                best_relative[pos], best_relative[next_pos] = best_relative[next_pos], best_relative[pos]
                board[blank], board[dest] = board[dest], 0
                rank, pos, blank = _rank(best_relative), next_pos, dest
        start = best_end
    return out[:length]


def optimize_order(board, rows, cols, costs, moves):
    """Сохраняет конечное поле и сокращает пару (стоимость, число ходов)."""
    if len(moves) < 2:
        return moves
    board = np.asarray(board, dtype=np.int32)
    codes = np.fromiter(((tile << 2) | direction for tile, direction in moves), np.int32, count=len(moves))
    simplified = _erase_cycles(board, cols, codes)
    if min(rows, cols) >= 2 and max(rows, cols) >= 3 and len(simplified) >= 3:
        # При одинаковых концах участка разности U−D и L−R фиксированы.
        # Удвоенная цена отличается от взвешенного числа сдвигов на константу.
        weights = _comparison_weights(costs[0] + costs[1], costs[2] + costs[3])
        simplified = _shorten_windows(board, rows, cols, simplified, weights, _policies(weights))
    if min(rows, cols) >= 3 and len(simplified) >= 7:
        from .order_window3 import WEIGHT_BOUND, improve_window3

        weights = _comparison_weights(costs[0] + costs[1], costs[2] + costs[3], WEIGHT_BOUND)
        simplified = improve_window3(board, rows, cols, simplified, weights)
    if len(simplified) == len(codes) and np.array_equal(simplified, codes):
        return moves
    return [(code >> 2, code & 3) for code in simplified.tolist()]
