"""Выборочная замена дорогих участков пути внутри окна 3 × 3."""
from heapq import heappop, heappush

import numpy as np
from numba import njit

from .order_optimize import _LOOKAHEAD, _neighbor, _window

_NODE_BUDGET = 900
# Число ходов в найденном пути плюс исходный участок и остаточная
# манхэттенская оценка для девяти клеток.
WEIGHT_BOUND = _NODE_BUDGET + _LOOKAHEAD + 36
_CANDIDATES = 256
_GOAL = np.uint64(sum(i << (4 * i) for i in range(9)))
_MASK = np.uint64(15)


@njit(inline="always")
def _component(cell, axis):
    return cell // 3 if axis == 0 else cell % 3


@njit(inline="always")
def _swap(state, blank, dest, blank_tile):
    tile = (state >> (4 * dest)) & _MASK
    delta = tile ^ np.uint64(blank_tile)
    return state ^ ((delta << (4 * dest)) | (delta << (4 * blank)))


@njit(cache=True)
def _cheaper_path(state, blank, goal_blank, weights, incumbent, estimate):
    queue = [(estimate[0], estimate[1], 0, 0, state, blank)]
    best = {state: (0, 0, -1, -1)}
    path = []
    while queue:
        f_cost, f_steps, cost, length, state, blank = heappop(queue)
        seen_cost, seen_length, previous, _ = best[state]
        if (cost, length) != (seen_cost, seen_length):
            continue
        if state == _GOAL:
            while True:
                _, _, previous, direction = best[state]
                if previous < 0:
                    break
                path.append(direction)
                state = _swap(state, blank, previous, goal_blank)
                blank = previous
            path.reverse()
            return True, path
        for direction in range(4):
            dest = _neighbor(blank, direction, 3, 3)
            if dest < 0 or dest == previous:
                continue
            tile = np.int64((state >> (4 * dest)) & _MASK)
            axis = direction // 2
            delta = abs(_component(tile, axis) - _component(blank, axis)) - abs(
                _component(tile, axis) - _component(dest, axis))
            est_cost = f_cost + (1 + delta) * weights[axis]
            est_steps = f_steps + 1 + delta
            if (est_cost, est_steps) >= incumbent:
                continue
            nxt = _swap(state, blank, dest, goal_blank)
            new_cost, new_len = cost + weights[axis], length + 1
            have_cost, have_len, _, _ = best.get(nxt, (-1, -1, -1, -1))
            if have_cost >= 0 and (have_cost, have_len) <= (new_cost, new_len):
                continue
            if have_cost < 0 and len(best) >= _NODE_BUDGET:
                return False, path
            best[nxt] = (new_cost, new_len, blank, direction)
            heappush(queue, (est_cost, est_steps, new_cost, new_len, nxt, dest))
    return False, path


@njit(cache=True)
def _candidates(moves, blank, rows, cols, offsets, weights):
    # Для длинного ORDER оставляем по одному перспективному участку из
    # каждого отрезка трассы. Число вызовов локального A* ограничено.
    stride = max(1, (len(moves) + _CANDIDATES - 1) // _CANDIDATES)
    selected = []
    endpoint = np.empty(9, dtype=np.int64)
    for block in range(0, len(moves), stride):
        best_gain = (0, 0)
        best = (0, 0, np.uint64(0), 0, 0, 0, 0, 0)
        for start in range(block, min(block + stride, len(moves))):
            end, origin = _window(moves, start, blank, rows, cols, 3, 3, offsets)
            if end - start >= 7:
                for i in range(9):
                    endpoint[i] = i
                local = (blank - origin) // cols * 3 + (blank - origin) % cols
                goal = local
                old_cost = 0
                for i in range(start, end):
                    direction = moves[i] & 3
                    nxt = _neighbor(goal, direction, 3, 3)
                    endpoint[goal], endpoint[nxt] = endpoint[nxt], endpoint[goal]
                    goal = nxt
                    old_cost += weights[direction // 2]

                state = np.uint64(0)
                h_cost = h_steps = 0
                for i in range(9):
                    before = endpoint[i]
                    state |= np.uint64(i) << (4 * before)
                    if i == goal:
                        continue
                    v, h = abs(i // 3 - before // 3), abs(i % 3 - before % 3)
                    h_cost += v * weights[0] + h * weights[1]
                    h_steps += v + h
                score = old_cost - h_cost, end - start - h_steps
                if score[0] > 0 and score > best_gain:
                    best_gain = score
                    best = (start, end, state, local, goal, old_cost, h_cost, h_steps)
            blank += offsets[moves[start] & 3]
        if best_gain[0] > 0:
            selected.append(best)
    return selected


@njit(cache=True)
def improve_window3(board, rows, cols, moves, weights):
    offsets = (cols, -cols, 1, -1)
    blank = np.where(board == 0)[0][0]
    candidates = _candidates(moves, blank, rows, cols, offsets, weights)
    if not candidates:
        return moves
    board = board.copy()
    out = np.empty(len(moves), dtype=np.int32)
    size = 0
    cursor = 0
    for start, end, state, local, goal, cost, h_cost, h_steps in candidates:
        if start < cursor:
            continue
        found, path = _cheaper_path(state, local, goal, weights, (cost, end - start), (h_cost, h_steps))
        if not found:
            continue
        # Путь с меньшей стоимостью может иметь больше ходов.
        capacity = size + len(moves) - cursor + len(path) - (end - start)
        if capacity > len(out):
            grown = np.empty(max(len(out) * 2, capacity), dtype=np.int32)
            grown[:size] = out[:size]
            out = grown
        out[size:size + start - cursor] = moves[cursor:start]
        size += start - cursor
        for i in range(cursor, start):
            nxt = blank + offsets[moves[i] & 3]
            board[blank], board[nxt] = board[nxt], 0
            blank = nxt
        for direction in path:
            nxt = blank + offsets[direction]
            out[size] = (board[nxt] << 2) | direction
            size += 1
            board[blank], board[nxt] = board[nxt], 0
            blank = nxt
        cursor = end
    if not cursor:
        return moves
    out[size:size + len(moves) - cursor] = moves[cursor:]
    return out[:size + len(moves) - cursor]
