"""Взвешенная послойная сборка поля 4 × 4 по методу Парберри."""
from functools import lru_cache
from heapq import heappop, heappush
from sys import maxsize

from numba import njit

from .ida_pdb import _neighbors
from .search import SOLVED, cost_bound, shortest_path

_STAGES = (((0, 1, 2, 3), 0), ((4, 8, 12), 4))
_REST = (5, 6, 7, 9, 10, 11, 13, 14, 15)
_REST_TILES = (6, 7, 8, 10, 11, 12, 14, 15)
_TRANSPOSE = tuple(4 * (p % 4) + p // 4 for p in range(16))
_STAGE_LIMIT = 15_000
_TAIL_LIMIT = 181_440


@njit(inline="always")
def _move(key, blank, dest, size):
    # Младшая тетрада хранит пустую клетку, остальные — выбранные фишки.
    moved = (key & -16) | dest
    for shift in range(4, 4 * (size + 1), 4):
        if (key >> shift) & 15 == dest:
            moved ^= (blank ^ dest) << shift
            break
    return moved


@njit(inline="always")
def _heuristic(key, targets, costs):
    distance = cost = 0
    for i, goal in enumerate(targets):
        cell = (key >> (4 * (i + 1))) & 15
        dr = goal // 4 - cell // 4
        dc = goal % 4 - cell % 4
        distance += abs(dr) + abs(dc)
        cost += abs(dr) * costs[int(dr > 0)] + abs(dc) * costs[2 + int(dc > 0)]
    return cost, distance


@njit(cache=True)
def _stage_search(start, targets, first_cell, costs, neighbors, limit):
    size = len(targets)
    h_cost, h_steps = _heuristic(start, targets, costs)
    queue = [(h_cost, h_steps, 0, 0, start)]
    best = {start: (0, 0, -1)}
    visited = 0
    moves = []
    while queue:
        _, steps, cost, neg_depth, key = heappop(queue)
        depth = -neg_depth
        saved_cost, saved_depth, previous = best[key]
        if (cost, depth) != (saved_cost, saved_depth):
            continue
        if steps == depth:
            while key != start:
                direction = best[key][2]
                moves.append(direction)
                blank = key & 15
                key = _move(key, blank, neighbors[blank, direction ^ 1], size)
            moves.reverse()
            return True, moves, visited
        if visited >= limit:
            break
        visited += 1
        blank = key & 15
        back = previous ^ 1
        for direction in range(4):
            dest = neighbors[blank, direction]
            if dest < first_cell or direction == back:
                continue
            nxt = _move(key, blank, dest, size)
            label = (cost + costs[direction], depth + 1)
            old_cost, old_depth, _ = best.get(nxt, (maxsize, maxsize, -1))
            if label >= (old_cost, old_depth):
                continue
            best[nxt] = (label[0], label[1], direction)
            h_cost, h_steps = _heuristic(nxt, targets, costs)
            heappush(queue, (label[0] + h_cost, label[1] + h_steps, label[0], -label[1], nxt))
    return False, moves, visited


@lru_cache(maxsize=1)
def _edges():
    return _neighbors()


def _projection(tiles, blank, targets):
    key = int(blank)
    for i, cell in enumerate(targets, 1):
        key |= tiles.index(cell + 1) << (4 * i)
    return key


def _run_orientation(tiles, costs):
    tiles = tiles.copy()
    moves = []
    blank = tiles.index(0)
    expanded = 0
    edges = _edges()
    for targets, first_cell in _STAGES:
        start = _projection(tiles, blank, targets)
        ok, directions, count = _stage_search(start, targets, first_cell, costs, edges, _STAGE_LIMIT)
        expanded += count
        if not ok:
            return [], expanded
        for direction in directions:
            dest = edges[blank, direction]
            tile = tiles[dest]
            moves.append((tile, direction))
            tiles[blank], tiles[dest] = tile, 0
            blank = int(dest)
    # После фиксации строки и столбца остаётся задача 3 × 3.
    rest = [_REST_TILES.index(tiles[i]) + 1 if tiles[i] else 0 for i in _REST]
    code, tail, count = shortest_path(rest, 3, 3, costs, _TAIL_LIMIT)
    expanded += count
    if code != SOLVED:
        return [], expanded
    moves.extend((_REST_TILES[tile - 1], direction) for tile, direction in tail)
    return moves, expanded


def weighted_parberry(board, costs):
    """Сравнивает сборку со строки и со столбца по стоимости и числу ходов."""
    if cost_bound(4, 4, _STAGE_LIMIT, costs) > maxsize:
        return [], 0
    direct, count = _run_orientation(board, costs)
    transposed = [_TRANSPOSE[board[p] - 1] + 1 if board[p] else 0 for p in _TRANSPOSE]
    reflected, extra = _run_orientation(transposed, costs[2:] + costs[:2])
    reflected = [(_TRANSPOSE[tile - 1] + 1, direction ^ 2) for tile, direction in reflected]
    candidates = (moves for moves in (direct, reflected) if moves)
    best = min(candidates, key=lambda moves: (sum(costs[d] for _, d in moves), len(moves)), default=[])
    return best, count + extra
