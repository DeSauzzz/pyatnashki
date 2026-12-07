"""Точный A* с приоритетом по числу ходов, затем по стоимости."""
from heapq import heappop, heappush
from sys import maxsize

from .config import DEFAULT_PDB, PDB_CHOICES

# Смещения фишки в порядке U, D, L, R. Обратное направление: d ^ 1.
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
SOLVED, NODE_LIMIT, NOT_FOUND = range(3)


def _tile_at(state, cell, width, mask):
    return (state >> (cell * width)) & mask


def _slide(state, tile, origin, dest, width):
    return state ^ ((tile << (origin * width)) | (tile << (dest * width)))


def _line_detours(state, rows, cols, width, mask, axis, line):
    """Число фишек вне наибольшей возрастающей подпоследовательности."""
    first, length, stride = (line * cols, cols, 1) if axis == 0 else (line, rows, cols)
    tails = 0
    detours = 0
    for cell in range(first, first + length * stride, stride):
        tile = _tile_at(state, cell, width, mask)
        if tile == 0:
            continue
        target_row, target_col = divmod(tile - 1, cols)
        target_line, target = (target_row, target_col) if axis == 0 else (target_col, target_row)
        if target_line == line:
            # Биты отмечают минимальные концы подпоследовательностей.
            # Заменяем первый конец не меньше target или добавляем новый.
            at_or_above = tails & (-1 << target)
            if at_or_above:
                tails ^= at_or_above & -at_or_above
                detours += 1
            tails |= 1 << target
    return detours


def _estimate_line(state, rows, cols, width, mask, axis, line, table):
    return _line_detours(state, rows, cols, width, mask, axis, line)


def shortest_path(board, rows, cols, costs, max_nodes, *, ida_workers=1, pdb=DEFAULT_PDB):
    """Ищет кратчайший путь на поле, для которого уже проверена разрешимость."""
    if pdb not in PDB_CHOICES:
        raise ValueError(f"неизвестное разбиение PDB {pdb!r}")
    n = len(board)
    blank = board.index(0)
    if rows == 1 or cols == 1:
        direction = 2 if rows == 1 else 0
        return SOLVED, [(board[i], direction) for i in range(blank + 1, n)], 0

    goal_blank = n - 1
    if blank == goal_blank and all(board[i] == i + 1 for i in range(goal_blank)):
        return SOLVED, [], 0
    if (max_nodes >= 2 and blank in (goal_blank - 1, goal_blank - cols)
            and board[goal_blank] == goal_blank
            and all(i == blank or board[i] == i + 1 for i in range(goal_blank))):
        direction = 2 if blank == goal_blank - 1 else 0
        return SOLVED, [(goal_blank, direction)], 1

    # Промежуточная стоимость включает путь и оценку оставшихся ходов.
    cost_bound = (max(1, max_nodes) + n * (rows + cols + 4)) * max(costs)
    if n <= 24 and 0 <= max_nodes <= maxsize and cost_bound <= maxsize:
        # При фиксированной длине пути и конечном положении пустой клетки
        # разность ходов каждой противоположной пары фиксирована. Если
        # суммы цен обеих пар равны, цена всех кратчайших путей одинакова.
        if rows == cols == 4 and costs[0] + costs[1] == costs[2] + costs[3]:
            from .ida_pdb import search_hybrid

            return search_hybrid(board, blank, tuple(costs), max_nodes, ida_workers=ida_workers, pdb=pdb)

        from .search_numba import search_compiled

        return search_compiled(board, blank, rows, cols, tuple(costs), max_nodes)

    width = 8 if n <= 256 else 16
    data = b"".join(tile.to_bytes(width // 8, "little") for tile in board)
    start = int.from_bytes(data, "little")
    return _search(start, blank, rows, cols, tuple(costs), max_nodes, width, (1 << width) - 1)


def _search(start, blank, rows, cols, costs, max_nodes, width, mask, table=None):
    n = rows * cols
    coordinates = [divmod(i, cols) for i in range(n)]
    neighbors = [
        (i + cols if r + 1 < rows else -1, i - cols if r > 0 else -1,
         i + 1 if c + 1 < cols else -1, i - 1 if c > 0 else -1)
        for i, (r, c) in enumerate(coordinates)
    ]

    initial_steps = initial_cost = 0
    for p in range(n):
        tile = _tile_at(start, p, width, mask)
        if tile:
            r, c = coordinates[p]
            tr, tc = coordinates[tile - 1]
            initial_steps += abs(tr - r) + abs(tc - c)
            initial_cost += abs(tr - r) * costs[int(tr > r)]
            initial_cost += abs(tc - c) * costs[2 + int(tc > c)]
    pair_costs = (costs[0] + costs[1], costs[2] + costs[3])
    for axis, count in enumerate((rows, cols)):
        for index in range(count):
            detours = _estimate_line(start, rows, cols, width, mask, axis, index, table)
            initial_steps += 2 * detours
            initial_cost += pair_costs[axis] * detours

    # При равном числе ходов та же оценка учитывает стоимость обязательных
    # перемещений. Python int сохраняет точность для любых входных стоимостей.
    # best: (ходы, стоимость, предыдущая позиция пустой клетки, направление).
    best = {start: (0, 0, -1, -1)}
    queue = [(initial_steps, initial_cost, 0, 0, start, blank)]
    expanded = 0
    moves = []
    while queue:
        f_steps, f_cost, neg_depth, cost, state, blank = heappop(queue)
        depth, best_cost, previous_blank, _ = best[state]
        if (-neg_depth, cost) != (depth, best_cost):
            continue
        if f_steps == depth:
            while best[state][2] != -1:
                _, _, previous_blank, direction = best[state]
                tile = _tile_at(state, previous_blank, width, mask)
                moves.append((tile, direction))
                state = _slide(state, tile, blank, previous_blank, width)
                blank = previous_blank
            moves.reverse()
            return SOLVED, moves, expanded
        expanded += 1

        for direction, dest in enumerate(neighbors[blank]):
            if dest < 0 or dest == previous_blank:
                continue
            tile = _tile_at(state, dest, width, mask)
            successor = _slide(state, tile, dest, blank, width)
            next_depth, next_cost = depth + 1, cost + costs[direction]
            known_depth, known_cost, _, _ = best.get(successor, (-1, 0, -1, -1))
            if known_depth >= 0:
                if (next_depth, next_cost) >= (known_depth, known_cost):
                    continue
            elif len(best) >= max_nodes:
                return NODE_LIMIT, moves, expanded

            # Только сдвинутая фишка меняет своё манхэттенское расстояние.
            axis = direction // 2
            target = coordinates[tile - 1][axis]
            before = coordinates[dest][axis]
            after = coordinates[blank][axis]
            extra = int(abs(target - after) > abs(target - before))

            # При сдвиге вдоль линии взаимный порядок фишек в ней сохраняется.
            # В перпендикулярных линиях конфликт может измениться лишь в
            # целевой линии сдвинутой фишки.
            if target == before or target == after:
                extra += (
                    _estimate_line(successor, rows, cols, width, mask, axis, target, table)
                    - _estimate_line(state, rows, cols, width, mask, axis, target, table)
                )
            best[successor] = (next_depth, next_cost, blank, direction)
            heappush(queue, (f_steps + 2 * extra, f_cost + pair_costs[axis] * extra,
                             -next_depth, next_cost, successor, dest))

    return NOT_FOUND, moves, expanded
