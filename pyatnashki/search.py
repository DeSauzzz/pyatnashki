"""Точный A* с приоритетом по числу ходов, затем по стоимости."""
from bisect import bisect_left
from heapq import heappop, heappush

# Смещения фишки в порядке U, D, L, R. Обратное направление: d ^ 1.
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
SOLVED, NODE_LIMIT, NOT_FOUND = range(3)


def _neighbors(row, col, rows, cols):
    for direction, (dr, dc) in enumerate(DIRECTIONS):
        r, c = row - dr, col - dc
        if 0 <= r < rows and 0 <= c < cols:
            yield r * cols + c, direction, direction // 2


def _line_detours(state, cells, axis, line, coordinates, shifts, mask):
    """Сколько фишек надо вывести из линии, чтобы восстановить их порядок."""
    increasing = []
    count = 0
    for cell in cells:
        tile = (state >> shifts[cell]) & mask
        if tile and coordinates[tile - 1][axis] == line:
            target = coordinates[tile - 1][1 - axis]
            index = bisect_left(increasing, target)
            if index == len(increasing):
                increasing.append(target)
            else:
                increasing[index] = target
            count += 1
    return count - len(increasing)


def _restore_path(state, blank, best, shifts, mask):
    moves = []
    while best[state][2] != -1:
        previous_blank, direction = best[state][2:]
        tile = (state >> shifts[previous_blank]) & mask
        moves.append((tile, direction))
        state ^= (tile << shifts[blank]) | (tile << shifts[previous_blank])
        blank = previous_blank
    return list(reversed(moves))


def shortest_path(board, rows, cols, costs, max_nodes):
    """Ищет кратчайший путь на поле, для которого уже проверена разрешимость."""
    n = len(board)
    blank = board.index(0)
    if rows == 1 or cols == 1:
        # На линии путь единственный, если исключить взаимно обратные ходы.
        direction = 2 if rows == 1 else 0
        return SOLVED, [(board[i], direction) for i in range(blank + 1, n)], 0

    # Кодировка без коллизий: один байт на клетку до 256 клеток, иначе два.
    width = 8 if n <= 256 else 16
    mask = (1 << width) - 1
    shifts = range(0, width * n, width)
    data = b"".join(tile.to_bytes(width // 8, "little") for tile in board)
    start = int.from_bytes(data, "little")
    coordinates = [divmod(i, cols) for i in range(n)]
    lines = (
        [range(r * cols, (r + 1) * cols) for r in range(rows)],
        [range(c, n, cols) for c in range(cols)],
    )
    neighbors = [tuple(_neighbors(r, c, rows, cols)) for r, c in coordinates]

    initial_steps = initial_cost = 0
    for p, tile in enumerate(board):
        if tile:
            r, c = coordinates[p]
            tr, tc = coordinates[tile - 1]
            initial_steps += abs(tr - r) + abs(tc - c)
            initial_cost += abs(tr - r) * costs[int(tr > r)]
            initial_cost += abs(tc - c) * costs[2 + int(tc > c)]
    pair_costs = (costs[0] + costs[1], costs[2] + costs[3])
    for axis, group in enumerate(lines):
        for index, cells in enumerate(group):
            detours = _line_detours(start, cells, axis, index, coordinates, shifts, mask)
            initial_steps += 2 * detours
            initial_cost += pair_costs[axis] * detours

    # При равном числе ходов та же оценка учитывает стоимость обязательных
    # перемещений. Python int сохраняет точность для любых входных стоимостей.
    # best: (ходы, стоимость, предыдущая позиция пустой клетки, направление).
    best = {start: (0, 0, -1, -1)}
    queue = [(initial_steps, initial_cost, 0, 0, start, blank)]
    expanded = 0
    while queue:
        f_steps, f_cost, neg_depth, cost, state, blank = heappop(queue)
        depth, best_cost, previous_blank, _ = best[state]
        if (-neg_depth, cost) != (depth, best_cost):
            continue
        if f_steps == depth:
            return SOLVED, _restore_path(state, blank, best, shifts, mask), expanded
        expanded += 1

        for dest, direction, axis in neighbors[blank]:
            if dest == previous_blank:
                continue
            tile = (state >> shifts[dest]) & mask
            successor = state ^ ((tile << shifts[dest]) | (tile << shifts[blank]))
            distance = (depth + 1, cost + costs[direction])
            known = best.get(successor)
            if known is not None and distance >= known[:2]:
                continue
            if known is None and len(best) >= max_nodes:
                return NODE_LIMIT, [], expanded

            # Только сдвинутая фишка меняет своё манхэттенское расстояние.
            target = coordinates[tile - 1][axis]
            before = coordinates[dest][axis]
            after = coordinates[blank][axis]
            extra = int(abs(target - after) > abs(target - before))

            # При сдвиге вдоль линии взаимный порядок фишек в ней сохраняется.
            # В перпендикулярных линиях конфликт может измениться лишь в
            # целевой линии сдвинутой фишки.
            if target == before or target == after:
                cells = lines[axis][target]
                extra += (
                    _line_detours(successor, cells, axis, target, coordinates, shifts, mask)
                    - _line_detours(state, cells, axis, target, coordinates, shifts, mask)
                )
            best[successor] = (*distance, blank, direction)
            heappush(queue, (f_steps + 2 * extra, f_cost + pair_costs[axis] * extra,
                             -distance[0], distance[1], successor, dest))

    return NOT_FOUND, [], expanded
