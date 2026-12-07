"""Точный A* с приоритетом по числу ходов, затем по стоимости."""
from heapq import heappop, heappush
from sys import maxsize

from .config import DEFAULT_PDB, MAX_SIDE, PDB_CHOICES

# Смещения фишки в порядке U, D, L, R. Обратное направление: d ^ 1.
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
SOLVED, NODE_LIMIT, NOT_FOUND = range(3)

# В последнем поле записи очереди храним координату пустой клетки,
# два признака ограничений последнего хода и число выходов из линий.
_BLANK_BITS = (MAX_SIDE * MAX_SIDE - 1).bit_length()
_BLANK_MASK = (1 << _BLANK_BITS) - 1
_DETOUR_SHIFT = _BLANK_BITS + 2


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
    last_move_flags = detour_count = 0
    last_tiles = (n - cols, n - 1)
    last_lines = (rows - 1, cols - 1)
    for p in range(n):
        tile = _tile_at(start, p, width, mask)
        if tile:
            r, c = coordinates[p]
            tr, tc = coordinates[tile - 1]
            if tile == last_tiles[0] and r != last_lines[0]:
                last_move_flags |= 1
            if tile == last_tiles[1] and c != last_lines[1]:
                last_move_flags |= 2
            initial_steps += abs(tr - r) + abs(tc - c)
            initial_cost += abs(tr - r) * costs[int(tr > r)]
            initial_cost += abs(tc - c) * costs[2 + int(tc > c)]
    pair_costs = (costs[0] + costs[1], costs[2] + costs[3])
    cheapest_pair = min(pair_costs)
    for axis, count in enumerate((rows, cols)):
        for index in range(count):
            detours = _estimate_line(start, rows, cols, width, mask, axis, index, table)
            detour_count += detours
            initial_steps += 2 * detours
            initial_cost += pair_costs[axis] * detours

    # Последняя фишка должна пройти через правый нижний угол. Если ни одна
    # из двух возможных фишек ещё не на нужном краю, обязателен лишний ход
    # туда и обратно. При наличии линейного конфликта эта пара уже может
    # учитываться в оценке, поэтому применяем поправку только без конфликтов.
    bonus = int(initial_steps > 0 and detour_count == 0 and last_move_flags == 3)
    packed_blank = blank | (last_move_flags << _BLANK_BITS) | (detour_count << _DETOUR_SHIFT)

    # При равном числе ходов та же оценка учитывает стоимость обязательных
    # перемещений. Python int сохраняет точность для любых входных стоимостей.
    # best: (ходы, стоимость, предыдущая позиция пустой клетки, направление).
    best = {start: (0, 0, -1, -1)}
    queue = [(initial_steps + 2 * bonus, initial_cost + cheapest_pair * bonus, 0, 0, start, packed_blank)]
    expanded = 0
    moves = []
    while queue:
        f_steps, f_cost, neg_depth, cost, state, packed_blank = heappop(queue)
        blank = packed_blank & _BLANK_MASK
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
        last_move_flags = (packed_blank >> _BLANK_BITS) & 3
        detour_count = packed_blank >> _DETOUR_SHIFT
        bonus = int(detour_count == 0 and last_move_flags == 3)
        base_steps = f_steps - 2 * bonus
        base_cost = f_cost - cheapest_pair * bonus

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
            detour_change = 0
            if target == before or target == after:
                detour_change = (
                    _estimate_line(successor, rows, cols, width, mask, axis, target, table)
                    - _estimate_line(state, rows, cols, width, mask, axis, target, table)
                )
            extra += detour_change

            next_flags = last_move_flags
            if tile == last_tiles[axis]:
                axis_bit = 1 << axis
                next_flags = (last_move_flags & ~axis_bit) | (int(after != last_lines[axis]) << axis)
            next_detours = detour_count + detour_change
            next_packed_blank = dest | (next_flags << _BLANK_BITS) | (next_detours << _DETOUR_SHIFT)
            next_steps = base_steps + 2 * extra
            next_bonus = int(next_steps > next_depth and next_detours == 0 and next_flags == 3)
            best[successor] = (next_depth, next_cost, blank, direction)
            heappush(queue, (next_steps + 2 * next_bonus,
                             base_cost + pair_costs[axis] * extra + cheapest_pair * next_bonus,
                             -next_depth, next_cost, successor, next_packed_blank))

    return NOT_FOUND, moves, expanded
