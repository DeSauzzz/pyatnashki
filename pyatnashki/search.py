"""Точный A* с приоритетом по стоимости, затем по числу ходов."""
from heapq import heapify, heappop, heappush
from sys import maxsize

from .config import DEFAULT_PDB, MAX_SIDE, PDB_CHOICES

# Смещения фишки в порядке U, D, L, R. Обратное направление: d ^ 1.
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
SOLVED, NODE_LIMIT, NOT_FOUND = range(3)
SEED_WEIGHTS = (2, 3)

# В последнем поле записи очереди храним координату пустой клетки,
# два признака ограничений последнего хода и число выходов из линий.
# Для Walking Distance старшие биты хранят две проекции.
_BLANK_BITS = (MAX_SIDE * MAX_SIDE - 1).bit_length()
_BLANK_MASK = (1 << _BLANK_BITS) - 1
_DETOUR_SHIFT = _BLANK_BITS + 2
# На 4×4 не больше 24 выходов из линий и 24 964 индексов Walking Distance.
# Каждая фишка добавляет к оценке по оси до 3 ходов (Манхэттен) или 2
# (выход из целевой линии), поэтому для оценки достаточно 6 бит.
_WALK_SHIFT = _DETOUR_SHIFT + 5
_WALK_INDEX_BITS = 15
_WALK_INDEX_MASK = (1 << _WALK_INDEX_BITS) - 1
_AXIS_STEPS_SHIFT = 2 * _WALK_INDEX_BITS
_AXIS_STEPS_BITS = 6
# На 4×4 координата занимает четыре бита. Следующий бит помечает путь до цели.
_TERMINAL_BIT = 16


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


def _walking_extra(projection, distances, pair_costs, bonus):
    row_id = projection & _WALK_INDEX_MASK
    col_id = (projection >> _WALK_INDEX_BITS) & _WALK_INDEX_MASK
    row_steps = (projection >> _AXIS_STEPS_SHIFT) & ((1 << _AXIS_STEPS_BITS) - 1)
    col_steps = projection >> (_AXIS_STEPS_SHIFT + _AXIS_STEPS_BITS)
    # Расстояния по каждой оси имеют одинаковую чётность: пустая клетка
    # заканчивает на одной и той же линии. Удлинение даёт пары ходов.
    vertical = max(0, int(distances[row_id]) - row_steps) // 2
    horizontal = max(0, int(distances[col_id]) - col_steps) // 2
    # Если проекция требует ещё хотя бы одну пару, поправка на последний
    # ход уже учтена: её цена не выше цены любой такой пары.
    if vertical or horizontal:
        return 2 * (vertical + horizontal), pair_costs[0] * vertical + pair_costs[1] * horizontal
    return 2 * bonus, min(pair_costs) * bonus


def _unit_pdb_key(state, unit_pdb, reflected=False):
    _, groups, shifts = unit_pdb
    key = 0
    # В 60 битах хранятся позиции 15 фишек, по 24 бита на большую группу.
    for cell in range(16):
        tile = _tile_at(state, cell, 4, 15)
        if tile:
            position = (cell % 4) * 4 + cell // 4 if reflected else cell
            key |= position << (24 * int(groups[tile]) + int(shifts[tile]))
    return key


def _unit_pdb_distance(key, unit_pdb):
    tables, _, _ = unit_pdb
    mask = (1 << 24) - 1
    return int(tables[0][key & mask]) + int(tables[1][(key >> 24) & mask]) + int(tables[2][key >> 48])


def _pack_unit_keys(first, reflected, reflected_pdb):
    return first if reflected_pdb is None else (first, reflected)


def _unpack_unit_keys(keys):
    return keys if isinstance(keys, tuple) else (keys, 0)


def _walking_pdb_cost(key, remaining_steps, axes_cost, cheapest_pair, unit_pdb):
    if remaining_steps == 0:
        return axes_cost
    pdb_steps = _unit_pdb_distance(key, unit_pdb)
    # Чётность числа ходов по каждой оси фиксирована. Оценка по осям
    # уже оплатила remaining_steps ходов, включая поправку на последний ход.
    extra_pairs = (max(0, pdb_steps - remaining_steps) + 1) // 2
    return axes_cost + extra_pairs * cheapest_pair


def _new_best(start, storage):
    return {start: (0, 0, -1, -1)}


def _lookup(best, state):
    return best.get(state, (-1, 0, -1, -1))


def _save(best, state, cost, depth, parent_blank, direction):
    best[state] = (cost, depth, parent_blank, direction)


def _count(best):
    return len(best)


def _reserve(best, max_nodes):
    return best


def _tail_label(perimeter, state):
    return (-1, -1)


def _append_tail(perimeter, state, blank, width, mask, moves):
    pass


def _queue_entry(priority, steps, neg_depth, cost, state, blank, base_cost, key, projection_cost,
                 weighted_pdb, unit_key, unit_pdb):
    return priority, steps, neg_depth, cost, state, blank


def _queue_metadata(entry):
    return entry[0], 0, 0, 0


def _capture_frontier(queue, active, best, target):
    pass


def _reweight_queue(queue, old_weight, weight, weighted_pdb, unit_pdb):
    for i, entry in enumerate(queue):
        priority, steps, neg_depth, cost, state, blank = entry[:6]
        base_cost, key, projection_cost, unit_key = _queue_metadata(entry)
        priority = cost + weight * ((priority - cost) // old_weight)
        steps = weight * ((steps + neg_depth) // old_weight) - neg_depth
        base_cost = cost + weight * ((base_cost - cost) // old_weight)
        queue[i] = _queue_entry(priority, steps, neg_depth, cost, state, blank,
                                base_cost, key, projection_cost, weighted_pdb, unit_key, unit_pdb)
    heapify(queue)


def _pdb_start_cost(weighted_pdb, key):
    return 0


def _pdb_slide(weighted_pdb, key, projection_cost, tile, origin, dest):
    return key, projection_cost


def _directional_cost(projection_cost, blank, costs):
    # Сумма разностей противоположных ходов задаётся смещением пустой
    # клетки. В PDB учитывается удвоенная цена без этого слагаемого.
    row, col = divmod(blank, 4)
    offset = (row - 3) * (costs[1] - costs[0]) + (col - 3) * (costs[3] - costs[2])
    return (projection_cost + offset) // 2


def _fixed_cost_steps(projection, distances, blank, costs, budget, pairs, steps):
    row, col = divmod(blank, 4)
    min_vertical = (projection >> _AXIS_STEPS_SHIFT) & ((1 << _AXIS_STEPS_BITS) - 1)
    min_horizontal = projection >> (_AXIS_STEPS_SHIFT + _AXIS_STEPS_BITS)
    vertical = max(int(distances[projection & _WALK_INDEX_MASK]), min_vertical)
    horizontal = max(int(distances[(projection >> _WALK_INDEX_BITS) & _WALK_INDEX_MASK]), min_horizontal)
    a, b, divisor, inverse = pairs
    offset = (row - 3) * (costs[1] - costs[0]) + (col - 3) * (costs[3] - costs[2])
    twice = 2 * budget - offset - divisor * (a * vertical + b * horizontal)
    if twice < 0 or twice % (2 * divisor):
        return -1
    # После осевых минимумов остаются пары сдвигов a*x + b*y = remaining.
    remaining = twice // (2 * divisor)
    x = (remaining % b) * inverse % b
    y = (remaining - a * x) // b
    if y < 0:
        return -1
    # (x + b*k, y - a*k) перечисляет все допустимые пары.
    first = x + y
    last = first + (b - a) * (y // a)
    minimum = min(first, last)
    needed = max(0, (steps - vertical - horizontal + 1) // 2)
    if needed > max(first, last):
        return -1
    if needed > minimum:
        stride = abs(a - b)
        minimum += (needed - minimum + stride - 1) // stride * stride
    return vertical + horizontal + 2 * minimum


def _reconstruct(best, state, blank, width, mask):
    moves = []
    _, _, previous_blank, direction = _lookup(best, state)
    while previous_blank != -1:
        tile = _tile_at(state, previous_blank, width, mask)
        moves.append((tile, direction))
        state = _slide(state, tile, blank, previous_blank, width)
        blank = previous_blank
        _, _, previous_blank, direction = _lookup(best, state)
    moves.reverse()
    return moves


def shortest_path(board, rows, cols, costs, max_nodes, *, ida_workers=1, pdb=DEFAULT_PDB):
    """Ищет самый дешёвый путь, при равной цене выбирает кратчайший."""
    if pdb not in PDB_CHOICES:
        raise ValueError(f"неизвестное разбиение PDB {pdb!r}")
    n = len(board)
    blank = board.index(0)
    direct = direct_path(board, blank, rows, cols, max_nodes)
    if direct is not None:
        return direct

    if n <= 32 and 0 <= max_nodes <= maxsize and cost_bound(rows, cols, max_nodes, costs) <= maxsize:
        # Начало и цель фиксируют разность ходов в каждой противоположной
        # паре. При равных суммах цен стоимость зависит только от длины
        # и не убывает с ней, поэтому кратчайший путь решает обе задачи.
        if rows == cols == 4 and costs[0] + costs[1] == costs[2] + costs[3]:
            from .ida_pdb import search_hybrid

            return search_hybrid(board, blank, tuple(costs), max_nodes, ida_workers=ida_workers, pdb=pdb)

        from .search_numba import search_compiled

        return search_compiled(board, blank, rows, cols, tuple(costs), max_nodes)

    width = 8 if n <= 256 else 16
    data = b"".join(tile.to_bytes(width // 8, "little") for tile in board)
    start = int.from_bytes(data, "little")
    return _search(start, blank, rows, cols, tuple(costs), max_nodes, width, (1 << width) - 1)[:3]


def cost_bound(rows, cols, max_nodes, costs):
    # Промежуточная стоимость включает путь и оценку оставшихся ходов.
    return (max(1, max_nodes) + rows * cols * (rows + cols + 4)) * max(costs)


def direct_path(board, blank, rows, cols, max_nodes):
    n = len(board)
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
    return None


def _search(start, blank, rows, cols, costs, max_nodes, width, mask, table=None,
            walking=None, initial_ids=(0, 0), weight=None, cutoff=None, keep_candidate=False, storage=None,
            perimeter=None, weighted_pdb=None, pdb_key=0, phase_nodes=None, unit_pdb=None,
            reflected_pdb=None, fixed_pairs=None, frontier=None):
    n = rows * cols
    coordinates = [divmod(i, cols) for i in range(n)]
    neighbors = [
        (i + cols if r + 1 < rows else -1, i - cols if r > 0 else -1,
         i + 1 if c + 1 < cols else -1, i - 1 if c > 0 else -1)
        for i, (r, c) in enumerate(coordinates)
    ]

    initial_steps = initial_cost = vertical_steps = 0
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
            vertical = abs(tr - r)
            if walking is not None:
                vertical_steps += vertical
            initial_steps += vertical + abs(tc - c)
            initial_cost += vertical * costs[int(tr > r)]
            initial_cost += abs(tc - c) * costs[2 + int(tc > c)]
    pair_costs = (costs[0] + costs[1], costs[2] + costs[3])
    cheapest_pair = min(pair_costs)
    for axis, count in enumerate((rows, cols)):
        for index in range(count):
            detours = _estimate_line(start, rows, cols, width, mask, axis, index, table)
            detour_count += detours
            initial_steps += 2 * detours
            initial_cost += pair_costs[axis] * detours
            if walking is not None and axis == 0:
                vertical_steps += 2 * detours

    # Последняя фишка должна пройти через правый нижний угол. Если ни одна
    # из двух возможных фишек ещё не на нужном краю, обязателен лишний ход
    # туда и обратно. При наличии линейного конфликта эта пара уже может
    # учитываться в оценке, поэтому применяем поправку только без конфликтов.
    bonus = int(initial_steps > 0 and detour_count == 0 and last_move_flags == 3)
    packed_blank = blank | (last_move_flags << _BLANK_BITS) | (detour_count << _DETOUR_SHIFT)
    extra_steps, extra_cost = 2 * bonus, cheapest_pair * bonus
    if walking is not None:
        distances, transitions = walking
        projection = initial_ids[0] | (initial_ids[1] << _WALK_INDEX_BITS)
        projection |= vertical_steps << _AXIS_STEPS_SHIFT
        projection |= (initial_steps - vertical_steps) << (_AXIS_STEPS_SHIFT + _AXIS_STEPS_BITS)
        packed_blank |= projection << _WALK_SHIFT
        extra_steps, extra_cost = _walking_extra(projection, distances, pair_costs, bonus)

    # Python int сохраняет точность для любых входных стоимостей.
    # best: (стоимость, ходы, предыдущая позиция пустой клетки, направление).
    best = _new_best(start, storage)
    first_cost = initial_cost + extra_cost
    first_steps = initial_steps + extra_steps
    if perimeter is not None:
        tail_cost, tail_steps = _tail_label(perimeter, start)
        if tail_cost >= 0:
            moves = _reconstruct(best, start, blank, width, mask)
            _append_tail(perimeter, start, blank, width, mask, moves)
            return SOLVED, moves, 0, tail_cost
    projection_cost = _pdb_start_cost(weighted_pdb, pdb_key)
    priority = first_cost
    if weighted_pdb is not None:
        priority = max(priority, _directional_cost(projection_cost, blank, costs))
    first_unit_key = 0
    if unit_pdb is not None:
        first_unit_key = _unit_pdb_key(start, unit_pdb)
        priority = max(priority, _walking_pdb_cost(first_unit_key, first_steps, first_cost, cheapest_pair, unit_pdb))
    reflected_key = 0
    if reflected_pdb is not None:
        reflected_key = _unit_pdb_key(start, reflected_pdb, reflected=True)
        priority = max(priority, _walking_pdb_cost(
            reflected_key, first_steps, first_cost, cheapest_pair, reflected_pdb,
        ))
    unit_key = _pack_unit_keys(first_unit_key, reflected_key, reflected_pdb)
    initial_lower = priority
    active_weight = 1 if weight is None else weight
    if phase_nodes is not None:
        active_weight = 3
        switch_at = phase_nodes
    else:
        switch_at = 0
    priority *= active_weight
    first_cost *= active_weight
    first_steps *= active_weight
    queue = [_queue_entry(priority, first_steps, 0, 0, start, packed_blank,
                          first_cost, pdb_key, projection_cost, weighted_pdb, unit_key, unit_pdb)]
    expanded = 0
    moves = _reconstruct(best, start, blank, width, mask)
    saved_goal = start
    saved_blank = n - 1
    saved_cost, saved_steps = -1, 0
    best_label = cutoff
    while queue:
        if phase_nodes is not None and active_weight > 1 and expanded >= switch_at:
            # Перестраиваем только очередь. Лучшие пути до состояний сохраняются.
            _reweight_queue(queue, active_weight, active_weight - 1, weighted_pdb, unit_pdb)
            active_weight -= 1
            switch_at = expanded + phase_nodes
        entry = heappop(queue)
        priority, f_steps, neg_depth, cost, state, packed_blank = entry[:6]
        f_cost, pdb_key, projection_cost, unit_key = _queue_metadata(entry)
        blank = packed_blank & _BLANK_MASK
        terminal = False
        if perimeter is not None:
            terminal = bool(blank & _TERMINAL_BIT)
            blank &= _TERMINAL_BIT - 1
        best_cost, depth, previous_blank, _ = _lookup(best, state)
        if (cost, -neg_depth) != (best_cost, depth):
            continue
        if active_weight > 1:
            f_cost = cost + (f_cost - cost) // active_weight
            f_steps = depth + (f_steps - depth) // active_weight
            priority = cost + (priority - cost) // active_weight
        if best_label is not None and (priority, f_steps) >= best_label:
            # По взвешенному порядку нельзя доказать, что остальные узлы хуже.
            if phase_nodes is None or active_weight == 1:
                break
            continue
        if f_steps == depth or terminal:
            moves = _reconstruct(best, state, blank, width, mask)
            if perimeter is not None:
                _append_tail(perimeter, state, blank, width, mask, moves)
            return SOLVED, moves, expanded, f_cost
        expanded += 1
        last_move_flags = (packed_blank >> _BLANK_BITS) & 3
        if walking is not None:
            detour_count = (packed_blank >> _DETOUR_SHIFT) & 31
            projection = packed_blank >> _WALK_SHIFT
        else:
            detour_count = packed_blank >> _DETOUR_SHIFT
        bonus = int(detour_count == 0 and last_move_flags == 3)
        extra_steps, extra_cost = 2 * bonus, cheapest_pair * bonus
        if walking is not None:
            extra_steps, extra_cost = _walking_extra(projection, distances, pair_costs, bonus)
        base_steps = f_steps - extra_steps
        base_cost = f_cost - extra_cost

        for direction, dest in enumerate(neighbors[blank]):
            if dest < 0 or dest == previous_blank:
                continue
            tile = _tile_at(state, dest, width, mask)
            successor = _slide(state, tile, dest, blank, width)
            next_depth, next_cost = depth + 1, cost + costs[direction]
            known_cost, known_depth, _, _ = _lookup(best, successor)
            if known_cost >= 0:
                if (next_cost, next_depth) >= (known_cost, known_depth):
                    continue
            elif best_label is None and _count(best) >= max_nodes:
                if keep_candidate and saved_goal != start:
                    moves = _reconstruct(best, saved_goal, saved_blank, width, mask)
                    if perimeter is not None:
                        _append_tail(perimeter, saved_goal, saved_blank, width, mask, moves)
                if frontier is not None:
                    _capture_frontier(queue, entry, best, frontier)
                return NODE_LIMIT, moves, expanded, priority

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
            extra_steps, extra_cost = 2 * next_bonus, cheapest_pair * next_bonus
            if walking is not None:
                index_shift = _WALK_INDEX_BITS * axis
                projection_id = (projection >> index_shift) & _WALK_INDEX_MASK
                next_id = int(transitions[projection_id, 4 * (direction & 1) + target])
                next_projection = projection + ((next_id - projection_id) << index_shift)
                steps_shift = _AXIS_STEPS_SHIFT + _AXIS_STEPS_BITS * axis
                next_projection += (2 * extra - 1) << steps_shift
                next_packed_blank |= next_projection << _WALK_SHIFT
                extra_steps, extra_cost = _walking_extra(next_projection, distances, pair_costs, next_bonus)
            estimated_cost = base_cost + pair_costs[axis] * extra + extra_cost
            estimated_steps = next_steps + extra_steps
            has_tail = False
            if perimeter is not None:
                tail_cost, tail_steps = _tail_label(perimeter, successor)
                has_tail = tail_cost >= 0
                if has_tail:
                    estimated_cost = next_cost + tail_cost
                    estimated_steps = next_depth + tail_steps
                    next_packed_blank |= _TERMINAL_BIT
            next_key, next_projection_cost = _pdb_slide(weighted_pdb, pdb_key, projection_cost, tile, dest, blank)
            next_priority = estimated_cost
            if weighted_pdb is not None:
                next_priority = max(next_priority, next_cost + _directional_cost(next_projection_cost, dest, costs))
            next_unit_key = unit_key
            if unit_pdb is not None and not has_tail:
                if best_label is not None and (next_priority, estimated_steps) >= best_label:
                    continue
                _, groups, shifts = unit_pdb
                delta = blank ^ dest
                first_key, ref_key = _unpack_unit_keys(unit_key)
                first_key ^= delta << (24 * int(groups[tile]) + int(shifts[tile]))
                next_priority = max(next_priority, _walking_pdb_cost(
                    first_key, estimated_steps - next_depth, estimated_cost, cheapest_pair, unit_pdb,
                ))
                if reflected_pdb is not None:
                    _, ref_groups, ref_shifts = reflected_pdb
                    ref_delta = ((delta & 3) << 2) | (delta >> 2)
                    ref_key ^= ref_delta << (24 * int(ref_groups[tile]) + int(ref_shifts[tile]))
                    if best_label is None or (next_priority, estimated_steps) < best_label:
                        next_priority = max(next_priority, _walking_pdb_cost(
                            ref_key, estimated_steps - next_depth, estimated_cost, cheapest_pair, reflected_pdb,
                        ))
                next_unit_key = _pack_unit_keys(first_key, ref_key, reflected_pdb)
            if best_label is not None:
                if (next_priority, estimated_steps) >= best_label:
                    continue
                if fixed_pairs is not None and not has_tail:
                    remaining = estimated_steps - next_depth
                    if unit_pdb is not None:
                        key_for_bound, _ = _unpack_unit_keys(next_unit_key)
                        remaining = max(remaining, int(_unit_pdb_distance(key_for_bound, unit_pdb)))
                    allowed = _fixed_cost_steps(next_projection, distances, dest, costs,
                                                best_label[0] - next_cost, fixed_pairs, remaining)
                    if allowed < 0 or next_depth + allowed >= best_label[1]:
                        continue
                if known_cost < 0 and _count(best) >= max_nodes:
                    # f_cost извлечённого узла остаётся нижней границей:
                    # его ветвь ещё не просмотрена полностью.
                    if phase_nodes is not None:
                        return NODE_LIMIT, moves, expanded, priority if active_weight == 1 else initial_lower
                    if keep_candidate and saved_goal != start:
                        moves = _reconstruct(best, saved_goal, saved_blank, width, mask)
                        if perimeter is not None:
                            _append_tail(perimeter, saved_goal, saved_blank, width, mask, moves)
                    if frontier is not None:
                        _capture_frontier(queue, entry, best, frontier)
                    return NODE_LIMIT, moves, expanded, priority
            if storage is not None and known_cost < 0:
                best = _reserve(best, max_nodes)
            _save(best, successor, next_cost, next_depth, blank, direction)
            if keep_candidate and (estimated_steps == next_depth or has_tail):
                if phase_nodes is not None:
                    # Сохраняем путь сразу: при переоткрытии узлов его префикс меняется.
                    moves = _reconstruct(best, successor, dest, width, mask)
                    if perimeter is not None:
                        _append_tail(perimeter, successor, dest, width, mask, moves)
                    saved_cost = 0
                    for _, move_direction in moves:
                        saved_cost += costs[move_direction]
                    best_label = (saved_cost, len(moves))
                    switch_at = min(switch_at, expanded)
                    continue
                if perimeter is None or saved_cost < 0 or (estimated_cost, estimated_steps) < (saved_cost, saved_steps):
                    saved_goal, saved_blank = successor, dest
                    saved_cost, saved_steps = estimated_cost, estimated_steps
            if active_weight > 1:
                estimated_cost = next_cost + active_weight * (estimated_cost - next_cost)
                estimated_steps = next_depth + active_weight * (estimated_steps - next_depth)
                next_priority = next_cost + active_weight * (next_priority - next_cost)
            heappush(queue, _queue_entry(next_priority, estimated_steps, -next_depth, next_cost, successor,
                                        next_packed_blank, estimated_cost, next_key, next_projection_cost, weighted_pdb,
                                        next_unit_key, unit_pdb))

    if phase_nodes is not None and saved_cost >= 0:
        return SOLVED, moves, expanded, saved_cost
    return NOT_FOUND, moves, expanded, 0
