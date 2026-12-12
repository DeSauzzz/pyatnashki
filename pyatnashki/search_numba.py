"""Специализации общего A* для полей, упакованных в машинные слова."""
from functools import lru_cache
from math import gcd
from sys import maxsize

import numpy as np
from numba import njit, types
from numba.extending import overload, register_jitable

from .beam import beam_path
from .compact import allocate_storage, grow_storage, slot_for
from .native_search import active_native
from .perimeter import build_perimeter, perimeter_size
from .search import (DIRECTIONS, NODE_LIMIT, NOT_FOUND, SEED_WEIGHTS, SOLVED, _capture_frontier, _append_tail, _count,
                     _WALK_INDEX_BITS, _WALK_INDEX_MASK, _WALK_SHIFT,
                     _directional_cost, _estimate_line, _fixed_cost_steps, _line_detours, _lookup, _new_best, _pdb_slide,
                     _pack_unit_keys, _pdb_start_cost, _queue_entry, _queue_metadata, _reconstruct, _reserve, _reweight_queue,
                     _save, _search, _slide, _tail_label, _tile_at, _unit_pdb_distance, _unit_pdb_key,
                     _unpack_unit_keys, _walking_extra, _walking_pdb_cost)
from .walking import walking_ids, walking_table

# В каждом 64-битном слове помещается 12 пятибитных номеров фишек.
CELLS_PER_WORD = 12
_WEIGHTED_PROBE_DISTANCE = 18
_WEIGHTED_PROBE_STATES = 2_048
_WEIGHTED_PROBE_MIN_LIMIT = 32_768


@overload(_tile_at, inline="always")
def _tile_at_overload(state, cell, width, mask):
    if isinstance(state, types.BaseTuple) and len(state) == 3:
        def tile_at_three_words(state, cell, width, mask):
            word = state[2 - cell // CELLS_PER_WORD]
            return (word >> ((cell % CELLS_PER_WORD) * width)) & mask

        return tile_at_three_words
    if isinstance(state, types.BaseTuple):
        def tile_at_pair(state, cell, width, mask):
            word = state[cell // CELLS_PER_WORD]
            return (word >> ((cell % CELLS_PER_WORD) * width)) & mask

        return tile_at_pair
    return _tile_at


@overload(_slide)
def _slide_overload(state, tile, origin, dest, width):
    if isinstance(state, types.BaseTuple) and len(state) == 3:
        def slide_three_words(state, tile, origin, dest, width):
            high, middle, low = state
            origin_bits = tile << ((origin % CELLS_PER_WORD) * width)
            dest_bits = tile << ((dest % CELLS_PER_WORD) * width)
            origin_word = origin // CELLS_PER_WORD
            dest_word = dest // CELLS_PER_WORD
            low ^= (origin_bits if origin_word == 0 else np.uint64(0)) ^ (dest_bits if dest_word == 0 else np.uint64(0))
            middle ^= (origin_bits if origin_word == 1 else np.uint64(0)) ^ (dest_bits if dest_word == 1 else np.uint64(0))
            high ^= (origin_bits if origin_word == 2 else np.uint64(0)) ^ (dest_bits if dest_word == 2 else np.uint64(0))
            return high, middle, low

        return slide_three_words
    if isinstance(state, types.BaseTuple):
        def slide_pair(state, tile, origin, dest, width):
            low, high = state
            origin_bits = tile << ((origin % CELLS_PER_WORD) * width)
            dest_bits = tile << ((dest % CELLS_PER_WORD) * width)
            if origin < CELLS_PER_WORD:
                low ^= origin_bits
            else:
                high ^= origin_bits
            if dest < CELLS_PER_WORD:
                low ^= dest_bits
            else:
                high ^= dest_bits
            return low, high

        return slide_pair
    return _slide


@overload(_estimate_line, inline="always")
def _estimate_line_overload(state, rows, cols, width, mask, axis, line, table):
    if isinstance(table, types.NoneType):
        return _estimate_line

    def lookup(state, rows, cols, width, mask, axis, line, table):
        # Ключ содержит четыре номера фишек. В значении по два бита на линию.
        if axis == 0:
            row_key = (state >> (16 * line)) & 0xFFFF
            return (table[0, row_key] >> (2 * line)) & 3
        column = state >> (4 * line)
        col_key = ((column & 0x000F) | ((column >> 12) & 0x00F0)
                   | ((column >> 24) & 0x0F00) | ((column >> 36) & 0xF000))
        return (table[1, col_key] >> (2 * line)) & 3

    return lookup


register_jitable(_line_detours)
register_jitable(_reconstruct)
register_jitable(_reweight_queue)
register_jitable(inline="always")(_walking_extra)
register_jitable(_unit_pdb_key)
register_jitable(inline="always")(_unit_pdb_distance)
register_jitable(inline="always")(_walking_pdb_cost)
register_jitable(inline="always")(_directional_cost)
register_jitable(_fixed_cost_steps)


@overload(_pack_unit_keys, inline="always")
def _pack_unit_keys_overload(first, reflected, reflected_pdb):
    if isinstance(reflected_pdb, types.NoneType):
        def single(first, reflected, reflected_pdb):
            return first
        return single

    def pair(first, reflected, reflected_pdb):
        return first, reflected
    return pair


@overload(_unpack_unit_keys, inline="always")
def _unpack_unit_keys_overload(keys):
    if isinstance(keys, types.BaseTuple):
        def pair(keys):
            return keys
        return pair

    def single(keys):
        return keys, 0
    return single


@overload(_queue_entry, inline="always")
def _queue_entry_overload(priority, steps, neg_depth, cost, state, blank, base_cost, key, projection_cost,
                          weighted_pdb, unit_key, unit_pdb):
    if isinstance(weighted_pdb, types.NoneType):
        return _queue_entry

    if isinstance(unit_pdb, types.NoneType):
        def entry(priority, steps, neg_depth, cost, state, blank, base_cost, key, projection_cost,
                  weighted_pdb, unit_key, unit_pdb):
            return priority, steps, neg_depth, cost, state, blank, base_cost, key, projection_cost

        return entry

    def entry_with_unit_key(priority, steps, neg_depth, cost, state, blank, base_cost, key, projection_cost,
                            weighted_pdb, unit_key, unit_pdb):
        return priority, steps, neg_depth, cost, state, blank, base_cost, key, projection_cost, unit_key

    return entry_with_unit_key


@overload(_queue_metadata, inline="always")
def _queue_metadata_overload(entry):
    if len(entry) == 6:
        return _queue_metadata
    if len(entry) == 9:
        def metadata(entry):
            return entry[6], entry[7], entry[8], 0

        return metadata

    def metadata_with_unit_key(entry):
        return entry[6], entry[7], entry[8], entry[9]

    return metadata_with_unit_key


@register_jitable
def _append_frontier_entry(entry, best, roots):
    priority, steps, neg_depth, cost, state, packed_blank = entry[:6]
    known, depth, _, _ = _lookup(best, state)
    if (cost, -neg_depth) != (known, depth):
        return
    _, key, projection_cost, unit_keys = _queue_metadata(entry)
    walking = packed_blank >> _WALK_SHIFT
    ids = walking & _WALK_INDEX_MASK, (walking >> _WALK_INDEX_BITS) & _WALK_INDEX_MASK
    roots.append((priority, steps, state, packed_blank & 15, cost, depth, ids, key, projection_cost, unit_keys))


@overload(_capture_frontier)
def _capture_frontier_overload(queue, active, best, target):
    def capture(queue, active, best, target):
        roots, storage = target
        storage.append(best)
        for entry in queue:
            _append_frontier_entry(entry, best, roots)
        # A* мог исчерпать лимит посреди раскрытия извлечённого узла.
        _append_frontier_entry(active, best, roots)

    return capture


@overload(_pdb_start_cost, inline="always")
def _pdb_start_cost_overload(weighted_pdb, key):
    if isinstance(weighted_pdb, types.NoneType):
        return _pdb_start_cost

    def cost(weighted_pdb, key):
        tables, _ = weighted_pdb
        result = 0
        for group in range(4):
            result += tables[group, (key >> (16 * group)) & np.uint64(65535)]
        return result

    return cost


@overload(_pdb_slide, inline="always")
def _pdb_slide_overload(weighted_pdb, key, projection_cost, tile, origin, dest):
    if isinstance(weighted_pdb, types.NoneType):
        return _pdb_slide

    def slide(weighted_pdb, key, projection_cost, tile, origin, dest):
        tables, shifts = weighted_pdb
        shift = np.int64(shifts[tile])
        group = shift // 16
        successor = key ^ (np.uint64(origin ^ dest) << shift)
        old = (key >> (16 * group)) & np.uint64(65535)
        new = (successor >> (16 * group)) & np.uint64(65535)
        return successor, projection_cost + tables[group, new] - tables[group, old]

    return slide


@overload(_new_best)
def _new_best_overload(start, storage):
    if isinstance(storage, types.NoneType):
        return _new_best

    def initialize(start, storage):
        _save(storage, start, 0, 0, -1, -1)
        return storage

    return initialize


@overload(_lookup)
def _lookup_overload(best, state):
    if isinstance(best, types.DictType):
        return _lookup

    def lookup(best, state):
        slots, keys, costs, depths, parents, count = best
        index = slots[slot_for(state, slots, keys)] - 1
        if index < 0:
            return -1, 0, -1, -1
        parent = np.int64(parents[index])
        return costs[index], np.int64(depths[index]), (parent >> 2) if parent != 255 else -1, parent & 3

    return lookup


@overload(_save)
def _save_overload(best, state, cost, depth, parent_blank, direction):
    if isinstance(best, types.DictType):
        return _save

    def save(best, state, cost, depth, parent_blank, direction):
        slots, keys, costs, depths, parents, count = best
        slot = slot_for(state, slots, keys)
        index = slots[slot] - 1
        if index < 0:
            index = count[0]
            count[0] += 1
            slots[slot] = index + 1
            keys[index] = state
        costs[index], depths[index] = cost, depth
        # Положение пустой клетки и направление занимают один байт.
        parents[index] = ((parent_blank << 2) | direction) if parent_blank >= 0 else 255

    return save


@overload(_count)
def _count_overload(best):
    if isinstance(best, types.DictType):
        return _count

    def count(best):
        return int(best[-1][0])

    return count


@overload(_reserve)
def _reserve_overload(best, max_nodes):
    if isinstance(best, types.DictType):
        return _reserve

    def reserve(best, max_nodes):
        if best[-1][0] < len(best[1]):
            return best
        return grow_storage(best, max_nodes)

    return reserve


@overload(_tail_label, inline="always")
def _tail_label_overload(perimeter, state):
    if isinstance(perimeter, types.NoneType):
        return _tail_label

    def lookup(perimeter, state):
        cost, steps, _ = perimeter.get(state, (-1, -1, -1))
        return cost, steps

    return lookup


@overload(_append_tail)
def _append_tail_overload(perimeter, state, blank, width, mask, moves):
    if isinstance(perimeter, types.NoneType):
        return _append_tail

    def append(perimeter, state, blank, width, mask, moves):
        direction = perimeter[state][2]
        while direction >= 0:
            dr, dc = DIRECTIONS[direction]
            dest = blank - (dr * 4 + dc)
            tile = _tile_at(state, dest, width, mask)
            moves.append((tile, direction))
            state = _slide(state, tile, dest, blank, width)
            blank = dest
            direction = perimeter[state][2]

    return append


_search_jit = njit(cache=True)(_search)
_table_line_detours = njit(inline="always")(_line_detours)


@lru_cache(maxsize=1)
@njit(cache=True)
def _conflict_table_4x4():
    """Число необходимых выходов из линии для каждого 16-битного ключа."""
    table = np.empty((2, 1 << 16), dtype=np.uint8)
    mask = np.uint64(15)
    for key in range(1 << 16):
        row = np.uint64(key)
        column = ((row & 0x000F) | ((row & 0x00F0) << 12)
                  | ((row & 0x0F00) << 24) | ((row & 0xF000) << 36))
        row_detours = col_detours = 0
        for line in range(4):
            row_state = row << (16 * line)
            col_state = column << (4 * line)
            row_detours |= _table_line_detours(row_state, 4, 4, 4, mask, 0, line) << (2 * line)
            col_detours |= _table_line_detours(col_state, 4, 4, 4, mask, 1, line) << (2 * line)
        table[0, key] = row_detours
        table[1, key] = col_detours
    return table


def _pack(tiles, width):
    return np.uint64(sum(tile << (i * width) for i, tile in enumerate(tiles)))


def search_compiled(board, blank, rows, cols, costs, max_nodes):
    if len(board) <= 16:
        width = 4
        state = _pack(board, width)
    elif len(board) > 2 * CELLS_PER_WORD:
        width = 5
        # Старшее слово первым сохраняет порядок целочисленных ключей Python.
        state = tuple(_pack(board[start:start + CELLS_PER_WORD], width)
                      for start in (2 * CELLS_PER_WORD, CELLS_PER_WORD, 0))
    else:
        width = 5
        state = (_pack(board[:CELLS_PER_WORD], width), _pack(board[CELLS_PER_WORD:], width))
    mask = np.uint64((1 << width) - 1)
    table = _conflict_table_4x4() if rows == cols == 4 else None
    if table is not None and costs[0] + costs[1] != costs[2] + costs[3]:
        walking, ids = _walking_args(board)
        return _run_weighted((state, blank, rows, cols, costs), max_nodes, (width, mask, table, walking, ids))[:3]
    return _search_jit(state, blank, rows, cols, costs, max_nodes, width, mask, table)[:3]


def _walking_args(board):
    index, distances, transitions = walking_table()
    return (distances, transitions), walking_ids(board, index)


@njit(cache=True)
def _perimeter_arrays(perimeter):
    states = np.empty(len(perimeter), np.uint64)
    labels = np.empty((len(perimeter), 3), np.int64)
    for i, (state, label) in enumerate(perimeter.items()):
        states[i], labels[i] = state, label
    return states, labels


def _run_weighted(args, max_nodes, tables, *, weight=None, cutoff=None, keep_candidate=False, compact=False,
                  perimeter=None, weighted_args=(), unit_pdb=None, phase_nodes=None, reflected_pdb=None,
                  fixed_pairs=None, frontier=None, progress=None):
    backend = active_native()
    if backend is not None and reflected_pdb is None and fixed_pairs is None:
        result = backend.astar(args, max_nodes, tables, weight=weight, cutoff=cutoff, keep_candidate=keep_candidate,
                               compact=compact, perimeter=perimeter, weighted_args=weighted_args,
                               unit_pdb=unit_pdb, phase_nodes=phase_nodes, progress=progress)
        if result is not None:
            return result
    storage = None
    if compact and 0 < max_nodes <= np.iinfo(np.int32).max:
        storage = allocate_storage(min(max_nodes, 32_768))
    if phase_nodes is not None:
        weighted_args = (*weighted_args, phase_nodes)
    return _search_jit(*args, max_nodes, *tables, weight, cutoff, keep_candidate, storage,
                       perimeter, *weighted_args, unit_pdb=unit_pdb, reflected_pdb=reflected_pdb,
                       fixed_pairs=fixed_pairs, frontier=frontier)


def search_bounded_4x4(board, costs, max_nodes, *, compact=True, use_perimeter=False, use_beam=True,
                       use_weighted_pdb=False):
    """Ищет допустимый путь, затем доказывает его оптимальность или улучшает его."""
    return next(search_bounded_passes(board, costs, max_nodes, compact=compact, use_perimeter=use_perimeter,
                                      use_beam=use_beam, use_weighted_pdb=use_weighted_pdb))


def search_bounded_passes(board, costs, max_nodes, *, compact=True, use_perimeter=False, use_beam=True,
                          use_weighted_pdb=False, incumbent=None, incumbent_rank=None, reflect=False,
                          continuation=None, progress=None):
    """Переиспользует подготовку при запуске второго варианта A*."""
    blank = board.index(0)
    probe_expanded = 0
    if (use_perimeter or use_weighted_pdb) and max_nodes >= _WEIGHTED_PROBE_MIN_LIMIT:
        distance = sum(abs(cell // 4 - (tile - 1) // 4) + abs(cell % 4 - (tile - 1) % 4)
                       for cell, tile in enumerate(board) if tile)
        if distance <= _WEIGHTED_PROBE_DISTANCE:
            # Лёгкое поле может решиться до построения обратной таблицы и PDB.
            code, moves, probe_expanded = search_compiled(board, blank, 4, 4, costs, _WEIGHTED_PROBE_STATES)
            if code == SOLVED:
                yield code, moves, probe_expanded, sum(costs[d] for _, d in moves)
                return

    perimeter_limit = perimeter_size(max_nodes) if use_perimeter else 0
    perimeter = build_perimeter(costs, perimeter_limit) if perimeter_limit else None
    full_limit = max_nodes
    max_nodes -= perimeter_limit
    walking, ids = _walking_args(board)
    args = (_pack(board, 4), blank, 4, 4, costs)
    tables = (4, np.uint64(15), _conflict_table_4x4(), walking, ids)
    seed_limit = min(max_nodes, 15_000)
    seed, cutoff, seed_expanded = [], None, 0
    for weight in SEED_WEIGHTS:
        _, candidate, visited, _ = _run_weighted(args, seed_limit, tables, weight=weight,
                                                 keep_candidate=True, perimeter=perimeter)
        seed_expanded += visited
        if candidate:
            key = (sum(costs[d] for _, d in candidate), len(candidate))
            if cutoff is None or key < cutoff:
                seed, cutoff = candidate, key
                if progress is not None:
                    progress(seed, probe_expanded + seed_expanded, 0)
    if use_beam and seed_expanded:
        candidate, visited = beam_path(args[0], args[1], costs, walking, ids, tables[2], seed_limit)
        seed_expanded += visited
        if candidate:
            key = (sum(costs[d] for _, d in candidate), len(candidate))
            if cutoff is None or key < cutoff:
                seed, cutoff = candidate, key
                if progress is not None:
                    progress(seed, probe_expanded + seed_expanded, 0)

    weighted_args = ()
    unit_pdb = None
    if use_weighted_pdb:
        from .weighted_pdb import prepare_weighted_pdb

        weighted_args = prepare_weighted_pdb(board, costs)
        if min(costs[0] + costs[1], costs[2] + costs[3]) > 0:
            from .ida_pdb import cached_unit_pdb

            unit_pdb = cached_unit_pdb()
    prepared_expanded = probe_expanded + seed_expanded
    if incumbent_rank is not None and incumbent_rank[0] <= maxsize and (cutoff is None or incumbent_rank < cutoff):
        # Дополнительный точный проход использует уже проверенную верхнюю границу.
        exact = _bounded_pass(args, max_nodes, tables, compact, perimeter, weighted_args, incumbent,
                              incumbent_rank, prepared_expanded, unit_pdb=unit_pdb, progress=progress)
        if exact[0] == SOLVED:
            yield exact
            return
        if progress is not None and exact[1]:
            progress(*exact[1:])
        prepared_expanded = exact[2]
    if unit_pdb is not None:
        if reflect:
            from .ida_pdb import reflected_unit_mapping

            reflected = (unit_pdb[0], *reflected_unit_mapping())
            frontier = None
            if continuation is not None and perimeter is not None:
                from .ida_frontier import prepare_frontier

                frontier = prepare_frontier()
            exact = _bounded_pass(args, max_nodes, tables, compact, perimeter, weighted_args, seed, cutoff,
                                  prepared_expanded, unit_pdb=unit_pdb, reflected_pdb=reflected, frontier=frontier)
            if exact[0] == SOLVED:
                yield exact
                return
            if progress is not None and exact[1]:
                progress(*exact[1:])
            if frontier is not None and len(frontier[0]):
                from .ida_frontier import continue_frontier

                saved = (frontier[0], frontier[1][0], costs, walking, perimeter, weighted_args[0], unit_pdb, reflected)
                _, first_path, nodes, first_bound = exact
                trial = continue_frontier(saved, full_limit, first_path, first_bound, progress)
                if trial[0] == SOLVED:
                    yield trial[0], trial[1], nodes + trial[2], trial[3]
                    return
                if progress is not None and trial[1]:
                    progress(trial[1], nodes + trial[2], trial[3])
                continuation.append((saved, first_path, first_bound, (trial[0], trial[1], 0, trial[3])))
                exact = exact[0], first_path, nodes + trial[2], first_bound
                del saved
            del frontier
            prepared_expanded = exact[2]
        exact = _bounded_pass(args, max_nodes, tables, compact, perimeter, weighted_args, seed, cutoff,
                              prepared_expanded, unit_pdb=unit_pdb, progress=progress)
        if exact[0] == SOLVED:
            yield exact
            return
        if progress is not None and exact[1]:
            progress(*exact[1:])
        # Более сильная оценка меняет порядок обхода. Без доказательства
        # сохраняем результат прежнего поиска с его полным лимитом.
        prepared_expanded = exact[2]
    result = _bounded_pass(args, max_nodes, tables, compact, perimeter, weighted_args, seed, cutoff,
                           prepared_expanded, progress=progress)
    yield result
    if (result[0] == NODE_LIMIT and weighted_args and perimeter is not None and seed_expanded
            and min(costs[0] + costs[1], costs[2] + costs[3]) > 0):
        phase_nodes = min(6_000, max(1, max_nodes // 15))
        yield _bounded_pass(args, max_nodes, tables, compact, perimeter, weighted_args,
                            seed, cutoff, prepared_expanded, phase_nodes=phase_nodes, progress=progress)


def _bounded_pass(args, max_nodes, tables, compact, perimeter, weighted_args, seed, cutoff, seed_expanded,
                  *, unit_pdb=None, phase_nodes=None, reflected_pdb=None, fixed_pairs=None, frontier=None,
                  progress=None):
    search_cutoff = cutoff
    if phase_nodes is not None and cutoff is None:
        search_cutoff = (maxsize, maxsize)

    def checkpoint(moves, expanded, lower_cost):
        progress(moves, expanded + seed_expanded, lower_cost)

    code, moves, expanded, lower_cost = _run_weighted(
        args, max_nodes, tables, cutoff=search_cutoff, keep_candidate=True, compact=compact,
        perimeter=perimeter, weighted_args=weighted_args, unit_pdb=unit_pdb, phase_nodes=phase_nodes,
        reflected_pdb=reflected_pdb, fixed_pairs=fixed_pairs,
        frontier=frontier, progress=checkpoint if progress is not None else None,
    )
    if cutoff is not None:
        if code == NOT_FOUND:
            return SOLVED, seed, expanded + seed_expanded, cutoff[0]
        if code == NODE_LIMIT:
            return NODE_LIMIT, moves or seed, expanded + seed_expanded, min(cutoff[0], lower_cost)
    return code, moves, expanded + seed_expanded, lower_cost


def prove_weighted_steps(board, costs, max_nodes, seed, cost):
    from .ida_pdb import cached_unit_pdb
    from .weighted_pdb import prepare_weighted_pdb

    vertical, horizontal = costs[0] + costs[1], costs[2] + costs[3]
    divisor = gcd(vertical, horizontal)
    a, b = vertical // divisor, horizontal // divisor
    # Ограничиваем произведение двух остатков при решении сравнения.
    if max(a, b) >= 1 << 31:
        return NODE_LIMIT, seed, 0, cost
    pairs = (a, b, divisor, pow(a, -1, b))
    reverse_limit = perimeter_size(max_nodes)
    perimeter = build_perimeter(costs, reverse_limit) if reverse_limit else None
    budget = min(150_000, max_nodes - reverse_limit)
    walking, ids = _walking_args(board)
    args = (_pack(board, 4), board.index(0), 4, 4, costs)
    tables = (4, np.uint64(15), _conflict_table_4x4(), walking, ids)
    return _bounded_pass(args, budget, tables, True, perimeter, prepare_weighted_pdb(board, costs), seed,
                         (cost, len(seed)), 0, unit_pdb=cached_unit_pdb(), fixed_pairs=pairs)
