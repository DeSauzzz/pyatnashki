"""Constructive row/column solver and its local pattern tables."""

from functools import lru_cache
from math import gcd

import numpy as np
from numba import njit


def construct_moves(board, rows, cols, costs, *, compare_strategies=False):
    """Solve a reachable rectangle with at least two rows and columns."""
    vertical = costs[0] + costs[1]
    horizontal = costs[2] + costs[3]
    divisor = gcd(vertical, horizontal)
    if divisor:
        vertical //= divisor
        horizontal //= divisor

    # Keep weighted table distances and intermediate scores comfortably
    # below the Numba kernels' int64 sentinel, including layer comparisons.
    # The caller scores the resulting moves with the original Python ints.
    weights_fit = max(vertical, horizontal) <= 10**8
    if not (vertical or horizontal) or not weights_fit:
        vertical = horizontal = 1

    initial = np.asarray(board, dtype=np.int32)
    tables, finishes = _triple_tables_for(vertical, horizontal)
    codes = _triple_search(initial.copy(), rows, cols, tables, finishes,
                           vertical, horizontal, 2)
    if rows * cols > 256 and codes.size >= 4:
        if weights_fit:
            from .route_polish import shorten_route
            from .route_wide import polish_wider

            codes = shorten_route(initial, rows, cols, codes, vertical, horizontal)
            codes = polish_wider(initial, rows, cols, codes, vertical, horizontal)
        if compare_strategies:
            if min(vertical, horizontal) == 0:
                # With a free axis, favour routes that make more use of it
                # instead of committing early to a large Manhattan decrease.
                alternate = _triple_search(initial.copy(), rows, cols, tables, finishes,
                                           vertical, horizontal, 1)
            else:
                alternate = _solve_transposed(initial, rows, cols, vertical, horizontal)
            if weights_fit:
                alternate = shorten_route(initial, rows, cols, alternate, vertical, horizontal)
                alternate = polish_wider(initial, rows, cols, alternate, vertical, horizontal)
            if _route_key(alternate, costs) < _route_key(codes, costs):
                codes = alternate
    return [(code >> 2, code & 3) for code in codes.tolist()]


def _route_key(codes, costs):
    counts = np.bincount(codes & 3, minlength=4)
    return sum(int(count) * price for count, price in zip(counts, costs)), codes.size


def _solve_transposed(board, rows, cols, vertical, horizontal):
    """Run the same solver with rows and columns exchanged, including goals."""
    targets = np.arange(board.size - 1, dtype=np.int32)
    labels = np.empty(board.size, dtype=np.int32)
    labels[0] = 0
    labels[1:] = (targets % cols) * rows + targets // cols + 1
    transposed = labels[board.reshape(rows, cols).T.ravel()]
    tables, finishes = _triple_tables_for(horizontal, vertical)
    codes = _triple_search(transposed, cols, rows, tables, finishes,
                           horizontal, vertical, 2)
    transposed_targets = (codes >> 2) - 1
    tiles = (transposed_targets % rows) * cols + transposed_targets // rows + 1
    return (tiles << 2) | ((codes & 3) ^ 2)


@njit(cache=True)
def _move(board, positions, blank, source, cols, log, count):
    """Slide tile at `source` into blank. Returns updated blank, log and count."""
    tile = int(board[source])
    if source == blank + cols:
        d = 0  # tile UP
    elif source == blank - cols:
        d = 1  # tile DOWN
    elif source == blank + 1:
        d = 2  # tile LEFT
    else:
        d = 3  # tile RIGHT

    board[blank] = tile
    board[source] = 0
    positions[tile] = blank
    positions[0] = source
    code = (tile << 2) | d
    if count > 0 and log[count - 1] == (code ^ 1):
        # The actual board is restored by the reverse move; its two log
        # entries can be removed without changing the represented state.
        return source, log, count - 1
    if count >= log.size:
        enlarged = np.empty(log.size * 2, dtype=np.int32)
        enlarged[:log.size] = log
        log = enlarged
    log[count] = code
    return source, log, count + 1


@njit(cache=True)
def _bfs(start, goal, cols, locked, excluded, stamp, seen,
         parent, queue, path):
    """BFS for positions of one token; exclude a cell and all locked cells.

    `path[:length]` gives consecutive positions after start, ending at goal.
    Reuses scratch arrays and timestamps so there are no O(N*M) resets.
    """
    if start == goal:
        return 0
    if locked[goal] or goal == excluded:
        return -1
    head = 0
    tail = 1
    queue[0] = start
    seen[start] = stamp
    found = False
    rows = locked.size // cols
    while head < tail:
        x = queue[head]
        head += 1
        row, col = x // cols, x % cols
        for d in range(4):
            if d == 0:
                if row == 0:
                    continue
                y = x - cols
            elif d == 1:
                if row + 1 == rows:
                    continue
                y = x + cols
            elif d == 2:
                if col == 0:
                    continue
                y = x - 1
            else:
                if col + 1 == cols:
                    continue
                y = x + 1
            if y == excluded or locked[y] or seen[y] == stamp:
                continue
            seen[y] = stamp
            parent[y] = x
            if y == goal:
                found = True
                break
            queue[tail] = y
            tail += 1
        if found:
            break
    if not found:
        return -1
    length = 0
    x = goal
    while x != start:
        path[length] = x
        x = parent[x]
        length += 1
    for i in range(length // 2):
        temp = path[i]
        path[i] = path[length - 1 - i]
        path[length - 1 - i] = temp
    return length


@njit(cache=True)
def _adjacent(cell, direction, rows, cols):
    row, col = cell // cols, cell % cols
    if direction == 0:
        return cell - cols if row > 0 else -1
    if direction == 1:
        return cell + cols if row + 1 < rows else -1
    if direction == 2:
        return cell - 1 if col > 0 else -1
    return cell + 1 if col + 1 < cols else -1


@njit(cache=True)
def _tile_distances(origin, goal, cols, locked, distances, queue):
    """Distances to goal, including all cells nearer than the current tile."""
    distances[:] = -1
    distances[goal] = 0
    queue[0] = goal
    head, tail = 0, 1
    rows = locked.size // cols
    while head < tail:
        cell = int(queue[head])
        head += 1
        if cell == origin:
            return int(distances[cell])
        for direction in range(4):
            nxt = _adjacent(cell, direction, rows, cols)
            if nxt >= 0 and not locked[nxt] and distances[nxt] < 0:
                distances[nxt] = distances[cell] + 1
                queue[tail] = nxt
                tail += 1
    return -1


@njit(cache=True)
def _monotone_tile_paths(origin, goal, cols, locked, distances):
    """Mark Manhattan-shortest paths inside the rectangle from goal to origin.

    Such paths also minimize any nonnegative axis weights, then step count.
    """
    origin_row, origin_col = divmod(origin, cols)
    goal_row, goal_col = divmod(goal, cols)
    row_count = abs(origin_row - goal_row) + 1
    col_count = abs(origin_col - goal_col) + 1
    row_step = cols if origin_row >= goal_row else -cols
    col_step = 1 if origin_col >= goal_col else -1
    for r in range(row_count):
        cell = goal + r * row_step
        for c in range(col_count):
            reachable = ((r == 0 and c == 0)
                         or (r > 0 and distances[cell - row_step] >= 0)
                         or (c > 0 and distances[cell - col_step] >= 0))
            distances[cell] = r + c if reachable and not locked[cell] else -1
            cell += col_step
    return distances[origin] >= 0


@njit(cache=True, inline="always")
def _toward_goal(current, nxt, direction, goal_row, goal_col, cols):
    if direction < 2:
        line = current // cols
        target = goal_row
        next_line = nxt // cols
    else:
        line = current % cols
        target = goal_col
        next_line = nxt % cols
    return abs(next_line - target) < abs(line - target)


@njit(cache=True)
def _md_change(tile, source, destination, cols):
    return _w_weighted_change(tile, source, destination, cols, 1, 1)


@njit(cache=True)
def _bfs_blank(start, goal, cols, locked, excluded, stamp, seen,
                parent, queue, path, board, metrics):
    """Shortest blank route; ties minimize the other tiles' Manhattan change.

    BFS layers form a DAG. A simple route visits each source only once, so
    the tile at that source can be scored using the unchanged input board.
    """
    if start == goal:
        return 0, 0
    if locked[goal] or goal == excluded:
        return -1, 0
    seen[start] = stamp
    metrics[0, start] = 0
    metrics[1, start] = 0
    queue[0] = start
    head, tail = 0, 1
    rows = board.size // cols
    while head < tail:
        cell = int(queue[head])
        head += 1
        if cell == goal:
            length = int(metrics[0, cell])
            score = int(metrics[1, cell])
            pos = cell
            for i in range(length - 1, -1, -1):
                path[i] = pos
                pos = parent[pos]
            return length, score
        depth = int(metrics[0, cell])
        for direction in range(4):
            nxt = _adjacent(cell, direction, rows, cols)
            if nxt < 0 or locked[nxt] or nxt == excluded:
                continue
            fresh = seen[nxt] != stamp
            if not fresh and metrics[0, nxt] != depth + 1:
                continue
            score = int(metrics[1, cell]) + _md_change(int(board[nxt]), nxt, cell, cols)
            if fresh:
                seen[nxt] = stamp
                metrics[0, nxt] = depth + 1
                metrics[1, nxt] = score
                parent[nxt] = cell
                queue[tail] = nxt
                tail += 1
            elif score < metrics[1, nxt]:
                metrics[1, nxt] = score
                parent[nxt] = cell
    return -1, 0


@njit(cache=True)
def _place_tile_baseline(tile, goal, board, positions, blank, cols, locked,
                         seen, parent, queue, tile_path, blank_path,
                         log, count, stamp):
    """Previous shortest-path policy, retained as a no-regression candidate."""
    origin = int(positions[tile])
    if origin == goal:
        return blank, log, count, stamp
    if locked[goal] or locked[origin]:
        return blank, log, -1, stamp
    stamp += 1
    length = _bfs(origin, goal, cols, locked, -1, stamp, seen,
                  parent, queue, tile_path)
    if length < 0:
        return blank, log, -1, stamp
    for i in range(length):
        current = int(positions[tile])
        next_pos = int(tile_path[i])
        stamp += 1
        route = _bfs(blank, next_pos, cols, locked, current, stamp,
                      seen, parent, queue, blank_path)
        if route < 0:
            return blank, log, -1, stamp
        for j in range(route):
            blank, log, count = _move(board, positions, blank,
                                      int(blank_path[j]), cols, log, count)
        blank, log, count = _move(board, positions, blank, current,
                                  cols, log, count)
    return blank, log, count, stamp


@njit(cache=True)
def _place_tile(tile, goal, board, positions, blank, cols, locked,
                seen, parent, queue, tile_path, blank_path, log, count, stamp,
                mode, metrics):
    """Same shortest-tile policy, with one blank search per tile step."""
    if mode == 0:
        return _place_tile_baseline(tile, goal, board, positions, blank, cols,
            locked, seen, parent, queue, tile_path, blank_path, log, count, stamp)
    origin = int(positions[tile])
    if origin == goal:
        return blank, log, count, stamp
    if locked[goal] or locked[origin]:
        return blank, log, -1, stamp
    monotone = _monotone_tile_paths(origin, goal, cols, locked, tile_path)
    if not monotone and _tile_distances(origin, goal, cols, locked, tile_path, queue) < 0:
        return blank, log, -1, stamp
    rows = board.size // cols
    goal_row, goal_col = divmod(goal, cols)
    destinations = np.empty(4, dtype=np.int32)
    while int(positions[tile]) != goal:
        current = int(positions[tile])
        n = 0
        for direction in range(4):
            nxt = _adjacent(current, direction, rows, cols)
            if (nxt >= 0
                    and (not monotone or _toward_goal(current, nxt, direction, goal_row, goal_col, cols))
                    and tile_path[nxt] == tile_path[current] - 1):
                destinations[n] = nxt
                n += 1
        stamp += 1
        length, _, chosen = _blank_many_bfs(
            blank, destinations[:n], cols, locked, current, stamp,
            seen, parent, queue, blank_path, board, metrics, mode >= 2)
        if length < 0:
            return blank, log, -1, stamp
        for j in range(length):
            blank, log, count = _move(board, positions, blank, int(blank_path[j]), cols, log, count)
        blank, log, count = _move(board, positions, blank, current, cols, log, count)
    return blank, log, count, stamp


@njit(cache=True)
def _rank(state, size):
    key = 0
    for p in state:
        key = key * size + int(p)
    return key


@njit(cache=True)
def _build_pdb(height, width, goals):
    """Reverse, multi-source BFS over tracked tokens plus blank.

    Untracked tiles are indistinguishable. Each edge is one actual tile move.
    policy[s] is the local source cell of a move toward a nearest goal.
    Colliding encodings remain -1; no Python dictionaries are needed.
    """
    size = height * width
    tokens = goals.size
    capacity = size ** (tokens + 1)
    distance = np.full(capacity, -1, dtype=np.int16)
    policy = np.full(capacity, -1, dtype=np.int8)
    queue = np.empty(capacity, dtype=np.int32)
    state = np.empty(tokens + 1, dtype=np.int32)
    state[:tokens] = goals
    head = 0
    tail = 0
    # Pair goals do not constrain the final blank position.
    for z in range(size):
        occupied = False
        for i in range(tokens):
            if goals[i] == z:
                occupied = True
        if occupied:
            continue
        state[tokens] = z
        key = _rank(state, size)
        distance[key] = 0
        queue[tail] = key
        tail += 1
    while head < tail:
        key = queue[head]
        head += 1
        encoded = key
        for i in range(tokens, -1, -1):
            state[i] = encoded % size
            encoded //= size
        z = state[tokens]
        row, col = z // width, z % width
        for direction in range(4):
            if direction == 0:
                if row == 0:
                    continue
                source = z - width
            elif direction == 1:
                if row + 1 == height:
                    continue
                source = z + width
            elif direction == 2:
                if col == 0:
                    continue
                source = z - 1
            else:
                if col + 1 == width:
                    continue
                source = z + 1
            nxt = state.copy()
            for i in range(tokens):
                if state[i] == source:
                    nxt[i] = z
            nxt[tokens] = source
            neighbour = _rank(nxt, size)
            if distance[neighbour] < 0:
                distance[neighbour] = distance[key] + 1
                # Reverse of z -> source slides the tile at old z back.
                policy[neighbour] = z
                queue[tail] = neighbour
                tail += 1
    return distance, policy


@njit(cache=True)
def _permutation_rank(state):
    """Dense Lehmer rank, in 0..size!-1; identity permutation has rank 0."""
    result = 0
    size = state.size
    for i in range(size):
        smaller = 0
        for j in range(i + 1, size):
            if state[j] < state[i]:
                smaller += 1
        result = result * (size - i) + smaller
    return result


@njit(cache=True)
def _build_tail_pdb(rows, cols):
    """Exact full-state reverse BFS for a final rectangle of at most nine cells."""
    size = rows * cols
    capacity = 1
    for i in range(2, size + 1):
        capacity *= i
    distance = np.full(capacity, -1, dtype=np.int8)
    policy = np.full(capacity, -1, dtype=np.int8)
    queue = np.empty(capacity, dtype=np.uint64)
    encoded = np.uint64(0)
    for i in range(size):
        encoded |= np.uint64(i) << np.uint64(4 * i)
    queue[0] = encoded
    distance[0] = 0
    head, tail = 0, 1
    state = np.empty(size, dtype=np.int32)
    while head < tail:
        encoded = queue[head]
        head += 1
        blank = -1
        for i in range(size):
            state[i] = int((encoded >> np.uint64(4 * i)) & np.uint64(15))
            if state[i] == size - 1:
                blank = i
        key = _permutation_rank(state)
        depth = int(distance[key])
        for direction in range(4):
            source = _adjacent(blank, direction, rows, cols)
            if source < 0:
                continue
            tile = int(state[source])
            state[blank], state[source] = tile, size - 1
            nxt = _permutation_rank(state)
            if distance[nxt] < 0:
                distance[nxt] = depth + 1
                policy[nxt] = blank
                change = np.uint64(tile ^ (size - 1))
                queue[tail] = (encoded ^ (change << np.uint64(4 * blank))
                               ^ (change << np.uint64(4 * source)))
                tail += 1
            state[blank], state[source] = size - 1, tile
    return distance, policy


@lru_cache(maxsize=6)
def _get_tail_pdb(rows, cols):
    if (rows, cols) not in ((2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)):
        raise ValueError('Unsupported final PDB geometry')
    distance, policy = _build_tail_pdb(rows, cols)
    distance.flags.writeable = False
    policy.flags.writeable = False
    return distance, policy


@njit(cache=True)
def _enter_patch(blank, cols, locked, patch, state, distance, stamp,
                 seen, parent, queue, path, board, metrics):
    """Choose entry by blank travel plus exact remaining pair distance."""
    size = patch.size
    prefix = 0
    for i in range(state.size - 1):
        prefix = prefix * size + int(state[i])
    rows = board.size // cols
    queue[0] = blank
    seen[blank] = stamp
    metrics[0, blank] = metrics[1, blank] = 0
    head, tail = 0, 1
    best_total, best_score, best_cell = 2147483647, 2147483647, -1
    while head < tail:
        cell = int(queue[head])
        head += 1
        depth = int(metrics[0, cell])
        if depth > best_total:
            break
        for j in range(size):
            if patch[j] == cell:
                rest = int(distance[prefix * size + j])
                if rest >= 0:
                    total = depth + rest
                    score = int(metrics[1, cell])
                    if total < best_total or (total == best_total and score < best_score):
                        best_total, best_score, best_cell = total, score, cell
                break
        for direction in range(4):
            nxt = _adjacent(cell, direction, rows, cols)
            if nxt < 0 or locked[nxt]:
                continue
            fresh = seen[nxt] != stamp
            if not fresh and metrics[0, nxt] != depth + 1:
                continue
            score = int(metrics[1, cell]) + _md_change(int(board[nxt]), nxt, cell, cols)
            if fresh:
                seen[nxt] = stamp
                metrics[0, nxt] = depth + 1
                metrics[1, nxt] = score
                parent[nxt] = cell
                queue[tail] = nxt
                tail += 1
            elif score < metrics[1, nxt]:
                metrics[1, nxt] = score
                parent[nxt] = cell
    if best_cell < 0:
        return -1
    length = int(metrics[0, best_cell])
    cell = best_cell
    for i in range(length - 1, -1, -1):
        path[i] = cell
        cell = int(parent[cell])
    return length


@njit(cache=True)
def _apply_pdb(board, positions, blank, cols, locked, goals, patch,
               distance, policy, seen, parent, queue, blank_path,
               log, count, stamp, mode, metrics):
    """Bring blank into patch, then follow its exact abstract PDB policy."""
    tokens = goals.size
    size = patch.size
    state = np.full(tokens + 1, -1, dtype=np.int32)
    for i in range(tokens):
        location = positions[goals[i] + 1]
        for j in range(size):
            if patch[j] == location:
                state[i] = j
        if state[i] < 0:
            raise RuntimeError('Tracked tile is outside the local patch')
        locked[location] = 1

    length = -1
    # Already inside: use the PDB immediately, preserving this local optimum.
    for j in range(size):
        if patch[j] == blank:
            length = 0
            break
    if length < 0 and mode >= 3:
        stamp += 1
        length = _enter_patch(blank, cols, locked, patch, state, distance,
                              stamp, seen, parent, queue, blank_path, board, metrics)
    elif length < 0:
        for j in range(size):
            if locked[patch[j]]:
                continue
            stamp += 1
            if mode >= 2:
                length, _ = _bfs_blank(
                    blank, int(patch[j]), cols, locked, -1, stamp,
                    seen, parent, queue, blank_path, board, metrics)
            else:
                length = _bfs(blank, int(patch[j]), cols, locked, -1, stamp,
                              seen, parent, queue, blank_path)
            if length >= 0:
                break
    for i in range(tokens):
        locked[positions[goals[i] + 1]] = 0
    if length < 0:
        if mode >= 3:
            return blank, log, -1, stamp
        raise RuntimeError('Blank cannot enter the local patch')
    for j in range(length):
        blank, log, count = _move(board, positions, blank,
                                  int(blank_path[j]), cols, log, count)
    for j in range(size):
        if patch[j] == blank:
            state[tokens] = j
    key = _rank(state, size)
    if distance[key] < 0:
        raise RuntimeError('Local pattern is unreachable')
    while distance[key] > 0:
        source = int(policy[key])
        z = int(state[tokens])
        if mode >= 2:
            best_change = _md_change(int(board[patch[source]]),
                                     int(patch[source]), blank, cols)
            for candidate in range(size):
                cell = int(patch[candidate])
                if abs(cell // cols - blank // cols) + abs(cell % cols - blank % cols) != 1:
                    continue
                nxt = 0
                for i in range(tokens):
                    pos = z if state[i] == candidate else int(state[i])
                    nxt = nxt * size + pos
                nxt = nxt * size + candidate
                if distance[nxt] != distance[key] - 1:
                    continue
                change = _md_change(int(board[cell]), cell, blank, cols)
                if change < best_change:
                    best_change, source = change, candidate
        for i in range(tokens):
            if state[i] == source:
                state[i] = z
        state[tokens] = source
        blank, log, count = _move(board, positions, blank,
                                  int(patch[source]), cols, log, count)
        key = _rank(state, size)
    return blank, log, count, stamp


@njit(cache=True)
def _append_codes(log, count, codes):
    for code in codes:
        if count > 0 and log[count - 1] == (code ^ 1):
            count -= 1
        else:
            if count == log.size:
                grown = np.empty(2 * log.size, dtype=np.int32)
                grown[:count] = log
                log = grown
            log[count] = code
            count += 1
    return log, count


@njit(cache=True)
def _potential(board, cols):
    value = 0
    for p in range(board.size):
        tile = int(board[p])
        if tile:
            goal = tile - 1
            value += abs(p // cols - goal // cols) + abs(p % cols - goal % cols)
    return value


@njit(cache=True)
def _group_trial(goal_a, goal_b, board, positions, blank, cols, locked,
                  distance, policy, seen, parent, queue, tile_path, blank_path,
                  stamp, metrics, recipe, axis):
    """A bounded pair search, optionally following a moving 3x3 window."""
    goals = np.array((goal_a, goal_b), dtype=np.int32)
    patch = np.empty(9, dtype=np.int32)
    log = np.empty(64, dtype=np.int32)
    count = 0
    if recipe == 0:
        blank, log, count, stamp = _place_tile(
            goal_a + 1, goal_a, board, positions, blank, cols, locked,
            seen, parent, queue, tile_path, blank_path, log, count, stamp, 2, metrics)
        if count < 0:
            return blank, log, count, stamp
        locked[goal_a] = 1
        blank, log, count, stamp = _place_tile(
            goal_b + 1, goal_b, board, positions, blank, cols, locked,
            seen, parent, queue, tile_path, blank_path, log, count, stamp, 2, metrics)
        return blank, log, count, stamp

    anchor = goal_a
    if recipe >= 3:
        rows = board.size // cols
        a, b = int(positions[goal_a + 1]), int(positions[goal_b + 1])
        mr = min(rows - 3, max(goal_a // cols, min(a // cols, b // cols - axis)))
        mc = min(cols - 3, max(goal_a % cols, min(a % cols, b % cols - (1 - axis))))
        anchor = mr * cols + mc
        blank, log, count, stamp = _place_tile(
            goal_a + 1, anchor, board, positions, blank, cols, locked,
            seen, parent, queue, tile_path, blank_path, log, count, stamp, 2, metrics)
        if count < 0:
            return blank, log, count, stamp
        locked[anchor] = 1
        blank, log, count, stamp = _place_tile(
            goal_b + 1, anchor + (1 if axis == 0 else cols), board, positions, blank, cols, locked,
            seen, parent, queue, tile_path, blank_path, log, count, stamp, 2, metrics)
        locked[anchor] = 0
        if count < 0:
            return blank, log, count, stamp
        while anchor != goal_a:
            dr, dc = anchor // cols - goal_a // cols, anchor % cols - goal_a % cols
            if dr and (not dc or (recipe == 3 and dr >= dc)):
                anchor -= cols
            else:
                anchor -= 1
            for j in range(9):
                patch[j] = anchor + (j // 3) * cols + j % 3
            blank, log, count, stamp = _apply_pdb(
                board, positions, blank, cols, locked, goals, patch,
                distance, policy, seen, parent, queue, blank_path,
                log, count, stamp, 3, metrics)
            if count < 0:
                return blank, log, count, stamp
        return blank, log, count, stamp

    for j in range(9):
        patch[j] = goal_a + (j // 3) * cols + j % 3
    a_inside, b_inside = False, False
    for p in patch:
        a_inside |= p == positions[goal_a + 1]
        b_inside |= p == positions[goal_b + 1]
    if not (a_inside and b_inside):
        tile = goal_a + 1 if recipe == 1 else goal_b + 1
        other = goal_b + 1 if recipe == 1 else goal_a + 1
        target = goal_b if recipe == 1 else goal_a
        blank, log, count, stamp = _place_tile(
            tile, target, board, positions, blank, cols, locked,
            seen, parent, queue, tile_path, blank_path, log, count, stamp, 2, metrics)
        if count < 0:
            return blank, log, count, stamp
        inside = False
        for p in patch:
            inside |= p == positions[other]
        if not inside:
            locked[target] = 1
            blank, log, count, stamp = _place_tile(
                other, target + (cols if axis == 0 else 1), board, positions, blank, cols, locked,
                seen, parent, queue, tile_path, blank_path, log, count, stamp, 2, metrics)
            locked[target] = 0
            if count < 0:
                return blank, log, count, stamp
    return _apply_pdb(board, positions, blank, cols, locked, goals, patch,
                      distance, policy, seen, parent, queue, blank_path,
                      log, count, stamp, 3, metrics)


@njit(cache=True)
def _place_group(goal_a, goal_b, board, positions, blank, cols, locked,
                  distance, policy, seen, parent, queue, tile_path, blank_path,
                  log, count, stamp, mode, metrics, axis=0):
    best_score = 2147483647
    best_count = 2147483647
    best_board, best_positions = board, positions
    best_blank = blank
    best_codes = np.empty(0, dtype=np.int32)
    for recipe in range(5 if mode >= 4 else 3):
        trial_board, trial_positions, trial_locked = board.copy(), positions.copy(), locked.copy()
        z, trial_log, n, stamp = _group_trial(
            goal_a, goal_b, trial_board, trial_positions, blank, cols, trial_locked,
            distance, policy, seen, parent, queue, tile_path, blank_path,
            stamp, metrics, recipe, axis)
        if n < 0:
            continue
        score = n + _potential(trial_board, cols)
        if score < best_score or (score == best_score and n < best_count):
            best_score, best_count = score, n
            best_board, best_positions, best_blank = trial_board, trial_positions, z
            best_codes = trial_log[:n].copy()
    if best_score == 2147483647:
        raise RuntimeError('No legal pair placement')
    board[:] = best_board
    positions[:] = best_positions
    locked[goal_a] = locked[goal_b] = 1
    log, count = _append_codes(log, count, best_codes)
    return best_blank, log, count, stamp


@njit(cache=True)
def _tail_index(height, width):
    if height == 2 and width == 2:
        return 0
    if height == 2 and width == 3:
        return 1
    if height == 3 and width == 2:
        return 2
    if height == 3 and width == 3:
        return 3
    if height == 2 and width == 4:
        return 4
    if height == 4 and width == 2:
        return 5
    return -1


_w_inf = np.int64(1 << 60)


_w_inf_steps = np.int32(1 << 29)


@njit(cache=True)
def _w_less(a, b, distance, steps):
    if distance[a] != distance[b]:
        return distance[a] < distance[b]
    if steps[a] != steps[b]:
        return steps[a] < steps[b]
    return a < b


@njit(cache=True)
def _w_heap_update(node, heap, where, count, distance, steps):
    index = int(where[node])
    if index < 0:
        index = count
        count += 1
    while index:
        parent = (index - 1) // 2
        other = int(heap[parent])
        if not _w_less(node, other, distance, steps):
            break
        heap[index] = other
        where[other] = index
        index = parent
    heap[index] = node
    where[node] = index
    return count


@njit(cache=True)
def _w_heap_pop(heap, where, count, distance, steps):
    result = int(heap[0])
    where[result] = -2
    count -= 1
    if count:
        node = int(heap[count])
        index = 0
        while 2 * index + 1 < count:
            child = 2 * index + 1
            if child + 1 < count and _w_less(int(heap[child + 1]), int(heap[child]), distance, steps):
                child += 1
            other = int(heap[child])
            if not _w_less(other, node, distance, steps):
                break
            heap[index] = other
            where[other] = index
            index = child
        heap[index] = node
        where[node] = index
    return result, count


@njit(cache=True, inline="always")
def _w_weighted_change(tile, source, destination, cols, vertical, horizontal):
    """Manhattan change for one adjacent slide. Only one axis changes."""
    goal = tile - 1
    if abs(destination - source) == cols:
        before, target, weight = source // cols, goal // cols, vertical
    else:
        before, target, weight = source % cols, goal % cols, horizontal
    closer = (before < target) if destination > source else (before > target)
    return -weight if closer else weight


@njit(cache=True)
def _w_potential(positions, cols, vertical, horizontal):
    result = np.int64(0)
    for tile in range(1, positions.size):
        pos, goal = int(positions[tile]), tile - 1
        result += (vertical * abs(pos // cols - goal // cols)
                   + horizontal * abs(pos % cols - goal % cols))
    return result


@njit(cache=True)
def _w_code_cost(codes, vertical, horizontal):
    total = np.int64(0)
    for code in codes:
        total += vertical if (int(code) & 3) < 2 else horizontal
    return total


@njit(cache=True)
def _w_append_codes(log, count, codes):
    for raw in codes:
        code = int(raw)
        if count and int(log[count - 1]) == (code ^ 1):
            count -= 1
            continue
        if count == log.size:
            enlarged = np.empty(2 * log.size, dtype=np.int32)
            enlarged[:count] = log[:count]
            log = enlarged
        log[count] = code
        count += 1
    return log, count


@njit(cache=True)
def _w_make_scratch(size):
    return (
        np.zeros(size, dtype=np.int64),  # seen stamps
        np.empty(size, dtype=np.int32),  # parents
        np.empty(size, dtype=np.int32),  # BFS queue
        np.empty(size, dtype=np.int32),  # tile path / BFS distances
        np.empty(size, dtype=np.int32),  # blank path
        np.empty((2, size), dtype=np.int32),  # legacy BFS metrics
        np.empty(size, dtype=np.int64),  # blank distance
        np.empty(size, dtype=np.int32),  # blank step count
        np.empty(size, dtype=np.int64),  # blank disturbance
        np.empty(size, dtype=np.int32),  # heap
        np.empty(size, dtype=np.int32),  # heap indices
        np.empty(size, dtype=np.int64),  # tile distance to goal
        np.empty(size, dtype=np.int32),  # tile step count
    )


@njit(cache=True)
def _w_blank_route(start, destinations, extra_cost, extra_steps, cols, locked,
                  board, scratch, stamp, vertical, horizontal):
    """Dijkstra with (cost, steps) keys; zero-cost edges remain terminating."""
    seen, parent, queue, tile_path, path, metrics, distance, steps, disturbance, heap, where, td, ts = scratch
    stamp += 1
    seen[start] = stamp
    distance[start], steps[start], disturbance[start] = 0, 0, 0
    where[start] = -1
    count = _w_heap_update(start, heap, where, 0, distance, steps)
    best = -1
    best_cost, best_steps, best_disturbance = _w_inf, _w_inf_steps, _w_inf
    rows = board.size // cols
    while count:
        cell, count = _w_heap_pop(heap, where, count, distance, steps)
        g, length = distance[cell], int(steps[cell])
        if g > best_cost or (g == best_cost and length > best_steps):
            break
        for i in range(destinations.size):
            if destinations[i] != cell:
                continue
            value = g + extra_cost[i]
            n = length + int(extra_steps[i])
            if (value < best_cost or (value == best_cost and n < best_steps)
                    or (value == best_cost and n == best_steps and disturbance[cell] < best_disturbance)):
                best, best_cost, best_steps = cell, value, n
                best_disturbance = disturbance[cell]
        for direction in range(4):
            nxt = _adjacent(cell, direction, rows, cols)
            if nxt < 0 or locked[nxt]:
                continue
            fresh = seen[nxt] != stamp
            if not fresh and where[nxt] == -2:
                continue
            ng = g + (vertical if direction < 2 else horizontal)
            ns = length + 1
            md = disturbance[cell] + _w_weighted_change(int(board[nxt]), nxt, cell, cols, vertical, horizontal)
            if fresh:
                seen[nxt] = stamp
                distance[nxt], steps[nxt], disturbance[nxt] = ng, ns, md
                where[nxt] = -1
                parent[nxt] = cell
                count = _w_heap_update(nxt, heap, where, count, distance, steps)
            elif ng < distance[nxt] or (ng == distance[nxt] and ns < steps[nxt]):
                distance[nxt], steps[nxt], disturbance[nxt] = ng, ns, md
                parent[nxt] = cell
                count = _w_heap_update(nxt, heap, where, count, distance, steps)
            elif ng == distance[nxt] and ns == steps[nxt] and md < disturbance[nxt]:
                disturbance[nxt] = md
                parent[nxt] = cell
    if best < 0:
        return -1, _w_inf, 0, stamp
    length = int(steps[best])
    pos = best
    for i in range(length - 1, -1, -1):
        path[i] = pos
        pos = int(parent[pos])
    return length, distance[best], disturbance[best], stamp


@njit(cache=True)
def _w_tile_costs(origin, goal, cols, locked, scratch, vertical, horizontal):
    seen, parent, queue, tile_path, path, metrics, bg, bs, bmd, heap, where, distance, steps = scratch
    distance[:] = _w_inf
    steps[:] = _w_inf_steps
    distance[goal], steps[goal], where[goal] = 0, 0, -1
    count = _w_heap_update(goal, heap, where, 0, distance, steps)
    rows = locked.size // cols
    while count:
        cell, count = _w_heap_pop(heap, where, count, distance, steps)
        if cell == origin:
            return True
        for direction in range(4):
            nxt = _adjacent(cell, direction, rows, cols)
            if nxt < 0 or locked[nxt]:
                continue
            g = distance[cell] + (vertical if direction < 2 else horizontal)
            n = int(steps[cell]) + 1
            if g < distance[nxt] or (g == distance[nxt] and n < steps[nxt]):
                if distance[nxt] == _w_inf:
                    where[nxt] = -1
                distance[nxt], steps[nxt] = g, n
                count = _w_heap_update(nxt, heap, where, count, distance, steps)
    return False


@njit(cache=True)
def _w_put_tile(tile, goal, board, positions, blank, cols, locked, scratch,
                log, count, stamp, vertical, horizontal):
    if vertical == horizontal:
        seen, parent, queue, tile_path, path, metrics, bg, bs, md, heap, where, td, ts = scratch
        return _place_tile(tile, goal, board, positions, blank, cols, locked,
                           seen, parent, queue, tile_path, path, log, count, stamp, 2, metrics)
    origin = int(positions[tile])
    if origin == goal:
        return blank, log, count, stamp
    if locked[goal] or locked[origin]:
        return blank, log, -1, stamp
    monotone_distances = scratch[3]
    monotone = _monotone_tile_paths(origin, goal, cols, locked, monotone_distances)
    if not monotone and not _w_tile_costs(origin, goal, cols, locked, scratch, vertical, horizontal):
        return blank, log, -1, stamp
    td, ts = scratch[11], scratch[12]
    destinations = np.empty(4, dtype=np.int32)
    rows = board.size // cols
    goal_row, goal_col = divmod(goal, cols)
    while int(positions[tile]) != goal:
        current = int(positions[tile])
        n = 0
        locked[current] = 1
        for direction in range(4):
            nxt = _adjacent(current, direction, rows, cols)
            if nxt < 0 or locked[nxt]:
                continue
            if monotone:
                follows_path = (_toward_goal(current, nxt, direction, goal_row, goal_col, cols)
                                and monotone_distances[nxt] == monotone_distances[current] - 1)
            else:
                weight = vertical if direction < 2 else horizontal
                follows_path = (td[nxt] != _w_inf and weight + td[nxt] == td[current]
                                and int(ts[nxt]) + 1 == ts[current])
            if follows_path:
                destinations[n] = nxt
                n += 1
        length, _, _, chosen, stamp = _blank_many_weighted(
            blank, destinations[:n], cols, locked, board, scratch, stamp, vertical, horizontal)
        locked[current] = 0
        if length < 0:
            return blank, log, -1, stamp
        for j in range(length):
            blank, log, count = _move(board, positions, blank, int(scratch[4][j]), cols, log, count)
        blank, log, count = _move(board, positions, blank, current, cols, log, count)
    return blank, log, count, stamp


@njit(cache=True)
def _w_weighted_pattern(height, width, goals, vertical, horizontal):
    size, tokens = height * width, goals.size
    capacity = size ** (tokens + 1)
    distance = np.full(capacity, _w_inf, dtype=np.int64)
    steps = np.full(capacity, _w_inf_steps, dtype=np.int32)
    policy = np.full(capacity, -1, dtype=np.int8)
    heap = np.empty(capacity, dtype=np.int32)
    where = np.full(capacity, -1, dtype=np.int32)
    state = np.empty(tokens + 1, dtype=np.int32)
    state[:tokens] = goals
    count = 0
    for blank in range(size):
        occupied = False
        for g in goals:
            if g == blank:
                occupied = True
        if occupied:
            continue
        state[tokens] = blank
        key = _rank(state, size)
        distance[key], steps[key] = 0, 0
        count = _w_heap_update(key, heap, where, count, distance, steps)
    while count:
        key, count = _w_heap_pop(heap, where, count, distance, steps)
        encoded = key
        for i in range(tokens, -1, -1):
            state[i] = encoded % size
            encoded //= size
        blank = int(state[tokens])
        for direction in range(4):
            source = _adjacent(blank, direction, height, width)
            if source < 0:
                continue
            nxt = 0
            for i in range(tokens):
                pos = blank if state[i] == source else int(state[i])
                nxt = nxt * size + pos
            nxt = nxt * size + source
            if where[nxt] == -2:
                continue
            g = distance[key] + (vertical if direction < 2 else horizontal)
            n = int(steps[key]) + 1
            if g < distance[nxt] or (g == distance[nxt] and n < steps[nxt]):
                distance[nxt], steps[nxt], policy[nxt] = g, n, blank
                count = _w_heap_update(nxt, heap, where, count, distance, steps)
    return distance, steps, policy


@lru_cache(maxsize=32)
def _w_pattern(height, width, goals, vertical, horizontal):
    if vertical == horizontal:
        d, policy = _build_pdb(height, width, np.array(goals, dtype=np.int32))
        cost = d.astype(np.int64)
        cost[d < 0] = _w_inf
        steps = d.astype(np.int32)
        steps[d < 0] = _w_inf_steps
    else:
        cost, steps, policy = _w_weighted_pattern(height, width, np.array(goals,dtype=np.int32), vertical, horizontal)
    for a in (cost,steps,policy): a.flags.writeable = False
    return cost,steps,policy


@njit(cache=True)
def _w_weighted_tail(rows, cols, vertical, horizontal):
    size = rows * cols
    capacity = 1
    for i in range(2,size+1):capacity *= i
    distance = np.full(capacity,_w_inf,dtype=np.int64)
    steps = np.full(capacity,_w_inf_steps,dtype=np.int32)
    policy = np.full(capacity,-1,dtype=np.int8)
    encoded_state = np.empty(capacity,dtype=np.uint64)
    heap=np.empty(capacity,dtype=np.int32)
    where=np.full(capacity,-1,dtype=np.int32)
    encoded=np.uint64(0)
    for i in range(size):encoded |= np.uint64(i)<<np.uint64(4*i)
    encoded_state[0]=encoded
    distance[0],steps[0]=0,0
    count=_w_heap_update(0,heap,where,0,distance,steps)
    state=np.empty(size,dtype=np.int32)
    while count:
        key,count=_w_heap_pop(heap,where,count,distance,steps)
        encoded=encoded_state[key]
        blank=-1
        for i in range(size):
            state[i]=int((encoded>>np.uint64(4*i))&np.uint64(15))
            if state[i]==size-1:blank=i
        for direction in range(4):
            source=_adjacent(blank,direction,rows,cols)
            if source<0:continue
            tile=int(state[source])
            state[blank],state[source]=tile,size-1
            nxt=_permutation_rank(state)
            state[blank],state[source]=size-1,tile
            if where[nxt]==-2:continue
            g=distance[key]+(vertical if direction<2 else horizontal)
            n=int(steps[key])+1
            if g<distance[nxt] or (g==distance[nxt] and n<steps[nxt]):
                distance[nxt],steps[nxt],policy[nxt]=g,n,blank
                change=np.uint64(tile^(size-1))
                encoded_state[nxt]=(encoded^(change<<np.uint64(4*blank))^(change<<np.uint64(4*source)))
                count=_w_heap_update(nxt,heap,where,count,distance,steps)
    return distance,steps,policy


@lru_cache(maxsize=18)
def _w_tail(rows,cols,vertical,horizontal):
    if vertical==horizontal:
        d,policy=_get_tail_pdb(rows,cols)
        cost=d.astype(np.int64);cost[d<0]=_w_inf
        steps=d.astype(np.int32);steps[d<0]=_w_inf_steps
    else:
        cost,steps,policy=_w_weighted_tail(rows,cols,vertical,horizontal)
    for a in (cost,steps,policy):a.flags.writeable=False
    return cost,steps,policy


@njit(cache=True)
def _w_apply_group(goals, patch, patch_rows, patch_cols, board, positions, blank,
                   cols, locked, table, scratch, log, count, stamp, vertical, horizontal):
    distance, steps, policy = table
    size = patch.size
    state = np.full(goals.size + 1,-1,dtype=np.int32)
    for i in range(goals.size):
        location = int(positions[goals[i]+1])
        for j in range(size):
            if patch[j] == location:state[i]=j
        if state[i]<0:return blank,log,-1,stamp
    for i in range(goals.size):locked[positions[goals[i]+1]]=1
    for j in range(size):
        if patch[j]==blank:state[-1]=j
    if state[-1]<0:
        destinations=np.empty(size-goals.size,dtype=np.int32)
        terminal_cost=np.empty(size-goals.size,dtype=np.int64)
        terminal_steps=np.empty(size-goals.size,dtype=np.int32)
        prefix=0
        for i in range(goals.size):prefix=prefix*size+int(state[i])
        n=0
        for j in range(size):
            if locked[patch[j]]:continue
            destinations[n]=patch[j]
            terminal_cost[n]=distance[prefix*size+j]
            terminal_steps[n]=steps[prefix*size+j]
            n+=1
        length,_,_,stamp=_w_blank_route(blank,destinations[:n],terminal_cost[:n],terminal_steps[:n],
            cols,locked,board,scratch,stamp,vertical,horizontal)
        for i in range(goals.size):locked[positions[goals[i]+1]]=0
        if length<0:return blank,log,-1,stamp
        path=scratch[4]
        for i in range(length):blank,log,count=_move(board,positions,blank,int(path[i]),cols,log,count)
        for j in range(size):
            if patch[j]==blank:state[-1]=j
    else:
        for i in range(goals.size):locked[positions[goals[i]+1]]=0
    key=_rank(state,size)
    if distance[key]==_w_inf:return blank,log,-1,stamp
    while steps[key]>0:
        z=int(state[-1]);source=int(policy[key])
        best_md=_w_weighted_change(int(board[patch[source]]),int(patch[source]),blank,cols,vertical,horizontal)
        for direction in range(4):
            candidate=_adjacent(z,direction,patch_rows,patch_cols)
            if candidate<0:continue
            nxt=0
            for i in range(goals.size):
                p=z if state[i]==candidate else int(state[i])
                nxt=nxt*size+p
            nxt=nxt*size+candidate
            edge=vertical if direction<2 else horizontal
            if edge+distance[nxt]!=distance[key] or int(steps[nxt])+1!=steps[key]:continue
            change=_w_weighted_change(int(board[patch[candidate]]),int(patch[candidate]),blank,cols,vertical,horizontal)
            if change<best_md:best_md,source=change,candidate
        for i in range(goals.size):
            if state[i]==source:state[i]=z
        state[-1]=source
        blank,log,count=_move(board,positions,blank,int(patch[source]),cols,log,count)
        key=_rank(state,size)
    return blank,log,count,stamp


@njit(cache=True)
def _w_stage_pair(goal_a,goal_b,stage_a,stage_b,patch,patch_rows,patch_cols,
                  board,positions,blank,cols,locked,table,scratch,stamp,vertical,horizontal,recipe):
    log=np.empty(64,dtype=np.int32);count=0
    goals=np.array((goal_a,goal_b),dtype=np.int32)
    if recipe==0:
        blank,log,count,stamp=_w_put_tile(goal_a+1,goal_a,board,positions,blank,cols,locked,scratch,
            log,count,stamp,vertical,horizontal)
        if count<0:return blank,log,count,stamp
        locked[goal_a]=1
        blank,log,count,stamp=_w_put_tile(goal_b+1,goal_b,board,positions,blank,cols,locked,scratch,
            log,count,stamp,vertical,horizontal)
        return blank,log,count,stamp
    # Try direct joint placement before any staging, including an outside blank.
    a_inside=b_inside=False
    for p in patch:
        if p==positions[goal_a+1]:a_inside=True
        if p==positions[goal_b+1]:b_inside=True
    if a_inside and b_inside:
        z,new_log,n,stamp=_w_apply_group(goals,patch,patch_rows,patch_cols,board,positions,blank,
            cols,locked,table,scratch,log,count,stamp,vertical,horizontal)
        if n>=0:return z,new_log,n,stamp
    if recipe==1:
        anchor,other,anchor_goal,other_stage=goal_a+1,goal_b+1,goal_b,stage_b
    else:
        anchor,other,anchor_goal,other_stage=goal_b+1,goal_a+1,goal_a,stage_a
    blank,log,count,stamp=_w_put_tile(anchor,anchor_goal,board,positions,blank,cols,locked,scratch,
        log,count,stamp,vertical,horizontal)
    if count<0:return blank,log,count,stamp
    inside=False
    for p in patch:
        if p==positions[other]:inside=True
    if not inside:
        locked[anchor_goal]=1
        blank,log,count,stamp=_w_put_tile(other,other_stage,board,positions,blank,cols,locked,scratch,
            log,count,stamp,vertical,horizontal)
        locked[anchor_goal]=0
        if count<0:return blank,log,count,stamp
    return _w_apply_group(goals,patch,patch_rows,patch_cols,board,positions,blank,cols,locked,
        table,scratch,log,count,stamp,vertical,horizontal)


@njit(cache=True)
def _w_pair_phase(goal_a,goal_b,axis,patch_rows,patch_cols,board,positions,blank,cols,
                  locked,table,scratch,stamp,vertical,horizontal,terminal):
    if positions[goal_a+1]==goal_a and positions[goal_b+1]==goal_b:
        locked[goal_a]=locked[goal_b]=1
        return board,positions,locked,blank,np.empty(0,dtype=np.int32),stamp
    patch=np.empty(patch_rows*patch_cols,dtype=np.int32)
    for i in range(patch.size):patch[i]=goal_a+(i//patch_cols)*cols+i%patch_cols
    stage_a=goal_a+(cols if axis==0 else 1)
    stage_b=goal_b+(cols if axis==0 else 1)
    best_board,best_positions,best_locked=board,positions,locked
    best_blank=blank;best_codes=np.empty(0,dtype=np.int32)
    best_cost,best_count,best_potential=_w_inf,_w_inf_steps,_w_inf
    for recipe in range(1 if terminal else 0,3):
        trial_board,trial_positions,trial_locked=board.copy(),positions.copy(),locked.copy()
        z,log,count,stamp=_w_stage_pair(goal_a,goal_b,stage_a,stage_b,patch,patch_rows,patch_cols,
            trial_board,trial_positions,blank,cols,trial_locked,table,scratch,stamp,vertical,horizontal,recipe)
        if count<0:continue
        cost=_w_code_cost(log[:count],vertical,horizontal)
        potential=_w_potential(trial_positions,cols,vertical,horizontal)
        if (cost<best_cost or (cost==best_cost and count<best_count)
                or (cost==best_cost and count==best_count and potential<best_potential)):
            best_board,best_positions,best_locked=trial_board,trial_positions,trial_locked
            best_blank=z;best_codes=log[:count].copy()
            best_cost,best_count,best_potential=cost,count,potential
    if best_cost==_w_inf:raise RuntimeError('No legal grouped placement')
    best_locked[goal_a]=best_locked[goal_b]=1
    return best_board,best_positions,best_locked,best_blank,best_codes,stamp


@njit(cache=True)
def _w_layer(axis,top,left,board,positions,blank,cols,locked,tables,scratch,stamp,
             vertical,horizontal,grouped):
    rows=board.size//cols
    log=np.empty(64,dtype=np.int32);count=0
    end=cols-2 if axis==0 else rows-2
    cursor=left if axis==0 else top
    while cursor<end:
        goal=top*cols+cursor if axis==0 else cursor*cols+left
        if grouped and cursor+1<end:
            goal_b=goal+(1 if axis==0 else cols)
            table=tables[2] if axis==0 else tables[3]
            board,positions,locked,blank,codes,stamp=_w_pair_phase(goal,goal_b,axis,3,3,
                board,positions,blank,cols,locked,table,scratch,stamp,vertical,horizontal,False)
            log,count=_w_append_codes(log,count,codes)
            cursor+=2
        else:
            blank,log,count,stamp=_w_put_tile(goal+1,goal,board,positions,blank,cols,locked,scratch,
                log,count,stamp,vertical,horizontal)
            if count<0:raise RuntimeError('Unable to place layer tile')
            locked[goal]=1;cursor+=1
    goal_a=top*cols+cols-2 if axis==0 else (rows-2)*cols+left
    goal_b=goal_a+(1 if axis==0 else cols)
    table=tables[0] if axis==0 else tables[1]
    ph,pw=(3,2) if axis==0 else (2,3)
    board,positions,locked,blank,codes,stamp=_w_pair_phase(goal_a,goal_b,axis,ph,pw,
        board,positions,blank,cols,locked,table,scratch,stamp,vertical,horizontal,True)
    log,count=_w_append_codes(log,count,codes)
    return board,positions,locked,blank,log[:count].copy(),stamp


@njit(cache=True)
def _w_finish(board,positions,blank,cols,height,width,table,log,count):
    distance,steps,policy=table
    rows=board.size//cols
    top,left=rows-height,cols-width
    size=height*width
    cells=np.empty(size,dtype=np.int32)
    state=np.empty(size,dtype=np.int32)
    z=-1
    for i in range(size):
        cell=(top+i//width)*cols+left+i%width;cells[i]=cell
        tile=int(board[cell])
        if tile==0:state[i]=size-1;z=i
        else:
            goal=tile-1
            state[i]=(goal//cols-top)*width+goal%cols-left
    key=_permutation_rank(state)
    if distance[key]==_w_inf:raise RuntimeError('Unreachable exact finish')
    while steps[key]>0:
        source=int(policy[key])
        blank,log,count=_move(board,positions,blank,int(cells[source]),cols,log,count)
        state[z],state[source]=state[source],size-1;z=source
        key=_permutation_rank(state)
    return log[:count].copy()


def _w_tables_for(vertical,horizontal):
    pairs=(_w_pattern(3,2,(0,1),vertical,horizontal),_w_pattern(2,3,(0,3),vertical,horizontal),
           _w_pattern(3,3,(0,1),vertical,horizontal),_w_pattern(3,3,(0,3),vertical,horizontal))
    geometries=((2,2),(2,3),(3,2),(3,3),(2,4),(4,2))
    finishes=tuple(_w_tail(h,w,vertical,horizontal) for h,w in geometries)
    return pairs,finishes


@njit(cache=True)
def _triple_trial(goals, axis, patch_rows, patch_cols, board, positions,
                  blank, cols, locked, table, scratch, stamp,
                  vertical, horizontal, recipe, group_table):
    """Stage three labelled tiles, or carry them through moving windows."""
    step = 1 if axis == 0 else cols
    cross = cols if axis == 0 else 1
    anchor = int(goals[0])
    patch = np.empty(patch_rows * patch_cols, dtype=np.int32)
    log = np.empty(64, dtype=np.int32)
    count = 0
    if recipe >= 5:
        if recipe == 6:
            blank, log, count, stamp = _w_put_tile(
                int(goals[0]) + 1, int(goals[0]), board, positions, blank,
                cols, locked, scratch, log, count, stamp, vertical, horizontal)
            if count < 0:
                return blank, log, count, stamp
            locked[goals[0]] = 1
        a = int(goals[0] if recipe == 5 else goals[1])
        b = int(goals[1] if recipe == 5 else goals[2])
        if vertical == horizontal:
            _, distance, policy = group_table
            blank, log, count, stamp = _place_group(
                a, b, board, positions, blank, cols, locked, distance, policy,
                scratch[0], scratch[1], scratch[2], scratch[3], scratch[4],
                log, count, stamp, 4, scratch[5], axis)
        else:
            tb, tp, tl, blank, codes, stamp = _w_pair_phase(
                a, b, axis, 3, 3, board, positions, blank, cols, locked,
                group_table, scratch, stamp, vertical, horizontal, False)
            board[:], positions[:], locked[:] = tb, tp, tl
            log, count = _w_append_codes(log, count, codes)
        if recipe == 5:
            blank, log, count, stamp = _w_put_tile(
                int(goals[2]) + 1, int(goals[2]), board, positions, blank,
                cols, locked, scratch, log, count, stamp, vertical, horizontal)
            if count >= 0:
                locked[goals[2]] = 1
        return blank, log, count, stamp
    if recipe == 0:
        for i in range(3):
            blank, log, count, stamp = _w_put_tile(
                int(goals[i]) + 1, int(goals[i]), board, positions, blank,
                cols, locked, scratch, log, count, stamp, vertical, horizontal)
            if count < 0:
                return blank, log, count, stamp
            locked[goals[i]] = 1
        return blank, log, count, stamp

    if recipe >= 3:
        rows = board.size // cols
        mr, mc = rows, cols
        for i in range(3):
            pos = int(positions[goals[i] + 1])
            mr = min(mr, pos // cols - i * axis)
            mc = min(mc, pos % cols - i * (1 - axis))
        mr = min(rows - patch_rows, max(anchor // cols, mr))
        mc = min(cols - patch_cols, max(anchor % cols, mc))
        anchor = mr * cols + mc
        for j in range(3):
            i = j if recipe == 3 else 2 - j
            target = anchor + i * step
            blank, log, count, stamp = _w_put_tile(
                int(goals[i]) + 1, target, board, positions, blank,
                cols, locked, scratch, log, count, stamp, vertical, horizontal)
            if count < 0:
                return blank, log, count, stamp
            locked[target] = 1
        for i in range(3):
            locked[anchor + i * step] = 0
        while anchor != goals[0]:
            dr = anchor // cols - goals[0] // cols
            dc = anchor % cols - goals[0] % cols
            if dr and (not dc or (recipe == 3 and dr >= dc)):
                anchor -= cols
            else:
                anchor -= 1
            for j in range(patch.size):
                patch[j] = anchor + (j // patch_cols) * cols + j % patch_cols
            blank, log, count, stamp = _w_apply_group(
                goals, patch, patch_rows, patch_cols, board, positions, blank,
                cols, locked, table, scratch, log, count, stamp, vertical, horizontal)
            if count < 0:
                return blank, log, count, stamp
        return blank, log, count, stamp

    for j in range(patch.size):
        patch[j] = anchor + (j // patch_cols) * cols + j % patch_cols
    # Put the first anchor in the interior, where it cannot cut off a corner.
    # The last tile only has to enter the patch, not a particular corner cell.
    for j in range(3):
        i = j if recipe == 1 else 2 - j
        if j == 0:
            target = int(goals[1]) + cross
        elif j == 1:
            target = int(goals[1])
        else:
            origin = int(positions[goals[i] + 1])
            inside = False
            for p in patch:
                if p == origin:
                    inside = True
            if inside:
                break
            target, best = -1, _w_inf
            rows = board.size // cols
            for p in patch:
                if locked[p]:
                    continue
                degree = 0
                for direction in range(4):
                    q = _adjacent(p, direction, rows, cols)
                    if q >= 0 and not locked[q]:
                        degree += 1
                if degree < 2:
                    continue
                score = (vertical * abs(p // cols - origin // cols)
                         + horizontal * abs(p % cols - origin % cols))
                if score < best:
                    best, target = score, p
            if target < 0:
                return blank, log, -1, stamp
        blank, log, count, stamp = _w_put_tile(
            int(goals[i]) + 1, target, board, positions, blank,
            cols, locked, scratch, log, count, stamp, vertical, horizontal)
        if count < 0:
            return blank, log, count, stamp
        locked[target] = 1
    for i in range(3):
        locked[positions[goals[i] + 1]] = 0
    for j in range(patch.size):
        patch[j] = anchor + (j // patch_cols) * cols + j % patch_cols
    return _w_apply_group(
        goals, patch, patch_rows, patch_cols, board, positions, blank,
        cols, locked, table, scratch, log, count, stamp, vertical, horizontal)


@njit(cache=True)
def _triple_phase(goal, axis, terminal, board, positions, blank, cols,
                  locked, table, pair_table, group_table, scratch, stamp,
                  vertical, horizontal, potential_weight):
    step = 1 if axis == 0 else cols
    goals = np.array((goal, goal + step, goal + 2 * step), dtype=np.int32)
    complete = True
    for g in goals:
        if positions[g + 1] != g:
            complete = False
    if complete:
        for g in goals:
            locked[g] = 1
        return board, positions, locked, blank, np.empty(0, dtype=np.int32), stamp
    ph, pw = (3, 3) if terminal else ((3, 4) if axis == 0 else (4, 3))
    patch = np.empty(ph * pw, dtype=np.int32)
    for j in range(patch.size):
        patch[j] = goal + (j // pw) * cols + j % pw
    inside = True
    for g in goals:
        found = False
        for p in patch:
            if p == positions[g + 1]:
                found = True
                break
        inside &= found
    if inside:
        log = np.empty(64, dtype=np.int32)
        z, log, count, stamp = _w_apply_group(
            goals, patch, ph, pw, board, positions, blank, cols, locked,
            table, scratch, log, 0, stamp, vertical, horizontal)
        if count >= 0:
            for g in goals:
                locked[g] = 1
            return board, positions, locked, z, log[:count].copy(), stamp

    best_score, best_cost, best_count = _w_inf, _w_inf, _w_inf_steps
    best_board, best_positions, best_locked = board, positions, locked
    best_blank = blank
    best_codes = np.empty(0, dtype=np.int32)
    if terminal:
        # A known legal completion is also a candidate: first tile + last pair.
        tb, tp, tl = board.copy(), positions.copy(), locked.copy()
        prefix = np.empty(64, dtype=np.int32)
        z, prefix, n, stamp = _w_put_tile(
            int(goals[0]) + 1, int(goals[0]), tb, tp, blank, cols, tl,
            scratch, prefix, 0, stamp, vertical, horizontal)
        if n >= 0:
            tl[goals[0]] = 1
            ph2, pw2 = (3, 2) if axis == 0 else (2, 3)
            tb, tp, tl, z, suffix, stamp = _w_pair_phase(
                int(goals[1]), int(goals[2]), axis, ph2, pw2, tb, tp, z, cols,
                tl, pair_table, scratch, stamp, vertical, horizontal, True)
            prefix, n = _w_append_codes(prefix, n, suffix)
            best_cost = _w_code_cost(prefix[:n], vertical, horizontal)
            best_score = best_cost + potential_weight * _w_potential(tp, cols, vertical, horizontal)
            best_count = n
            best_board, best_positions, best_locked, best_blank = tb, tp, tl, z
            best_codes = prefix[:n].copy()
    for recipe in range(1 if terminal else 0, 3 if terminal else 7):
        tb, tp, tl = board.copy(), positions.copy(), locked.copy()
        z, codes, count, stamp = _triple_trial(
            goals, axis, ph, pw, tb, tp, blank, cols, tl, table, scratch,
            stamp, vertical, horizontal, recipe, group_table)
        if count < 0:
            continue
        cost = _w_code_cost(codes[:count], vertical, horizontal)
        score = cost + potential_weight * _w_potential(tp, cols, vertical, horizontal)
        if (score < best_score or (score == best_score and cost < best_cost)
                or (score == best_score and cost == best_cost and count < best_count)):
            best_score, best_cost, best_count = score, cost, count
            best_board, best_positions, best_locked, best_blank = tb, tp, tl, z
            best_codes = codes[:count].copy()
    if best_score == _w_inf:
        raise RuntimeError('No legal triple placement')
    for g in goals:
        best_locked[g] = 1
    return best_board, best_positions, best_locked, best_blank, best_codes, stamp


@njit(cache=True)
def _triple_layer(axis, top, left, board, positions, blank, cols, locked,
                  tables, scratch, stamp, vertical, horizontal, potential_weight):
    rows = board.size // cols
    extent = cols - left if axis == 0 else rows - top
    if extent < 3:
        return _w_layer(axis, top, left, board, positions, blank, cols, locked,
                         tables, scratch, stamp, vertical, horizontal, True)
    step = 1 if axis == 0 else cols
    cursor = left if axis == 0 else top
    end = cols - 3 if axis == 0 else rows - 3
    log = np.empty(64, dtype=np.int32)
    count = 0
    while cursor < end:
        goal = top * cols + cursor if axis == 0 else cursor * cols + left
        if cursor + 2 < end:
            board, positions, locked, blank, codes, stamp = _triple_phase(
                goal, axis, False, board, positions, blank, cols, locked,
                tables[4 + axis], tables[axis], tables[2 + axis], scratch, stamp,
                vertical, horizontal, potential_weight)
            log, count = _w_append_codes(log, count, codes)
            cursor += 3
        elif cursor + 1 < end:
            board, positions, locked, blank, codes, stamp = _w_pair_phase(
                goal, goal + step, axis, 3, 3, board, positions, blank, cols,
                locked, tables[2 + axis], scratch, stamp, vertical, horizontal, False)
            log, count = _w_append_codes(log, count, codes)
            cursor += 2
        else:
            blank, log, count, stamp = _w_put_tile(
                goal + 1, goal, board, positions, blank, cols, locked, scratch,
                log, count, stamp, vertical, horizontal)
            if count < 0:
                raise RuntimeError('Unable to place triple-layer head')
            locked[goal] = 1
            cursor += 1
    goal = top * cols + cols - 3 if axis == 0 else (rows - 3) * cols + left
    board, positions, locked, blank, codes, stamp = _triple_phase(
        goal, axis, True, board, positions, blank, cols, locked,
        tables[6 + axis], tables[axis], tables[2 + axis], scratch, stamp,
        vertical, horizontal, potential_weight)
    log, count = _w_append_codes(log, count, codes)
    return board, positions, locked, blank, log[:count].copy(), stamp


@njit(cache=True)
def _triple_search(board, rows, cols, tables, finishes, vertical, horizontal, strategy):
    positions = np.empty(board.size, dtype=np.int32)
    for p in range(board.size):
        positions[board[p]] = p
    blank = int(positions[0])
    locked = np.zeros(board.size, dtype=np.uint8)
    scratch = _w_make_scratch(board.size)
    stamp = 0
    log = np.empty(max(64, 8 * board.size), dtype=np.int32)
    count, top, left = 0, 0, 0
    potential_weight = 3 if strategy == 2 else 1
    while _tail_index(rows - top, cols - left) < 0:
        height, width = rows - top, cols - left
        if strategy == 0:
            axis = 0 if height > 3 or width == 2 else 1
            board, positions, locked, blank, codes, stamp = _triple_layer(
                axis, top, left, board, positions, blank, cols, locked,
                tables, scratch, stamp, vertical, horizontal, potential_weight)
        else:
            before = _w_potential(positions, cols, vertical, horizontal)
            found = False
            best_num, best_den, best_cost = np.int64(0), 1, _w_inf
            best_board, best_positions, best_locked = board, positions, locked
            best_blank, axis = blank, -1
            best_codes = np.empty(0, dtype=np.int32)
            for trial_axis in range(2):
                if trial_axis == 0 and height < 3:
                    continue
                if trial_axis == 1 and width < 3:
                    continue
                tb, tp, tl = board.copy(), positions.copy(), locked.copy()
                tb, tp, tl, z, candidate, stamp = _triple_layer(
                    trial_axis, top, left, tb, tp, blank, cols, tl,
                    tables, scratch, stamp, vertical, horizontal, potential_weight)
                cost = _w_code_cost(candidate, vertical, horizontal)
                after = _w_potential(tp, cols, vertical, horizontal)
                weight = 1 if strategy == 1 else 3
                numerator = cost + weight * (after - before)
                denominator = width if trial_axis == 0 else height
                if (not found or numerator * best_den < best_num * denominator
                        or (numerator * best_den == best_num * denominator and cost < best_cost)):
                    found = True
                    best_num, best_den, best_cost = numerator, denominator, cost
                    best_board, best_positions, best_locked = tb, tp, tl
                    best_blank, axis, best_codes = z, trial_axis, candidate
            board, positions, locked, blank, codes = (
                best_board, best_positions, best_locked, best_blank, best_codes)
        log, count = _w_append_codes(log, count, codes)
        if axis == 0:
            top += 1
        else:
            left += 1
    height, width = rows - top, cols - left
    return _w_finish(board, positions, blank, cols, height, width,
                      finishes[_tail_index(height, width)], log, count)


def _triple_tables_for(vertical, horizontal):
    pairs, finishes = _w_tables_for(vertical, horizontal)
    triples = (
        _w_pattern(3, 4, (0, 1, 2), vertical, horizontal),
        _w_pattern(4, 3, (0, 3, 6), vertical, horizontal),
        _w_pattern(3, 3, (0, 1, 2), vertical, horizontal),
        _w_pattern(3, 3, (0, 3, 6), vertical, horizontal),
    )
    return pairs + triples, finishes


@njit(cache=True)
def _blank_many_bfs(start, destinations, cols, locked, excluded, stamp,
                    seen, parent, queue, path, board, metrics, score_tiles):
    """One BFS for all candidate neighbours, preserving the former tie order."""
    seen[start] = stamp
    metrics[0, start], metrics[1, start] = 0, 0
    queue[0] = start
    head, tail = 0, 1
    best, best_length, best_score, best_order = -1, board.size + 1, board.size + 1, 5
    rows = board.size // cols
    while head < tail:
        cell = int(queue[head])
        head += 1
        depth = int(metrics[0, cell])
        if depth > best_length:
            break
        for i in range(destinations.size):
            if destinations[i] == cell:
                score = int(metrics[1, cell])
                if (depth < best_length or (depth == best_length and score < best_score)
                        or (depth == best_length and score == best_score and i < best_order)):
                    best, best_length, best_score, best_order = cell, depth, score, i
        if depth >= best_length:
            continue
        for direction in range(4):
            nxt = _adjacent(cell, direction, rows, cols)
            if nxt < 0 or locked[nxt] or nxt == excluded:
                continue
            fresh = seen[nxt] != stamp
            if not fresh and metrics[0, nxt] != depth + 1:
                continue
            score = int(metrics[1, cell])
            if score_tiles:
                score += _md_change(int(board[nxt]), nxt, cell, cols)
            if fresh:
                seen[nxt] = stamp
                metrics[0, nxt], metrics[1, nxt], parent[nxt] = depth + 1, score, cell
                queue[tail] = nxt
                tail += 1
            elif score_tiles and score < metrics[1, nxt]:
                metrics[1, nxt], parent[nxt] = score, cell
    if best < 0:
        return -1, 0, -1
    pos = best
    for i in range(best_length - 1, -1, -1):
        path[i] = pos
        pos = int(parent[pos])
    return best_length, best_score, best


@njit(cache=True)
def _blank_many_weighted(start, destinations, cols, locked, board, scratch,
                         stamp, vertical, horizontal):
    """One lexicographic Dijkstra for all next positions of a tracked tile."""
    seen, parent, queue, tile_path, path, metrics, distance, steps, disturbance, heap, where, td, ts = scratch
    stamp += 1
    seen[start] = stamp
    distance[start], steps[start], disturbance[start], where[start] = 0, 0, 0, -1
    count = _w_heap_update(start, heap, where, 0, distance, steps)
    best, best_order = -1, 5
    best_cost, best_steps, best_change = _w_inf, _w_inf_steps, _w_inf
    rows = board.size // cols
    while count:
        cell, count = _w_heap_pop(heap, where, count, distance, steps)
        g, n = distance[cell], int(steps[cell])
        if g > best_cost or (g == best_cost and n > best_steps):
            break
        for i in range(destinations.size):
            if destinations[i] != cell:
                continue
            change = disturbance[cell]
            if (g < best_cost or (g == best_cost and n < best_steps)
                    or (g == best_cost and n == best_steps and change < best_change)
                    or (g == best_cost and n == best_steps and change == best_change and i < best_order)):
                best, best_cost, best_steps, best_change, best_order = cell, g, n, change, i
        for direction in range(4):
            nxt = _adjacent(cell, direction, rows, cols)
            if nxt < 0 or locked[nxt]:
                continue
            fresh = seen[nxt] != stamp
            if not fresh and where[nxt] == -2:
                continue
            ng = g + (vertical if direction < 2 else horizontal)
            ns = n + 1
            md = disturbance[cell] + _w_weighted_change(int(board[nxt]), nxt, cell, cols, vertical, horizontal)
            if fresh or ng < distance[nxt] or (ng == distance[nxt] and ns < steps[nxt]):
                if fresh:
                    seen[nxt], where[nxt] = stamp, -1
                distance[nxt], steps[nxt], disturbance[nxt], parent[nxt] = ng, ns, md, cell
                count = _w_heap_update(nxt, heap, where, count, distance, steps)
            elif ng == distance[nxt] and ns == steps[nxt] and md < disturbance[nxt]:
                disturbance[nxt], parent[nxt] = md, cell
    if best < 0:
        return -1, _w_inf, 0, -1, stamp
    pos = best
    for i in range(int(best_steps) - 1, -1, -1):
        path[i] = pos
        pos = int(parent[pos])
    return int(best_steps), best_cost, best_change, best, stamp
