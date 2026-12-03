"""A* по графу состояний поля.

Узел хранится в параллельных массивах: поле (boards), g, h, родитель, ход,
позиция пустой клетки, признак закрытости. Дубликаты состояний отсекаются
хеш-таблицей по рангу перестановки, открытый список - двоичная куча с
«ленивым» удалением устаревших записей."""
import numpy as np

from ..jit import njit
from .encoding import factorials, perm_rank
from .hashtable import hash_grow, hash_new, hash_slot
from .heap import heap_new, heap_pop, heap_push
from .heuristic import board_heuristic, heuristic_table
from .storage import grow_bool, grow_boards, grow_i64

FOUND, NODE_LIMIT, NOT_FOUND = 0, 1, 2


@njit(cache=True)
def _neighbor(k, bpos, N, M):
    """k-й сосед пустой клетки: (клетка j, направление фишки из j) или (-1, -1)."""
    br = bpos // M
    bc = bpos % M
    if k == 0:
        if br == 0:
            return -1, -1
        return bpos - M, 1             # фишка сверху едет вниз
    if k == 1:
        if br == N - 1:
            return -1, -1
        return bpos + M, 0             # фишка снизу едет вверх
    if k == 2:
        if bc == 0:
            return -1, -1
        return bpos - 1, 3             # фишка слева едет вправо
    if bc == M - 1:
        return -1, -1
    return bpos + 1, 2                 # фишка справа едет влево


@njit(cache=True)
def _reconstruct(goal, parent, mtile, mdir):
    length = 0
    v = goal
    while parent[v] >= 0:
        length += 1
        v = parent[v]
    ptiles = np.empty(length, np.int64)
    pdirs = np.empty(length, np.int64)
    v = goal
    k = length - 1
    while parent[v] >= 0:
        ptiles[k] = mtile[v]
        pdirs[k] = mdir[v]
        k -= 1
        v = parent[v]
    return ptiles, pdirs


@njit(cache=True)
def astar_nb(start, N, M, W, max_nodes):
    """Оптимальный путь из start в конечное расположение.
    W[d] > 0 - вес хода фишки в направлении d (стоимость*BIG + 1).
    Возвращает (код, фишки пути, направления пути, раскрыто узлов):
    0 - найдено, 1 - превышен лимит узлов, 2 - решения нет."""
    n = N * M
    fact = factorials(n)
    H = heuristic_table(N, M, W)

    cap = 1024
    boards = np.empty((cap, n), np.int8)
    g = np.empty(cap, np.int64)
    h = np.empty(cap, np.int64)
    parent = np.empty(cap, np.int64)
    mtile = np.empty(cap, np.int64)
    mdir = np.empty(cap, np.int64)
    blank = np.empty(cap, np.int64)
    closed = np.zeros(cap, np.bool_)

    hkeys, hvals = hash_new(4096)
    hused = 0
    qf, qg, qn = heap_new(1024)
    qsize = 0

    # стартовый узел
    b0 = 0
    for i in range(n):
        boards[0, i] = start[i]
        if start[i] == 0:
            b0 = i
    g[0] = 0
    h[0] = board_heuristic(start, n, H)
    parent[0] = -1
    mtile[0] = 0
    mdir[0] = 0
    blank[0] = b0
    count = 1
    key0 = perm_rank(start, n, fact)
    s = hash_slot(hkeys, key0)
    hkeys[s] = key0
    hvals[s] = 0
    hused = 1
    qf, qg, qn, qsize = heap_push(qf, qg, qn, qsize, h[0], 0, 0)

    nb = np.empty(n, np.int64)
    expanded = 0
    goal = -1
    while qsize > 0:
        cf, cg, cur, qsize = heap_pop(qf, qg, qn, qsize)
        if closed[cur] or cg != g[cur]:
            continue                       # закрыт или устаревшая запись кучи
        closed[cur] = True
        if h[cur] == 0:                    # все фишки на местах
            goal = cur
            break
        expanded += 1
        if count >= max_nodes:
            return NODE_LIMIT, np.zeros(0, np.int64), np.zeros(0, np.int64), expanded

        bpos = blank[cur]
        for k in range(4):
            j, d = _neighbor(k, bpos, N, M)
            if j < 0:
                continue
            if parent[cur] >= 0 and j == blank[parent[cur]]:
                continue                   # не отменяем предыдущий ход
            t = boards[cur, j]
            for i in range(n):
                nb[i] = boards[cur, i]
            nb[bpos] = t
            nb[j] = 0
            ng = g[cur] + W[d]
            nh = h[cur] - H[t, j] + H[t, bpos]
            key = perm_rank(nb, n, fact)
            s = hash_slot(hkeys, key)
            if hkeys[s] == key:            # состояние уже встречалось
                node = hvals[s]
                if closed[node] or ng >= g[node]:
                    continue
                g[node] = ng
                parent[node] = cur
                mtile[node] = t
                mdir[node] = d
            else:                          # новое состояние
                if count == cap:
                    cap *= 2
                    boards = grow_boards(boards, cap)
                    g = grow_i64(g, cap)
                    h = grow_i64(h, cap)
                    parent = grow_i64(parent, cap)
                    mtile = grow_i64(mtile, cap)
                    mdir = grow_i64(mdir, cap)
                    blank = grow_i64(blank, cap)
                    closed = grow_bool(closed, cap)
                node = count
                count += 1
                for i in range(n):
                    boards[node, i] = nb[i]
                g[node] = ng
                h[node] = nh
                parent[node] = cur
                mtile[node] = t
                mdir[node] = d
                blank[node] = j
                hkeys[s] = key
                hvals[s] = node
                hused += 1
                if hused * 2 > hkeys.shape[0]:
                    hkeys, hvals = hash_grow(hkeys, hvals)
            qf, qg, qn, qsize = heap_push(qf, qg, qn, qsize, ng + nh, ng, node)

    if goal < 0:
        return NOT_FOUND, np.zeros(0, np.int64), np.zeros(0, np.int64), expanded
    ptiles, pdirs = _reconstruct(goal, parent, mtile, mdir)
    return FOUND, ptiles, pdirs, expanded
