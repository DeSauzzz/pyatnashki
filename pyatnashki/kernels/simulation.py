"""Симуляция последовательности ходов (режим проверки ORDER)."""
import numpy as np

from ..jit import njit

OK, NO_TILE, OUT_OF_FIELD, NOT_FREE = 0, 1, 2, 3


@njit(cache=True)
def simulate_nb(board, N, M, tiles, dirs):
    """Возвращает (код, номер ошибочного хода с 0, counts[4], итоговое поле).
    Коды: 0 - корректно, 1 - нет такой фишки, 2 - выход за поле,
          3 - клетка в направлении хода не свободна."""
    n = N * M
    b = board.copy()
    pos = np.empty(n, np.int64)
    for i in range(n):
        pos[b[i]] = i
    counts = np.zeros(4, np.int64)
    dr = np.array([-1, 1, 0, 0], np.int64)
    dc = np.array([0, 0, -1, 1], np.int64)
    for k in range(tiles.shape[0]):
        t = tiles[k]
        d = dirs[k]
        if t < 1 or t >= n:
            return 1, k, counts, b
        p = pos[t]
        nr = p // M + dr[d]
        nc = p % M + dc[d]
        if nr < 0 or nr >= N or nc < 0 or nc >= M:
            return 2, k, counts, b
        dest = nr * M + nc
        if b[dest] != 0:
            return 3, k, counts, b
        b[dest] = t
        b[p] = 0
        pos[t] = dest
        pos[0] = p
        counts[d] += 1
    return 0, -1, counts, b
