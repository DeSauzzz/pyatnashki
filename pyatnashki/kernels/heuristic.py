"""Эвристика A*: взвешенное манхэттенское расстояние (допустимая и согласованная)."""
import numpy as np

from ..jit import njit


@njit(cache=True)
def heuristic_table(N, M, W):
    """H[t, p] - нижняя оценка веса доставки фишки t из клетки p на её место.
    W[d] - вес хода фишки в направлении d (U, D, L, R)."""
    n = N * M
    H = np.zeros((n, n), np.int64)
    for t in range(1, n):
        rq = (t - 1) // M
        cq = (t - 1) % M
        for p in range(n):
            rp = p // M
            cp = p % M
            v = 0
            if rq < rp:
                v += (rp - rq) * W[0]      # фишке нужно вверх
            else:
                v += (rq - rp) * W[1]      # вниз
            if cq < cp:
                v += (cp - cq) * W[2]      # влево
            else:
                v += (cq - cp) * W[3]      # вправо
            H[t, p] = v
    return H


@njit(cache=True)
def board_heuristic(board, n, H):
    h = 0
    for i in range(n):
        if board[i] != 0:
            h += H[board[i], i]
    return h
