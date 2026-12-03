"""Критерий разрешимости (инвариант чётности; для линий - порядок фишек)."""
import numpy as np

from ..jit import njit


@njit(cache=True)
def permutation_parity(board, n):
    """Чётность перестановки, где пустая клетка считается числом n (разложение на циклы)."""
    perm = np.empty(n, np.int64)
    for i in range(n):
        perm[i] = n - 1 if board[i] == 0 else board[i] - 1
    seen = np.zeros(n, np.bool_)
    cycles = 0
    for i in range(n):
        if not seen[i]:
            cycles += 1
            j = i
            while not seen[j]:
                seen[j] = True
                j = perm[j]
    return (n - cycles) & 1


@njit(cache=True)
def is_solvable_nb(board, N, M):
    """True, если конечное расположение достижимо. board: int64[N*M], 0 - пустая клетка."""
    n = N * M
    if N == 1 or M == 1:
        # на линии фишки не обгоняют друг друга: порядок должен быть верным
        expect = 1
        for i in range(n):
            if board[i] != 0:
                if board[i] != expect:
                    return False
                expect += 1
        return True
    blank = 0
    for i in range(n):
        if board[i] == 0:
            blank = i
    d = (N - 1 - blank // M) + (M - 1 - blank % M)
    return permutation_parity(board, n) == (d & 1)
