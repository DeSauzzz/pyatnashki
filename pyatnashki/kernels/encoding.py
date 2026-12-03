"""Кодирование состояния: ранг перестановки (код Лемера) - ключ без коллизий, N*M <= 20."""
import numpy as np

from ..jit import njit


@njit(cache=True)
def factorials(n):
    fact = np.ones(n + 1, np.int64)
    for i in range(1, n + 1):
        fact[i] = fact[i - 1] * i
    return fact


@njit(cache=True)
def perm_rank(b, n, fact):
    """Взаимно однозначное отображение расстановки в число 0 .. n! - 1."""
    r = 0
    for i in range(n - 1):
        smaller = 0
        for j in range(i + 1, n):
            if b[j] < b[i]:
                smaller += 1
        r += smaller * fact[n - 1 - i]
    return r
