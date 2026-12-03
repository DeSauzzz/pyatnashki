"""Хранилище узлов поиска: расширяемые массивы фиксированного типа."""
import numpy as np

from ..jit import njit


@njit(cache=True)
def grow_i64(a, cap):
    t = np.empty(cap, np.int64)
    t[:a.shape[0]] = a
    return t


@njit(cache=True)
def grow_bool(a, cap):
    t = np.zeros(cap, np.bool_)
    t[:a.shape[0]] = a
    return t


@njit(cache=True)
def grow_boards(a, cap):
    t = np.empty((cap, a.shape[1]), np.int8)
    t[:a.shape[0], :] = a
    return t
