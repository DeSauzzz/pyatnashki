"""Хеш-таблица с открытой адресацией на массивах: ключ (ранг) -> номер узла."""
import numpy as np

from ..jit import njit

EMPTY = -1


@njit(cache=True)
def hash_new(capacity):
    """capacity - степень двойки."""
    return np.full(capacity, EMPTY, np.int64), np.empty(capacity, np.int64)


@njit(cache=True)
def hash_slot(keys, key):
    """Слот, где лежит key, либо первый свободный слот (линейное пробирование)."""
    mask = keys.shape[0] - 1
    s = (key ^ (key >> 13) ^ (key >> 27) ^ (key >> 41)) & mask
    while keys[s] != EMPTY and keys[s] != key:
        s = (s + 1) & mask
    return s


@njit(cache=True)
def hash_grow(keys, vals):
    """Перехеширование в таблицу вдвое большего размера."""
    nkeys, nvals = hash_new(keys.shape[0] * 2)
    for q in range(keys.shape[0]):
        if keys[q] != EMPTY:
            s = hash_slot(nkeys, keys[q])
            nkeys[s] = keys[q]
            nvals[s] = vals[q]
    return nkeys, nvals
