"""Компактное хранилище состояний для A* на поле 4 × 4."""
import numpy as np
from numba import njit


@njit(cache=True)
def allocate_storage(size):
    # Таблица открытой адресации содержит только индексы в плотных массивах.
    capacity = 1
    while capacity <= size * 4 // 3:
        capacity *= 2
    return (np.zeros(capacity, dtype=np.int32), np.empty(size, dtype=np.uint64),
            np.empty(size, dtype=np.int64), np.empty(size, dtype=np.uint32),
            np.empty(size, dtype=np.uint8), np.zeros(1, dtype=np.int32))


@njit(inline="always")
def slot_for(state, slots, keys):
    # Перемешиваем обе половины поля перед выбором младших битов.
    mixed = (state ^ (state >> 32)) * np.uint64(0xbf58476d1ce4e5b9)
    mixed ^= mixed >> 31
    mask = len(slots) - 1
    slot = np.int64(mixed & np.uint64(mask))
    while slots[slot] and keys[slots[slot] - 1] != state:
        slot = (slot + 1) & mask
    return slot


@njit(cache=True)
def grow_storage(storage, max_nodes):
    _, keys, costs, depths, parents, count = storage
    new = allocate_storage(min(2 * len(keys), max_nodes))
    new_slots, new_keys, new_costs, new_depths, new_parents, new_count = new
    size = count[0]
    new_keys[:size] = keys[:size]
    new_costs[:size] = costs[:size]
    new_depths[:size] = depths[:size]
    new_parents[:size] = parents[:size]
    new_count[0] = size
    for index in range(size):
        slot = slot_for(keys[index], new_slots, new_keys)
        new_slots[slot] = index + 1
    return new
