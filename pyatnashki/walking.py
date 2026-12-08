"""Таблица Walking Distance для проекций поля 4×4 на строки и столбцы."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def walking_table():
    # Ключ хранит 16 счётчиков по три бита. Счётчик (линия, цель)
    # содержит число фишек из целевой группы, стоящих в данной линии.
    goal = sum((4 if i < 3 else 3) << (15 * i) for i in range(4))
    keys = [goal]
    ids = {goal: 0}
    distances = [0]
    transitions = []
    for position, key in enumerate(keys):
        blank = next(line for line in range(4)
                     if sum((key >> (12 * line + 3 * group)) & 7 for group in range(4)) == 3)
        edges = [-1] * 8
        for direction, source in enumerate((blank + 1, blank - 1)):
            if 0 <= source < 4:
                for group in range(4):
                    shift = 12 * source + 3 * group
                    if (key >> shift) & 7:
                        neighbor = key - (1 << shift) + (1 << (12 * blank + 3 * group))
                        if neighbor not in ids:
                            ids[neighbor] = len(keys)
                            keys.append(neighbor)
                            distances.append(distances[position] + 1)
                        edges[4 * direction + group] = ids[neighbor]
        transitions.append(edges)
    return ids, np.array(distances, dtype=np.uint8), np.array(transitions, dtype=np.int16)


def walking_ids(board, index):
    keys = [0, 0]
    for cell, tile in enumerate(board):
        if tile:
            row, col = divmod(cell, 4)
            target_row, target_col = divmod(tile - 1, 4)
            keys[0] += 1 << (12 * row + 3 * target_row)
            keys[1] += 1 << (12 * col + 3 * target_col)
    return index[keys[0]], index[keys[1]]
