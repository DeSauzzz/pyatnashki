"""Плотные аддитивные базы для шаблонов из семи и восьми фишек."""
from functools import lru_cache
from math import factorial, perm

import numpy as np
from numba import njit, types
from numba.core.extending import intrinsic

from .pdb_cache import cache_path, read_mapped_table

PATTERNS = (tuple(range(1, 8)), tuple(range(8, 16)))
TABLE_SIZES = tuple(perm(16, len(pattern)) for pattern in PATTERNS)
CHANNEL_SIZE = 7
PROJECTION_SIZE = 2 * CHANNEL_SIZE
# На ориентацию храним два ключа позиций, две маски занятых клеток,
# две оценки групп и их сумму.


def table_path(tile_count):
    return cache_path(f"pdb-78-{tile_count}-v1.bin")


@lru_cache(maxsize=1)
def load_tables():
    offsets = np.full((2, 1 << 16), -1, dtype=np.int32)
    tables = []
    for group, (pattern, size) in enumerate(zip(PATTERNS, TABLE_SIZES)):
        count = len(pattern)
        tables.append(read_mapped_table(table_path(count), size))
        masks = [mask for mask in range(1 << 16) if mask.bit_count() == count]
        offsets[group, masks] = np.arange(len(masks), dtype=np.int32) * factorial(count)
    return tuple(tables), offsets


@intrinsic
def _popcount(typing_context, value):
    signature = types.uint32(types.uint32)

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return signature, codegen


@njit(cache=True, inline="always")
def _rank(key, mask, slots):
    # Ранг перестановки фишек среди отсортированных занятых клеток.
    available = np.uint32(mask)
    rank = 0
    for i in range(slots):
        pos = (np.uint32(key) >> (4 * i)) & 15
        rank = rank * (slots - i) + _popcount(np.uint32(available & ((1 << pos) - 1)))
        available ^= np.uint32(1 << pos)
    return rank


@njit(inline="always")
def project_move(state, blank, dest, keys, new_keys, tables, shape_offsets, groups, shifts, remaining):
    tile = (state >> (4 * dest)) & np.uint64(15)
    for channel in range(2):
        offset = channel * CHANNEL_SIZE
        group = groups[channel, tile]
        origin = blank if channel == 0 else ((blank & 3) << 2) | (blank >> 2)
        target = dest if channel == 0 else ((dest & 3) << 2) | (dest >> 2)
        key = np.uint32(keys[offset + group]) ^ ((origin ^ target) << shifts[channel, tile])
        mask = keys[offset + 2 + group] ^ ((1 << origin) | (1 << target))
        if group == 0:
            v = np.int32(tables[0][shape_offsets[0, mask] + _rank(key, mask, 7)])
        else:
            v = np.int32(tables[1][shape_offsets[1, mask] + _rank(key, mask, 8)])
        h = v + keys[offset + 5 - group]
        if h > remaining:
            return state, tile, h
        for i in range(CHANNEL_SIZE - 1):
            new_keys[offset + i] = keys[offset + i]
        new_keys[offset + group] = key
        new_keys[offset + 2 + group] = mask
        new_keys[offset + 4 + group] = v
        new_keys[offset + 6] = h
    successor = state ^ ((tile << (4 * dest)) | (tile << (4 * blank)))
    return successor, tile, max(new_keys[CHANNEL_SIZE - 1], new_keys[PROJECTION_SIZE - 1])


def pack_keys(board, groups, shifts, tables, shape_offsets):
    keys = np.zeros(PROJECTION_SIZE, dtype=np.int32)
    unsigned = keys.view(np.uint32)
    for cell, tile in enumerate(board):
        if tile:
            for channel, pos in enumerate((cell, ((cell & 3) << 2) | (cell >> 2))):
                group = groups[channel, tile]
                offset = CHANNEL_SIZE * channel + group
                unsigned[offset] |= np.uint32(pos << int(shifts[channel, tile]))
                keys[offset + 2] |= 1 << pos
    for offset in (0, CHANNEL_SIZE):
        for group, slots in enumerate((7, 8)):
            i = offset + group
            mask = keys[i + 2]
            index = shape_offsets[group, mask] + _rank(unsigned[i], mask, slots)
            keys[i + 4] = tables[group][index]
        keys[offset + 6] = keys[offset + 4] + keys[offset + 5]
    return keys
