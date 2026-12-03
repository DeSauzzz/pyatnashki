"""Специализации общего A* для полей, упакованных в машинные слова."""
import numpy as np
from numba import njit, types
from numba.extending import overload, register_jitable

from .search import _line_detours, _search, _slide, _tile_at

# В каждом 64-битном слове помещается 12 пятибитных номеров фишек.
CELLS_PER_WORD = 12


@overload(_tile_at, inline="always")
def _tile_at_overload(state, cell, width, mask):
    if isinstance(state, types.BaseTuple):
        def tile_at_pair(state, cell, width, mask):
            word = state[cell // CELLS_PER_WORD]
            return (word >> ((cell % CELLS_PER_WORD) * width)) & mask

        return tile_at_pair
    return _tile_at


@overload(_slide)
def _slide_overload(state, tile, origin, dest, width):
    if isinstance(state, types.BaseTuple):
        def slide_pair(state, tile, origin, dest, width):
            low, high = state
            origin_bits = tile << ((origin % CELLS_PER_WORD) * width)
            dest_bits = tile << ((dest % CELLS_PER_WORD) * width)
            if origin < CELLS_PER_WORD:
                low ^= origin_bits
            else:
                high ^= origin_bits
            if dest < CELLS_PER_WORD:
                low ^= dest_bits
            else:
                high ^= dest_bits
            return low, high

        return slide_pair
    return _slide


register_jitable(_line_detours)
_search_jit = njit(cache=True)(_search)


def _pack(tiles, width):
    return np.uint64(sum(tile << (i * width) for i, tile in enumerate(tiles)))


def search_compiled(board, blank, rows, cols, costs, max_nodes):
    if len(board) <= 16:
        width = 4
        state = _pack(board, width)
    else:
        width = 5
        state = (_pack(board[:CELLS_PER_WORD], width), _pack(board[CELLS_PER_WORD:], width))
    mask = np.uint64((1 << width) - 1)
    return _search_jit(state, blank, rows, cols, costs, max_nodes, width, mask)
