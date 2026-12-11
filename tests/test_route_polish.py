import unittest

import numpy as np

from pyatnashki.model import Problem
from pyatnashki.route_polish import shorten_route
from pyatnashki.route_wide import polish_wider
from pyatnashki.validator import validate_order


class RoutePolishTests(unittest.TestCase):
    def test_wide_window_preserves_endpoint_with_a_free_axis(self):
        rows, cols = 17, 19
        goal = list(range(1, rows * cols)) + [0]
        start = goal.copy()
        start[-2], start[-1] = start[-1], start[-2]
        board = start.copy()
        blank = len(board) - 2
        offsets = (cols, -cols, 1, -1)
        codes = []
        for direction in (3, 3, 1, 1, 1, 2, 3, 0, 0, 0, 2, 2, 3, 2, 2):
            source = blank + offsets[direction]
            codes.append((board[source] << 2) | direction)
            board[blank], board[source] = board[source], 0
            blank = source

        problem = Problem(rows, cols, start, [0, 0, 2, 1], cost_given=True)
        original = validate_order(problem, [(code >> 2, code & 3) for code in codes])
        self.assertEqual((original.code, original.final), (0, goal))
        shortened = polish_wider(np.asarray(start, dtype=np.int32), rows, cols,
                                  np.asarray(codes, dtype=np.int32), 0, 3)
        moves = [(code >> 2, code & 3) for code in shortened.tolist()]
        checked = validate_order(problem, moves)
        self.assertEqual((checked.code, checked.final), (0, goal))
        self.assertEqual(moves, [(rows * cols - 1, 2)])

    def test_removes_cycle_and_preserves_following_move(self):
        # The blank starts in the bottom-middle cell. Three turns around
        # the same square return the blank and all three tiles to that state.
        board = [1, 2, 3, 4, 5, 6, 7, 0, 8]
        cycle = [
            (5, 1), (6, 2), (8, 0), (5, 3),
            (6, 1), (8, 2), (5, 0), (6, 3),
            (8, 1), (5, 2), (6, 0), (8, 3),
        ]
        moves = cycle + [(8, 2)]
        codes = np.array([(tile << 2) | direction for tile, direction in moves], dtype=np.int32)
        initial = np.asarray(board, dtype=np.int32)
        for prices in ([1, 1, 1, 1], [0, 0, 3, 1]):
            with self.subTest(prices=prices):
                problem = Problem(3, 3, board, prices, cost_given=True)
                expected = validate_order(problem, moves)
                self.assertEqual((expected.code, expected.P), (0, 8))
                vertical, horizontal = prices[0] + prices[1], prices[2] + prices[3]
                shortened = shorten_route(initial, 3, 3, codes, vertical, horizontal)
                result = [(code >> 2, code & 3) for code in shortened.tolist()]
                checked = validate_order(problem, result)
                self.assertEqual((checked.code, checked.final), (0, expected.final))
                self.assertEqual(result, [(8, 2)])
