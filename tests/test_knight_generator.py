from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from pyatnashki.parsing import parse_file
from pyatnashki.solver import is_solvable
from tools.generate_knight_fields import generate_fields


class KnightFieldTests(TestCase):
    def test_generated_fields_match_the_tours_and_their_twins(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self.assertEqual(generate_fields(directory), 160)
            solvable = sorted((directory / "solvable").glob("*.txt"))
            unsolvable = sorted((directory / "unsolvable").glob("*.txt"))
            self.assertEqual((len(solvable), len(unsolvable)), (160, 160))
            boards = set()
            for yes, no in zip(solvable, unsolvable):
                self.assertEqual(yes.stem.removesuffix("-solvable"), no.stem.removesuffix("-unsolvable"))
                first, twin = parse_file(yes), parse_file(no)
                self.assertTrue(is_solvable(first), yes.name)
                self.assertFalse(is_solvable(twin), no.name)
                blank = first.board.index(0)
                opposite = 15 - blank
                expected = first.board.copy()
                expected[blank], expected[opposite] = expected[opposite], expected[blank]
                self.assertEqual(twin.board, expected)
                self.assertIn(blank, (0, 3, 12, 15))

                for problem in (first, twin):
                    self.assertEqual((problem.N, problem.M, problem.cost), (4, 4, [1] * 4))
                    self.assertIsNone(problem.order)
                    positions = [divmod(problem.board.index(tile), 4) for tile in range(1, 16)]
                    for (r, c), (next_r, next_c) in zip(positions, positions[1:]):
                        self.assertEqual(sorted((abs(r - next_r), abs(c - next_c))), [1, 2])
                    boards.add(tuple(problem.board))

            self.assertEqual(len(boards), 320)
