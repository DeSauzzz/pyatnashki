from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from pyatnashki.cli import main
from pyatnashki.model import Problem
from pyatnashki.native_search import LIBRARY_PATH, active_native, native_backend
from pyatnashki.perimeter import build_perimeter
from pyatnashki.search import NODE_LIMIT, SOLVED
from pyatnashki.search_numba import _conflict_table_4x4, _pack, _run_weighted, _search_jit, _walking_args
from pyatnashki.solver import solve_best_effort, solve_optimal
from pyatnashki.validator import validate_order
from pyatnashki.weighted_ida import search_weighted_ida
from pyatnashki.weighted_pdb import prepare_weighted_pdb


WEIGHTED = """DATA
SIZE 4 4
13 7 6 =
9 14 11 10
2 4 3 5
15 8 12 1
/
COST
8 0 0 6 /
"""


class NativeLoaderTests(TestCase):
    def test_requested_missing_library_reports_build_command(self):
        error = StringIO()
        with TemporaryDirectory() as directory:
            with patch("pyatnashki.native_search.LIBRARY_PATH", Path(directory) / "missing.so"):
                with redirect_stderr(error), self.assertRaises(SystemExit) as status:
                    main(["--native", "tests/t01.txt"])
        self.assertEqual(status.exception.code, 2)
        self.assertIn("python -m tools.build_native", error.getvalue())


@skipUnless(LIBRARY_PATH.is_file(), "Для проверки сначала соберите C++-ядра")
class NativeSearchTests(TestCase):
    def test_native_astar_publishes_a_verified_route_before_it_returns(self):
        problem = Problem(4, 4, [13, 1, 0, 15, 2, 3, 8, 6, 9, 7, 10, 4, 14, 5, 12, 11],
                          [3, 0, 13, 0], True)
        costs = tuple(problem.cost)
        args = (_pack(problem.board, 4), problem.board.index(0), 4, 4, costs)
        walking, ids = _walking_args(problem.board)
        tables = (4, np.uint64(15), _conflict_table_4x4(), walking, ids)
        options = dict(perimeter=build_perimeter(costs, 11_250), keep_candidate=True, compact=True,
                       weighted_args=prepare_weighted_pdb(problem.board, costs))
        observed = []

        def stop(moves, expanded, lower_cost):
            score = validate_order(problem, moves)
            self.assertEqual((score.code, score.P), (0, problem.tiles))
            self.assertLessEqual(lower_cost, score.cost)
            observed.append((score.F, expanded))
            raise InterruptedError("поиск остановлен после контрольной точки")

        with native_backend():
            if active_native().run_astar_with_progress is None:
                self.skipTest("Для проверки пересоберите C++-ядра")
        with native_backend(live_progress=True):
            result = _run_weighted(args, 78_750, tables, **options)
            with self.assertRaisesRegex(InterruptedError, "контрольной точки"):
                _run_weighted(args, 78_750, tables, progress=stop, **options)
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0][0], validate_order(problem, result[1]).F)
        self.assertLess(observed[0][1], result[2])

    def test_weighted_astar_matches_numba_at_limit_and_when_proven(self):
        problem = Problem(4, 4, [13, 7, 6, 0, 9, 14, 11, 10, 2, 4, 3, 5, 15, 8, 12, 1],
                          [8, 0, 0, 6], True)
        limits = (90_000, 1_000_000)
        expected = [solve_best_effort(problem, limit, portfolio=True) for limit in limits]
        self.assertEqual([result[0] for result in expected], [NODE_LIMIT, SOLVED])
        with native_backend():
            self.assertIsNotNone(active_native())
            with patch("pyatnashki.search_numba._search_jit", wraps=_search_jit) as jit:
                self.assertEqual([solve_best_effort(problem, limit, portfolio=True) for limit in limits], expected)
                for call in jit.call_args_list:
                    self.assertTrue(call.kwargs["reflected_pdb"] is not None or call.kwargs["fixed_pairs"] is not None)
        self.assertIsNone(active_native())

    def test_ida_663_uses_native_after_astar_probe(self):
        problem = Problem(4, 4, [6, 10, 4, 13, 2, 8, 1, 15, 3, 12, 0, 9, 14, 7, 5, 11],
                          [1, 1, 1, 1], True)
        expected = solve_optimal(problem, 500_000)
        self.assertEqual((expected[0], len(expected[1])), (SOLVED, 52))
        with native_backend(), patch("pyatnashki.ida_pdb._ida", side_effect=AssertionError):
            self.assertEqual(solve_optimal(problem, 500_000), expected)

    def test_native_weighted_ida_matches_root_and_frontier_search(self):
        problem = Problem(4, 4, [6, 15, 5, 1, 12, 8, 13, 9, 7, 2, 14, 0, 4, 3, 10, 11],
                          [0, 2, 8, 5], True)
        limit = 140_000
        with native_backend():
            if active_native().run_weighted_ida is None or active_native().run_weighted_forest is None:
                self.skipTest("Для проверки пересоберите C++-ядра")
        with native_backend(weighted_ida=True):
            backend = active_native()
            with patch.object(backend, "weighted_ida", return_value=None):
                code, moves, _, bound = solve_best_effort(problem, limit, portfolio=True)
                self.assertEqual(code, NODE_LIMIT)
                args = problem.board, tuple(problem.cost), limit, moves, bound
                expected_root = search_weighted_ida(*args)
                expected_full = solve_best_effort(problem, limit, weighted_ida=True)
            with patch("pyatnashki.weighted_ida._contour", side_effect=AssertionError):
                self.assertEqual(search_weighted_ida(*args), expected_root)
                with patch("pyatnashki.ida_frontier._forest_contour", side_effect=AssertionError):
                    self.assertEqual(solve_best_effort(problem, limit, weighted_ida=True), expected_full)

    def test_cli_reports_same_solution_at_limit(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            source = path / "weighted.txt"
            source.write_text(WEIGHTED, encoding="utf-8")
            args = [str(source), "--portfolio", "--max-nodes", "90000"]
            main([*args, "-o", str(path / "numba")])
            main([*args, "--native", "-o", str(path / "cpp")])
            got = (path / "cpp" / "weighted_result.txt").read_bytes()
            self.assertEqual(got, (path / "numba" / "weighted_result.txt").read_bytes())
