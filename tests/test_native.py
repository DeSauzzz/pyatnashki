from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from pyatnashki.cli import main
from pyatnashki.model import Problem
from pyatnashki.native_search import LIBRARY_PATH, active_native, native_backend
from pyatnashki.search import NODE_LIMIT, SOLVED
from pyatnashki.search_numba import _search_jit
from pyatnashki.solver import solve_best_effort, solve_optimal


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
