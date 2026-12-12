from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from pyatnashki.parsing import FormatError, parse_text
from pyatnashki.pipeline import process_file
from pyatnashki.solver import NODE_LIMIT, SOLVED, check_order, cost_of, solve_optimal


class PuzzleWorkflowTests(TestCase):
    def process(self, text, max_nodes=1000, **options):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.txt"
            path.write_text(text, encoding="utf-8")
            return process_file(path, max_nodes, **options)

    def test_blank_and_block_terminator(self):
        board = "DATA\nSIZE 1 2\n= 1/ -- конец блока\n"
        self.assertEqual(parse_text(board).cost, [1, 1, 1, 1])
        for invalid in (board.replace("=", "0"), board.replace("=", "_"), board.replace("/", "")):
            with self.subTest(invalid=invalid), self.assertRaises(FormatError):
                parse_text(invalid)
        with self.assertRaises(FormatError):
            parse_text(board + "ORDER\n1 UD\n/\n")
        result = self.process(board)
        self.assertEqual((result.moves, result.cost, result.F), (1, 1, 99))

    def test_unsolvable_and_limit_are_distinct(self):
        unsolvable = self.process("DATA\nSIZE 2 2\n2 1\n3 =\n/\n")
        self.assertEqual(unsolvable.text, "Решение не существует\n")
        problem = parse_text("DATA\nSIZE 2 2\n1 2\n= 3\n/\n")
        self.assertEqual(solve_optimal(problem, 1)[0], NODE_LIMIT)

    def test_order_only_simulates_and_scores_legal_prefix(self):
        board = "DATA\nSIZE 2 3\n1 2 3\n4 = 5\n/\nORDER\n"
        with patch("pyatnashki.pipeline.solve_optimal", side_effect=AssertionError):
            partial = self.process(board + "/\n")
            complete = self.process(board + "5 L\n/\n")
            illegal = self.process(board + "5 L\n5 L\n/\n")
            self.assertEqual((partial.result, partial.F), ("ORDER не собирает поле", 400))
            self.assertEqual((complete.result, complete.F), ("ORDER корректен", 499))
            self.assertEqual(illegal.result, "ORDER некорректен")
            self.assertIn("ход 2", illegal.text)
            unsolvable = self.process("DATA\nSIZE 2 2\n2 1\n3 =\n/\nORDER\n/\n")
            self.assertIn("Решение не существует", unsolvable.text)
            self.assertEqual(unsolvable.moves, 0)

    def test_maximizes_f_and_minimizes_moves_among_cheapest_solutions(self):
        board = "DATA\nSIZE 3 3\n1 8 2\n= 6 3\n4 7 5\n/\nCOST\n"
        expensive = 10**20
        cases = (("7 7 0 0", 13, 35), ("7 7 1 1", 13, 43), ("0 0 0 0", 11, 0),
                 (f"{expensive} {expensive} 0 0", 13, 5 * expensive))
        for prices, moves, cost in cases:
            with self.subTest(prices=prices):
                result = self.process(board + prices + " /\n")
                self.assertEqual((result.result, result.P), ("решено", 8))
                self.assertEqual((result.moves, result.cost, result.F), (moves, cost, 800 - cost))

    def test_search_above_the_previous_size_limit(self):
        n = 100
        board = list(range(1, n * n - 2)) + [0, n * n - 2, n * n - 1]
        rows = [" ".join(str(tile) if tile else "=" for tile in board[i:i + n])
                for i in range(0, len(board), n)]
        text = "\n".join(["DATA", "SIZE 100 100", *rows, "/", "COST", "0 0 100000000000000000000 0 /"])
        result = self.process(text)
        self.assertEqual((result.moves, result.P, result.cost), (2, 9999, 2 * 10**20))
        self.assertIn("9998 L\n9999 L\n/\n", result.text)

    def test_compiled_search_moves_across_packed_words(self):
        problem = parse_text(
            "DATA\nSIZE 4 6\n1 2 3 4 5 6\n7 8 9 10 = 11\n"
            "13 14 15 16 17 12\n19 20 21 22 23 18\n/\n"
        )
        code, problem.order, _ = solve_optimal(problem, 100)
        self.assertEqual(code, SOLVED)
        self.assertEqual(problem.order, [(11, 2), (12, 0), (18, 0)])
        self.assertEqual(check_order(problem).final, list(range(1, 24)) + [0])

    def test_constructive_mode_writes_a_valid_order_at_a_tiny_exact_search_limit(self):
        board = ("DATA\nSIZE 4 6\n1 2 3 4 5 6\n7 8 9 10 = 11\n"
                 "13 14 15 16 17 12\n19 20 21 22 23 18\n/\n")
        for prices in ("3 0 2 1", "0 0 0 0", "100000000000000000000 0 1 0"):
            with self.subTest(prices=prices):
                result = self.process(board + f"COST\n{prices} /\n", 1, constructive=True)
                self.assertEqual((result.result, result.P), ("собрано конструктивно", 23))
                completed = parse_text(result.text)
                checked = check_order(completed)
                self.assertEqual(checked.code, 0)
                self.assertEqual(checked.final, list(range(1, 24)) + [0])
                self.assertEqual((result.cost, result.F), (checked.cost, checked.F))

    def test_constructive_mode_checks_reachability_and_respects_supplied_order(self):
        unsolvable = self.process("DATA\nSIZE 2 2\n2 1\n3 =\n/\n", constructive=True)
        self.assertEqual(unsolvable.result, "нет решения")
        board = "DATA\nSIZE 2 3\n1 2 3\n4 = 5\n/\nORDER\n5 L\n/\n"
        with patch("pyatnashki.pipeline.solve_constructive", side_effect=AssertionError):
            self.assertEqual(self.process(board, constructive=True).result, "ORDER корректен")

    def test_constructive_compare_preserves_rectangular_goal_and_cost(self):
        rows, cols = 17, 19
        board = list(range(1, rows * cols)) + [0]
        blank = len(board) - 1
        for offset in (-1, -cols, -1, -cols, 1, -cols, -1, -cols, 1, 1, cols, -1):
            source = blank + offset
            board[blank], board[source] = board[source], board[blank]
            blank = source
        lines = [" ".join(str(tile) if tile else "=" for tile in board[i:i + cols])
                 for i in range(0, len(board), cols)]
        for prices in ("3 1 2 1 /", "0 0 2 1 /", f"{10**20} 0 1 0 /"):
            with self.subTest(prices=prices):
                text = "\n".join(["DATA", f"SIZE {rows} {cols}", *lines, "/", "COST", prices])
                baseline = self.process(text, 1, constructive=True)
                candidate = self.process(text, 1, constructive=True, compare_strategies=True)
                self.assertEqual(candidate.result, "собрано конструктивно")
                self.assertEqual(candidate.P, rows * cols - 1)
                self.assertLessEqual((candidate.cost, candidate.moves), (baseline.cost, baseline.moves))
                checked = check_order(parse_text(candidate.text))
                self.assertEqual((checked.code, checked.P, checked.cost), (0, candidate.P, candidate.cost))
    def test_three_word_search_keeps_order_and_limit_of_python_search(self):
        from pyatnashki.search_numba import _search_jit

        problem = parse_text(
            "DATA\nSIZE 5 5\n1 2 3 4 =\n6 7 8 9 5\n11 12 18 13 10\n"
            "16 17 24 15 14\n21 22 23 20 19\n/\nCOST\n1 1 3 3 /\n"
        )
        limits = (5, 5000)
        with patch("pyatnashki.search.cost_bound", return_value=1 << 64):
            expected = [solve_optimal(problem, limit) for limit in limits]
        self.assertEqual([result[0] for result in expected], [NODE_LIMIT, SOLVED])

        with patch("pyatnashki.search_numba._search_jit", wraps=_search_jit) as compile_search:
            actual = [solve_optimal(problem, limit) for limit in limits]
        self.assertEqual(compile_search.call_count, len(limits))
        self.assertEqual(actual, expected)

    def test_incumbent_from_result_directory_is_checked_and_used_for_proof(self):
        field = "DATA\nSIZE 4 4\n1 2 3 4\n5 = 7 8\n9 6 10 12\n13 14 11 15\n/\nCOST\n2 1 4 1 /\n"
        order = "ORDER\n6 U\n10 L\n11 U\n15 L\n/\n"
        with TemporaryDirectory() as directory:
            source = Path(directory) / "field.txt"
            source.write_text(field, encoding="utf-8")
            previous = Path(directory) / "field_result.txt"
            previous.write_text(field + order, encoding="utf-8")
            baseline = process_file(source, 1, portfolio=True)
            self.assertEqual(baseline.result, "превышен лимит узлов")
            reused = process_file(source, 1, portfolio=True, incumbent=directory)
            self.assertEqual((reused.result, reused.F, reused.moves), ("решено", 1488, 4))
            previous.write_text(field.replace("2 1 4 1", "3 1 4 1") + order, encoding="utf-8")
            self.assertEqual(process_file(source, 1, portfolio=True, incumbent=directory).text, baseline.text)

    def test_large_cost_on_small_board_preserves_exact_arithmetic(self):
        problem = parse_text(
            "DATA\nSIZE 2 3\n1 2 3\n= 4 5\n/\nCOST\n0 0 100000000000000000000 0 /\n"
        )
        code, problem.order, _ = solve_optimal(problem, 100)
        self.assertEqual(code, SOLVED)
        checked = check_order(problem)
        self.assertEqual(checked.final, [1, 2, 3, 4, 5, 0])
        self.assertEqual(cost_of(problem.cost, checked.counts), 2 * 10**20)

    def test_compiled_search_with_line_conflict_table(self):
        text = ("DATA\nSIZE 4 4\n1 3 = 4\n5 2 12 14\n9 6 15 7\n13 11 8 10\n/\n")
        problem = parse_text(text)
        code, problem.order, _ = solve_optimal(problem, 1000)
        self.assertEqual(code, SOLVED)
        self.assertEqual(len(problem.order), 24)
        checked = check_order(problem)
        self.assertEqual(checked.code, 0)
        self.assertEqual(checked.final, list(range(1, 16)) + [0])

    def test_ida_pdb_finds_an_optimal_path(self):
        from pyatnashki.ida_pdb import search_ida

        problem = parse_text(
            "DATA\nSIZE 4 4\n1 3 = 4\n5 2 12 14\n9 6 15 7\n13 11 8 10\n/\n"
        )
        code, problem.order, _ = search_ida(problem.board, problem.board.index(0), 1000)
        self.assertEqual(code, SOLVED)
        self.assertEqual(len(problem.order), 24)
        checked = check_order(problem)
        self.assertEqual(checked.code, 0)
        self.assertEqual(checked.final, list(range(1, 16)) + [0])

    def test_ida_transposition_collisions_preserve_proof_and_node_limit(self):
        from pyatnashki.ida_pdb import _ida, _prepare_search
        from pyatnashki.model import Problem

        board = [6, 10, 4, 13, 2, 8, 1, 15, 3, 12, 0, 9, 14, 7, 5, 11]
        state, *tables = _prepare_search(board, "6-6-3")
        args = state, board.index(0), *tables
        code, _, _, expanded = _ida(*args, 100, (2, 2))
        self.assertEqual((code, expanded), (NODE_LIMIT, 100))

        code, tiles, directions, _ = _ida(*args, 500_000, (2, 2))
        self.assertEqual((code, len(tiles)), (SOLVED, 52))
        problem = Problem(4, 4, board, [1] * 4, False, list(zip(tiles.tolist(), directions.tolist())))
        checked = check_order(problem)
        self.assertEqual((checked.code, checked.P), (0, 15))

    def test_hard_4x4_uses_ida_with_equal_axis_pair_costs(self):
        from pyatnashki import ida_pdb

        problem = parse_text(
            "DATA\nSIZE 4 4\n6 10 4 13\n2 8 1 15\n3 12 = 9\n14 7 5 11\n/\n"
            "COST\n7 0 4 3 /\n"
        )
        with patch.object(ida_pdb, "search_ida", wraps=ida_pdb.search_ida) as ida:
            code, problem.order, _ = solve_optimal(problem, 500_000)
        ida.assert_called_once()
        self.assertEqual(code, SOLVED)
        self.assertEqual(len(problem.order), 52)
        checked = check_order(problem)
        self.assertEqual(checked.code, 0)
        self.assertEqual(checked.final, list(range(1, 16)) + [0])
        self.assertEqual(cost_of(problem.cost, checked.counts), 186)

    def test_4x4_uses_cost_first_search_when_pair_sums_differ(self):
        problem = parse_text(
            "DATA\nSIZE 4 4\n1 3 = 4\n5 2 12 14\n9 6 15 7\n13 11 8 10\n/\n"
            "COST\n7 0 2 4 /\n"
        )
        with patch("pyatnashki.ida_pdb.search_ida", side_effect=AssertionError):
            code, problem.order, _ = solve_optimal(problem, 1000)
        self.assertEqual((code, len(problem.order)), (SOLVED, 24))
        self.assertEqual(cost_of(problem.cost, check_order(problem).counts), 87)

    def test_walking_distance_finds_weighted_solution_within_node_limit(self):
        text = ("DATA\nSIZE 4 4\n2 6 15 10\n9 4 11 5\n7 14 = 12\n3 1 13 8\n/\n"
                "COST\n0 2 8 5 /\n")
        result = self.process(text, max_nodes=200_000)
        self.assertEqual((result.result, result.moves, result.cost, result.P),
                         ("решено", 50, 177, 15))

    def test_best_effort_returns_valid_solution_and_upper_score_at_limit(self):
        text = ("DATA\nSIZE 4 4\n6 10 4 13\n2 8 1 15\n3 12 = 9\n14 7 5 11\n/\n"
                "COST\n7 0 2 4 /\n")
        self.assertEqual(self.process(text, max_nodes=50_000).result, "превышен лимит узлов")
        limited = self.process(text, max_nodes=50_000, best_effort=True)
        self.assertEqual(limited.result, "найдено при лимите поиска")
        checked = check_order(parse_text(limited.text))
        self.assertEqual((checked.code, checked.P, checked.F), (0, 15, limited.F))
        self.assertGreaterEqual(limited.F, 1304)
        exact = self.process(text, max_nodes=500_000, best_effort=True)
        self.assertEqual((exact.result, exact.cost, exact.moves, exact.F), ("решено", 169, 52, 1331))
        upper = int(limited.detail.split("верхняя оценка F = ", 1)[1].split(",", 1)[0])
        self.assertLessEqual(limited.F, exact.F)
        self.assertGreaterEqual(upper, exact.F)
        self.assertIn(f"разрыв до максимума не более {upper - limited.F}", limited.text)

    def test_compact_storage_preserves_labels_when_it_grows(self):
        from pyatnashki.search_numba import search_bounded_4x4

        problem = parse_text("DATA\nSIZE 4 4\n6 10 4 13\n2 8 1 15\n3 12 = 9\n14 7 5 11\n/\nCOST\n7 0 2 4 /\n")
        args = problem.board, tuple(problem.cost), 50_000
        self.assertEqual(search_bounded_4x4(*args), search_bounded_4x4(*args, compact=False))

    def test_generated_order_optimization_erases_cycles_and_keeps_input_order(self):
        from pyatnashki.order_optimize import optimize_order

        text = "DATA\nSIZE 2 3\n1 2 3\n4 5 =\n/\nCOST\n1 9 3 5 /\nORDER\n5 R\n5 L\n/\n"
        problem = parse_text(text)
        self.assertEqual(optimize_order(problem.board, 2, 3, problem.cost, problem.order), [])
        checked = self.process(text, perimeter=True)
        self.assertEqual((checked.result, checked.moves, checked.cost, checked.F), ("ORDER корректен", 2, 8, 492))

    def test_generated_order_optimization_increases_score_at_search_limit(self):
        text = ("DATA\nSIZE 4 4\n1 15 14 8\n10 4 3 2\n6 7 12 5\n11 13 = 9\n/\n"
                "COST\n0 0 7 9 /\n")
        result = self.process(text, max_nodes=15_000, perimeter=True)
        self.assertEqual(result.result, "найдено при лимите поиска")
        self.assertGreaterEqual(result.F, 1253)
        self.assertEqual(check_order(parse_text(result.text)).code, 0)

    def test_large_order_window_improves_weighted_path_at_search_limit(self):
        text = ("DATA\nSIZE 4 4\n3 11 4 8\n2 9 13 12\n5 = 7 14\n15 10 1 6\n/\n"
                "COST\n1 1 1 2 /\n")
        result = self.process(text, max_nodes=15_000, perimeter=True)
        self.assertEqual(result.result, "найдено при лимите поиска")
        self.assertGreaterEqual(result.F, 1439)
        self.assertEqual(check_order(parse_text(result.text)).code, 0)

    def test_weighted_pdb_proves_minimum_cost_and_steps_at_same_limit(self):
        text = ("DATA\nSIZE 4 4\n= 6 10 5\n15 11 8 4\n9 12 1 3\n14 2 7 13\n/\n"
                "COST\n1 1 1 2 /\n")
        limited = self.process(text, max_nodes=500_000, perimeter=True)
        self.assertEqual(limited.result, "найдено при лимите поиска")
        result = self.process(text, max_nodes=500_000, perimeter=True, weighted_pdb=True)
        self.assertEqual((result.result, result.cost, result.moves, result.F), ("решено", 64, 54, 1436))
        self.assertGreater(result.F, limited.F)
        self.assertEqual(check_order(parse_text(result.text)).code, 0)

    def test_combined_walking_and_pdb_improves_weighted_solution_at_same_limit(self):
        from pyatnashki.ida_pdb import _prepare

        text = ("DATA\nSIZE 4 4\n3 9 10 11\n4 8 13 5\n14 = 7 15\n12 2 6 1\n/\n"
                "COST\n0 10 0 15 /\n")
        options = dict(max_nodes=500_000, perimeter=True, weighted_pdb=True)
        with patch("pyatnashki.ida_pdb.cached_unit_pdb", return_value=None):
            baseline = self.process(text, **options)
        _prepare()
        result = self.process(text, **options)
        self.assertEqual(baseline.result, "найдено при лимите поиска")
        self.assertEqual((result.result, result.F, result.moves), ("решено", 1150, 59))
        self.assertGreater(result.F, baseline.F)
        self.assertEqual(check_order(parse_text(result.text)).code, 0)

    def test_easy_weighted_field_proves_optimum_before_building_tables(self):
        text = ("DATA\nSIZE 4 4\n1 2 4 8\n10 = 6 3\n5 9 7 12\n13 14 11 15\n/\n"
                "COST\n1 1 3 3 /\n")
        with (patch("pyatnashki.search_numba.build_perimeter", side_effect=AssertionError),
              patch("pyatnashki.weighted_pdb.prepare_weighted_pdb", side_effect=AssertionError),
              patch("pyatnashki.parberry.weighted_parberry", side_effect=AssertionError)):
            result = self.process(text, max_nodes=100_000, perimeter=True, weighted_pdb=True, parberry=True)

        self.assertEqual((result.result, result.F, result.moves), ("решено", 1476, 12))
        checked = check_order(parse_text(result.text))
        self.assertEqual((checked.code, checked.P, checked.cost), (0, 15, 24))

    def test_parberry_returns_valid_weighted_route_after_node_limit(self):
        text = ("DATA\nSIZE 4 4\n= 2 3 6\n5 7 10 8\n4 12 1 15\n13 11 14 9\n/\n"
                "COST\n9 1 2 4 /\n")
        options = dict(max_nodes=2500, perimeter=True, weighted_pdb=True)
        self.assertEqual(self.process(text, **options).result, "превышен лимит узлов")
        result = self.process(text, **options, parberry=True)
        self.assertEqual(result.result, "найдено при лимите поиска")
        self.assertEqual((result.F, result.moves, result.cost), (1263, 58, 237))
        checked = check_order(parse_text(result.text))
        self.assertEqual((checked.code, checked.P, checked.F), (0, 15, result.F))

    def test_weighted_pdb_reuses_frontier_to_improve_score_at_limit(self):
        text = ("DATA\nSIZE 4 4\n13 7 6 =\n9 14 11 10\n2 4 3 5\n15 8 12 1\n/\n"
                "COST\n8 0 0 6 /\n")
        baseline = self.process(text, max_nodes=90_000, perimeter=True, weighted_pdb=True)
        self.assertEqual(baseline.F, 1228)
        result = self.process(text, max_nodes=90_000, portfolio=True)
        self.assertEqual(result.result, "найдено при лимите поиска")
        self.assertGreaterEqual(result.F, 1248)
        checked = check_order(parse_text(result.text))
        self.assertEqual((checked.code, checked.P, checked.F), (0, 15, result.F))

    def test_portfolio_keeps_baseline_when_reweighted_search_finds_worse_path(self):
        text = ("DATA\nSIZE 4 4\n14 13 4 5\n10 = 1 8\n7 6 3 12\n11 15 9 2\n/\n"
                "COST\n1 1 1 2 /\n")
        with patch("pyatnashki.ida_pdb.cached_unit_pdb", return_value=None):
            baseline = self.process(text, max_nodes=100_000, perimeter=True, weighted_pdb=True)
            portfolio = self.process(text, max_nodes=100_000, portfolio=True)
        self.assertEqual((portfolio.F, portfolio.moves), (1436, 52))
        self.assertEqual(portfolio.text, baseline.text)

    def test_full_board_segment_search_improves_generated_order_at_limit(self):
        text = ("DATA\nSIZE 4 4\n13 11 2 10\n9 12 6 7\n5 3 8 =\n4 1 15 14\n/\n"
                "COST\n3 0 13 0 /\n")
        options = dict(max_nodes=160_000, perimeter=True, weighted_pdb=True)
        baseline = self.process(text, **options)
        improved = self.process(text, refine_segments=True, **options)
        self.assertEqual((baseline.F, improved.F, improved.moves), (1207, 1236, 75))
        self.assertEqual(improved.result, "найдено при лимите поиска")
        checked = check_order(parse_text(improved.text))
        self.assertEqual((checked.code, checked.P, checked.F), (0, 15, improved.F))

    def test_segment_combination_can_outperform_the_best_single_replacement(self):
        from pyatnashki.order_segments import _combine_replacements

        moves = list(range(8))
        first = [(0, 4, (8, 3), [10]), (0, 2, (5, 1), [11])]
        extra = [(2, 4, (4, 1), [12])]
        self.assertEqual(_combine_replacements(moves, first, extra), [11, 12, 4, 5, 6, 7])

    def test_weighted_pdb_disk_cache_reuses_frontiers_across_tariffs(self):
        import os

        import numpy as np

        from pyatnashki import weighted_pdb

        for cached in (weighted_pdb._frontiers, weighted_pdb.weighted_tables):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        with TemporaryDirectory() as tmp, patch.dict(os.environ, PYATNASHKI_PDB_CACHE_DIR=tmp):
            first = weighted_pdb.weighted_tables(2, 3)
            second = weighted_pdb.weighted_tables(7, 6)
            path = Path(tmp) / weighted_pdb._CACHE_NAME
            payload = path.read_bytes()
            self.assertFalse(np.array_equal(first, second))
            self.assertEqual(len(list(Path(tmp).iterdir())), 1)

            weighted_pdb._frontiers.cache_clear()
            weighted_pdb.weighted_tables.cache_clear()
            with patch.object(weighted_pdb, "_build_frontier", side_effect=AssertionError):
                np.testing.assert_array_equal(weighted_pdb.weighted_tables(7, 6), second)
            self.assertEqual(path.read_bytes(), payload)

            path.write_bytes(payload[:-1])
            weighted_pdb._frontiers.cache_clear()
            weighted_pdb.weighted_tables.cache_clear()
            self.assertIsNone(weighted_pdb._load_frontiers(path))
            np.testing.assert_array_equal(weighted_pdb.weighted_tables(2, 3), first)
            self.assertEqual(path.read_bytes(), payload)

    def test_beam_improves_the_score_and_preserves_the_proven_optimum(self):
        from pyatnashki.search_numba import search_bounded_4x4
        from pyatnashki.validator import validate_order

        text = ("DATA\nSIZE 4 4\n2 6 15 10\n9 4 11 5\n7 14 = 12\n3 1 13 8\n/\n"
                "COST\n0 2 8 5 /\n")
        problem = parse_text(text)
        args = problem.board, tuple(problem.cost), 50_000
        code, old_moves, _, _ = search_bounded_4x4(*args, use_perimeter=True, use_beam=False)
        self.assertEqual(code, NODE_LIMIT)
        limited = self.process(text, max_nodes=50_000, perimeter=True)
        self.assertEqual(limited.result, "найдено при лимите поиска")
        self.assertGreater(limited.F, validate_order(problem, old_moves).F)
        self.assertGreaterEqual(limited.F, 1321)
        self.assertEqual(check_order(parse_text(limited.text)).code, 0)
        exact = self.process(text, max_nodes=500_000, perimeter=True)
        self.assertEqual((exact.result, exact.moves, exact.F), ("решено", 50, 1323))

    def test_perimeter_uses_forward_tariffs_in_reverse_search(self):
        text = ("DATA\nSIZE 4 4\n1 2 3 4\n5 6 7 8\n9 10 = 11\n13 14 15 12\n/\n"
                "COST\n7 1 2 8 /\n")
        result = self.process(text, max_nodes=5000, perimeter=True)
        self.assertEqual((result.result, result.cost, result.moves, result.F), ("решено", 9, 2, 1491))
        self.assertEqual(result.detail, "раскрыто узлов 0")
        self.assertEqual(check_order(parse_text(result.text)).code, 0)

    def test_perimeter_reuses_tables_for_four_tariff_and_size_pairs(self):
        from pyatnashki.perimeter import build_perimeter

        build_perimeter.cache_clear()
        self.addCleanup(build_perimeter.cache_clear)
        first = (1, 2, 3, 4)
        second = (4, 3, 2, 1)
        keys = [(first, 32), (second, 32), (first, 64), (second, 64)]
        tables = [build_perimeter(costs, size) for costs, size in keys]
        for (costs, size), table in zip(keys, tables):
            self.assertIs(build_perimeter(costs, size), table)
            self.assertEqual(len(table), size)
        self.assertEqual(build_perimeter.cache_info().misses, 4)

    def test_perimeter_rescales_proportional_tariffs_with_exact_labels(self):
        import numpy as np

        from pyatnashki.perimeter import _build_perimeter, build_perimeter
        from pyatnashki.search_numba import _perimeter_arrays

        build_perimeter.cache_clear()
        self.addCleanup(build_perimeter.cache_clear)
        limit = 512
        first = (0, 6, 15, 3)
        second = (0, 4, 10, 2)
        expected = _perimeter_arrays(_build_perimeter(second, limit))
        original = build_perimeter(first, limit)
        labels = _perimeter_arrays(original)
        with patch("pyatnashki.perimeter._build_perimeter", side_effect=AssertionError):
            actual = _perimeter_arrays(build_perimeter(second, limit))
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)
        for got, want in zip(_perimeter_arrays(original), labels):
            np.testing.assert_array_equal(got, want)

    def test_perimeter_improves_score_under_the_same_limit(self):
        text = ("DATA\nSIZE 4 4\n13 15 12 14\n7 10 = 9\n4 8 5 6\n11 2 1 3\n/\n"
                "COST\n0 2 8 5 /\n")
        original = self.process(text, max_nodes=500_000, best_effort=True)
        result = self.process(text, max_nodes=500_000, perimeter=True)
        self.assertGreater(result.F, original.F)
        self.assertGreaterEqual(result.F, 1277)
        self.assertEqual(check_order(parse_text(result.text)).code, 0)

    def test_free_axis_can_prove_the_score_before_the_minimum_moves(self):
        text = ("DATA\nSIZE 4 4\n2 6 9 8\n3 14 = 5\n12 4 10 1\n7 11 15 13\n/\n"
                "COST\n5 5 0 0 /\n")
        limited = self.process(text, max_nodes=500_000, best_effort=True)
        self.assertEqual((limited.result, limited.cost, limited.F), ("найдено при лимите поиска", 110, 1390))
        self.assertIn("максимум F доказан", limited.detail)
        self.assertEqual(check_order(parse_text(limited.text)).code, 0)
        exact = self.process(text, max_nodes=2_000_000, best_effort=True)
        self.assertEqual((exact.result, exact.moves, exact.F), ("решено", 59, limited.F))

    def test_portfolio_minimizes_moves_at_proven_free_axis_cost(self):
        cases = (
            ("5 11 15 12\n13 6 7 10\n1 8 9 4\n14 = 3 2", "5 5 0 0", 500_000, 1360, 54),
            ("10 1 13 4\n11 6 8 3\n7 5 = 12\n14 15 2 9", "0 0 5 1", 140_000, 1435, 46),
        )
        for board, costs, limit, score, length in cases:
            with self.subTest(costs=costs), patch("pyatnashki.free_axis.cached_unit_pdb", return_value=None):
                text = f"DATA\nSIZE 4 4\n{board}\n/\nCOST\n{costs} /\n"
                base = self.process(text, max_nodes=limit, weighted_pdb=True, perimeter=True)
                self.assertIn("максимум F доказан", base.detail)
                solved = self.process(text, max_nodes=limit, portfolio=True)
                self.assertEqual((solved.result, solved.moves, solved.F), ("решено", length, score))
                self.assertEqual(solved.F, base.F)
                self.assertLess(solved.moves, base.moves)
                checked = check_order(parse_text(solved.text))
                self.assertEqual((checked.code, checked.P, checked.F), (0, 15, score))

    def test_portfolio_proves_a_higher_score_using_reflected_pdb(self):
        from pyatnashki.ida_pdb import _prepare

        _prepare()
        text = ("DATA\nSIZE 4 4\n1 = 2 6\n5 9 13 4\n10 14 7 3\n11 12 15 8\n/\n"
                "COST\n1 1 3 3 /\n")
        base = self.process(text, max_nodes=45_000, weighted_pdb=True, perimeter=True)
        result = self.process(text, max_nodes=45_000, portfolio=True)
        self.assertGreater(result.F, base.F)
        self.assertEqual((result.result, result.F, result.moves), ("решено", 1423, 41))
        self.assertEqual(check_order(parse_text(result.text)).F, result.F)

    def test_weighted_ida_improves_score_after_portfolio_limit(self):
        from pyatnashki.ida_pdb import _prepare

        _prepare()
        text = ("DATA\nSIZE 4 4\n10 14 8 12\n2 11 1 13\n4 7 9 3\n6 15 = 5\n/\n"
                "COST\n0 10 0 15 /\n")
        baseline = self.process(text, max_nodes=15_000, portfolio=True)
        result = self.process(text, max_nodes=15_000, weighted_ida=True)
        self.assertEqual(baseline.result, "найдено при лимите поиска")
        self.assertGreater(result.F, baseline.F)
        self.assertEqual((result.result, result.F, result.moves), ("решено", 1165, 55))
        checked = check_order(parse_text(result.text))
        self.assertEqual((checked.code, checked.P, checked.F), (0, 15, 1165))

    def test_weighted_ida_resumes_astar_frontier_at_small_budget(self):
        from pyatnashki.ida_pdb import _prepare

        _prepare()
        text = ("DATA\nSIZE 4 4\n2 6 3 8\n13 5 7 11\n9 = 1 4\n10 14 12 15\n/\n"
                "COST\n7 1 3 7 /\n")
        baseline = self.process(text, max_nodes=750, portfolio=True)
        result = self.process(text, max_nodes=750, weighted_ida=True)
        self.assertEqual(baseline.result, "превышен лимит узлов")
        self.assertEqual((result.result, result.F, result.moves), ("решено", 1335, 37))
        checked = check_order(parse_text(result.text))
        self.assertEqual((checked.code, checked.P, checked.F), (0, 15, 1335))

    def test_weighted_ida_reuses_completed_cost_subtrees(self):
        from pyatnashki.ida_pdb import _prepare
        from pyatnashki.solver import solve_best_effort
        from pyatnashki.validator import validate_order
        from pyatnashki.weighted_ida import search_weighted_ida

        _prepare()
        problem = parse_text("DATA\nSIZE 4 4\n10 = 3 15\n9 7 6 12\n1 13 2 11\n8 4 5 14\n/\nCOST\n7 1 3 7 /\n")
        status, seed, _, lower = solve_best_effort(problem, 10_000, portfolio=True)
        self.assertEqual(status, NODE_LIMIT)
        args = (problem.board, tuple(problem.cost), 10_000, seed, lower)
        self.assertEqual(search_weighted_ida(*args, use_proofs=False)[0], NODE_LIMIT)
        code, moves, _, cost = search_weighted_ida(*args)
        score = validate_order(problem, moves)
        self.assertEqual((code, len(moves), cost), (SOLVED, 51, 233))
        self.assertEqual((score.code, score.P, score.F), (0, 15, 1267))

    def test_fixed_cost_proof_shortens_a_route_on_two_paid_axes(self):
        from pyatnashki.search_numba import prove_weighted_steps
        from pyatnashki.validator import validate_order

        text = ("DATA\nSIZE 4 4\n= 6 4 8\n5 3 11 7\n2 1 12 15\n9 13 10 14\n/\nCOST\n1 1 2 2 /\n"
                "ORDER\n5 U\n2 U\n9 U\n13 L\n10 L\n14 L\n15 D\n12 R\n11 D\n7 L\n8 D\n4 R\n"
                "6 R\n3 U\n1 U\n10 U\n14 L\n11 D\n7 D\n6 D\n3 R\n1 U\n2 R\n5 D\n1 L\n"
                "2 U\n6 L\n7 U\n11 U\n15 L\n/\n")
        problem = parse_text(text)
        self.assertEqual((len(problem.order), check_order(problem).cost), (30, 43))
        code, path, _, cost = prove_weighted_steps(problem.board, tuple(problem.cost), 4096, problem.order, 43)
        self.assertEqual((code, len(path), cost), (SOLVED, 28, 43))
        checked = validate_order(problem, path)
        self.assertEqual((checked.code, checked.P, checked.cost), (0, 15, 43))

    def test_batch_3x3_reuses_policy_for_proportional_costs(self):
        from pyatnashki.batch_3x3 import _policy

        _policy.cache_clear()
        self.addCleanup(_policy.cache_clear)
        for costs in ("2 1 1 1", "8 1 4 2"):
            text = f"DATA\nSIZE 3 3\n1 8 2\n= 6 3\n4 7 5\n/\nCOST\n{costs} /\n"
            result = self.process(text, max_nodes=181_440, batch_3x3=True)
            base = self.process(text, max_nodes=181_440)
            self.assertEqual((result.result, result.F, result.moves), ("решено", base.F, base.moves))
            checked = check_order(parse_text(result.text))
            self.assertEqual((checked.code, checked.P, checked.F), (0, 8, base.F))
        self.assertEqual(_policy.cache_info().misses, 1)
        with patch("pyatnashki.batch_3x3._policy", side_effect=AssertionError):
            self.assertEqual(self.process(text, max_nodes=1, batch_3x3=True).result, "превышен лимит узлов")

    def test_parallel_ida_keeps_optimal_length_and_node_limit(self):
        from numba import config, get_num_threads
        from pyatnashki.ida_parallel import search_parallel

        if config.NUMBA_NUM_THREADS < 2:
            self.skipTest("Для проверки нужны два потока Numba")
        problem = parse_text(
            "DATA\nSIZE 4 4\n6 10 4 13\n2 8 1 15\n3 12 = 9\n14 7 5 11\n/\n"
        )
        threads_before = get_num_threads()
        blank = problem.board.index(0)
        code, _, expanded = search_parallel(problem.board, blank, 100, 2)
        self.assertEqual(code, NODE_LIMIT)
        self.assertLessEqual(expanded, 100)
        code, problem.order, _ = solve_optimal(problem, 500_000, ida_workers=2)
        self.assertEqual((code, len(problem.order)), (SOLVED, 52))
        checked = check_order(problem)
        self.assertEqual(checked.code, 0)
        self.assertEqual(checked.final, list(range(1, 16)) + [0])
        self.assertEqual(get_num_threads(), threads_before)

    def test_parallel_ida_resumes_subtrees_with_remaining_budget(self):
        from numba import config
        from pyatnashki.ida_parallel import search_parallel

        if config.NUMBA_NUM_THREADS < 4:
            self.skipTest("Для проверки нужны четыре потока Numba")
        problem = parse_text("DATA\nSIZE 4 4\n14 5 1 3\n9 7 8 =\n6 10 4 13\n2 11 15 12\n/\n")
        budget = 20_618
        code, problem.order, expanded = search_parallel(problem.board, problem.board.index(0), budget, 4)
        self.assertEqual((code, len(problem.order)), (SOLVED, 44))
        self.assertLessEqual(expanded, budget)
        self.assertEqual(check_order(problem).final, list(range(1, 16)) + [0])

    def test_pdb_disk_cache_detects_truncation_and_corruption(self):
        import numpy as np
        from pyatnashki.pdb_cache import PDBCacheError, read_mapped_table, read_table, write_table

        table = np.array([0, 2, 255, 4], dtype=np.uint8)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache" / "table.bin"
            write_table(path, table)
            self.assertEqual(read_table(path, table.size).tolist(), table.tolist())
            self.assertEqual(read_mapped_table(path, table.size).tolist(), table.tolist())
            intact = path.read_bytes()
            path.write_bytes(intact[:-1])
            self.assertIsNone(read_table(path, table.size))
            with self.assertRaises(PDBCacheError):
                read_mapped_table(path, table.size)
            path.write_bytes(intact[:-1] + b"\x05")
            self.assertIsNone(read_table(path, table.size))
            with self.assertRaisesRegex(PDBCacheError, "tools.build_pdb78"):
                read_mapped_table(path, table.size)

    def test_pdb78_is_loaded_only_on_ida_search(self):
        from pyatnashki.pdb_cache import PDBCacheError

        problem = parse_text(
            "DATA\nSIZE 4 4\n6 10 4 13\n2 8 1 15\n3 12 = 9\n14 7 5 11\n/\n"
        )
        with patch("pyatnashki.ida_pdb._prepare_78", side_effect=PDBCacheError("PDB 7–8 отсутствует")) as prepare:
            self.assertEqual(solve_optimal(problem, 100, pdb="7-8")[0], NODE_LIMIT)
            prepare.assert_not_called()
            with self.assertRaisesRegex(PDBCacheError, "PDB 7–8"):
                solve_optimal(problem, 500_000, pdb="7-8")
            prepare.assert_called_once()

    def test_validator_scores_legal_prefix_without_mutating_input(self):
        from pyatnashki.validator import validate_order

        problem = parse_text("DATA\nSIZE 2 2\n1 2\n= 3\n/\nCOST\n1 1 2 3 /\nORDER\n3 L\n3 R\n2 D\n/\n")
        start = problem.board.copy()
        result = validate_order(problem)
        self.assertEqual(problem.board, start)
        self.assertEqual((result.code, result.bad_move), (3, 2))
        self.assertEqual((result.cost, result.P, result.F), (5, 2, 195))
        self.assertEqual(result.final, start)
        self.assertEqual(result.counts, [0, 0, 1, 1])

    def test_generated_order_is_validated_before_writing(self):
        text = "DATA\nSIZE 2 2\n1 2\n= 3\n/\nCOST\n1 1 150 1 /\n"
        result = self.process(text)
        self.assertEqual((result.result, result.cost, result.F), ("решено", 150, 150))
        self.assertIn("стоимость 150, P = 3, F = 150", result.text)
        for moves in ([], [(3, 3)]):
            with self.subTest(moves=moves), patch("pyatnashki.pipeline.solve_optimal",
                                                 return_value=(SOLVED, moves, 1)):
                rejected = self.process(text)
                self.assertEqual(rejected.result, "ошибка проверки решения")
                self.assertIn("Ошибка проверки сгенерированного решения", rejected.text)

    def test_validator_accepts_empty_order_on_solved_field(self):
        from pyatnashki.validator import validate_order

        problem = parse_text("DATA\nSIZE 2 2\n1 2\n3 =\n/\nORDER\n/\n")
        result = validate_order(problem)
        self.assertEqual((result.code, result.cost, result.P, result.F), (0, 0, 3, 300))

    def test_validator_rejects_horizontal_wrap_and_unknown_direction(self):
        from pyatnashki.validator import validate_order

        problem = parse_text("DATA\nSIZE 2 2\n1 2\n= 3\n/\n")
        self.assertEqual(validate_order(problem, [(2, 3)]).code, 2)
        self.assertEqual(validate_order(problem, [(3, -1)]).code, 4)
