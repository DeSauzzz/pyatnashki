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
