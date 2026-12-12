from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

from pyatnashki.batch import run_batch
from pyatnashki.deadline import run_timed
from pyatnashki.model import TestResult
from pyatnashki.parsing import parse_file
from pyatnashki.report import write_text
from pyatnashki.validator import validate_order


class DeadlineTests(TestCase):
    def test_atomic_write_preserves_previous_report_on_failure(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "test_result.txt"
            write_text(out, "complete")
            with patch("pyatnashki.report.os.replace", side_effect=OSError), self.assertRaises(OSError):
                write_text(out, "new")
            self.assertEqual(out.read_text(), "complete")
            self.assertEqual(list(Path(temp).iterdir()), [out])

    def test_interruption_keeps_valid_candidate_for_current_file(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input.txt"
            out = root / "results"
            source.write_text("DATA\nSIZE 4 4\n1 2 3 4\n5 6 7 8\n9 10 11 12\n13 = 14 15\n/\nCOST\n4 4 2 2 /\n")

            def interrupted(problem, limit, *, progress, **options):
                progress([(15, 2)], 1, 0)
                progress([(14, 2), (15, 2)], 2, 0)
                raise KeyboardInterrupt

            with patch("pyatnashki.pipeline.solve_best_effort", side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
                run_batch([str(source)], out, 50_000, {"incumbent": None, "portfolio": True})
            solved = parse_file(out / "input_result.txt")
            score = validate_order(solved)
            self.assertEqual((score.code, score.P, score.F), (0, 15, 1496))
            self.assertIn("найдено во время поиска", (out / "summary.txt").read_text())

    def test_dataset_checks_each_file_before_expensive_retries(self):
        with TemporaryDirectory() as temp:
            calls = []

            def attempt(path, limit, **options):
                calls.append((path, limit))
                result = "превышен лимит узлов" if limit == 8192 else "нет решения"
                return TestResult(path, "решение", result, text=f"{result}\n")

            with patch("pyatnashki.batch.process_file", side_effect=attempt):
                self.assertTrue(run_batch(["a.txt", "b.txt"], temp, 12_000, {"incumbent": None}, monotonic() + 30))
            self.assertEqual(calls[:2], [("a.txt", 8192), ("b.txt", 8192)])
            self.assertCountEqual(calls[2:], [("a.txt", 12_000), ("b.txt", 12_000)])

    def test_retry_budget_threshold_puts_cheaper_pending_attempts_first(self):
        with TemporaryDirectory() as temp:
            calls = []

            def attempt(path, limit, **options):
                calls.append((path, limit))
                if path == "a.txt" and limit <= 32_768:
                    return TestResult(path, "решение", "превышен лимит узлов")
                if path == "b.txt" and limit == 8_192:
                    return TestResult(path, "решение", "найдено при лимите поиска", moves=12, F=100,
                                      upper_f=102)
                return TestResult(path, "решение", "решено", moves=10, F=102, upper_f=102)

            with patch("pyatnashki.batch.process_file", side_effect=attempt):
                self.assertTrue(run_batch(["a.txt", "b.txt"], temp, 131_072, {"incumbent": None},
                                          monotonic() + 30, prioritize_nodes=32_768))
            self.assertEqual(calls, [
                ("a.txt", 8_192), ("b.txt", 8_192), ("a.txt", 32_768), ("b.txt", 32_768), ("a.txt", 131_072),
            ])

    def test_deadline_stops_busy_worker_and_keeps_written_file(self):
        script = """
import ctypes
import os
import sys
import time
from pathlib import Path
Path(sys.argv[2]).write_text("started")
if os.name == "posix":
    ctypes.PyDLL(None).sleep(30)
else:
    time.sleep(30)
"""
        with TemporaryDirectory() as temp, patch("pyatnashki.deadline._WORKER", script):
            marker = Path(temp) / "complete.txt"
            started = monotonic()
            self.assertEqual(run_timed([str(marker)], started + 1.0), 124)
            self.assertLess(monotonic() - started, 3.0)
            self.assertEqual(marker.read_text(), "started")
