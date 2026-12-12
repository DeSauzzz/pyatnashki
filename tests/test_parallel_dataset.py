from multiprocessing import active_children, get_all_start_methods, get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from pyatnashki.batch import run_batch
from pyatnashki.model import TestResult
from pyatnashki.pdb_cache import read_table, write_table


class ParallelDatasetTests(TestCase):
    def test_workers_process_files_and_write_one_summary(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "fields"
            inputs.mkdir()
            files = [inputs / f"{i}.txt" for i in range(4)]
            contents = "DATA\nSIZE 2 2\n1 2\n3 =\n/\n"
            for path in files:
                path.write_text(contents)
            out = root / "out"
            self.assertTrue(run_batch([str(f) for f in files], out, 100, {"incumbent": None}, workers=2))
            self.assertEqual(len(list(out.glob("*_result.txt"))), 4)
            self.assertIn("решено: 4", (out / "summary.txt").read_text())
            self.assertTrue(all(f.read_text() == contents for f in files))

    @skipUnless("fork" in get_all_start_methods(), "Для подмены вычисления в дочернем процессе нужен fork")
    def test_parallel_deadline_stops_busy_worker_and_preserves_results(self):
        children = {p.pid for p in active_children()}
        with TemporaryDirectory() as temp:
            def attempt(path, limit, **options):
                if path == "b.txt":
                    sleep(30)
                return TestResult(path, "решение", "нет решения", text="Решение не существует\n")

            started = monotonic()
            context = get_context("fork")
            with patch("pyatnashki.batch_workers.multiprocessing.get_context", return_value=context):
                with patch("pyatnashki.batch_workers.process_file", side_effect=attempt):
                    completed = run_batch(["a.txt", "b.txt"], temp, 100, {"incumbent": None},
                                          started + 1, workers=2)
            self.assertFalse(completed)
            self.assertLess(monotonic() - started, 3)
            self.assertTrue((Path(temp) / "a_result.txt").is_file())
            self.assertFalse((Path(temp) / "b_result.txt").is_file())
        self.assertEqual({p.pid for p in active_children()}, children)

    def test_cached_pdb_pages_do_not_write_back(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "pdb.bin"
            data = np.arange(16, dtype=np.uint8)
            write_table(path, data)
            cached = read_table(path, data.size)
            self.assertIsInstance(cached, np.memmap)
            cached[0] = 100
            self.assertEqual(read_table(path, data.size).tolist(), data.tolist())
