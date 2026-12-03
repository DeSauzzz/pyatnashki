"""Командная строка: обработка файла или папки с тестами."""
import argparse
import os
import time

import numpy as np

from .config import DEFAULT_MAX_NODES
from .jit import NUMBA
from .kernels import astar_nb, is_solvable_nb, simulate_nb
from .pipeline import process_file
from .report import write_summary


def warm_up():
    """Компиляция ядра numba на крошечном примере (не учитывается во времени тестов)."""
    t0 = time.perf_counter()
    b = np.array([1, 2, 0, 3], np.int64)
    is_solvable_nb(b, 2, 2)
    simulate_nb(b, 2, 2, np.array([3], np.int64), np.array([2], np.int64))
    astar_nb(b, 2, 2, np.array([1, 1, 1, 1], np.int64), 1000)
    return time.perf_counter() - t0


def collect_inputs(path):
    if os.path.isdir(path):
        files = sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(".txt"))
        default_out = os.path.join(os.path.dirname(os.path.abspath(path.rstrip("/\\"))), "results")
    else:
        files = [path]
        default_out = os.path.join(os.path.dirname(os.path.abspath(path)), "results")
    return files, default_out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pyatnashki", description="Пятнашки N x M: точное решение")
    ap.add_argument("input", help="файл теста или папка с тестами (*.txt)")
    ap.add_argument("-o", "--outdir", help="папка результатов (по умолчанию results рядом с входом)")
    ap.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_NODES)
    args = ap.parse_args(argv)

    files, default_out = collect_inputs(args.input)
    outdir = args.outdir or default_out
    os.makedirs(outdir, exist_ok=True)

    compile_time = warm_up() if NUMBA else 0.0
    results, t_all = [], time.perf_counter()
    for path in files:
        res = process_file(path, args.max_nodes)
        name = os.path.splitext(os.path.basename(path))[0] + "_result.txt"
        with open(os.path.join(outdir, name), "w", encoding="utf-8") as f:
            f.write(res.text)
        results.append(res)
        print(f"{res.test}: {res.result}" + (f" ({res.detail})" if res.detail else ""))
    summary = os.path.join(outdir, "summary.txt")
    write_summary(summary, results, time.perf_counter() - t_all, compile_time)
    print(f"\nИтоговый файл: {summary}")
