"""Командная строка: обработка файла или папки с тестами."""
import argparse
import os
import time

from .config import DEFAULT_MAX_NODES, DEFAULT_PDB, PDB_CHOICES
from .pdb_cache import PDBCacheError
from .pipeline import process_file
from .report import write_summary


def collect_inputs(path):
    if os.path.isdir(path):
        files = sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(".txt"))
        default_out = os.path.join(os.path.dirname(os.path.abspath(path.rstrip("/\\"))), "results")
    else:
        files = [path]
        default_out = os.path.join(os.path.dirname(os.path.abspath(path)), "results")
    return files, default_out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pyatnashki", description="Пятнашки N x M: решение и проверка")
    ap.add_argument("input", help="файл теста или папка с тестами (*.txt)")
    ap.add_argument("-o", "--outdir", help="папка результатов (по умолчанию results рядом с входом)")
    ap.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_NODES)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--best-effort", action="store_true",
                      help="сохранить допустимое решение при лимите поиска на 4 × 4 с разными тарифами по осям")
    mode.add_argument("--constructive", action="store_true",
                      help="собрать поле послойно без доказательства оптимальности")
    mode.add_argument("--constructive-compare", action="store_true",
                      help="на больших полях сравнить два порядка послойной сборки")
    ap.add_argument("--ida-workers", type=int, default=1,
                    help="число потоков IDA* для сложных полей 4 × 4 (по умолчанию 1)")
    ap.add_argument("--pdb", choices=PDB_CHOICES, default=DEFAULT_PDB,
                    help="разбиение фишек для IDA* (по умолчанию 6-6-3)")
    args = ap.parse_args(argv)
    if args.ida_workers < 1:
        ap.error("--ida-workers должен быть положительным числом")
    if args.ida_workers > 1:
        from numba import config

        if args.ida_workers > config.NUMBA_NUM_THREADS:
            ap.error(f"--ida-workers не может превышать {config.NUMBA_NUM_THREADS}")

    files, default_out = collect_inputs(args.input)
    outdir = args.outdir or default_out
    os.makedirs(outdir, exist_ok=True)

    results, t_all = [], time.perf_counter()
    for path in files:
        try:
            res = process_file(path, args.max_nodes, ida_workers=args.ida_workers, pdb=args.pdb,
                               best_effort=args.best_effort,
                               constructive=args.constructive or args.constructive_compare,
                               compare_strategies=args.constructive_compare)
        except PDBCacheError as error:
            ap.exit(2, f"{ap.prog}: {error}\n")
        name = os.path.splitext(os.path.basename(path))[0] + "_result.txt"
        with open(os.path.join(outdir, name), "w", encoding="utf-8") as f:
            f.write(res.text)
        results.append(res)
        print(f"{res.test}: {res.result}" + (f" ({res.detail})" if res.detail else ""))
    summary = os.path.join(outdir, "summary.txt")
    write_summary(summary, results, time.perf_counter() - t_all)
    print(f"\nИтоговый файл: {summary}")
