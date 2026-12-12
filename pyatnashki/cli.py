"""Командная строка: обработка файла или папки с тестами."""
import argparse
import os
import sys
from math import isfinite
from time import monotonic
from pathlib import Path

from .config import DEFAULT_MAX_NODES, DEFAULT_PDB, PDB_CHOICES
from .native_search import NativeSearchError, native_backend
from .pdb_cache import PDBCacheError
from .batch import run_batch


def collect_inputs(path):
    if os.path.isdir(path):
        files = sorted(os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(".txt"))
        default_out = os.path.join(os.path.dirname(os.path.abspath(path.rstrip("/\\"))), "results")
    else:
        files = [path]
        default_out = os.path.join(os.path.dirname(os.path.abspath(path)), "results")
    return files, default_out


def main(argv=None, *, deadline=None):
    started = monotonic()
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="pyatnashki", description="Пятнашки N x M: точное решение")
    ap.add_argument("input", help="файл теста или папка с тестами (*.txt)")
    ap.add_argument("-o", "--outdir", help="папка результатов (по умолчанию results рядом с входом)")
    ap.add_argument("--max-nodes", type=int, default=DEFAULT_MAX_NODES)
    ap.add_argument("--time-limit", type=float,
                    help="общий лимит времени в секундах для обработки файла или каталога")
    ap.add_argument("--prioritize-nodes", type=int,
                    help="при дедлайне дать приоритет повторным попыткам с лимитом до N узлов", metavar="N")
    ap.add_argument("--best-effort", action="store_true",
                    help="сохранить допустимое решение при лимите поиска на 4 × 4 с разными тарифами по осям")
    ap.add_argument("--perimeter", action="store_true",
                    help="включить best-effort с таблицей точных путей от цели на взвешенном поле 4 × 4")
    ap.add_argument("--weighted-pdb", action="store_true",
                    help="включить best-effort с дополнительной PDB 4–4–4–3 на взвешенном поле 4 × 4")
    ap.add_argument("--portfolio", action="store_true",
                    help="сравнить варианты поиска на взвешенном поле 4 × 4 и доказать минимум ходов при возможности")
    ap.add_argument("--weighted-ida", action="store_true",
                    help="после лимита портфеля уточнить решение взвешенного поля 4 × 4 с помощью IDA*")
    ap.add_argument("--refine-segments", action="store_true",
                    help="после исчерпания лимита попробовать удешевить участки найденного пути на поле 4 × 4")
    ap.add_argument("--parberry", action="store_true",
                    help="после исчерпания лимита сравнить найденный ORDER со сборкой Парберри на взвешенном поле 4 × 4")
    ap.add_argument("--incumbent", type=Path, help="файл с прежним ORDER или каталог прежних результатов для 4 × 4")
    ap.add_argument("--batch-3x3", action="store_true",
                    help="переиспользовать точные обратные таблицы для больших серий полей 3 × 3")
    ap.add_argument("--native", action="store_true",
                    help="использовать C++ для взвешенного A* и последовательного IDA* 6–6–3 на поле 4 × 4")
    ap.add_argument("--native-weighted-ida", action="store_true",
                    help="включить взвешенный IDA* на C++ с --native")
    ap.add_argument("--native-progress", action="store_true",
                    help="с --native сохранять улучшенные маршруты внутри прохода C++ A*")
    ap.add_argument("--file-workers", type=int, default=1,
                    help="число процессов для решения разных входных файлов")
    ap.add_argument("--ida-workers", type=int, default=1,
                    help="число потоков IDA* для сложных полей 4 × 4 (по умолчанию 1)")
    ap.add_argument("--pdb", choices=PDB_CHOICES, default=DEFAULT_PDB,
                    help="разбиение фишек для IDA* (по умолчанию 6-6-3)")
    args = ap.parse_args(argv)
    if args.time_limit is not None:
        if not isfinite(args.time_limit) or args.time_limit <= 0:
            ap.error("--time-limit должен быть положительным числом секунд")
        if args.max_nodes < 1:
            ap.error("для --time-limit нужен положительный --max-nodes")
    if args.prioritize_nodes is not None and (args.prioritize_nodes < 1 or args.time_limit is None):
        ap.error("--prioritize-nodes требует положительного числа узлов и --time-limit")
    if args.incumbent is not None and not args.incumbent.exists():
        ap.error(f"не найден файл или каталог прежних результатов: {args.incumbent}")
    if args.incumbent is not None and os.path.isdir(args.input) and not args.incumbent.is_dir():
        ap.error("при обработке каталога --incumbent должен указывать на каталог")
    if args.file_workers < 1:
        ap.error("--file-workers должен быть положительным числом")
    if args.native_progress and not args.native:
        ap.error("--native-progress требует --native")
    if args.native_weighted_ida and not args.native:
        ap.error("--native-weighted-ida требует --native")
    if args.ida_workers < 1:
        ap.error("--ida-workers должен быть положительным числом")
    if args.ida_workers > 1:
        from numba import config

        if args.ida_workers > config.NUMBA_NUM_THREADS:
            ap.error(f"--ida-workers не может превышать {config.NUMBA_NUM_THREADS}")

    if args.time_limit is not None and deadline is None and args.file_workers == 1:
        from .deadline import run_timed

        status = run_timed(argv, started + args.time_limit)
        if status == 124:
            ap.exit(status, "Достигнут общий лимит времени. Записанные результаты сохранены.\n")
        if status:
            ap.exit(status if status > 0 else 128 - status)
        return
    if args.time_limit is not None and deadline is None:
        deadline = started + args.time_limit
    try:
        with native_backend(args.native and args.file_workers == 1, live_progress=args.native_progress,
                            weighted_ida=args.native_weighted_ida):
            _run(args, deadline)
    except (PDBCacheError, NativeSearchError) as error:
        ap.exit(2, f"{ap.prog}: {error}\n")


def _run(args, deadline):
    files, default_out = collect_inputs(args.input)
    options = dict(ida_workers=args.ida_workers, pdb=args.pdb, best_effort=args.best_effort,
                   perimeter=args.perimeter, weighted_pdb=args.weighted_pdb, portfolio=args.portfolio,
                   refine_segments=args.refine_segments, parberry=args.parberry, incumbent=args.incumbent,
                   batch_3x3=args.batch_3x3, weighted_ida=args.weighted_ida or args.native_weighted_ida)
    if not run_batch(files, args.outdir or default_out, args.max_nodes, options, deadline,
                     workers=args.file_workers, native=args.native, prioritize_nodes=args.prioritize_nodes,
                     native_progress=args.native_progress, native_weighted_ida=args.native_weighted_ida):
        if args.file_workers > 1 and deadline is not None:
            print("Достигнут общий лимит времени. Записанные результаты сохранены.", file=sys.stderr)
        raise SystemExit(124)
