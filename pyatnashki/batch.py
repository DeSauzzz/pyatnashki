"""Сохранение результатов и распределение лимита по входным файлам."""
from contextlib import closing
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path
from time import monotonic

from .model import TestResult
from .pipeline import process_file
from .report import write_summary, write_text

_FIRST_PASS_NODES = 8_192
_LIMITED = ("превышен лимит узлов", "найдено при лимите поиска", "найдено во время поиска")
_LIVE = "найдено во время поиска"


@dataclass
class Job:
    path: str
    output: Path
    result: TestResult | None = None
    spent: float = 0.0


def _rank(result):
    if not isinstance(result.F, int):
        return (False, 0, 0, False, 0, False)
    upper = result.upper_f if result.upper_f is not None else result.F
    return (True, result.F, -result.moves, result.result == "решено", -upper, result.result != _LIVE)


def _priority(job, previous_time):
    result = job.result
    duration = max(0.001, previous_time)
    if not isinstance(result.F, int):
        return 0, duration
    upper = result.upper_f if result.upper_f is not None else result.F
    gap = min(10**9, max(0, upper - result.F))
    return (1 if gap else 2), -gap / duration


def _serial_attempts(take, options, save):
    while (task := take()) is not None:
        _, job, limit, incumbent, _ = task

        def progress(result):
            save(task, result)

        # Для последовательного режима контрольные точки сохраняются сразу.
        result = process_file(job.path, limit, **dict(options, incumbent=incumbent), progress=progress)
        yield task, result, True


def run_batch(files, outdir, max_nodes, options, deadline=None, *, workers=1, native=False,
              prioritize_nodes=None, native_progress=False, native_weighted_ida=False):
    """При общем дедлайне сначала даёт короткую попытку каждому файлу."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [Job(path, outdir / f"{Path(path).stem}_result.txt") for path in files]
    started = monotonic()
    last_summary = started

    def remaining():
        return deadline is None or monotonic() < deadline

    def summarize():
        nonlocal last_summary
        last_summary = monotonic()
        results = [job.result for job in jobs if job.result is not None]
        write_summary(outdir / "summary.txt", results, last_summary - started)

    pending = []
    first_index = in_flight = 0
    first_limit = min(max_nodes, _FIRST_PASS_NODES) if deadline is not None else max_nodes

    def take():
        nonlocal first_index, in_flight
        if not remaining():
            return None
        if first_index < len(jobs):
            index, limit = first_index, first_limit
            first_index += 1
        elif pending:
            _, _, previous, index = heappop(pending)
            limit = min(max_nodes, 4 * previous)
        else:
            return None
        job = jobs[index]
        incumbent = options["incumbent"]
        if job.result is not None and job.result.mode == "решение" and isinstance(job.result.F, int):
            incumbent = job.output
        in_flight += 1
        return index, job, limit, incumbent, monotonic()

    def save(task, result):
        _, job, _, _, start = task
        if job.result is not None and _rank(result) < _rank(job.result):
            return
        if job.result is not None and _rank(result) == _rank(job.result) and result.result == _LIVE:
            return
        result.time = f"{job.spent + (monotonic() - start):.3f}"
        write_text(job.output, result.text)
        job.result = result
        if deadline is not None and monotonic() - last_summary >= 0.5:
            summarize()

    if deadline is not None:
        summarize()
    if workers > 1:
        from .batch_workers import attempts

        count = min(workers, len(jobs))
        if len({job.output for job in jobs}) != len(jobs):
            count = 1
        source = attempts(take, count, options, native, deadline, native_progress=native_progress,
                          native_weighted_ida=native_weighted_ida)
    else:
        source = _serial_attempts(take, options, save)

    try:
        with closing(source) as events:
            for task, result, done in events:
                save(task, result)
                if not done:
                    continue
                index, job, limit, _, start = task
                in_flight -= 1
                duration = monotonic() - start
                job.spent += duration
                job.result.time = f"{job.spent:.3f}"
                result = job.result
                if limit < max_nodes and result.result in _LIMITED:
                    next_limit = min(max_nodes, 4 * limit)
                    deeper = prioritize_nodes is not None and next_limit > prioritize_nodes
                    heappush(pending, (deeper, _priority(job, duration), limit, index))
                print(f"{result.test}: {result.result}" + (f" ({result.detail})" if result.detail else ""))
    finally:
        summarize()
    print(f"\nИтоговый файл: {outdir / 'summary.txt'}")
    return first_index == len(jobs) and not pending and not in_flight
