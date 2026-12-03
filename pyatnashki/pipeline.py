"""Обработка одного тестового файла: разбор, проверка или решение."""
import os
import time

from . import output
from .config import TILE_SCORE
from .model import TestResult
from .parsing import FormatError, parse_file
from .solver import (NODE_LIMIT, NOT_FOUND, check_order, cost_of, is_solvable, move_stats,
                     placed_tiles, solve_optimal)


def _check_mode(prob, res):
    chk = check_order(prob)
    if chk.code != 0:
        tile, direction = prob.order[chk.bad_move]
        line, why = output.check_error(chk.bad_move, tile, direction, chk.code)
        res.result = "ORDER некорректен"
        res.detail = f"ход {chk.bad_move + 1}: {why}"
    else:
        placed = placed_tiles(chk.final)
        total = cost_of(prob.cost, chk.counts)
        res.moves, res.cost, res.P = len(prob.order), total, placed
        res.F = TILE_SCORE * placed - total
        if placed == prob.tiles:
            res.result = "ORDER корректен"
            line = output.check_ok(res.moves, total, placed, res.F)
        else:
            res.result = "ORDER не собирает поле"
            line = output.check_incomplete(placed, prob.tiles, total, res.F)
    res.text = line + "\n"
    if not is_solvable(prob):
        res.text += output.no_solution()
        res.detail = " | ".join(filter(None, (res.detail, output.no_solution().strip())))


def _solve_mode(prob, res, max_nodes, ida_workers):
    code, moves, expanded = solve_optimal(prob, max_nodes, ida_workers=ida_workers)
    if code == NOT_FOUND:
        res.result, res.text = "нет решения", output.no_solution()
    elif code == NODE_LIMIT:
        res.result, res.detail = "превышен лимит узлов", f"лимит {max_nodes}"
        res.text = output.node_limit(max_nodes)
    else:
        st = move_stats(prob, moves)
        res.result, res.moves, res.cost, res.P, res.F = "решено", len(moves), st.cost, st.P, st.F
        res.detail = f"раскрыто узлов {expanded}"
        res.text = output.solution(prob, moves, st)


def process_file(path, max_nodes, *, ida_workers=1):
    """Возвращает TestResult; текст файла результата - в поле text."""
    t0 = time.perf_counter()
    res = TestResult(test=os.path.basename(path))
    try:
        prob = parse_file(path)
    except FormatError as e:
        res.result, res.detail, res.text = "формат некорректен", str(e), output.bad_format(e)
    else:
        res.mode = "проверка" if prob.order is not None else "решение"
        if prob.order is not None:
            _check_mode(prob, res)
        else:
            _solve_mode(prob, res, max_nodes, ida_workers)
    res.time = f"{time.perf_counter() - t0:.3f}"
    return res
