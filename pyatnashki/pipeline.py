"""Обработка одного тестового файла: разбор -> разрешимость -> проверка или решение."""
import os
import time

from . import output
from .config import TILE_SCORE
from .model import TestResult
from .parsing import FormatError, parse_file
from .solver import (NODE_LIMIT, TOO_LARGE, check_order, cost_of, is_solvable, move_stats,
                     placed_tiles, solve_optimal)


def _check_mode(prob, res, max_nodes):
    chk = check_order(prob)
    lines = []
    if chk.code != 0:
        tile, d = prob.order[chk.bad_move]
        line, why = output.check_error(chk.bad_move, tile, d, chk.code)
        lines.append(line)
        res.result, res.detail = "ORDER некорректен", f"ход {chk.bad_move + 1}: {why}"
    else:
        P = placed_tiles(chk.final)
        total = cost_of(prob.cost, chk.counts)
        res.moves, res.cost, res.P = len(prob.order), total, P
        if P == prob.tiles:
            res.F = TILE_SCORE * P - total
            res.result = "ORDER корректен"
            lines.append(output.check_ok(len(prob.order), total, P, res.F))
        else:
            res.result = "ORDER не собирает поле"
            lines.append(output.check_incomplete(P, prob.tiles))
    # для сравнения - оптимальное решение
    code, moves, _ = solve_optimal(prob, max_nodes)
    if code == 0:
        st = move_stats(prob, moves)
        lines.append(output.optimum_note(st, len(moves)))
        if res.F != "":
            res.detail = "оптимально" if res.F == st.F else f"оптимум F = {st.F}"
    res.text = "\n".join(lines) + "\n"


def _solve_mode(prob, res, max_nodes):
    code, moves, expanded = solve_optimal(prob, max_nodes)
    if code == TOO_LARGE:
        res.result, res.detail = "поле слишком велико", "точный метод ограничен по размеру поля"
        res.text = output.too_large()
    elif code == NODE_LIMIT:
        res.result, res.detail = "превышен лимит узлов", f"лимит {max_nodes}"
        res.text = output.node_limit(max_nodes)
    else:
        st = move_stats(prob, moves)
        res.result, res.moves, res.cost, res.P, res.F = "решено", len(moves), st.cost, st.P, st.F
        res.detail = f"раскрыто узлов {expanded}"
        res.text = output.solution(prob, moves)


def process_file(path, max_nodes):
    """Возвращает TestResult; текст файла результата - в поле text."""
    t0 = time.perf_counter()
    res = TestResult(test=os.path.basename(path))
    try:
        prob = parse_file(path)
    except FormatError as e:
        res.result, res.detail, res.text = "формат некорректен", str(e), output.bad_format(e)
    else:
        res.mode = "проверка" if prob.order is not None else "решение"
        if not is_solvable(prob):
            res.result, res.text = "нет решения", output.no_solution()
        elif prob.order is not None:
            _check_mode(prob, res, max_nodes)
        else:
            _solve_mode(prob, res, max_nodes)
    res.time = f"{time.perf_counter() - t0:.3f}"
    return res
