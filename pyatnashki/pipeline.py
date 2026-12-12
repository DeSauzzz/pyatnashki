"""Обработка одного тестового файла: разбор, проверка или решение."""
import os
import time
from pathlib import Path

from . import output
from .config import DEFAULT_PDB, TILE_SCORE
from .model import TestResult
from .parsing import FormatError, parse_file
from .solver import (
    NODE_LIMIT, NOT_FOUND, is_solvable, solve_best_effort, solve_constructive, solve_optimal,
)
from .validator import validate_order


def _check_mode(prob, res):
    chk = validate_order(prob)
    if chk.code != 0:
        tile, direction = prob.order[chk.bad_move]
        line, why = output.check_error(chk.bad_move, tile, direction, chk.code)
        res.result = "ORDER некорректен"
        res.detail = f"ход {chk.bad_move + 1}: {why}"
    else:
        res.moves, res.cost, res.P, res.F = len(prob.order), chk.cost, chk.P, chk.F
        if chk.P == prob.tiles:
            res.result = "ORDER корректен"
            line = output.check_ok(res.moves, chk.cost, chk.P, chk.F)
        else:
            res.result = "ORDER не собирает поле"
            line = output.check_incomplete(chk.P, prob.tiles, chk.cost, chk.F)
    res.text = line + "\n"
    if not is_solvable(prob):
        res.text += output.no_solution()
        res.detail = " | ".join(filter(None, (res.detail, output.no_solution().strip())))

def _solve_mode(
    prob, res, max_nodes, *,
    ida_workers, pdb, best_effort, constructive, compare_strategies,
    perimeter, weighted_pdb, portfolio, refine_segments, parberry,
    incumbent, batch_3x3, weighted_ida, progress,
):
    lower_cost = None
    if constructive:
        code, moves = solve_constructive(prob, compare_strategies=compare_strategies)
        expanded = 0
    elif batch_3x3 and prob.N == prob.M == 3:
        code, moves, expanded = solve_optimal(
            prob, max_nodes, ida_workers=ida_workers, pdb=pdb, batch_3x3=True,
        )
    elif (
        best_effort or perimeter or weighted_pdb or portfolio or refine_segments
        or parberry or incumbent is not None or weighted_ida
    ):
        code, moves, expanded, lower_cost = solve_best_effort(
            prob, max_nodes, ida_workers=ida_workers, pdb=pdb,
            perimeter=perimeter, weighted_pdb=weighted_pdb, portfolio=portfolio,
            refine_segments=refine_segments, parberry=parberry, incumbent=incumbent,
            weighted_ida=weighted_ida, progress=progress,
        )
    else:
        code, moves, expanded = solve_optimal(
            prob, max_nodes, ida_workers=ida_workers, pdb=pdb,
        )
    _record_search_result(
        prob, res, max_nodes, code, moves, expanded, lower_cost,
        constructive=constructive,
    )


def _record_search_result(
    prob, res, max_nodes, code, moves, expanded, lower_cost, *,
    partial=False, constructive=False,
):
    if code == NOT_FOUND:
        res.result, res.text = "нет решения", output.no_solution()
        return
    if code == NODE_LIMIT and not moves:
        res.result, res.detail = "превышен лимит узлов", f"лимит {max_nodes}"
        res.text = output.node_limit(max_nodes)
        return

    st = validate_order(prob, moves)
    if st.code or st.P != prob.tiles:
        res.result = "ошибка проверки решения"
        res.detail = (
            f"ход {st.bad_move + 1} недопустим" if st.code
            else f"на своих местах {st.P} из {prob.tiles} фишек"
        )
        res.text = f"Ошибка проверки сгенерированного решения: {res.detail}\n"
        return

    res.result, res.moves, res.cost, res.P, res.F = "решено", len(moves), st.cost, st.P, st.F
    res.text = output.solution(prob, moves, st)
    if constructive:
        res.result = "собрано конструктивно"
        res.detail = "оптимальность не проверялась"
        res.text += "-- Конструктивная сборка. Оптимальность не проверялась.\n"
        return

    res.upper_f = res.F
    res.detail = f"раскрыто узлов {expanded}"
    if code == NODE_LIMIT:
        res.upper_f = TILE_SCORE * st.P - lower_cost
        gap = res.upper_f - st.F
        proof = (
            "максимум F доказан, минимальное число ходов ещё не подтверждено"
            if gap == 0
            else f"верхняя оценка F = {res.upper_f}, разрыв до максимума не более {gap}"
        )
        res.result = "найдено во время поиска" if partial else "найдено при лимите поиска"
        context = "сохранено во время поиска" if partial else f"лимит {max_nodes}"
        res.detail = f"{context}, {proof}"
        prefix = "Сохранено во время поиска" if partial else f"При лимите поиска {max_nodes}"
        res.text += f"-- {prefix} {proof}.\n"


def _saved_order(path, source, problem):
    path = Path(path)
    if path.is_dir():
        path = path / f"{Path(source).stem}_result.txt"
    try:
        previous = parse_file(path)
    except (FormatError, OSError):
        return None
    if not previous.order or (previous.N, previous.M, previous.board, previous.cost) != (
        problem.N, problem.M, problem.board, problem.cost
    ):
        return None
    checked = validate_order(problem, previous.order)
    return previous.order if not checked.code and checked.P == problem.tiles else None


def process_file(
    path, max_nodes, *, ida_workers=1, pdb=DEFAULT_PDB,
    best_effort=False, perimeter=False, weighted_pdb=False, portfolio=False,
    refine_segments=False, parberry=False, incumbent=None,
    batch_3x3=False, weighted_ida=False, progress=None,
    constructive=False, compare_strategies=False,
):
    """Возвращает TestResult с текстом результата в поле text."""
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
            previous = (
                _saved_order(incumbent, path, prob)
                if incumbent is not None and not constructive
                else None
            )

            def checkpoint(moves, expanded, lower_cost):
                snapshot = TestResult(
                    test=res.test, mode=res.mode, time=f"{time.perf_counter() - t0:.3f}",
                )
                _record_search_result(
                    prob, snapshot, max_nodes, NODE_LIMIT, moves, expanded, lower_cost,
                    partial=True,
                )
                if isinstance(snapshot.F, int):
                    progress(snapshot)

            _solve_mode(
                prob, res, max_nodes,
                ida_workers=ida_workers, pdb=pdb, best_effort=best_effort,
                constructive=constructive, compare_strategies=compare_strategies,
                perimeter=perimeter, weighted_pdb=weighted_pdb, portfolio=portfolio,
                refine_segments=refine_segments, parberry=parberry, incumbent=previous,
                batch_3x3=batch_3x3, weighted_ida=weighted_ida,
                progress=checkpoint if progress is not None else None,
            )
    res.time = f"{time.perf_counter() - t0:.3f}"
    return res
