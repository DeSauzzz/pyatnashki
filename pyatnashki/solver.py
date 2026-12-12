"""Проверка разрешимости и поиск решения."""
from sys import maxsize
from typing import List

from .config import DEFAULT_PDB
from .model import Problem
from .search import NODE_LIMIT, NOT_FOUND, SEED_WEIGHTS, SOLVED, cost_bound, direct_path, shortest_path


def is_solvable(prob: Problem) -> bool:
    board = prob.board
    if prob.N == 1 or prob.M == 1:
        return all(tile == i for i, tile in enumerate(filter(None, board), 1))

    # При ходе меняются и чётность перестановки, и цвет пустой клетки.
    n = prob.cells
    seen = bytearray(n)
    parity = n
    for i in range(n):
        if not seen[i]:
            parity -= 1
            cell = i
            while not seen[cell]:
                seen[cell] = 1
                cell = board[cell] - 1 if board[cell] else n - 1
    row, col = divmod(board.index(0), prob.M)
    distance = (prob.N - 1 - row) + (prob.M - 1 - col)
    return parity % 2 == distance % 2


def check_order(prob: Problem):
    from .validator import validate_order

    return validate_order(prob)


def cost_of(cost: List[int], counts: List[int]) -> int:
    return sum(c * k for c, k in zip(cost, counts))


def solve_optimal(prob: Problem, max_nodes: int, *, ida_workers=1, pdb=DEFAULT_PDB, batch_3x3=False):
    """Возвращает (код, ходы, раскрытые узлы)."""
    if not is_solvable(prob):
        return NOT_FOUND, [], 0
    if batch_3x3 and prob.N == prob.M == 3:
        from .batch_3x3 import solve_batch_3x3

        direct = direct_path(prob.board, prob.board.index(0), 3, 3, max_nodes)
        if direct is not None:
            return direct
        result = solve_batch_3x3(prob.board, prob.cost, max_nodes)
        if result is not None:
            return result
    return shortest_path(prob.board, prob.N, prob.M, prob.cost, max_nodes,
                         ida_workers=ida_workers, pdb=pdb)


def solve_constructive(prob: Problem, *, compare_strategies=False):
    """Возвращает полный путь для достижимого поля без доказательства оптимальности."""
    if not is_solvable(prob):
        return NOT_FOUND, []
    direct = direct_path(prob.board, prob.board.index(0), prob.N, prob.M, 2)
    if direct is not None:
        return direct[0], direct[1]

    from .constructive import construct_moves

    return SOLVED, construct_moves(
        prob.board, prob.N, prob.M, prob.cost,
        compare_strategies=compare_strategies,
    )


def solve_best_effort(
    prob, max_nodes, *, ida_workers=1, pdb=DEFAULT_PDB,
    perimeter=False, weighted_pdb=False, portfolio=False,
    refine_segments=False, parberry=False, incumbent=None,
    weighted_ida=False, progress=None,
):
    """К результату поиска добавляет нижнюю границу стоимости при остановке."""
    costs = tuple(prob.cost)
    if (prob.N != 4 or prob.M != 4 or costs[0] + costs[1] == costs[2] + costs[3]
            or not 0 < max_nodes <= maxsize
            or cost_bound(4, 4, max_nodes, costs) > maxsize // max(SEED_WEIGHTS)):
        return (*solve_optimal(prob, max_nodes, ida_workers=ida_workers, pdb=pdb), None)
    if not is_solvable(prob):
        return NOT_FOUND, [], 0, None
    direct = direct_path(prob.board, prob.board.index(0), 4, 4, max_nodes)
    if direct is not None:
        return (*direct, None)

    from .search_numba import search_bounded_passes

    incumbent_rank = None
    if incumbent is not None:
        from .validator import validate_order

        score = validate_order(prob, incumbent)
        if not score.code and score.P == prob.tiles:
            incumbent_rank = (score.cost, len(incumbent))
            if progress is not None:
                progress(incumbent, 0, 0)
        else:
            incumbent = None
    portfolio = portfolio or weighted_ida
    perimeter = perimeter or portfolio
    continuation = [] if weighted_ida and max_nodes <= 500_000 else None
    passes = search_bounded_passes(prob.board, costs, max_nodes, use_perimeter=perimeter,
                                  use_weighted_pdb=weighted_pdb or portfolio, incumbent=incumbent,
                                  incumbent_rank=incumbent_rank, reflect=portfolio, continuation=continuation,
                                  progress=progress)
    result = next(passes)
    if result[0] != NODE_LIMIT:
        return result
    if progress is not None and result[1]:
        progress(*result[1:])
    free_axis = min(costs[0] + costs[1], costs[2] + costs[3]) == 0
    if free_axis:
        result = _try_free_axis(prob, costs, max_nodes, perimeter, result)
    result = _optimize_limited_path(prob, costs, result)
    if portfolio:
        alternative = next(passes, None)
        if alternative is not None:
            alternative = _optimize_limited_path(prob, costs, alternative)
            result = _best_valid_result(prob, result, alternative)
    code, moves, expanded, lower_cost = result
    if progress is not None and code == NODE_LIMIT and moves:
        progress(moves, expanded, lower_cost)
    if refine_segments:
        if code == NODE_LIMIT and moves and sum(costs[d] for _, d in moves) > lower_cost:
            from .order_segments import refine_order_segments

            moves = refine_order_segments(prob.board, costs, moves, max_nodes)
            result = code, moves, expanded, lower_cost
    if parberry and code == NODE_LIMIT:
        from .parberry import weighted_parberry

        candidate, extra = weighted_parberry(prob.board, costs)
        result = code, moves, expanded + extra, lower_cost
        if candidate:
            alternative = _optimize_limited_path(prob, costs, (code, candidate, expanded + extra, lower_cost))
            result = _best_valid_result(prob, result, alternative)
    if incumbent is not None and result[0] == NODE_LIMIT:
        result = _best_valid_result(prob, result, (NODE_LIMIT, incumbent, result[2], lower_cost))
    code, moves, expanded, lower_cost = result
    if (portfolio and code == NODE_LIMIT and moves
            and sum(costs[d] for _, d in moves) == lower_cost):
        if free_axis:
            from .free_axis import prove_free_axis_steps

            proof, candidate, visited = prove_free_axis_steps(prob.board, costs, moves, max_nodes)
        else:
            from .search_numba import prove_weighted_steps

            proof, candidate, visited, _ = prove_weighted_steps(prob.board, costs, max_nodes, moves, lower_cost)
        result = code, moves, expanded + visited, lower_cost
        if proof == SOLVED:
            result = _best_valid_result(prob, result, (SOLVED, candidate, expanded + visited, lower_cost))
    code, moves, expanded, lower_cost = result
    if weighted_ida and not free_axis and code == NODE_LIMIT:
        if progress is not None and moves:
            progress(moves, expanded, lower_cost)
        result = _continue_weighted_ida(prob, costs, max_nodes, result, continuation, progress)
    return result


def _continue_weighted_ida(prob, costs, max_nodes, result, continuation, progress):
    from .weighted_ida import search_weighted_ida

    _, moves, _, lower_cost = result
    handed_off = bool(continuation)
    if handed_off:
        from .ida_frontier import continue_frontier

        saved, first_path, first_bound, trial = continuation.pop()
        result = _apply_search_result(prob, result, trial)
        if first_path != moves or first_bound != lower_cost:
            trial = continue_frontier(saved, max_nodes, moves, lower_cost, progress)
            result = _apply_search_result(prob, result, trial)
            if result[0] == SOLVED:
                return result
        del saved

    # Сохраняем прежний маршрут и порядок обхода при исчерпании бюджета передачи.
    trial = search_weighted_ida(prob.board, costs, max_nodes, moves, lower_cost, use_proofs=not handed_off,
                                progress=progress)
    return _apply_search_result(prob, result, trial)


def _apply_search_result(prob, result, trial):
    code, moves, expanded, lower_cost = result
    status, candidate, visited, bound = trial
    expanded += visited
    bound = max(lower_cost, bound)
    return _best_valid_result(prob, (code, moves, expanded, bound), (status, candidate, expanded, bound))


def _optimize_limited_path(prob, costs, result):
    code, moves, expanded, lower_cost = result
    if code == NODE_LIMIT and moves:
        from .order_optimize import optimize_order

        moves = optimize_order(prob.board, prob.N, prob.M, costs, moves)
    return code, moves, expanded, lower_cost


def _best_valid_result(prob, first, second):
    from .validator import validate_order

    best = first
    best_rank = None
    for result in (first, second):
        code, moves, _, _ = result
        if code != SOLVED and not moves:
            continue
        score = validate_order(prob, moves)
        if score.code or score.P != prob.tiles:
            continue
        rank = (-score.F, len(moves), code)
        if best_rank is None or rank < best_rank:
            best, best_rank = result, rank
    return best


def _try_free_axis(prob, costs, max_nodes, perimeter, result):
    code, moves, expanded, lower_cost = result
    current_cost = sum(costs[d] for _, d in moves) if moves else None
    if current_cost == lower_cost:
        return result

    from .free_axis import search_free_axis
    from .perimeter import perimeter_size

    component_limit = max_nodes - perimeter_size(max_nodes) if perimeter else max_nodes
    component_code, candidate, visited = search_free_axis(prob.board, costs, component_limit)
    if component_code != SOLVED:
        return code, moves, expanded + visited, lower_cost
    optimal_cost = sum(costs[d] for _, d in candidate)
    if (optimal_cost == current_cost) and len(moves) <= len(candidate):
        candidate = moves
    return code, candidate, expanded + visited, optimal_cost
