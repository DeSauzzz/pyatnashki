"""Проверка допустимых ходов и оценок вдоль последовательности ORDER."""
import argparse
from dataclasses import dataclass

from . import output
from .config import TILE_SCORE
from .model import Move, Problem
from .parsing import FormatError, parse_file
from .search import DIRECTIONS


@dataclass
class CheckResult:
    code: int
    bad_move: int
    counts: list[int]
    final: list[int]
    cost: int
    P: int
    F: int
    max_F: int


def validate_order(prob: Problem, order: list[Move] | None = None) -> CheckResult:
    """Возвращает статистику допустимого префикса, включая начальное поле."""
    if order is None:
        order = prob.order
    if order is None:
        raise ValueError("отсутствует блок ORDER")

    board = prob.board.copy()
    cols, cells = prob.M, prob.cells
    offsets = tuple(dr * cols + dc for dr, dc in DIRECTIONS)
    costs = prob.cost
    positions = [0] * cells
    placed = 0
    for i, tile in enumerate(board):
        positions[tile] = i
        placed += tile == i + 1

    blank = positions[0]
    counts = [0] * 4
    score = max_score = TILE_SCORE * placed
    code, bad_move = 0, -1
    for k, (tile, direction) in enumerate(order):
        if not 1 <= tile < cells:
            code = 1
        elif not 0 <= direction < len(offsets):
            code = 4
        else:
            pos = positions[tile]
            target = pos + offsets[direction]
            crosses_row = direction >= 2 and target // cols != pos // cols
            if not 0 <= target < cells or crosses_row:
                code = 2
            elif target != blank:
                code = 3
        if code:
            bad_move = k
            break

        # Только перемещённая фишка меняет число фишек на своих местах.
        goal = tile - 1
        change = (goal == blank) - (goal == pos)
        placed += change
        score += TILE_SCORE * change - costs[direction]
        if score > max_score:
            max_score = score
        board[blank], board[pos] = tile, 0
        positions[tile] = blank
        blank = pos
        counts[direction] += 1

    return CheckResult(code, bad_move, counts, board,
                       TILE_SCORE * placed - score, placed, score, max_score)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Проверка последовательности ORDER")
    parser.add_argument("input", help="файл с полем и блоком ORDER")
    args = parser.parse_args(argv)
    try:
        problem = parse_file(args.input)
    except FormatError as error:
        print(output.bad_format(error).rstrip())
        return 1
    except OSError as error:
        print(f"Не удалось прочитать файл: {error}")
        return 1
    if problem.order is None:
        print("Ошибка: отсутствует блок ORDER")
        return 1

    result = validate_order(problem)
    if result.code:
        tile, direction = problem.order[result.bad_move]
        line, _ = output.check_error(result.bad_move, tile, direction, result.code)
    elif result.P != problem.tiles:
        line = f"Решение не завершено: на своих местах {result.P} из {problem.tiles} фишек"
    else:
        line = "ORDER корректен"
    print(line)
    print(f"Стоимость выполненных ходов = {result.cost}")
    print(f"F после выполненных ходов = {result.F}")
    print(output.max_score(result.max_F))
    return int(result.code != 0 or result.P != problem.tiles)


if __name__ == "__main__":
    raise SystemExit(main())
