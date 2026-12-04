"""Проверка допустимых ходов и оценок вдоль последовательности ORDER."""
import argparse
from dataclasses import dataclass

from . import output
from .config import TILE_SCORE
from .model import Move, Problem
from .parsing import FormatError, parse_file
from .search import DIRECTIONS
from .solver import cost_of


@dataclass
class CheckResult:
    code: int
    bad_move: int
    counts: list[int]
    final: list[int]
    cost: int
    P: int
    F: int


def validate_order(prob: Problem, order: list[Move] | None = None) -> CheckResult:
    """Проверяет допустимый префикс и рассчитывает его итоговое F."""
    if order is None:
        order = prob.order
    if order is None:
        raise ValueError("отсутствует блок ORDER")

    cols, cells = prob.M, prob.cells
    offsets = tuple(dr * cols + dc for dr, dc in DIRECTIONS)
    positions = [0] * cells
    for i, tile in enumerate(prob.board):
        positions[tile] = i

    blank = positions[0]
    counts = [0] * 4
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
            if target == blank and not crosses_row:
                positions[tile], blank = blank, pos
                counts[direction] += 1
                continue
            code = 2 if crosses_row or not 0 <= target < cells else 3
        bad_move = k
        break

    positions[0] = blank
    final = [0] * cells
    placed = 0
    for tile, pos in enumerate(positions):
        final[pos] = tile
        placed += tile == pos + 1
    total = cost_of(prob.cost, counts)
    return CheckResult(code, bad_move, counts, final, total, placed, TILE_SCORE * placed - total)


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
    return int(result.code != 0 or result.P != problem.tiles)


if __name__ == "__main__":
    raise SystemExit(main())
