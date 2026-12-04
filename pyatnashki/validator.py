import sys
from parser import BoardSize, Move, MoveCosts, parse_file


K = 100  # Баллы за фишку на своём месте
DIRECTION_OFFSETS = {
    'U': (-1, 0),
    'D': (1, 0),
    'L': (0, -1),
    'R': (0, 1),
}


def validate_order(
    size: BoardSize, costs: MoveCosts, board: list[list[int]], order: list[Move]
) -> tuple[int, int, str | None]:
    """Return the total cost, final score and any error."""
    rows, columns = size
    positions = {
        tile: (row, column)
        for row, cells in enumerate(board)
        for column, tile in enumerate(cells)
    }
    cost_by_direction = dict(zip('UDLR', costs))
    total_cost = 0
    error = None

    for move_number, (tile, direction) in enumerate(order, start=1):
        if tile == 0:
            reason = 'нельзя перемещать пустую клетку'
        elif tile not in positions:
            reason = f'фишка {tile} отсутствует на поле'
        else:
            row, column = positions[tile]
            row_offset, column_offset = DIRECTION_OFFSETS[direction]
            destination = row + row_offset, column + column_offset
            if destination == positions[0]:
                positions[0], positions[tile] = positions[tile], destination
                total_cost += cost_by_direction[direction]
                continue
            reason = 'ход не ведёт в соседнюю свободную клетку'

        error = f'Недопустимый ход №{move_number}: {tile} {direction}. Причина: {reason}.'
        break

    correct_tiles = sum(
        tile != 0 and tile == row * columns + column + 1
        for tile, (row, column) in positions.items()
    )
    total_tiles = rows * columns - 1
    if error is None and correct_tiles != total_tiles:
        error = (
            f'Решение не завершено: на своих местах {correct_tiles} '
            f'из {total_tiles} фишек.'
        )

    final_score = K * correct_tiles - total_cost
    return total_cost, final_score, error


def main() -> int:
    if len(sys.argv) != 2:
        print('Использование: python validator.py путь_к_файлу')
        return 1

    try:
        size, costs, board, order = parse_file(sys.argv[1])
    except (OSError, ValueError) as error:
        print(f'Ошибка чтения или формата файла: {error}')
        return 1

    if isinstance(order, str):
        print('Ошибка: отсутствует секция ORDER')
        return 1

    total_cost, final_score, error = validate_order(size, costs, board.tolist(), order)
    if error is not None:
        print(error)

    print(f'Стоимость выполненных ходов = {total_cost}')
    print(f'Итоговая F = {final_score}')
    return 1 if error is not None else 0


if __name__ == '__main__':
    sys.exit(main())
