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
) -> tuple[int, int, int, str | None]:
    """Return the maximum score, total cost, final score and any error."""
    rows, columns = size
    positions = {
        tile: (row, column)
        for row, cells in enumerate(board)
        for column, tile in enumerate(cells)
        if tile != 0
    }
    correct_tiles = sum(
        tile == row * columns + column + 1
        for tile, (row, column) in positions.items()
    )
    cost_by_direction = dict(zip('UDLR', costs))
    total_cost = 0
    max_score = K * correct_tiles
    error = None

    for move_number, (tile, direction) in enumerate(order, start=1):
        if tile == 0:
            error = 'нельзя перемещать пустую клетку'
        elif tile not in positions:
            error = f'фишка {tile} отсутствует на поле'
        else:
            row, column = positions[tile]
            row_offset, column_offset = DIRECTION_OFFSETS[direction]
            next_row = row + row_offset
            next_column = column + column_offset
            if not (0 <= next_row < rows and 0 <= next_column < columns):
                error = 'перемещение выходит за границы поля'
            elif board[next_row][next_column] != 0:
                error = 'клетка назначения не свободна'

        if error is not None:
            error = (
                f'Недопустимый ход №{move_number}: {tile} {direction}. '
                f'Причина: {error}.'
            )
            break

        # Only the moved tile can change its contribution to P.
        if tile == row * columns + column + 1:
            correct_tiles -= 1
        if tile == next_row * columns + next_column + 1:
            correct_tiles += 1
        board[row][column] = 0
        board[next_row][next_column] = tile
        positions[tile] = next_row, next_column
        total_cost += cost_by_direction[direction]
        max_score = max(max_score, K * correct_tiles - total_cost)

    total_tiles = rows * columns - 1
    if error is None and correct_tiles != total_tiles:
        error = (
            f'Решение не завершено: на своих местах {correct_tiles} '
            f'из {total_tiles} фишек.'
        )

    final_score = K * correct_tiles - total_cost
    return max_score, total_cost, final_score, error


def main() -> int:
    if len(sys.argv) != 2:
        print('Использование: python validator.py путь_к_файлу')
        return 1

    try:
        size, costs, board, order = parse_file(sys.argv[1])
    except (ValueError, UnicodeError) as error:
        print(f'Ошибка формата файла: {error}')
        return 1
    except OSError as error:
        print(f'Не удалось прочитать файл: {error}')
        return 1

    if isinstance(order, str):
        print('Ошибка: отсутствует секция ORDER')
        return 1

    max_score, total_cost, final_score, error = validate_order(
        size, costs, board.tolist(), order
    )
    if error is not None:
        print(error)

    print(f'Стоимость выполненных ходов = {total_cost}')
    print(f'F после выполненных ходов = {final_score}')
    print(f'Максимум F = {max_score}')
    return 1 if error is not None else 0


if __name__ == '__main__':
    sys.exit(main())
