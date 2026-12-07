"""Создаёт тестовые поля 4 × 4 по турам коня Хёрда и Траутмана."""
import argparse
from pathlib import Path


SIDE = 4
CELLS = SIDE * SIDE


def knight_tours():
    """Перечисляет пути коня через 15 различных клеток."""
    coordinates = [divmod(cell, SIDE) for cell in range(CELLS)]
    neighbors = [
        [cell for cell, (r, c) in enumerate(coordinates) if sorted((abs(row - r), abs(col - c))) == [1, 2]]
        for row, col in coordinates
    ]

    def extend(path):
        if len(path) == CELLS - 1:
            board = [0] * CELLS
            for tile, cell in enumerate(path, 1):
                board[cell] = tile
            yield tuple(board)
            return
        for cell in neighbors[path[-1]]:
            if cell not in path:
                yield from extend((*path, cell))

    for cell in range(CELLS):
        yield from extend((cell,))


def _even_width_solvable(board):
    # Считаем инверсии независимо от проверки решателя по циклам перестановки.
    tiles = [tile for tile in board if tile]
    inversions = sum(a > b for i, a in enumerate(tiles) for b in tiles[i + 1:])
    blank_row_from_bottom = SIDE - board.index(0) // SIDE
    return (inversions + blank_row_from_bottom) % 2 == 1


def generate_fields(directory: Path) -> int:
    """Записывает пары туров и возвращает их количество."""
    solvable = directory / "solvable"
    unsolvable = directory / "unsolvable"
    solvable.mkdir(parents=True, exist_ok=True)
    unsolvable.mkdir(parents=True, exist_ok=True)
    tours = (board for board in sorted(knight_tours()) if _even_width_solvable(board))
    count = 0
    for count, board in enumerate(tours, 1):
        # Предложение 1. Перестановка пустой клетки с противоположным
        # углом даёт тур с другой разрешимостью.
        blank = board.index(0)
        opposite = CELLS - 1 - blank
        twin = list(board)
        twin[blank], twin[opposite] = twin[opposite], twin[blank]
        for folder, field in ((solvable, board), (unsolvable, twin)):
            rows = [" ".join(str(tile) if tile else "=" for tile in field[i:i + SIDE])
                    for i in range(0, CELLS, SIDE)]
            filename = folder / f"tour-{count:03d}-{folder.name}.txt"
            filename.write_text("\n".join(["DATA", f"SIZE {SIDE} {SIDE}", *rows, "/", ""]),
                                encoding="utf-8")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="каталог для пар тестовых файлов")
    args = parser.parse_args()
    count = generate_fields(args.output_dir)
    print(f"Сохранено {count} разрешимых и {count} неразрешимых полей в {args.output_dir}")


if __name__ == "__main__":
    main()
