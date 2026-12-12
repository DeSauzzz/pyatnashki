"""Классы данных: задача и результат обработки теста."""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

Move = Tuple[int, int]          # (номер фишки, направление 0..3)


@dataclass
class Problem:
    N: int
    M: int
    board: List[int]            # построчно, 0 - пустая клетка
    cost: List[int]             # стоимости U D L R
    cost_given: bool
    order: Optional[List[Move]] = None   # None - режим решения, список - режим проверки

    @property
    def cells(self) -> int:
        return self.N * self.M

    @property
    def tiles(self) -> int:
        return self.N * self.M - 1


@dataclass
class TestResult:
    test: str
    mode: str = "-"
    result: str = ""
    moves: object = ""
    cost: object = ""
    P: object = ""
    F: object = ""
    time: str = ""
    detail: str = ""
    text: str = field(default="", repr=False)   # содержимое файла результата
    upper_f: Optional[int] = None
