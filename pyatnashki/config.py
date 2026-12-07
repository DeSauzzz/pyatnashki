"""Константы и тексты сообщений."""

DIRS = "UDLR"                 # направление движения ФИШКИ: 0 - U, 1 - D, 2 - L, 3 - R
KEYWORDS = ("DATA", "COST", "ORDER")

MAX_SIDE = 100                # ограничения из постановки задачи
DEFAULT_COST = (1, 1, 1, 1)
DEFAULT_MAX_NODES = 5_000_000
DEFAULT_PDB = "6-6-3"
PDB_CHOICES = (DEFAULT_PDB, "7-8")
TILE_SCORE = 100              # множитель при P в целевой функции

NO_SOLUTION_TEXT = "Решение не существует"
BAD_FORMAT_TEXT = "Формат входного файла некорректен"
