"""Разбор входного файла: блоки DATA, COST, ORDER, комментарии «--», окончание блока «/»."""
from pathlib import Path

from .config import DEFAULT_COST, DIRS, KEYWORDS, MAX_SIDE
from .model import Problem


class FormatError(Exception):
    """Нарушение формата входного файла."""


def read_text(path):
    """Читает файл в UTF-8 (с BOM или без), при неудаче - в cp1251."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("utf-8", errors="replace")


def _uint(tok):
    return tok.isascii() and tok.isdigit()


def split_blocks(text):
    """Разбивает текст на блоки: {ключевое слово: [(номер строки, [токены]), ...]}."""
    blocks, cur, cur_lines, cur_start = {}, None, None, 0
    for lineno, raw in enumerate(text.splitlines(), 1):
        toks = raw.split("--", 1)[0].replace("/", " / ").split()
        if not toks:
            continue
        if cur is None:
            kw = toks[0]
            if kw not in KEYWORDS:
                raise FormatError(f"строка {lineno}: ожидалось ключевое слово DATA, COST или ORDER, "
                                  f"найдено «{kw}»")
            if len(toks) > 1:
                raise FormatError(f"строка {lineno}: данные блока {kw} должны начинаться с новой строки")
            if kw in blocks:
                raise FormatError(f"строка {lineno}: блок {kw} задан повторно")
            cur, cur_lines, cur_start = kw, [], lineno
            continue
        if toks[0] in KEYWORDS:
            raise FormatError(f"блок {cur} (строка {cur_start}) не закрыт символом «/»")
        if "/" in toks:
            if toks.index("/") != len(toks) - 1:
                raise FormatError(f"строка {lineno}: после «/» не должно быть данных")
            if len(toks) > 1:
                cur_lines.append((lineno, toks[:-1]))
            blocks[cur] = cur_lines
            cur = None
        else:
            cur_lines.append((lineno, toks))
    if cur is not None:
        raise FormatError(f"блок {cur} (строка {cur_start}) не закрыт символом «/»")
    return blocks


def parse_data(lines):
    """Блок DATA -> (N, M, поле)."""
    if not lines:
        raise FormatError("блок DATA пуст")
    ln, t = lines[0]
    if t[0] != "SIZE":
        raise FormatError(f"строка {ln}: первая строка блока DATA должна иметь вид «SIZE N M»")
    if len(t) != 3:
        raise FormatError(f"строка {ln}: после SIZE должно быть ровно два числа")
    if not (_uint(t[1]) and _uint(t[2])):
        raise FormatError(f"строка {ln}: размеры поля должны быть целыми положительными числами")
    N, M = int(t[1]), int(t[2])
    if not (1 <= N <= MAX_SIDE and 1 <= M <= MAX_SIDE):
        raise FormatError(f"строка {ln}: недопустимый размер поля {N} x {M}")
    rows = lines[1:]
    if len(rows) != N:
        raise FormatError(f"блок DATA: ожидалось {N} строк поля, найдено {len(rows)}")
    board, blanks, seen = [], 0, set()
    for ln, row in rows:
        if len(row) != M:
            raise FormatError(f"строка {ln}: ожидалось {M} значений, найдено {len(row)}")
        for tok in row:
            if tok == "=":
                blanks += 1
                board.append(0)
            elif _uint(tok):
                v = int(tok)
                if not 1 <= v <= N * M - 1:
                    raise FormatError(f"строка {ln}: фишка {v} вне диапазона 1..{N * M - 1}")
                if v in seen:
                    raise FormatError(f"строка {ln}: фишка {v} встречается повторно")
                seen.add(v)
                board.append(v)
            else:
                raise FormatError(f"строка {ln}: некорректное значение «{tok}»")
    if blanks != 1:
        raise FormatError(f"блок DATA: свободная клетка «=» должна быть ровно одна, найдено {blanks}")
    return N, M, board


def parse_cost(lines):
    """Блок COST -> [U, D, L, R]."""
    toks = [(ln, x) for ln, r in lines for x in r]
    if len(toks) != 4:
        raise FormatError(f"блок COST: ожидалось 4 стоимости (U D L R), найдено {len(toks)}")
    for ln, x in toks:
        if not _uint(x):
            raise FormatError(f"строка {ln}: стоимость «{x}» должна быть целым неотрицательным числом")
    return [int(x) for _, x in toks]


def parse_order(lines):
    """Блок ORDER -> [(фишка, направление), ...]."""
    order = []
    for ln, r in lines:
        if len(r) != 2:
            raise FormatError(f"строка {ln}: ход должен иметь вид «<номер фишки> <U|D|L|R>»")
        if not _uint(r[0]):
            raise FormatError(f"строка {ln}: номер фишки «{r[0]}» должен быть целым положительным числом")
        if len(r[1]) != 1 or r[1] not in DIRS:
            raise FormatError(f"строка {ln}: направление «{r[1]}» должно быть одной из букв U, D, L, R")
        order.append((int(r[0]), DIRS.index(r[1])))
    return order


def parse_text(text):
    """Полный разбор файла -> Problem; при нарушении формата - FormatError."""
    blocks = split_blocks(text)
    if "DATA" not in blocks:
        raise FormatError("отсутствует блок DATA")
    N, M, board = parse_data(blocks["DATA"])
    cost_given = "COST" in blocks
    cost = parse_cost(blocks["COST"]) if cost_given else list(DEFAULT_COST)
    order = parse_order(blocks["ORDER"]) if "ORDER" in blocks else None
    return Problem(N=N, M=M, board=board, cost=cost, cost_given=cost_given, order=order)


def parse_file(path):
    return parse_text(read_text(path))
