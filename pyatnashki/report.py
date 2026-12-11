"""Итоговый файл с результатами по всем тестам."""
import os
import time
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

COLUMNS = [("Тест", "test"), ("Режим", "mode"), ("Результат", "result"), ("Ходов", "moves"),
           ("Стоимость", "cost"), ("P", "P"), ("F", "F"), ("Время, с", "time"),
           ("Пояснение", "detail")]


def write_text(path, text):
    """Заменяет отчёт только после полной записи в том же каталоге."""
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".pyatnashki-", delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(text)
            tmp.close()
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def write_summary(path, results, total_time):
    rows = [[str(getattr(r, k)) for _, k in COLUMNS] for r in results]
    widths = [max([len(h)] + [len(row[i]) for row in rows]) for i, (h, _) in enumerate(COLUMNS)]
    lines = [
        "Итоги расчёта: пятнашки N x M, точное решение",
        f"Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    lines += [f"Тестов: {len(results)}, общее время: {total_time:.2f} с", ""]
    lines.append("  ".join(h.ljust(w) for (h, _), w in zip(COLUMNS, widths)))
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    lines += ["", "Сводка по результатам:"]
    lines += [f"  {k}: {v}" for k, v in Counter(r.result for r in results).most_common()]
    write_text(path, "\n".join(lines) + "\n")
