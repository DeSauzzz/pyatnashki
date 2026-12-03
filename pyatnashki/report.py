"""Итоговый файл с результатами по всем тестам."""
import time
from collections import Counter

COLUMNS = [("Тест", "test"), ("Режим", "mode"), ("Результат", "result"), ("Ходов", "moves"),
           ("Стоимость", "cost"), ("P", "P"), ("F", "F"), ("Время, с", "time"),
           ("Пояснение", "detail")]


def write_summary(path, results, total_time):
    rows = [[str(getattr(r, k)) for _, k in COLUMNS] for r in results]
    widths = [max([len(h)] + [len(row[i]) for row in rows]) for i, (h, _) in enumerate(COLUMNS)]
    lines = [
        "Итоги расчёта: пятнашки N x M, точное решение (A*)",
        f"Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    lines += [f"Тестов: {len(results)}, общее время: {total_time:.2f} с", ""]
    lines.append("  ".join(h.ljust(w) for (h, _), w in zip(COLUMNS, widths)))
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    lines += ["", "Сводка по результатам:"]
    lines += [f"  {k}: {v}" for k, v in Counter(r.result for r in results).most_common()]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
