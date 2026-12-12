import json
from pathlib import Path
import sys
from time import perf_counter

from pyatnashki.pipeline import process_file

source, output = map(Path, sys.argv[1:3])
limit = int(sys.argv[3])
output.mkdir(parents=True, exist_ok=True)

started = perf_counter()
exact = process_file(source, limit)
exact_seconds = perf_counter() - started
fallback = exact.result == "превышен лимит узлов"
started = perf_counter()
result = process_file(source, limit, constructive=True) if fallback else exact
completion_seconds = perf_counter() - started if fallback else 0
assert result.P == 9899, (source.name, exact.result, result.result)
assert result.result in {"решено", "собрано конструктивно", "найдено при лимите поиска"}
(output / f"{source.stem}_result.txt").write_text(result.text, encoding="utf-8")
row = dict(test=source.name, max_nodes=limit, exact_status=exact.result, exact_seconds=round(exact_seconds, 3),
           completion_mode="constructive" if fallback else "exact", completion_seconds=round(completion_seconds, 3),
           total_seconds=round(exact_seconds+completion_seconds, 3), moves=result.moves, cost=result.cost, P=result.P, F=result.F)
(output / "summary.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
print(json.dumps(row, ensure_ascii=False), flush=True)
