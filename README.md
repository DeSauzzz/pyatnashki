# Пятнашки N x M — точное решение (A*), Python + numba

## Запуск

```
pip install numpy numba          # numba необязательна: без неё код выполняется интерпретатором
python -m pyatnashki tests/      # все *.txt из папки -> results/ и results/summary.txt
python -m pyatnashki tests/t01.txt -o out/
python tools/verify_optimality.py 15   # сверка с полным перебором на случайных полях
python tools/extract_rar5.py tests.rar .   # распаковка архива тестов RAR5 без внешних утилит
```

## Структура

```
pyatnashki/
  __main__.py        точка входа: python -m pyatnashki
  cli.py             аргументы командной строки, обход папки, прогрев numba
  pipeline.py        обработка одного теста: разбор -> разрешимость -> проверка или решение
  parsing.py         разбор файла: блоки DATA / COST / ORDER, «--», «/», ошибки формата
  solver.py          Python-обёртки над ядром: разрешимость, проверка ORDER, оптимум, P и F
  output.py          тексты файлов результатов
  report.py          итоговый файл summary.txt
  model.py           классы данных Problem и TestResult
  config.py          константы и тексты сообщений
  jit.py             декоратор njit (numba или запасной вариант без неё)
  kernels/           вычислительное ядро, @njit(cache=True), только numpy-массивы
    solvability.py   критерий разрешимости (чётность перестановки и расстояния)
    simulation.py    симуляция ходов ORDER
    encoding.py      ранг перестановки (код Лемера) - ключ состояния без коллизий
    heuristic.py     взвешенное манхэттенское расстояние
    hashtable.py     хеш-таблица с открытой адресацией
    heap.py          двоичная куча (открытый список)
    storage.py       расширяемые массивы узлов
    astar.py         алгоритм A*
tools/
  verify_optimality.py   сверка с полным перебором
  extract_rar5.py        распаковка архива тестов (RAR5) без внешних утилит
```

Зависимости направлены в одну сторону: `cli -> pipeline -> parsing / solver / output`,
`solver -> kernels`; ядро не зависит от Python-слоя.

## Требования

| Требование | Где реализовано |
|---|---|
| Нет решения -> одна строка «Решение не существует» | `kernels/solvability.py`, `output.no_solution` |
| Нет COST -> все стоимости 1 | `parsing.parse_text`, `config.DEFAULT_COST` |
| Нет DATA -> «Формат входного файла некорректен» | `parsing.parse_text`, `output.bad_format` |
| `=` - пустая клетка, `/` - конец блока, `--` - комментарий | `parsing.py` |
| Итоговый файл по всем тестам | `report.py` |
| Точный алгоритм | `kernels/astar.py` |
| Python + numba.jit | `jit.py`, `kernels/` |
