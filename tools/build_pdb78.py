"""Однократно построить дисковые таблицы PDB 7–8."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from pyatnashki.pdb78 import PATTERNS, TABLE_SIZES, table_path
from pyatnashki.pdb_cache import payload_info


def build_tables(compiler, threads):
    destinations = [table_path(len(pattern)) for pattern in PATTERNS]
    directory = destinations[0].parent
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    with TemporaryDirectory(prefix="pdb78-build-", dir=directory) as work:
        build = Path(work)
        source = Path(__file__).with_suffix(".cpp").resolve()
        binary = build / "build_pdb78"
        subprocess.run([compiler, "-std=c++17", "-O3", "-march=native", "-fopenmp",
                        str(source), "-o", str(binary)], check=True)

        for pattern, size, destination in zip(PATTERNS, TABLE_SIZES, destinations):
            temporary = build / destination.name
            subprocess.run([str(binary), str(temporary), *map(str, pattern)], env=env, check=True)
            with temporary.open("r+b") as stream:
                stream.seek(4)
                actual_size, checksum = payload_info(stream)
                if actual_size != size:
                    raise OSError(f"неожиданный размер таблицы {temporary}")
                stream.seek(0)
                stream.write(checksum.to_bytes(4, "little"))

        # Отдельные файлы заменяются атомарно. Таблицы одного формата
        # детерминированы и могут читаться из разных запусков генератора.
        for destination in destinations:
            (build / destination.name).replace(destination)
            print(f"Сохранено {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1),
                        help="число потоков построения (по умолчанию до 4)")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads должен быть положительным числом")

    compiler = os.environ.get("CXX") or "g++"
    try:
        build_tables(compiler, args.threads)
    except FileNotFoundError as error:
        parser.exit(1, f"Сборка PDB 7–8 не завершена. Нужен GNU g++ с OpenMP: {error}\n")
    except (OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Сборка PDB 7–8 не завершена: {error}\n")


if __name__ == "__main__":
    main()
