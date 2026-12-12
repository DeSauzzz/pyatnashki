"""Собрать опциональные ядра C++ для Linux и WSL."""
import argparse
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from pyatnashki.native_search import LIBRARY_PATH


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("сборка C++-ядер поддерживается в Linux и WSL")
    source = LIBRARY_PATH.parent / "_native" / "kernels.cpp"
    compiler = os.environ.get("CXX") or "g++"
    try:
        with TemporaryDirectory(prefix="native-build-", dir=LIBRARY_PATH.parent) as directory:
            binary = Path(directory) / LIBRARY_PATH.name
            subprocess.run([compiler, "-std=c++20", "-O3", "-DNDEBUG", "-march=native",
                            "-fPIC", "-shared", str(source), "-o", str(binary)], check=True)
            binary.replace(LIBRARY_PATH)
    except (OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Сборка C++-ядер не завершена. Нужен компилятор C++20. {error}\n")
    print(f"Сохранено {LIBRARY_PATH}")


if __name__ == "__main__":
    main()
