"""Общий срок для пакетного запуска, включая скомпилированные вызовы."""
import subprocess
import sys
from time import monotonic

_WORKER = """
import sys
from pyatnashki.cli import main
main(sys.argv[2:], deadline=float(sys.argv[1]))
"""


def run_timed(argv, deadline):
    command = [sys.executable, "-u", "-c", _WORKER, str(deadline), *argv]
    if monotonic() >= deadline:
        return 124
    with subprocess.Popen(command) as worker:
        try:
            # Отдельный процесс позволяет остановить даже длинный Numba или C++ вызов.
            return worker.wait(timeout=max(0, deadline - monotonic()))
        except subprocess.TimeoutExpired:
            worker.kill()
            return 124
        except KeyboardInterrupt:
            worker.kill()
            return 130
