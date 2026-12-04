"""Дисковый кэш для воспроизводимых таблиц IDA*."""
import os
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from zlib import crc32

import numpy as np


def cache_path():
    override = os.environ.get("PYATNASHKI_PDB_CACHE_DIR")
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    directory = Path(override) if override else Path(root) / "pyatnashki"
    return directory / "pdb-663-v1.bin"


def read_table(path, size):
    try:
        with path.open("rb") as stream:
            checksum = stream.read(4)
            table = np.empty(size, np.uint8)
            if len(checksum) != 4 or stream.readinto(table) != size or stream.read(1):
                return None
            if crc32(table) == int.from_bytes(checksum, "little"):
                return table
    except OSError:
        pass
    return None


def write_table(path, table):
    # Читающие процессы видят только полностью записанные файлы.
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(crc32(table).to_bytes(4, "little"))
            stream.write(table)
        temporary.replace(path)
    except OSError:
        # При отсутствии доступа решатель может использовать таблицу в памяти.
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
