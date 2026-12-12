"""Дисковый кэш для воспроизводимых таблиц IDA*."""
import os
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
from zlib import crc32


class PDBCacheError(Exception):
    """Недоступная таблица шаблонов."""


def cache_path(filename="pdb-663-v1.bin"):
    override = os.environ.get("PYATNASHKI_PDB_CACHE_DIR")
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    directory = Path(override) if override else Path(root) / "pyatnashki"
    return directory / filename


def payload_info(stream):
    """Размер и CRC32 полезной нагрузки от текущей позиции до конца."""
    size = checksum = 0
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        size += len(chunk)
        checksum = crc32(chunk, checksum)
    return size, checksum


def read_mapped_table(path, size):
    import numpy as np

    rebuild = "Соберите PDB 7–8 командой python -m tools.build_pdb78"
    try:
        with path.open("rb") as stream:
            checksum = stream.read(4)
            if len(checksum) == 4 and payload_info(stream) == (size, int.from_bytes(checksum, "little")):
                return np.memmap(stream, dtype=np.uint8, mode="r", offset=4, shape=(size,))
    except (OSError, ValueError) as error:
        raise PDBCacheError(f"не удалось открыть {path}. {rebuild}") from error
    raise PDBCacheError(f"повреждён файл {path}. {rebuild}")


def read_table(path, size):
    import numpy as np

    try:
        with path.open("rb") as stream:
            checksum = stream.read(4)
            if len(checksum) != 4 or os.fstat(stream.fileno()).st_size != size + 4:
                return None
            # Процессы поиска делят страницы файла. Локальная запись
            # сохранила бы частную копию страницы, не меняя кэш.
            table = np.memmap(stream, dtype=np.uint8, mode="c", offset=4, shape=(size,))
            if crc32(table) == int.from_bytes(checksum, "little"):
                return table
    except (OSError, ValueError):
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
