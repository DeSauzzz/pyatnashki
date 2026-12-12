"""Связь с опциональными ядрами поиска на C++."""
import ctypes as ct
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from sys import maxsize
from threading import RLock

from .search import cost_bound

LIBRARY_PATH = Path(__file__).with_name("_search_native.so")
_ABI_VERSION = 1
# В C++ число ходов и позиции в хранилище представлены знаковыми int32.
_MAX_NODES = 1 << 28
_MOVES = ct.c_int16 * 512
_PROGRESS = ct.CFUNCTYPE(ct.c_int32, ct.POINTER(ct.c_int16), ct.c_int32, ct.c_int32, ct.c_int64)
_active = ContextVar("native_search", default=None)


class NativeSearchError(Exception):
    """Запрошенное нативное ядро недоступно."""


class _Tables(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in (
            "conflicts", "walking", "walking_edges", "weighted", "weighted_shifts",
            "pdb0", "pdb1", "pdb2", "groups", "shifts", "perimeter",
        )
    ]


class _Options(ct.Structure):
    _fields_ = [
        ("costs", ct.c_int64 * 4),
        ("pdb_key", ct.c_uint64),
        ("cutoff_cost", ct.c_int64),
        ("cutoff_steps", ct.c_int64),
        *[
            (name, ct.c_int32)
            for name in ("blank", "limit", "row_id", "col_id", "weight", "keep", "phase", "storage")
        ],
    ]


class _Result(ct.Structure):
    _fields_ = [
        ("lower", ct.c_int64),
        ("code", ct.c_int32),
        ("expanded", ct.c_int32),
        ("length", ct.c_int32),
    ]


class _IdaTables(ct.Structure):
    _fields_ = [
        ("walking", ct.c_void_p), ("edges", ct.c_void_p),
        ("weighted", ct.c_void_p), ("weighted_shifts", ct.c_void_p),
        ("unit", ct.c_void_p * 3),
        ("unit_shifts", ct.c_void_p), ("reflected_shifts", ct.c_void_p), ("perimeter", ct.c_void_p),
    ]


class _IdaWorkspace(ct.Structure):
    _fields_ = [
        *((name, ct.c_void_p) for name in ("keys", "paid", "lengths", "stamps",
                                         "proof_keys", "proof_previous", "proof_bounds")),
        ("mask", ct.c_int32), ("proof_mask", ct.c_int32),
    ]


class _IdaPrices(ct.Structure):
    _fields_ = [("costs", ct.c_int64 * 4), *((name, ct.c_int64) for name in ("a", "b", "divisor", "inverse"))]


class _IdaLimit(ct.Structure):
    _fields_ = [
        ("bound", ct.c_int64), ("cost_cap", ct.c_int64),
        ("stamp", ct.c_int32), ("nodes", ct.c_int32), ("check_length", ct.c_int32),
    ]


_MAX_WEIGHTED_COST = (2**63 - 1) // 4


def _pointer(array):
    return None if array is None else array.ctypes.data


def _moves(buffer, length):
    return [(move >> 2, move & 3) for move in buffer[:length]]


class _NativeSearch:
    def __init__(self, live_progress=False, weighted_ida=False):
        integer, pointer = ct.c_int32, ct.c_void_p
        try:
            library = ct.CDLL(str(LIBRARY_PATH))
            library.search_abi_version.argtypes = []
            library.search_abi_version.restype = integer
            if library.search_abi_version() != _ABI_VERSION:
                raise NativeSearchError("версия библиотеки поиска не совпадает")
            library.prepare_perimeter.argtypes = [pointer, pointer, integer]
            library.prepare_perimeter.restype = pointer
            library.free_perimeter.argtypes = [pointer]
            library.free_perimeter.restype = None
            library.run_astar.argtypes = [
                ct.c_uint64, ct.POINTER(_Options), ct.POINTER(_Tables), pointer, integer,
            ]
            library.run_astar.restype = _Result
            self.run_astar_with_progress = getattr(library, "run_astar_with_progress", None)
            if self.run_astar_with_progress is not None:
                self.run_astar_with_progress.argtypes = [*library.run_astar.argtypes, _PROGRESS]
                self.run_astar_with_progress.restype = _Result
            elif live_progress:
                raise NativeSearchError("C++-ядра не поддерживают контрольные точки внутри A*")
            library.run_ida.argtypes = [
                ct.c_uint64, integer, pointer, pointer, pointer, pointer, pointer, pointer, integer, pointer,
            ]
            library.run_ida.restype = _Result
            self.run_weighted_ida = getattr(library, "run_weighted_ida", None)
            self.run_weighted_forest = getattr(library, "run_weighted_forest", None)
            if self.run_weighted_ida is not None and self.run_weighted_forest is not None:
                descriptors = [ct.POINTER(_IdaTables), ct.POINTER(_IdaWorkspace),
                               ct.POINTER(_IdaPrices), ct.POINTER(_IdaLimit), pointer]
                self.run_weighted_ida.argtypes = [ct.c_uint64, ct.c_uint64, integer, integer, integer, *descriptors]
                self.run_weighted_forest.argtypes = [pointer, integer, *descriptors, integer, ct.POINTER(integer)]
                self.run_weighted_ida.restype = self.run_weighted_forest.restype = _Result
            elif weighted_ida:
                raise NativeSearchError("C++-ядра не поддерживают взвешенный IDA*")
        except (OSError, AttributeError, NativeSearchError) as error:
            raise NativeSearchError(
                f"не удалось загрузить C++-ядра. Выполните python -m tools.build_native. {error}"
            ) from error
        self.library = library
        self.live_progress = live_progress
        self.use_weighted_ida = weighted_ida
        self.perimeters = OrderedDict()
        self.lock = RLock()

    def _perimeter_pointer(self, perimeter):
        key = id(perimeter)
        if key in self.perimeters:
            self.perimeters.move_to_end(key)
            return self.perimeters[key][1]
        from .search_numba import _perimeter_arrays

        states, labels = _perimeter_arrays(perimeter)
        address = self.library.prepare_perimeter(_pointer(states), _pointer(labels), len(states))
        if address:
            self.perimeters[key] = perimeter, address
            if len(self.perimeters) > 4:
                _, (_, old) = self.perimeters.popitem(last=False)
                self.library.free_perimeter(old)
        return address

    def close(self):
        with self.lock:
            for _, address in self.perimeters.values():
                self.library.free_perimeter(address)
            self.perimeters.clear()

    def astar(self, args, max_nodes, tables, *, weight, cutoff, keep_candidate, compact, perimeter,
              weighted_args, unit_pdb, phase_nodes, progress=None):
        state, blank, _, _, costs = args
        max_weight = 3 if phase_nodes else weight or 1
        if not 0 < max_nodes <= _MAX_NODES or cost_bound(4, 4, max_nodes, costs) > (2**63 - 1) // max_weight:
            return None
        _, _, conflicts, (walking, edges), ids = tables
        (weighted, weighted_shifts), pdb_key = weighted_args if weighted_args else ((None, None), 0)
        pdb, groups, shifts = unit_pdb if unit_pdb is not None else ((None,) * 3, None, None)
        cutoff_cost, cutoff_steps = cutoff if cutoff is not None else (-1, 0)
        options = _Options((ct.c_int64 * 4)(*costs), int(pdb_key), cutoff_cost, cutoff_steps,
                           blank, max_nodes, *ids, weight or 1, keep_candidate, phase_nodes or 0, compact)
        moves = _MOVES()
        arrays = (conflicts, walking, edges, weighted, weighted_shifts, *pdb, groups, shifts)
        error = None

        def publish(buffer, length, expanded, lower):
            nonlocal error
            try:
                progress(_moves(buffer, length), expanded, lower)
            except BaseException as failure:
                # ctypes не возвращает исключения из обратных вызовов.
                error = failure
                return 1
            return 0

        with self.lock:
            address = None if perimeter is None else self._perimeter_pointer(perimeter)
            if perimeter is not None and not address:
                return None
            table_pointers = _Tables(*map(_pointer, arrays), address)
            arguments = int(state), ct.byref(options), ct.byref(table_pointers), moves, len(moves)
            if progress is not None and self.live_progress:
                result = self.run_astar_with_progress(*arguments, _PROGRESS(publish))
            else:
                result = self.library.run_astar(*arguments)
        if error is not None:
            raise error
        if result.code < 0:
            return None
        return result.code, _moves(moves, result.length), result.expanded, result.lower

    def ida(self, state, blank, keys, tables, groups, shifts, max_nodes):
        if not 0 < max_nodes <= _MAX_NODES:
            return None
        moves = _MOVES()
        result = self.library.run_ida(int(state), blank, _pointer(keys), *map(_pointer, tables),
                                      _pointer(groups), _pointer(shifts), max_nodes, moves)
        if result.code < 0:
            return None
        return result.code, _moves(moves, result.length), result.expanded

    def weighted_ida(self, costs, walking, perimeter, weighted, unit, reflected, workspace, pairs,
                     depth, *, proofs=None, prefix_limit=0):
        if not self.use_weighted_ida:
            return None
        # Граница учитывает префикс A*, стек IDA* и возможный хвост из таблицы.
        max_steps = prefix_limit + depth + len(perimeter)
        if cost_bound(4, 4, max_steps, costs) > _MAX_WEIGHTED_COST:
            return None
        return _WeightedIda(self, costs, walking, perimeter, weighted, unit, reflected, workspace,
                            pairs, depth, proofs)


class _WeightedIda:
    def __init__(self, backend, costs, walking, perimeter, weighted, unit, reflected, workspace, pairs,
                 depth, proofs):
        self.backend = backend
        self.perimeter = perimeter
        pdb = (None, None, None)
        unit_shifts = reflected_shifts = None
        if unit is not None:
            pdb, groups, shifts = unit
            _, ref_groups, ref_shifts = reflected
            unit_shifts = 24 * groups + shifts
            reflected_shifts = 24 * ref_groups + ref_shifts
        self.tables = _IdaTables(*map(_pointer, (*walking, *weighted)),
                                 (ct.c_void_p * 3)(*map(_pointer, pdb)),
                                 _pointer(unit_shifts), _pointer(reflected_shifts), None)
        proof_arrays = proofs if proofs is not None else (None, None, None)
        self.workspace = _IdaWorkspace(*map(_pointer, (*workspace, *proof_arrays)),
                                       len(workspace[0]) - 1, len(proofs[0]) - 1 if proofs is not None else 0)
        self.prices = _IdaPrices((ct.c_int64 * 4)(*costs), *pairs)
        self.arrays = (walking, weighted, pdb, unit_shifts, reflected_shifts, workspace, proofs)
        # Хвост следует по состояниям таблицы до цели, поэтому достаточно её размера.
        self.moves = (ct.c_int16 * (depth + len(perimeter)))()
        self.sort_roots = True

    def _run(self, kernel, root_args, stamp, bound, cost_cap, check_length, nodes, *out):
        # В вычислении фиксированной цены используется удвоенный бюджет.
        if not 0 <= bound <= _MAX_WEIGHTED_COST or (
            (check_length or cost_cap != maxsize) and not 0 <= cost_cap <= _MAX_WEIGHTED_COST
        ):
            return None
        limit = _IdaLimit(bound, cost_cap, stamp, nodes, check_length)
        with self.backend.lock:
            self.tables.perimeter = self.backend._perimeter_pointer(self.perimeter)
            if not self.tables.perimeter:
                return None
            result = kernel(*root_args, ct.byref(self.tables), ct.byref(self.workspace),
                            ct.byref(self.prices), ct.byref(limit), self.moves, *out)
        return result.code, _moves(self.moves, result.length), result.expanded, result.lower

    def contour(self, start, key, blank, ids, stamp, bound, cost_cap, check_length, nodes):
        return self._run(self.backend.run_weighted_ida, (int(start), int(key), blank, *ids),
                         stamp, bound, cost_cap, check_length, nodes)

    def forest(self, roots, stamp, bound, cost_cap, check_length, nodes):
        winner = ct.c_int32(-1)
        result = self._run(self.backend.run_weighted_forest, (_pointer(roots), len(roots)),
                           stamp, bound, cost_cap, check_length, nodes, self.sort_roots, ct.byref(winner))
        if result is None:
            return None
        self.sort_roots = False
        return (*result, winner.value)


def active_native():
    return _active.get()


@contextmanager
def native_backend(enabled=True, *, live_progress=False, weighted_ida=False):
    """Активирует C++ для одного запуска, включая обработку каталога."""
    backend = _NativeSearch(live_progress, weighted_ida) if enabled else None
    token = _active.set(backend)
    try:
        yield
    finally:
        _active.reset(token)
        if backend is not None:
            backend.close()
