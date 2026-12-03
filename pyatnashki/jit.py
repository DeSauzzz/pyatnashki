"""Декоратор njit: numba, если установлена, иначе исполнение тем же кодом в Python."""
try:
    from numba import njit
    NUMBA = True
except ImportError:
    NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f

__all__ = ["njit", "NUMBA"]
