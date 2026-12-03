"""Двоичная куча на массивах (открытый список A*): приоритет (f, -g)."""
import numpy as np

from ..jit import njit


@njit(cache=True)
def heap_new(capacity):
    return (np.empty(capacity, np.int64), np.empty(capacity, np.int64),
            np.empty(capacity, np.int64))


@njit(cache=True)
def heap_less(af, ag, bf, bg):
    """Меньший f; при равенстве - больший g (более глубокий узел), это ускоряет A*."""
    if af != bf:
        return af < bf
    return ag > bg


@njit(cache=True)
def heap_push(qf, qg, qn, size, f, g, node):
    """Вставка; возвращает (qf, qg, qn, новый размер) - массивы могут быть увеличены."""
    if size == qf.shape[0]:
        cap = size * 2
        tf = np.empty(cap, np.int64); tf[:size] = qf; qf = tf
        tg = np.empty(cap, np.int64); tg[:size] = qg; qg = tg
        tn = np.empty(cap, np.int64); tn[:size] = qn; qn = tn
    i = size
    while i > 0:
        p = (i - 1) // 2
        if heap_less(f, g, qf[p], qg[p]):
            qf[i] = qf[p]
            qg[i] = qg[p]
            qn[i] = qn[p]
            i = p
        else:
            break
    qf[i] = f
    qg[i] = g
    qn[i] = node
    return qf, qg, qn, size + 1


@njit(cache=True)
def heap_pop(qf, qg, qn, size):
    """Извлечение минимума; возвращает (f, g, узел, новый размер)."""
    rf = qf[0]
    rg = qg[0]
    rn = qn[0]
    size -= 1
    if size > 0:
        lf = qf[size]
        lg = qg[size]
        ln = qn[size]
        i = 0
        while True:
            l = 2 * i + 1
            if l >= size:
                break
            r = l + 1
            m = l
            if r < size and heap_less(qf[r], qg[r], qf[l], qg[l]):
                m = r
            if heap_less(qf[m], qg[m], lf, lg):
                qf[i] = qf[m]
                qg[i] = qg[m]
                qn[i] = qn[m]
                i = m
            else:
                break
        qf[i] = lf
        qg[i] = lg
        qn[i] = ln
    return rf, rg, rn, size
