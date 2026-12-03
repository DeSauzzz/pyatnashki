"""Сверка решателя с независимым полным перебором (Дейкстра) на случайных полях.

Запуск из корня проекта: python tools/verify_optimality.py [число позиций на размер]
Проверяется: критерий разрешимости, корректность ходов, достижение конечного
расположения, минимальность числа ходов и (при равном числе ходов) стоимости."""
import heapq
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyatnashki.model import Problem                      # noqa: E402
from pyatnashki.solver import check_order, cost_of, is_solvable, solve_optimal  # noqa: E402


def brute_force(N, M, board, cost):
    """(число ходов, стоимость) оптимального решения или None."""
    n = N * M
    goal = tuple(list(range(1, n)) + [0])
    start = tuple(board)
    dist = {start: (0, 0)}
    pq = [(0, 0, start)]
    while pq:
        m, c, s = heapq.heappop(pq)
        if dist[s] < (m, c):
            continue
        if s == goal:
            return m, c
        b = s.index(0)
        r, cc = divmod(b, M)
        for j, d, ok in ((b - M, 1, r > 0), (b + M, 0, r < N - 1), (b - 1, 3, cc > 0), (b + 1, 2, cc < M - 1)):
            if not ok:
                continue
            t = list(s)
            t[b], t[j] = t[j], 0
            t = tuple(t)
            nd = (m + 1, c + cost[d])
            if t not in dist or nd < dist[t]:
                dist[t] = nd
                heapq.heappush(pq, (nd[0], nd[1], t))
    return None


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    rnd = random.Random(2026)
    sizes = [(2, 2), (1, 5), (4, 1), (2, 3), (3, 2), (2, 4), (3, 3)]
    checked = solvable = errors = 0
    for N, M in sizes:
        for _ in range(reps):
            board = list(range(N * M))
            rnd.shuffle(board)
            cost = [rnd.choice([0, 1, 1, 2, 3, 5, 10]) for _ in range(4)]
            prob = Problem(N=N, M=M, board=board, cost=cost, cost_given=True)
            ref = brute_force(N, M, board, cost)
            checked += 1
            if (ref is not None) != is_solvable(prob):
                errors += 1
                print("разрешимость не совпала:", N, M, board)
                continue
            if ref is None:
                continue
            solvable += 1
            code, moves, _ = solve_optimal(prob, 10 ** 7)
            prob.order = moves
            chk = check_order(prob)
            got = (len(moves), cost_of(cost, chk.counts))
            if code != 0 or chk.code != 0 or chk.final != list(range(1, N * M)) + [0] or got != ref:
                errors += 1
                print("РАСХОЖДЕНИЕ:", N, M, board, cost, "перебор", ref, "A*", got)
    print(f"позиций: {checked}, из них разрешимых: {solvable}, расхождений: {errors}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
