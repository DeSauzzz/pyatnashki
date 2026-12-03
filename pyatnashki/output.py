"""Тексты файлов результатов."""
from .config import BAD_FORMAT_TEXT, DIRS, MAX_CELLS, NO_SOLUTION_TEXT
from .solver import move_stats


def bad_format(reason):
    return f"{BAD_FORMAT_TEXT}\n-- {reason}\n"


def no_solution():
    return NO_SOLUTION_TEXT + "\n"


def too_large():
    return f"Поле слишком велико для точного метода (N*M > {MAX_CELLS})\n"


def node_limit(max_nodes):
    return f"Превышен лимит поиска ({max_nodes} узлов)\n"


def solution(prob, moves):
    """DATA + COST + ORDER + строка с целевой функцией."""
    w = len(str(prob.tiles))
    out = ["DATA", f"SIZE {prob.N} {prob.M}"]
    for r in range(prob.N):
        row = prob.board[r * prob.M:(r + 1) * prob.M]
        out.append(" ".join(("=" if v == 0 else str(v)).rjust(w) for v in row))
    out += ["/", "COST", " ".join(map(str, prob.cost)) + " /", "ORDER"]
    out += [f"{t} {DIRS[d]}" for t, d in moves]
    out.append("/")
    st = move_stats(prob, moves)
    c = st.counts
    out.append(f"-- ходов {len(moves)} (U {c[0]}, D {c[1]}, L {c[2]}, R {c[3]}), "
               f"стоимость {st.cost}, P = {st.P}, F = {st.F}")
    return "\n".join(out) + "\n"


def check_error(k, tile, d, code):
    why = {1: f"фишки {tile} нет на поле",
           2: f"фишка {tile} при ходе {DIRS[d]} выходит за пределы поля",
           3: f"клетка в направлении {DIRS[d]} от фишки {tile} не свободна"}[code]
    return f"ORDER некорректен: ход {k + 1} ({tile} {DIRS[d]}): {why}", why


def check_ok(n_moves, cost, P, F):
    return f"ORDER корректен: ходов {n_moves}, стоимость {cost}, P = {P}, F = {F}"


def check_incomplete(P, tiles):
    return (f"ORDER корректен, но не приводит к конечному расположению: на своих местах "
            f"{P} из {tiles} фишек; целевая функция не рассчитывается")


def optimum_note(stats, n_moves):
    return f"-- оптимальное решение: ходов {n_moves}, стоимость {stats.cost}, F = {stats.F}"
