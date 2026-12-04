"""Тексты файлов результатов."""
from .config import BAD_FORMAT_TEXT, DIRS, NO_SOLUTION_TEXT


def bad_format(reason):
    return f"{BAD_FORMAT_TEXT}\n-- {reason}\n"


def no_solution():
    return NO_SOLUTION_TEXT + "\n"


def node_limit(max_nodes):
    return f"Превышен лимит поиска ({max_nodes} узлов)\n"


def solution(prob, moves, st):
    """DATA + COST + ORDER + строка с целевой функцией."""
    w = len(str(prob.tiles))
    out = ["DATA", f"SIZE {prob.N} {prob.M}"]
    for r in range(prob.N):
        row = prob.board[r * prob.M:(r + 1) * prob.M]
        out.append(" ".join(("=" if v == 0 else str(v)).rjust(w) for v in row))
    out += ["/", "COST", " ".join(map(str, prob.cost)) + " /", "ORDER"]
    out += [f"{t} {DIRS[d]}" for t, d in moves]
    out.append("/")
    c = st.counts
    out.append(f"-- ходов {len(moves)} (U {c[0]}, D {c[1]}, L {c[2]}, R {c[3]}), "
               f"стоимость {st.cost}, P = {st.P}, F = {st.F}")
    out.append("-- " + max_score(st.max_F))
    return "\n".join(out) + "\n"


def check_error(k, tile, d, code):
    direction = DIRS[d] if 0 <= d < len(DIRS) else str(d)
    why = {1: f"фишки {tile} нет на поле",
           2: f"фишка {tile} при ходе {direction} выходит за пределы поля",
           3: f"клетка в направлении {direction} от фишки {tile} не свободна",
           4: f"недопустимое направление {direction}"}[code]
    return f"ORDER некорректен: ход {k + 1} ({tile} {direction}): {why}", why


def max_score(value):
    return f"Максимум F = {value}"


def check_ok(n_moves, cost, P, F):
    return f"ORDER корректен: ходов {n_moves}, стоимость {cost}, P = {P}, F = {F}"


def check_incomplete(P, tiles, cost, F):
    return (f"ORDER корректен, но не приводит к конечному расположению: на своих местах "
            f"{P} из {tiles} фишек, стоимость {cost}, F = {F}")
