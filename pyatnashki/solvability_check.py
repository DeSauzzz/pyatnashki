'''Проверка достижимости решения.'''

import numpy as np
from numba import njit
from .model import Problem


@njit
def permutation_parity(p: np.ndarray):
    '''
    Вычислить, является ли перестановка чётной

    p: np.ndarray любой размерности,
    содержащий n чисел от 0 до (n - 1)
    '''
    p = p.flat
    l = len(p)
    even = True
    seen = np.zeros(l, dtype='bool')
    for i in range(l):
        seen[i] = True
        j = p[i]
        while not seen[j]:
            seen[j] = True
            j = p[i]
            even = not even
    return even


def solution_exists(problem: Problem):
    N = problem.N
    M = problem.M
    board = np.array(problem.board, dtype='uint32')

    #  - погоди, жека, а ничё, что фишки
    # пронумерованы с единицы и у пустой номер 0?
    # разве не чепуха получится, а чётность перестановки фишек?
    wrong_parity = permutation_parity(board)

    #  - вы правы, но эта чепуха отличается от настоящей чётности
    # только тогда, когда количество клеток чётно
    parity = wrong_parity == problem.cells % 2

    #  - какога чёрта тут происходит?
    a, b = np.unravel_index(problem.tiles - board.argmin(), (N, M))

    #  - я бы всё равно использовал np.unravel_index() для
    # вычисления координат, и так я смог одним взмахом
    # отразить обе координаты
    taxicab_distance_from_lower_right_corner = a + b

    # it's all very pythonic
    return (taxicab_distance_from_lower_right_corner + parity) % 2 == 1


def test123():
    # a = np.array([[1,2,3,4],[5,6,7,8],[9,10,11,12],[13,14,15,0]], dtype='uint32')
    # a = np.array([[1,2,3,4],[5,10,7,8],[9,6,11,12],[13,14,15,0]], dtype='uint32')

    a = np.array([[1,2,3,4],[5,6,0,8],[9,10,7,11]], dtype='uint32')
    # a = np.array([[1,2,3,4],[6,5,0,8],[9,10,7,11]], dtype='uint32')

    # a = np.array([[1,2,3],[4,5,6],[7,8,0]], dtype='uint32')
    # a = np.array([[1,2,3],[4,5,6],[8,7,0]], dtype='uint32')

    problem = Problem(board=a, N=a.shape[0], M=a.shape[1], cost=[], cost_given=False)
    print(a, solution_exists(problem))
