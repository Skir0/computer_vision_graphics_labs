"""Лабораторная работа 4. Аппроксимация кубическими сплайнами.

Кубический сплайн (натуральные граничные условия) по узлам (x, y);
система уравнений для коэффициентов решается методом прогонки.

Сигнатура: splain_interpolation(x0, x, y, bc="natural")
    x0 - точки (равномерная сетка), в которых вычисляется сплайн;
    x, y - массивы координат исходных точек (узлов интерполяции);
    bc - граничные условия: "natural" (S''=0 на концах) или "clamped" (S'=0).
Возвращает массив значений сплайна в точках x0.

Демонстрация: y = tan(x) для x = 0, 1, ..., 10.
Синие точки - исходные данные, оранжевая кривая - сплайн.
"""

import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Метод прогонки (алгоритм Томаса)
# ----------------------------------------------------------------------
def solve_tridiagonal(lower, diag, upper, rhs):
    """Решает трёхдиагональную систему A * z = rhs методом прогонки.

    lower[i] - элемент под диагональю в строке i (lower[0] не используется);
    diag[i]  - элемент на диагонали;
    upper[i] - элемент над диагональю (upper[-1] не используется);
    rhs[i]   - правая часть.
    """
    n = len(diag)
    alpha = [0.0] * n                      # прогоночные коэффициенты
    beta = [0.0] * n

    # Прямой ход: исключаем нижнюю диагональ.
    alpha[0] = upper[0] / diag[0]
    beta[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denominator = diag[i] - lower[i] * alpha[i - 1]
        alpha[i] = upper[i] / denominator if i < n - 1 else 0.0
        beta[i] = (rhs[i] - lower[i] * beta[i - 1]) / denominator

    # Обратный ход: находим решение с конца.
    solution = [0.0] * n
    solution[-1] = beta[-1]
    for i in range(n - 2, -1, -1):
        solution[i] = beta[i] - alpha[i] * solution[i + 1]
    return solution


# ----------------------------------------------------------------------
# Кубический сплайн
# ----------------------------------------------------------------------
def spline_coefficients(x, y, bc="natural"):
    """Коэффициенты сплайна на каждом отрезке [x_i, x_{i+1}].

    S_i(t) = a_i + b_i*(t - x_i) + c_i*(t - x_i)^2 + d_i*(t - x_i)^3
    Возвращает массивы a, b, c, d длиной n-1 (n - число узлов).

    bc - граничные условия:
        "natural" - вторая производная на концах равна 0;
        "clamped" - первая производная на концах равна 0.
    """
    if bc not in ("natural", "clamped"):
        raise ValueError('bc должен быть "natural" или "clamped"')

    n = len(x)
    h = np.diff(x)                         # длины отрезков
    slope = np.diff(y) / h                 # разделённые разности (y_{i+1}-y_i)/h_i

    # Трёхдиагональная система для c_0 ... c_{n-1}.
    lower = [0.0] + [h[i - 1] for i in range(1, n - 1)] + [0.0]
    diag = [1.0] + [2.0 * (h[i - 1] + h[i]) for i in range(1, n - 1)] + [1.0]
    upper = [0.0] + [h[i] for i in range(1, n - 1)] + [0.0]
    rhs = [0.0] + [3.0 * (slope[i] - slope[i - 1]) for i in range(1, n - 1)] + [0.0]

    if bc == "clamped":                    # S'(x_0) = S'(x_{n-1}) = 0
        diag[0], upper[0], rhs[0] = 2.0 * h[0], h[0], 3.0 * slope[0]
        lower[-1], diag[-1], rhs[-1] = h[-1], 2.0 * h[-1], -3.0 * slope[-1]
    # Для "natural" крайние строки остаются «c = 0».

    c = np.array(solve_tridiagonal(lower, diag, upper, rhs))

    a = np.array(y[:-1], dtype=float)
    d = (c[1:] - c[:-1]) / (3.0 * h)
    b = slope - h * (c[1:] + 2.0 * c[:-1]) / 3.0
    return a, b, c[:-1], d


def splain_interpolation(x0, x, y, bc="natural"):
    """Значения кубического сплайна, построенного по узлам (x, y), в точках x0."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x0 = np.asarray(x0, dtype=float)

    if len(x) != len(y):
        raise ValueError("Массивы x и y должны быть одной длины")
    if len(x) < 2:
        raise ValueError("Нужно минимум два узла")
    if np.any(np.diff(x) <= 0):
        raise ValueError("Узлы x должны строго возрастать")
    eps = 1e-9 * (x[-1] - x[0])
    if np.any(x0 < x[0] - eps) or np.any(x0 > x[-1] + eps):
        raise ValueError("Точки x0 должны лежать внутри отрезка [x[0], x[-1]]")

    a, b, c, d = spline_coefficients(x, y, bc)

    # Для каждой точки находим отрезок, в который она попадает.
    segment = np.clip(np.searchsorted(x, x0, side="right") - 1, 0, len(x) - 2)
    t = x0 - x[segment]
    return a[segment] + t * (b[segment] + t * (c[segment] + t * d[segment]))


# ----------------------------------------------------------------------
# Основная программа
# ----------------------------------------------------------------------
def main():
    x = np.arange(0, 11)                   # узлы: 0, 1, ..., 10
    y = np.tan(x)                          # исходные данные
    x0 = np.linspace(0, 10, 500)           # равномерная сетка для графика

    y0 = splain_interpolation(x0, x, y, bc="natural")   # или bc="clamped"

    plt.figure("Кубический сплайн")
    plt.plot(x, y, "o", color="tab:blue", label="исходные данные tan(x)")
    plt.plot(x0, y0, color="tab:orange", label="кубический сплайн")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


if __name__ == "__main__":
    main()