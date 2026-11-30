"""Лабораторная работа 3. Отсечение объектов.

Алгоритм отсечения Сазерленда-Ходжмана (Sutherland-Hodgman).
Сигнатура: runSutherlandHogman(poly, shape)
    poly  - отсекаемый многоугольник (список вершин (x, y));
    shape - окно отсечения: выпуклый многоугольник (список вершин).
Функция возвращает отсечённый многоугольник в виде списка вершин
(пустой список, если многоугольник целиком вне окна).
"""

import turtle

# Демонстрационные данные в координатах Turtle (центр окна = (0, 0), Y вверх).
POLYGON = [(-220, -60), (-60, 110), (170, 20)]               # треугольник
WINDOW = [(-100, -20), (0, -20), (0, 70), (-100, 70)]        # прямоугольное окно

POLY_COLOR = "black"
WINDOW_COLOR = "blue"
RESULT_COLOR = "red"


def signed_area(points):
    """Удвоенная ориентированная площадь (формула шнурка).

    > 0 - вершины идут против часовой стрелки, < 0 - по часовой.
    """
    total = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return total


def is_inside(point, edge_start, edge_end):
    """Точка лежит слева от ребра (edge_start -> edge_end) или на нём.

    Для окна, обходимого против часовой стрелки, «слева» = «внутри».
    Определяется знаком векторного произведения.
    """
    (px, py), (ax, ay), (bx, by) = point, edge_start, edge_end
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax) >= 0


def intersection(p1, p2, edge_start, edge_end):
    """Точка пересечения отрезка p1-p2 с ПРЯМОЙ, проходящей через ребро окна.

    Вызывается, только когда p1 и p2 лежат по разные стороны прямой,
    поэтому знаменатель не равен нулю.
    """
    (x1, y1), (x2, y2) = p1, p2
    (ax, ay), (bx, by) = edge_start, edge_end

    # Расстояния (со знаком, с точностью до множителя) от p1 и p2 до прямой.
    d1 = (bx - ax) * (y1 - ay) - (by - ay) * (x1 - ax)
    d2 = (bx - ax) * (y2 - ay) - (by - ay) * (x2 - ax)
    t = d1 / (d1 - d2)                     # параметр точки на отрезке p1-p2
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


# ----------------------------------------------------------------------
# Алгоритм Сазерленда-Ходжмана
# ----------------------------------------------------------------------
def clip_by_edge(vertices, edge_start, edge_end):
    """Отсекает многоугольник одной границей окна (полуплоскостью)."""
    result = []
    previous = vertices[-1]                # начинаем с ребра «последняя -> первая»
    for current in vertices:
        current_in = is_inside(current, edge_start, edge_end)
        previous_in = is_inside(previous, edge_start, edge_end)

        if current_in:
            if not previous_in:            # вход в полуплоскость
                result.append(intersection(previous, current, edge_start, edge_end))
            result.append(current)         # текущая вершина внутри
        elif previous_in:                  # выход из полуплоскости
            result.append(intersection(previous, current, edge_start, edge_end))
        previous = current
    return result


def runSutherlandHogman(poly, shape):
    """Отсекает многоугольник poly выпуклым окном shape.

    Многоугольник последовательно отсекается каждой границей окна;
    результат одного шага является входом следующего.
    """
    window = list(shape)
    if signed_area(window) < 0:            # приводим обход окна к «против часовой»
        window.reverse()

    result = list(poly)
    for i, edge_start in enumerate(window):
        if not result:                     # ничего не осталось - дальше нет смысла
            break
        edge_end = window[(i + 1) % len(window)]
        result = clip_by_edge(result, edge_start, edge_end)
    return result

def draw_polygon(pen, points, color, width):
    """Рисует замкнутый многоугольник по списку вершин."""
    if not points:
        return
    pen.color(color)
    pen.pensize(width)
    pen.penup()
    pen.goto(points[0])
    pen.pendown()
    for point in points[1:] + [points[0]]:
        pen.goto(point)
    pen.penup()


def main():
    screen = turtle.Screen()
    screen.setup(820, 620)
    screen.title("Отсечение Сазерленда-Ходжмана")
    screen.tracer(0)

    pen = turtle.Turtle(visible=False)

    clipped = runSutherlandHogman(POLYGON, WINDOW)
    print("Вершины отсечённого многоугольника:")
    for x, y in clipped:
        print(f"  ({x:.2f}, {y:.2f})")

    draw_polygon(pen, POLYGON, POLY_COLOR, 3)      # исходный многоугольник
    draw_polygon(pen, WINDOW, WINDOW_COLOR, 3)     # окно отсечения
    draw_polygon(pen, clipped, RESULT_COLOR, 3)    # результат поверх
    screen.update()
    screen.mainloop()


if __name__ == "__main__":
    main()