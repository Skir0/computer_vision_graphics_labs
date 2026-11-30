"""Лабораторная работа 2. Закрашивание многоугольников.

Метод заливки: затравочное заполнение (flood filling).
Сигнатура: flood_filling(x, y, fill, bcgrnd)
    x, y   - координаты внутренней (затравочной) точки;
    fill   - цвет закрашивания;
    bcgrnd - цвет границы фигуры.
"""

import turtle

WIDTH, HEIGHT = 800, 600          # размер растра в пикселях
BACKGROUND = "white"              # цвет фона
BORDER = "black"                  # цвет границы многоугольников
FILL_COLORS = ["green", "orange", "royalblue", "crimson", "gold"]

DEMO_SHAPES = [
    {   # выпуклый четырёхугольник, как на примере из методички
        "vertices": [(-60, 60), (100, 160), (330, -200), (-90, -170)],
        "seed": (50, -20),
        "color": "green",
    },
    {   # невыпуклая фигура (буква «Г»): метод работает и для неё
        "vertices": [(-380, 100), (-250, 100), (-250, -50),
                     (-150, -50), (-150, -130), (-380, -130)],
        "seed": (-300, 0),
        "color": "orange",
    },
]


class Raster:
    """Растровое «полотно», по которому работает алгоритм заливки."""

    def __init__(self, width, height, background):
        self.width = width
        self.height = height
        self.pixels = [[background] * width for _ in range(height)]
        # Горизонтальные отрезки, закрашенные последней заливкой:
        # (строка, x_левый, x_правый). Нужны для быстрой отрисовки.
        self.filled_spans = []

    def in_bounds(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height

    def draw_line(self, x0, y0, x1, y1, color):
        """Алгоритм Брезенхема: отрезок из 8-связных пикселей."""
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        step_x = 1 if x0 < x1 else -1
        step_y = 1 if y0 < y1 else -1
        error = dx - dy
        while True:
            if self.in_bounds(x0, y0):
                self.pixels[y0][x0] = color
            if (x0, y0) == (x1, y1):
                break
            doubled = 2 * error
            if doubled > -dy:
                error -= dy
                x0 += step_x
            if doubled < dx:
                error += dx
                y0 += step_y

    def draw_polygon(self, vertices, color):
        """Замкнутая ломаная по списку вершин (в пикселях растра)."""
        for i, (x0, y0) in enumerate(vertices):
            x1, y1 = vertices[(i + 1) % len(vertices)]
            self.draw_line(x0, y0, x1, y1, color)

    def flood_filling(self, x, y, fill, bcgrnd):
        """Затравочная заливка (построчная, 4-связная).

        Закрашивает область, содержащую точку (x, y), пока не встретит
        пиксель цвета границы bcgrnd или уже закрашенный пиксель fill.
        Возвращает количество закрашенных пикселей.
        """
        self.filled_spans = []
        stop_colors = {fill, bcgrnd}

        if not self.in_bounds(x, y) or self.pixels[y][x] in stop_colors:
            return 0

        painted = 0
        stack = [(x, y)]                      # стек затравок вместо рекурсии
        while stack:
            seed_x, seed_y = stack.pop()
            row = self.pixels[seed_y]
            if row[seed_x] in stop_colors:    # уже закрашено другой затравкой
                continue

            # 1. Расширяем затравку влево и вправо до границы.
            left = seed_x
            while left > 0 and row[left - 1] not in stop_colors:
                left -= 1
            right = seed_x
            while right < self.width - 1 and row[right + 1] not in stop_colors:
                right += 1

            # 2. Закрашиваем найденный горизонтальный отрезок.
            for px in range(left, right + 1):
                row[px] = fill
            painted += right - left + 1
            self.filled_spans.append((seed_y, left, right))

            # 3. Ищем новые затравки в строках выше и ниже.
            for next_y in (seed_y - 1, seed_y + 1):
                if 0 <= next_y < self.height:
                    self._push_seeds(left, right, next_y, stop_colors, stack)
        return painted

    def _push_seeds(self, left, right, y, stop_colors, stack):
        """Добавляет по одной затравке на каждый свободный участок строки."""
        row = self.pixels[y]
        previous_is_free = False
        for px in range(left, right + 1):
            is_free = row[px] not in stop_colors
            if is_free and not previous_is_free:
                stack.append((px, y))
            previous_is_free = is_free


def to_raster(x, y):
    """Координаты Turtle (центр, Y вверх) -> координаты растра (угол, Y вниз)."""
    return int(round(x)) + WIDTH // 2, HEIGHT // 2 - int(round(y))


def to_turtle(col, row):
    """Координаты растра -> координаты Turtle."""
    return col - WIDTH // 2, HEIGHT // 2 - row


def draw_hline(pen, row, left, right, color):
    """Рисует горизонтальную линию толщиной в один пиксель."""
    x_start, y = to_turtle(left, row)
    x_end, _ = to_turtle(right + 1, row)
    pen.color(color)
    pen.penup()
    pen.goto(x_start, y)
    pen.pendown()
    pen.goto(x_end, y)


def draw_border(pen, raster):
    """Выводит на экран все пиксели границы (по непрерывным отрезкам)."""
    for row in range(raster.height):
        line = raster.pixels[row]
        col = 0
        while col < raster.width:
            if line[col] == BORDER:
                start = col
                while col + 1 < raster.width and line[col + 1] == BORDER:
                    col += 1
                draw_hline(pen, row, start, col, BORDER)
            col += 1


def draw_filled_spans(pen, raster, color):
    """Выводит на экран отрезки, закрашенные последней заливкой."""
    for row, left, right in raster.filled_spans:
        draw_hline(pen, row, left, right, color)



def main():
    screen = turtle.Screen()
    screen.setup(WIDTH + 20, HEIGHT + 20)
    screen.title("Flood filling - закрашивание многоугольников")
    screen.tracer(0)                       # рисуем без анимации, обновляем вручную

    pen = turtle.Turtle(visible=False)
    pen.hideturtle()
    pen.pensize(1)

    raster = Raster(WIDTH, HEIGHT, BACKGROUND)

    for shape in DEMO_SHAPES:
        vertices = [to_raster(x, y) for x, y in shape["vertices"]]
        raster.draw_polygon(vertices, BORDER)
    draw_border(pen, raster)

    for shape in DEMO_SHAPES:
        seed_x, seed_y = to_raster(*shape["seed"])
        raster.flood_filling(seed_x, seed_y, shape["color"], BORDER)
        draw_filled_spans(pen, raster, shape["color"])
    screen.update()

    color_index = 0

    def on_click(x, y):
        nonlocal color_index
        color = FILL_COLORS[color_index % len(FILL_COLORS)]
        color_index += 1
        col, row = to_raster(x, y)
        if raster.flood_filling(col, row, color, BORDER):
            draw_filled_spans(pen, raster, color)
            screen.update()

    screen.onscreenclick(on_click)
    screen.mainloop()


if __name__ == "__main__":
    main()