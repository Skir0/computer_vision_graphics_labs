import numpy as np
from PIL import Image


class Raster:
    def __init__(self, width: int, height: int, background=(255, 255, 255)):
        self.width = width
        self.height = height
        self.pixels = np.empty((height, width, 3), dtype=np.uint8)
        self.pixels[:, :] = background
        self.color = (0, 0, 0)

    def setColor(self, color) -> None:
        self.color = tuple(color)

    def setPixel(self, x: int, y: int) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            self.pixels[y, x] = self.color

    def save(self, path: str) -> None:
        Image.fromarray(self.pixels, "RGB").save(path)

    # ---------- отрезок ----------
    def drawLine(self, x1: int, y1: int, x2: int, y2: int) -> None:
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1      # направление по x
        sy = 1 if y1 < y2 else -1      # направление по y
        err = dx - dy                  # накопленная ошибка
        x, y = x1, y1
        while True:
            self.setPixel(x, y)
            if x == x2 and y == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy

    # ---------- окружность ----------
    def drawCircle(self, xc: int, yc: int, r: int) -> None:
        x, y = 0, r
        d = 3 - 2 * r                  # начальный параметр решения
        while y >= x:
            self._circlePoints(xc, yc, x, y)
            if d < 0:
                d += 4 * x + 6
            else:
                d += 4 * (x - y) + 10
                y -= 1
            x += 1

    def _circlePoints(self, xc: int, yc: int, x: int, y: int) -> None:
        for px, py in ((x, y), (y, x)):
            self.setPixel(xc + px, yc + py)
            self.setPixel(xc - px, yc + py)
            self.setPixel(xc + px, yc - py)
            self.setPixel(xc - px, yc - py)

    # ---------- эллипс ----------
    def drawEllipse(self, xc: int, yc: int, a: int, b: int) -> None:
        a2, b2 = a * a, b * b
        x, y = 0, b
        # область 1: идём по x, пока 2*b^2*x < 2*a^2*y
        d = 4 * b2 - 4 * a2 * b + a2
        while 2 * b2 * x < 2 * a2 * y:
            self._ellipsePoints(xc, yc, x, y)
            if d < 0:
                d += 4 * b2 * (2 * x + 3)
            else:
                d += 4 * b2 * (2 * x + 3) - 8 * a2 * (y - 1)
                y -= 1
            x += 1
        # область 2: идём по y вниз до y = 0
        d = b2 * (2 * x + 1) ** 2 + 4 * a2 * (y - 1) ** 2 - 4 * a2 * b2
        while y >= 0:
            self._ellipsePoints(xc, yc, x, y)
            if d > 0:
                d += 4 * a2 * (-2 * y + 3)
            else:
                d += 4 * b2 * (2 * x + 2) + 4 * a2 * (-2 * y + 3)
                x += 1
            y -= 1

    def _ellipsePoints(self, xc: int, yc: int, x: int, y: int) -> None:
        self.setPixel(xc + x, yc + y)
        self.setPixel(xc - x, yc + y)
        self.setPixel(xc + x, yc - y)
        self.setPixel(xc - x, yc - y)


if __name__ == "__main__":
    img = Raster(400, 300)
    img.setColor((255, 0, 0))
    img.drawLine(10, 10, 390, 60)
    img.drawLine(20, 280, 80, 20)
    img.drawLine(390, 290, 300, 150)
    img.setColor((0, 0, 255))
    img.drawCircle(100, 150, 60)
    img.setColor((0, 160, 0))
    img.drawEllipse(280, 150, 90, 40)
    img.drawEllipse(280, 150, 30, 100)
    img.save("lab1_result.png")
    print("saved lab1_result.png")