"""Лабораторная работа 7. Выделение границ объектов.

Реализованные функции принимают считанное изображение (массив numpy uint8):
    border_filter_binary(img)           - границы на бинарном изображении;
    border_filter_halftone(img, thr)    - границы на полутоновом изображении
                                          оператором Собеля.

Обе функции возвращают изображение uint8: границы чёрные (0) на белом фоне (255).
Нужен модуль lab5.py из лабораторной 5 (лежит в той же папке).

Запуск:
    python lab7.py photo.jpg
Без аргумента используется встроенное демонстрационное изображение.
"""

import sys

import numpy as np
import matplotlib.pyplot as plt

from lab5 import read_image, make_demo_image, get_halftone, image_to_binary

# Матрицы Собеля: Gx реагирует на вертикальные границы, Gy - на горизонтальные.
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=float)
SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=float)


# ----------------------------------------------------------------------
# Границы бинарного изображения
# ----------------------------------------------------------------------
def border_filter_binary(img):
    """Выделяет границы объектов на бинарном изображении.

    Объект - чёрные пиксели. Пиксель объекта является границей, если хотя бы
    один из четырёх его соседей (сверху, снизу, слева, справа) принадлежит
    фону. Внутренние пиксели объекта (все четыре соседа - объект) стираются.
    """
    obj = get_halftone(img) < 128                  # True - пиксель объекта (чёрный)

    # Края изображения дополняем повтором, чтобы рамка кадра не считалась границей.
    padded = np.pad(obj, 1, mode="edge")
    height, width = obj.shape
    up = padded[0:height, 1:width + 1]
    down = padded[2:height + 2, 1:width + 1]
    left = padded[1:height + 1, 0:width]
    right = padded[1:height + 1, 2:width + 2]

    interior = obj & up & down & left & right      # все соседи - тоже объект
    border = obj & ~interior
    return np.where(border, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# Границы полутонового изображения (оператор Собеля)
# ----------------------------------------------------------------------
def apply_kernel(gray, kernel):
    """Применяет матрицу 3x3 (скользящее взвешенное суммирование) ко всем пикселям."""
    height, width = gray.shape
    padded = np.pad(gray, 1, mode="edge")
    result = np.zeros((height, width))
    for dy in range(3):
        for dx in range(3):
            result += kernel[dy, dx] * padded[dy:dy + height, dx:dx + width]
    return result


def sobel_magnitude(gray):
    """Модуль градиента яркости по Собелю.

    gray - полутоновое изображение uint8. Яркость приводится к диапазону 0..1,
    модуль делится на 4: перепад «чёрное-белое» даёт значение 1, а однородная
    область - 0. Поэтому порог threshold имеет понятный смысл: минимальный
    перепад яркости (в долях диапазона), который считается границей.
    """
    brightness = gray.astype(float) / 255.0
    gx = apply_kernel(brightness, SOBEL_X)
    gy = apply_kernel(brightness, SOBEL_Y)
    return np.hypot(gx, gy) / 4.0


def border_filter_halftone(img, threshold=0.2):
    """Выделяет границы оператором Собеля: пиксель - граница, если модуль градиента > threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold должен быть в диапазоне [0, 1]")
    magnitude = sobel_magnitude(get_halftone(img))
    return np.where(magnitude > threshold, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------
# Демонстрация
# ----------------------------------------------------------------------
def main():
    img = read_image(sys.argv[1]) if len(sys.argv) > 1 else make_demo_image()

    halftone = get_halftone(img)
    binary = image_to_binary(img)

    panels = [
        ("Исходное", img),
        ("Бинарное", binary),
        ("Границы (бинарное)", border_filter_binary(binary)),
        ("Полутоновое", halftone),
        ("Собель, threshold = 0.2", border_filter_halftone(img, 0.2)),
        ("Собель, threshold = 0.4", border_filter_halftone(img, 0.4)),
    ]
    fig, axes = plt.subplots(2, 3, num="Выделение границ", figsize=(11, 9))
    for axis, (title, image) in zip(axes.ravel(), panels):
        if image.ndim == 2:
            axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        else:
            axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
