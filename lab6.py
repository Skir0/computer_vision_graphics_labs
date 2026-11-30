"""Лабораторная работа 6. Устранение шумов на изображении.

Реализованные функции принимают считанное изображение (массив numpy uint8):
    get_image_with_noise(img)   - добавление шума «соль и перец»;
    apply_median_filter(img)    - медианный фильтр (бинарные и полутоновые);
    apply_average_filter(img)   - усредняющий фильтр (полутоновые).

Нужен модуль lab5.py из лабораторной 5 (лежит в той же папке).

Запуск:
    python lab6.py photo.jpg
Без аргумента используется встроенное демонстрационное изображение.
"""

import sys

import numpy as np
import matplotlib.pyplot as plt

from lab5 import read_image, make_demo_image, get_halftone, image_to_binary


# ----------------------------------------------------------------------
# Шум
# ----------------------------------------------------------------------
def get_image_with_noise(img, amount=0.2, seed=None):
    """Добавляет шум «соль и перец».

    Доля amount пикселей (0..1) случайно заменяется на белый (255, «соль»)
    или чёрный (0, «перец») цвет с равной вероятностью. Исходный массив
    не изменяется. seed делает результат воспроизводимым.
    """
    img = np.asarray(img)
    if img.dtype != np.uint8:
        raise ValueError("Ожидается изображение uint8 (значения 0..255)")
    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount должен быть в диапазоне [0, 1]")

    rng = np.random.default_rng(seed)
    height, width = img.shape[:2]
    hit = rng.random((height, width)) < amount     # пиксели, поражённые шумом
    salt = rng.random((height, width)) < 0.5       # белая или чёрная точка

    noisy = img.copy()
    noisy[hit & salt] = 255                        # для цветного - все каналы пикселя
    noisy[hit & ~salt] = 0
    return noisy


# ----------------------------------------------------------------------
# Скользящее окно
# ----------------------------------------------------------------------
def _window_stack(img, size):
    """Для каждого пикселя собирает значения из окна size x size.

    Возвращает массив формы (size*size, высота, ширина[, каналы]): слой k -
    это изображение, сдвинутое на k-й вектор окна. Тогда медиана или среднее
    по первой оси - это результат фильтра сразу для всех пикселей.
    Края изображения дополняются повтором крайних пикселей.
    """
    if size < 1 or size % 2 == 0:
        raise ValueError("size должен быть нечётным положительным числом")

    radius = size // 2
    height, width = img.shape[:2]
    padding = ((radius, radius), (radius, radius)) + ((0, 0),) * (img.ndim - 2)
    padded = np.pad(img, padding, mode="edge")
    return np.stack([padded[dy:dy + height, dx:dx + width]
                     for dy in range(size) for dx in range(size)])


# ----------------------------------------------------------------------
# Фильтры
# ----------------------------------------------------------------------
def apply_median_filter(img, size=3):
    """Медианный фильтр: пиксель заменяется медианой значений окна size x size.

    Медиана - средний элемент отсортированного списка. Одиночные выбросы
    («соль и перец») оказываются на краях списка и в результат не попадают.
    Для бинарного изображения медиана - это голосование большинства.
    """
    stack = _window_stack(np.asarray(img), size)
    middle = stack.shape[0] // 2                   # окно нечётное -> медиана - элемент
    return np.partition(stack, middle, axis=0)[middle]


def apply_average_filter(img, size=3):
    """Усредняющий фильтр: пиксель заменяется средним значением окна size x size."""
    stack = _window_stack(np.asarray(img), size)
    return np.rint(stack.mean(axis=0)).astype(np.uint8)


# ----------------------------------------------------------------------
# Демонстрация
# ----------------------------------------------------------------------
def error_rate(result, reference):
    """Доля пикселей, не совпадающих с эталоном."""
    return float(np.mean(result != reference))


def mean_abs_error(result, reference):
    """Средняя абсолютная ошибка яркости относительно эталона (0..255)."""
    return float(np.mean(np.abs(result.astype(int) - reference.astype(int))))


def main():
    img = read_image(sys.argv[1]) if len(sys.argv) > 1 else make_demo_image()

    halftone = get_halftone(img)
    binary = image_to_binary(img)

    noisy_binary = get_image_with_noise(binary, seed=1)
    binary_median = apply_median_filter(noisy_binary)

    noisy_halftone = get_image_with_noise(halftone, seed=1)
    halftone_average = apply_average_filter(noisy_halftone)
    halftone_median = apply_median_filter(noisy_halftone)

    print("Бинарное изображение (доля неверных пикселей):")
    print(f"  с шумом:             {error_rate(noisy_binary, binary):.3f}")
    print(f"  медианный фильтр:    {error_rate(binary_median, binary):.3f}")
    print("Полутоновое изображение (средняя ошибка яркости, 0..255):")
    print(f"  с шумом:             {mean_abs_error(noisy_halftone, halftone):.1f}")
    print(f"  усредняющий фильтр:  {mean_abs_error(halftone_average, halftone):.1f}")
    print(f"  медианный фильтр:    {mean_abs_error(halftone_median, halftone):.1f}")

    rows = [
        ("Бинарное", binary, "Бинарное с шумом", noisy_binary, "Медианный фильтр", binary_median),
        ("Полутоновое", halftone, "Полутоновое с шумом", noisy_halftone,
         "Усредняющий фильтр", halftone_average),
        ("Полутоновое", halftone, "Полутоновое с шумом", noisy_halftone,
         "Медианный фильтр", halftone_median),
    ]
    fig, axes = plt.subplots(3, 3, num="Устранение шумов", figsize=(10, 12))
    for row, items in zip(axes, rows):
        for axis, (title, image) in zip(row, zip(items[0::2], items[1::2])):
            axis.imshow(image, cmap="gray", vmin=0, vmax=255)
            axis.set_title(title)
            axis.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
