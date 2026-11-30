"""Лабораторная работа 5. Обработка изображений.

Реализованные функции принимают считанное изображение (массив numpy):
    draw_hist(img)        - построение гистограммы яркости изображения;
    get_halftone(img)     - преобразование цветного изображения в полутоновое;
    otsu(img)             - поиск порога бинаризации методом Оцу;
    image_to_binary(img)  - бинаризация полутонового изображения.

Запуск:
    python lab5.py photo.jpg
Без аргумента используется встроенное демонстрационное изображение.
"""

import sys

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

LEVELS = 256                               # число уровней яркости (0..255)
LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])   # веса R, G, B (ITU-R BT.601)


# ----------------------------------------------------------------------
# Чтение и подготовка изображения
# ----------------------------------------------------------------------
def read_image(path):
    """Считывает изображение из файла в массив uint8 формы (высота, ширина, 3)."""
    return np.array(Image.open(path).convert("RGB"))


def _to_uint8(img):
    """Приводит изображение к uint8 (вещественные значения считаются из [0, 1])."""
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.floating):
        img = np.rint(np.clip(img, 0.0, 1.0) * 255)
    return img.astype(np.uint8)


# ----------------------------------------------------------------------
# Полутоновое изображение
# ----------------------------------------------------------------------
def get_halftone(img):
    """Преобразует цветное изображение в полутоновое (оттенки серого).

    Яркость = 0.299*R + 0.587*G + 0.114*B: глаз сильнее всего чувствителен
    к зелёному и слабее всего к синему. Уже полутоновое изображение
    (двумерный массив) возвращается без изменений.
    """
    img = _to_uint8(img)
    if img.ndim == 2:
        return img
    gray = img[..., :3] @ LUMA_WEIGHTS     # альфа-канал (если есть) игнорируется
    return np.rint(gray).astype(np.uint8)


# ----------------------------------------------------------------------
# Гистограмма
# ----------------------------------------------------------------------
def compute_histogram(gray):
    """Гистограмма: counts[v] - число пикселей яркости v (массив длины 256)."""
    return np.bincount(gray.ravel(), minlength=LEVELS)


def draw_hist(img, show=True):
    """Строит гистограмму яркости изображения.

    Для цветного изображения сначала вычисляется яркость (get_halftone).
    Возвращает массив из 256 значений гистограммы.
    """
    counts = compute_histogram(get_halftone(img))

    plt.figure("Гистограмма")
    plt.bar(np.arange(LEVELS), counts, width=1.0, color="tab:blue")
    plt.xlim(0, LEVELS - 1)
    plt.xlabel("Яркость")
    plt.ylabel("Количество пикселей")
    if show:
        plt.show()
    return counts


# ----------------------------------------------------------------------
# Метод Оцу и бинаризация
# ----------------------------------------------------------------------
def otsu(img):
    """Порог бинаризации по методу Оцу.

    Выбирается порог t, при котором межклассовая дисперсия двух групп
    пикселей (яркость <= t и яркость > t) максимальна, то есть группы
    как можно лучше разделены.
    """
    counts = compute_histogram(get_halftone(img))
    levels = np.arange(LEVELS)

    prob = counts / counts.sum()           # вероятность каждого уровня яркости
    omega = np.cumsum(prob)                # доля пикселей класса 0 (<= t)
    mu = np.cumsum(prob * levels)          # накопленное среднее класса 0
    mu_total = mu[-1]                      # средняя яркость всего изображения

    # sigma_b^2(t) = (mu_total*omega - mu)^2 / (omega * (1 - omega))
    denominator = omega * (1.0 - omega)
    valid = denominator > 0                # пустой класс - порог не подходит
    sigma_b = np.zeros(LEVELS)
    sigma_b[valid] = (mu_total * omega[valid] - mu[valid]) ** 2 / denominator[valid]
    return int(np.argmax(sigma_b))


def image_to_binary(img, threshold=None):
    """Бинаризация: пиксели ярче порога становятся белыми (255), остальные чёрными (0).

    Если порог не задан, он находится методом Оцу.
    """
    gray = get_halftone(img)
    if threshold is None:
        threshold = otsu(gray)
    return np.where(gray > threshold, 255, 0).astype(np.uint8)


# ----------------------------------------------------------------------
# Демонстрация
# ----------------------------------------------------------------------
def make_demo_image(height=300, width=200):
    """Небольшое цветное изображение: светлое небо и тёмный «лес» с шумом."""
    rng = np.random.default_rng(0)
    rows, cols = np.mgrid[0:height, 0:width]
    forest = (rows / height + 0.4 * np.sin(cols / 25.0)) > 0.55

    img = np.empty((height, width, 3))
    img[...] = np.array([230, 170, 150]) - np.array([60, 30, 10]) * (rows / height)[..., None]
    img[forest] = [40, 60, 35]
    img += rng.normal(0, 12, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    img = read_image(sys.argv[1]) if len(sys.argv) > 1 else make_demo_image()

    halftone = get_halftone(img)
    threshold = otsu(img)
    binary = image_to_binary(img)
    print(f"Порог Оцу: {threshold}")

    # Окно 1: гистограмма с найденным порогом.
    draw_hist(img, show=False)
    plt.axvline(threshold, color="tab:red", linestyle="--", label=f"порог Оцу = {threshold}")
    plt.legend()

    # Окно 2: исходное, полутоновое и бинарное изображения.
    fig, axes = plt.subplots(1, 3, num="Изображения", figsize=(10, 6))
    axes[0].imshow(img)
    axes[0].set_title("Исходное")
    axes[1].imshow(halftone, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Полутоновое")
    axes[2].imshow(binary, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Бинарное")
    for axis in axes:
        axis.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
