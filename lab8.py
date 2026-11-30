import collections
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def load_grayscale(image_path: str) -> np.ndarray:
    """Загружает изображение и переводит его в полутоновое (float64 в диапазоне [0.0, 1.0])."""
    img = Image.open(image_path).convert("L")
    return np.asarray(img, dtype=np.float64) / 255.0


def region_growing(img: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """
    Сегментация изображения методом роста областей (Region Growing).

    Параметры:
        img: 2D numpy-массив полутонового изображения со значениями в [0.0, 1.0] (или [0, 255]).
        threshold: максимально допустимая разница яркости между пикселем и средним значением области.

    Возвращает:
        labels: 2D матрица меток сегментов (int32).
    """
    if img.max() > 1.0:
        img = img.astype(np.float64) / 255.0
    else:
        img = img.astype(np.float64)

    height, width = img.shape
    labels = np.full((height, width), -1, dtype=np.int32)
    current_label = 0

    # 8-связная окрестность пикселя
    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    for y in range(height):
        for x in range(width):
            if labels[y, x] != -1:
                continue

            # Новая затравка (seed)
            queue = collections.deque([(y, x)])
            labels[y, x] = current_label
            region_sum = float(img[y, x])
            region_count = 1

            while queue:
                cy, cx = queue.popleft()
                region_mean = region_sum / region_count

                for dy, dx in neighbors:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width and labels[ny, nx] == -1:
                        # Критерий однородности: отклонение от средней яркости текущей области
                        if abs(float(img[ny, nx]) - region_mean) <= threshold:
                            labels[ny, nx] = current_label
                            queue.append((ny, nx))
                            region_sum += float(img[ny, nx])
                            region_count += 1

            current_label += 1

    return labels


class _QuadNode:
    """Узел квадродерева для этапа разделения (Split)."""
    def __init__(self, y: int, x: int, h: int, w: int, mean_val: float, label: int):
        self.y = y
        self.x = x
        self.h = h
        self.w = w
        self.mean_val = mean_val
        self.label = label


def split_and_merge(img: np.ndarray, threshold: float = 0.2) -> np.ndarray:
    """
    Сегментация изображения методом разделения и слияния областей (Split and Merge).

    Этап 1 (Split): рекурсивное разбиение квадродеревом блоков, где размах яркости
                    (max - min) превышает threshold.
    Этап 2 (Merge): объединение соседних однородных блоков, чьи средние яркости
                    отличаются не более чем на threshold.

    Параметры:
        img: 2D numpy-массив полутонового изображения со значениями в [0.0, 1.0] (или [0, 255]).
        threshold: порог неоднородности / слияния.

    Возвращает:
        labels: 2D матрица меток сегментов (int32).
    """
    if img.max() > 1.0:
        img = img.astype(np.float64) / 255.0
    else:
        img = img.astype(np.float64)

    height, width = img.shape
    leaves: list[_QuadNode] = []

    def is_homogeneous(region: np.ndarray) -> bool:
        return (float(region.max()) - float(region.min())) <= threshold

    # --- Этап 1: Разделение (Split) ---
    def split(y: int, x: int, h: int, w: int):
        region = img[y:y + h, x:x + w]
        if is_homogeneous(region) or (h <= 1 and w <= 1):
            node = _QuadNode(y, x, h, w, float(region.mean()), len(leaves))
            leaves.append(node)
            return

        mid_h = h // 2
        mid_w = w // 2

        if mid_h > 0 and mid_w > 0:
            split(y, x, mid_h, mid_w)
            split(y, x + mid_w, mid_h, w - mid_w)
            split(y + mid_h, x, h - mid_h, mid_w)
            split(y + mid_h, x + mid_w, h - mid_h, w - mid_w)
        elif mid_h > 0:
            split(y, x, mid_h, w)
            split(y + mid_h, x, h - mid_h, w)
        elif mid_w > 0:
            split(y, x, h, mid_w)
            split(y, x + mid_w, h, w - mid_w)

    split(0, 0, height, width)

    # Строим первичную карту меток листьев квадродерева
    leaf_grid = np.zeros((height, width), dtype=np.int32)
    for node in leaves:
        leaf_grid[node.y:node.y + node.h, node.x:node.x + node.w] = node.label

    # --- Этап 2: Поиск смежных листьев и слияние (Merge) ---
    num_leaves = len(leaves)
    adjacency = [set() for _ in range(num_leaves)]

    # Проверяем горизонтальные границы между соседними пикселями
    diff_h = leaf_grid[:, :-1] != leaf_grid[:, 1:]
    ys, xs = np.where(diff_h)
    for y, x in zip(ys, xs):
        u = int(leaf_grid[y, x])
        v = int(leaf_grid[y, x + 1])
        adjacency[u].add(v)
        adjacency[v].add(u)

    # Проверяем вертикальные границы между соседними пикселями
    diff_v = leaf_grid[:-1, :] != leaf_grid[1:, :]
    ys, xs = np.where(diff_v)
    for y, x in zip(ys, xs):
        u = int(leaf_grid[y, x])
        v = int(leaf_grid[y + 1, x])
        adjacency[u].add(v)
        adjacency[v].add(u)

    # Обход в ширину по графу смежности листьев для объединения близких по яркости областей
    merged_labels = np.full(num_leaves, -1, dtype=np.int32)
    final_label = 0

    for i in range(num_leaves):
        if merged_labels[i] != -1:
            continue

        queue = collections.deque([i])
        merged_labels[i] = final_label
        total_sum = leaves[i].mean_val * (leaves[i].h * leaves[i].w)
        total_pixels = leaves[i].h * leaves[i].w

        while queue:
            curr = queue.popleft()
            curr_mean = total_sum / total_pixels

            for neighbor in adjacency[curr]:
                if merged_labels[neighbor] == -1:
                    if abs(leaves[neighbor].mean_val - curr_mean) <= threshold:
                        merged_labels[neighbor] = final_label
                        queue.append(neighbor)
                        area = leaves[neighbor].h * leaves[neighbor].w
                        total_sum += leaves[neighbor].mean_val * area
                        total_pixels += area

        final_label += 1

    # Переносим итоговые метки на пиксельную сетку
    result_labels = merged_labels[leaf_grid]
    return result_labels


def colorize_segments(labels: np.ndarray, seed: int = 42) -> np.ndarray:
    """Раскрашивает карту меток сегментов в случайные контрастные цвета для визуализации."""
    rng = np.random.default_rng(seed)
    max_label = int(labels.max()) + 1
    palette = rng.integers(0, 256, size=(max_label, 3), dtype=np.uint8)
    return palette[labels]


def create_synthetic_test_image(size: int = 128) -> np.ndarray:
    """Создаёт тестовое изображение (геометрические фигуры), если нет внешнего файла."""
    img = np.ones((size, size), dtype=np.float64) * 0.92
    # Квадрат
    img[20:60, 20:60] = 0.25
    # Треугольник
    for i in range(45):
        img[65 + i, 55 - i:55 + i] = 0.55
    # Круг
    yy, xx = np.ogrid[:size, :size]
    mask = (yy - 40) ** 2 + (xx - 90) ** 2 <= 18 ** 2
    img[mask] = 0.1
    return img


if __name__ == "__main__":
    img = load_grayscale("photo.JPEG")
    # img = create_synthetic_test_image(128)

    rg_labels = region_growing(img, threshold=0.15)
    sm_labels = split_and_merge(img, threshold=0.2)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Исходное изображение")
    axes[0].axis("off")

    axes[1].imshow(colorize_segments(rg_labels))
    axes[1].set_title(f"Region Growing (сегментов: {rg_labels.max() + 1})")
    axes[1].axis("off")

    axes[2].imshow(colorize_segments(sm_labels))
    axes[2].set_title(f"Split & Merge (сегментов: {sm_labels.max() + 1})")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()
