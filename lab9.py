import os
import urllib.request
import bz2
import cv2
import dlib
import numpy as np


PREDICTOR_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"


def ensure_predictor(model_path: str = PREDICTOR_PATH) -> str:
    """Проверяет наличие весов dlib (68 точек) и при необходимости скачивает их."""
    if os.path.exists(model_path):
        return model_path

    archive_path = model_path + ".bz2"
    print(f"Скачивание модели {PREDICTOR_URL}...")
    urllib.request.urlretrieve(PREDICTOR_URL, archive_path)
    print("Распаковка архива...")
    with bz2.BZ2File(archive_path, "rb") as src, open(model_path, "wb") as dst:
        dst.write(src.read())
    os.remove(archive_path)
    print("Модель готова:", model_path)
    return model_path


def get_landmarks(gray_frame: np.ndarray, detector, predictor) -> list[np.ndarray]:
    """Находит лица на кадре и возвращает список массивов из 68 ключевых точек (x, y) для каждого лица."""
    faces = detector(gray_frame, 0)
    all_landmarks = []
    for face in faces:
        shape = predictor(gray_frame, face)
        coords = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)], dtype=np.int32)
        all_landmarks.append(coords)
    return all_landmarks


def draw_procedural_mask(frame: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Рисует медицинскую маску по ключевым точкам лица (контур нижней челюсти + переносица).
    Используется, если не передано внешнее PNG-изображение маски.

    Индексы dlib (0-based):
        2..14 — нижний контур лица от левой скулы через подбородок (8) до правой скулы;
        28    — точка на спинке носа (чуть ниже переносицы).
    """
    jaw_contour = pts[2:15]          # точки 3..15 в 1-based нумерации
    nose_bridge = pts[28:29]         # точка 29 в 1-based нумерации
    mask_polygon = np.vstack([nose_bridge, jaw_contour])

    overlay = frame.copy()
    # Бирюзовый цвет медицинской маски (BGR)
    cv2.fillPoly(overlay, [mask_polygon], color=(175, 180, 65))
    # Центральная складка маски (линия от переносицы 28 к подбородку 8)
    cv2.line(overlay, tuple(pts[28]), tuple(pts[8]), color=(145, 150, 45), thickness=2)
    # Тёмный контур по краю маски
    cv2.polylines(overlay, [mask_polygon], isClosed=True, color=(120, 125, 35), thickness=2)

    return cv2.addWeighted(overlay, 0.92, frame, 0.08, 0)


def overlay_png_mask(frame: np.ndarray, pts: np.ndarray, mask_rgba: np.ndarray) -> np.ndarray:
    """
    Накладывает PNG-маску с альфа-каналом (BGRA) на лицо с помощью аффинного преобразования
    по трём опорным точкам: левая скула (2), правая скула (14) и подбородок (8).
    """
    h_m, w_m = mask_rgba.shape[:2]
    # Три опорные точки на шаблоне маски (левый край, правый край, низ центра)
    src_tri = np.float32([
        [0, h_m * 0.2],
        [w_m, h_m * 0.2],
        [w_m * 0.5, h_m]
    ])
    # Соответствующие ключевые точки лица
    dst_tri = np.float32([
        pts[2],
        pts[14],
        pts[8]
    ])

    warp_mat = cv2.getAffineTransform(src_tri, dst_tri)
    warped = cv2.warpAffine(
        mask_rgba,
        warp_mat,
        (frame.shape[1], frame.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
    bgr = warped[:, :, :3].astype(np.float32)
    blended = alpha * bgr + (1.0 - alpha) * frame.astype(np.float32)
    return blended.astype(np.uint8)


def run_webcam_mask(mask_image_path: str | None = None, show_landmarks: bool = False):
    """Запускает захват видео с веб-камеры и накладывает медицинскую маску в реальном времени."""
    model_path = ensure_predictor()
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(model_path)

    mask_rgba = None
    if mask_image_path and os.path.exists(mask_image_path):
        loaded = cv2.imread(mask_image_path, cv2.IMREAD_UNCHANGED)
        if loaded is not None and loaded.shape[2] == 4:
            mask_rgba = loaded

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть веб-камеру (VideoCapture(0)).")

    print("Нажмите 'q' для выхода, 'l' для переключения отображения 68 точек.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Зеркальное отображение для удобства пользователя
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces_landmarks = get_landmarks(gray, detector, predictor)
        for pts in faces_landmarks:
            if mask_rgba is not None:
                frame = overlay_png_mask(frame, pts, mask_rgba)
            else:
                frame = draw_procedural_mask(frame, pts)

            if show_landmarks:
                for (x, y) in pts:
                    cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 0), -1)

        cv2.imshow("Lab 9 - Medical Mask AR", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("l"):
            show_landmarks = not show_landmarks

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Если есть свой файл mask.png с прозрачным фоном, передайте mask_image_path="mask.png"
    run_webcam_mask(mask_image_path=None, show_landmarks=False)
