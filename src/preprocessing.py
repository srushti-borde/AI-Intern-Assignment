"""OpenCV preprocessing with geometry-consistent affine box transforms."""
from __future__ import annotations
import cv2
import numpy as np


def transform_image_and_boxes(image: np.ndarray, boxes: np.ndarray, size: int = 128,
                              augment: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Resize to square and optionally apply a small affine transform.

    boxes are COCO xywh coordinates in the original image coordinate system.
    Returns a normalized RGB float image and clipped xywh boxes in resized coordinates.
    """
    h, w = image.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    transformed = boxes.astype(np.float32).copy().reshape(-1, 4)
    if len(transformed):
        transformed[:, [0, 2]] *= scale
        transformed[:, [1, 3]] *= scale
        transformed[:, 0] += pad_x
        transformed[:, 1] += pad_y

    if augment:
        angle = float(np.random.uniform(-8, 8))
        tx, ty = np.random.uniform(-4, 4, size=2)
        matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        canvas = cv2.warpAffine(canvas, matrix, (size, size), borderMode=cv2.BORDER_CONSTANT)
        if len(transformed):
            x, y, bw, bh = transformed.T
            corners = np.stack([
                np.stack([x, y], axis=1), np.stack([x + bw, y], axis=1),
                np.stack([x, y + bh], axis=1), np.stack([x + bw, y + bh], axis=1)
            ], axis=1)
            ones = np.ones((*corners.shape[:2], 1), dtype=np.float32)
            hom = np.concatenate([corners, ones], axis=2)
            moved = hom @ matrix.T
            x1, y1 = moved[:, :, 0].min(axis=1), moved[:, :, 1].min(axis=1)
            x2, y2 = moved[:, :, 0].max(axis=1), moved[:, :, 1].max(axis=1)
            transformed = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)

    if len(transformed):
        transformed[:, 0] = np.clip(transformed[:, 0], 0, size - 1)
        transformed[:, 1] = np.clip(transformed[:, 1], 0, size - 1)
        transformed[:, 2] = np.clip(transformed[:, 2], 0, size - transformed[:, 0])
        transformed[:, 3] = np.clip(transformed[:, 3], 0, size - transformed[:, 1])
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    normalized = rgb.astype(np.float32) / 255.0
    normalized = (normalized - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return normalized, transformed
