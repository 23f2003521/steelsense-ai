"""Overlays, bounding boxes and confidence heatmaps."""
from __future__ import annotations

import cv2
import numpy as np

from . import config as C
from .inference import InspectionResult


def _gray_rgb(gray: np.ndarray) -> np.ndarray:
    return (np.stack([gray] * 3, axis=-1) * 255).astype(np.uint8)


def overlay(result: InspectionResult, alpha: float = 0.45, boxes: bool = True) -> np.ndarray:
    img = _gray_rgb(result.image).astype(np.float32)
    for c, name in enumerate(C.CLASS_NAMES):
        m = result.masks[c] > 0
        if m.any():
            img[m] = (1 - alpha) * img[m] + alpha * np.array(C.COLORS[name], dtype=np.float32)
    img = img.astype(np.uint8)
    if boxes:
        for f in result.findings:
            col = C.COLORS[f.name]
            for x, y, w, h in f.boxes:
                cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), col, 1)
            if f.boxes:
                x, y, _, _ = f.boxes[0]
                cv2.putText(img, f.label, (x + 2, max(y - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, col, 1, cv2.LINE_AA)
    return img


def heatmap(result: InspectionResult) -> np.ndarray:
    """Max probability over all classes - shows where the model is (un)sure."""
    p = (result.probs.max(axis=0) * 255).astype(np.uint8)
    heat = cv2.applyColorMap(p, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    base = _gray_rgb(result.image)
    return cv2.addWeighted(base, 0.45, heat, 0.55, 0)


def upscale(img: np.ndarray, factor: int = 2) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (w * factor, h * factor), interpolation=cv2.INTER_NEAREST)
