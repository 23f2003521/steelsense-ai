"""ONNX inference engine: preprocessing, TTA, ensemble and post-processing.

Mirrors the training notebook exactly, but runs on CPU with ONNX Runtime
(no PyTorch needed in production).
"""
from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from . import config as C

_MEAN = np.array(C.MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD = np.array(C.STD, dtype=np.float32).reshape(3, 1, 1)


# ---------------------------------------------------------------- result objects
@dataclass
class DefectFinding:
    name: str
    label: str
    area_px: int
    area_pct: float
    max_confidence: float
    mean_confidence: float
    regions: int
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)  # x, y, w, h


@dataclass
class InspectionResult:
    image: np.ndarray                  # grey image (H, W), float 0..1 at model size
    probs: np.ndarray                  # (4, H, W) probabilities
    masks: np.ndarray                  # (4, H, W) uint8 after post-processing
    findings: list[DefectFinding]
    latency_ms: float
    mode: str

    @property
    def defect_found(self) -> bool:
        return len(self.findings) > 0


# ---------------------------------------------------------------- helpers
def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def load_gray(image) -> np.ndarray:
    """Path / PIL / numpy -> grey float32 (128, 800) in 0..1."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255 if arr.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
        image = Image.fromarray(arr)
    img = image.convert("L").resize((C.IMAGE_WIDTH, C.IMAGE_HEIGHT), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def to_model_input(gray: np.ndarray) -> np.ndarray:
    x = np.repeat(gray[None], 3, axis=0)
    return ((x - _MEAN) / _STD).astype(np.float32)


def ensure_models(model_dir: Path = C.MODEL_DIR) -> None:
    """Download the ONNX files if missing and STEELSENSE_MODEL_URL is set."""
    model_dir.mkdir(parents=True, exist_ok=True)
    for fname in C.MODEL_FILES.values():
        path = model_dir / fname
        if path.exists():
            continue
        if not C.MODEL_BASE_URL:
            raise FileNotFoundError(
                f"{path} not found. Put the ONNX files in {model_dir} or set STEELSENSE_MODEL_URL.")
        url = C.MODEL_BASE_URL.rstrip("/") + "/" + fname
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, path)


# ---------------------------------------------------------------- engine
class DefectInspector:
    """Loads the B3 + B4 U-Nets once and inspects images.

    Modes:
      * "accurate": B3 + B4 ensemble with 4-view TTA (same as the Kaggle submission)
      * "fast":     B3 only, no TTA (about 8x faster, for high-speed lines)
    """

    def __init__(self, model_dir: Path = C.MODEL_DIR, threads: int | None = None):
        ensure_models(model_dir)
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sessions = {
            key: ort.InferenceSession(str(model_dir / fname), sess_options=opts,
                                      providers=["CPUExecutionProvider"])
            for key, fname in C.MODEL_FILES.items()
        }

    # -- raw probabilities -------------------------------------------------
    def _run(self, key: str, batch: np.ndarray) -> np.ndarray:
        return _sigmoid(self.sessions[key].run(None, {"image": batch})[0])

    def _tta_probs(self, key: str, x: np.ndarray) -> np.ndarray:
        """x: (3, H, W). Predict on 4 flipped views, flip back, average."""
        views = np.stack([x, x[:, :, ::-1], x[:, ::-1, :], x[:, ::-1, ::-1]]).copy()
        p = self._run(key, views)
        return (p[0] + p[1][:, :, ::-1] + p[2][:, ::-1, :] + p[3][:, ::-1, ::-1]) / 4.0

    def predict_probs(self, gray: np.ndarray, mode: str = "accurate") -> np.ndarray:
        x = to_model_input(gray)
        if mode == "fast":
            return self._run("b3", x[None])[0]
        return sum(self._tta_probs(k, x) for k in self.sessions) / len(self.sessions)

    # -- full inspection ---------------------------------------------------
    def inspect(self, image, mode: str = "accurate") -> InspectionResult:
        start = time.perf_counter()
        gray = load_gray(image)
        probs = self.predict_probs(gray, mode)
        masks, findings = postprocess(probs)
        latency = (time.perf_counter() - start) * 1000
        return InspectionResult(gray, probs, masks, findings, latency, mode)


def postprocess(probs: np.ndarray):
    """Per-class threshold + minimum area, then measure every defect."""
    masks = np.zeros(probs.shape, dtype=np.uint8)
    findings: list[DefectFinding] = []
    total = probs.shape[1] * probs.shape[2]
    for c, name in enumerate(C.CLASS_NAMES):
        cfg = C.POST_PROCESSING[name]
        m = (probs[c] >= cfg["threshold"]).astype(np.uint8)
        area = int(m.sum())
        if area < max(cfg["min_area"], 1):
            continue
        masks[c] = m
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        boxes = [tuple(int(v) for v in stats[i, :4]) for i in range(1, n) if stats[i, 4] >= 30]
        conf = probs[c][m > 0]
        findings.append(DefectFinding(
            name=name, label=C.CLASS_LABELS[name], area_px=area,
            area_pct=round(100 * area / total, 3),
            max_confidence=round(float(conf.max()), 3),
            mean_confidence=round(float(conf.mean()), 3),
            regions=len(boxes), boxes=boxes,
        ))
    return masks, findings
