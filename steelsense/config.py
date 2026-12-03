"""Central configuration: model settings, post-processing and business rules.

Every value here comes from the training notebook (M7) or is a plain-language
business rule that a plant engineer can change without touching the model.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("STEELSENSE_MODEL_DIR", ROOT / "models"))
DATA_DIR = Path(os.getenv("STEELSENSE_DATA_DIR", ROOT / "data"))
SAMPLE_DIR = ROOT / "samples"
DB_PATH = DATA_DIR / "inspections.db"
FEEDBACK_DIR = DATA_DIR / "feedback"          # images flagged by operators -> retraining queue

# ---------------------------------------------------------------- model
IMAGE_HEIGHT, IMAGE_WIDTH = 128, 800
CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
CLASS_LABELS = {"defect_a": "Type A", "defect_b": "Type B", "defect_c": "Type C", "defect_d": "Type D"}
MODEL_FILES = {"b3": "unet_b3.onnx", "b4": "unet_b4.onnx"}

# ImageNet normalisation (the encoders were pretrained on ImageNet)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Post-processing tuned per class on validation ("safe" setting from the notebook):
# a pixel is a defect if prob >= threshold; a mask smaller than min_area pixels is erased.
POST_PROCESSING = {
    "defect_a": {"threshold": 0.40, "min_area": 100},
    "defect_b": {"threshold": 0.60, "min_area": 400},
    "defect_c": {"threshold": 0.35, "min_area": 200},
    "defect_d": {"threshold": 0.45, "min_area": 750},
}

# Overlay colours (RGB) - same as the notebook: red, green, blue, yellow
COLORS = {
    "defect_a": (239, 68, 68),
    "defect_b": (34, 197, 94),
    "defect_c": (59, 130, 246),
    "defect_d": (234, 179, 8),
}

# ---------------------------------------------------------------- business rules
# How serious each defect type is (1 = cosmetic, 3 = structural). Edit to match the plant's QC manual.
SEVERITY_WEIGHT = {"defect_a": 1.5, "defect_b": 2.0, "defect_c": 1.0, "defect_d": 3.0}

# Decision rules on the weighted severity score (0-100)
REWORK_SCORE = 1.0      # any confirmed defect -> at least REWORK
REJECT_SCORE = 25.0     # big or dangerous defects -> REJECT
# Severity score = sum over classes of (defect area % of the sheet) * weight * SCORE_SCALE, capped at 100
SCORE_SCALE = 5.0

# ---------------------------------------------------------------- LLM (optional, for QC reports)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Where to fetch the ONNX weights if they are not in MODEL_DIR (e.g. a GitHub Release URL)
MODEL_BASE_URL = os.getenv("STEELSENSE_MODEL_URL", "")
