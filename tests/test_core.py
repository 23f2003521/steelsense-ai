"""Unit tests that need no model files (run everywhere, including CI)."""
import numpy as np
import pytest

from steelsense import config as C
from steelsense import storage
from steelsense.decision import decide
from steelsense.inference import InspectionResult, load_gray, postprocess, to_model_input
from steelsense.report import generate_report


def _result(probs):
    masks, findings = postprocess(probs)
    return InspectionResult(np.zeros((128, 800), np.float32), probs, masks, findings, 1.0, "test")


def test_preprocessing_shapes():
    gray = load_gray(np.random.randint(0, 255, (256, 1600), dtype=np.uint8))
    assert gray.shape == (128, 800) and 0 <= gray.min() and gray.max() <= 1
    x = to_model_input(gray)
    assert x.shape == (3, 128, 800) and x.dtype == np.float32


def test_clean_image_passes():
    r = _result(np.zeros((4, 128, 800), np.float32))
    assert r.findings == []
    assert decide(r).verdict == "PASS"


def test_small_blob_is_removed_by_min_area():
    probs = np.zeros((4, 128, 800), np.float32)
    probs[3, 10:15, 10:15] = 0.99            # 25 px of Type D, min_area is 750
    assert _result(probs).findings == []


def test_large_defect_is_rejected():
    probs = np.zeros((4, 128, 800), np.float32)
    probs[3, 20:100, 100:400] = 0.95         # big Type D patch
    r = _result(probs)
    assert r.findings[0].label == "Type D" and r.findings[0].regions == 1
    assert decide(r).verdict == "REJECT"


def test_moderate_defect_goes_to_rework():
    probs = np.zeros((4, 128, 800), np.float32)
    probs[2, 50:70, 300:330] = 0.9           # 600 px of Type C (0.59 % of the sheet)
    assert decide(_result(probs)).verdict == "REWORK"


def test_threshold_is_per_class():
    probs = np.zeros((4, 128, 800), np.float32)
    probs[1, 0:40, 0:40] = 0.5               # Type B needs 0.60
    probs[2, 0:40, 100:140] = 0.5            # Type C needs 0.35
    names = [f.name for f in _result(probs).findings]
    assert names == ["defect_c"]


def test_storage_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DATA_DIR", tmp_path)
    monkeypatch.setattr(C, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(C, "FEEDBACK_DIR", tmp_path / "fb")
    monkeypatch.setattr(C, "GROQ_API_KEY", "")
    monkeypatch.setattr(C, "GEMINI_API_KEY", "")
    probs = np.zeros((4, 128, 800), np.float32)
    probs[3, 20:100, 100:400] = 0.95
    r = _result(probs)
    rid = storage.log_inspection(r, decide(r))
    storage.add_feedback(rid, correct=False, true_label="Type C")
    s = storage.summary()
    assert s["total"] == 1 and s["retraining_queue"] == 1 and s["operator_agreement_pct"] == 0.0
    md, engine = generate_report(s)
    assert engine == "template" and "1 sheets inspected" in md


@pytest.mark.parametrize("name", C.CLASS_NAMES)
def test_config_complete(name):
    assert name in C.POST_PROCESSING and name in C.SEVERITY_WEIGHT and name in C.COLORS
