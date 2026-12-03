"""REST API so a PLC, MES or camera gateway can call the inspector directly."""
from __future__ import annotations

import base64
import io
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from PIL import Image
from pydantic import BaseModel

from . import __version__, storage
from .decision import decide
from .inference import DefectInspector
from .report import generate_report
from .visualize import overlay

router = APIRouter(prefix="/api", tags=["inspection"])


@lru_cache(maxsize=1)
def get_inspector() -> DefectInspector:
    return DefectInspector()


class FeedbackIn(BaseModel):
    inspection_id: str
    correct: bool
    true_label: str = ""
    note: str = ""


@router.get("/health")
def health():
    get_inspector()
    return {"status": "ok", "version": __version__, "models": ["efficientnet-b3", "efficientnet-b4"]}


@router.post("/inspect")
async def inspect(file: UploadFile = File(...),
                  mode: str = Query("accurate", pattern="^(accurate|fast)$"),
                  line: str = Query("Line-1"),
                  return_overlay: bool = Query(False)):
    try:
        img = Image.open(io.BytesIO(await file.read()))
    except Exception as exc:
        raise HTTPException(400, "Could not read the image file.") from exc
    result = get_inspector().inspect(img, mode=mode)
    decision = decide(result)
    rid = storage.log_inspection(result, decision, source="api", line=line)
    body = {
        "inspection_id": rid,
        "verdict": decision.verdict,
        "severity": decision.severity,
        "reason": decision.reason,
        "latency_ms": round(result.latency_ms, 1),
        "mode": mode,
        "defects": [f.__dict__ for f in result.findings],
    }
    if return_overlay:
        buf = io.BytesIO()
        Image.fromarray(overlay(result)).save(buf, format="PNG")
        body["overlay_png_base64"] = base64.b64encode(buf.getvalue()).decode()
    return body


@router.post("/feedback")
def feedback(fb: FeedbackIn):
    storage.add_feedback(fb.inspection_id, fb.correct, fb.true_label, fb.note)
    return {"saved": True}


@router.get("/stats")
def stats():
    return storage.summary()


@router.get("/report")
def report():
    md, engine = generate_report(storage.summary())
    return {"engine": engine, "markdown": md}


def warmup() -> None:
    """Run one dummy image so the first real request is fast."""
    get_inspector().inspect(np.zeros((128, 800), dtype=np.uint8), mode="fast")
