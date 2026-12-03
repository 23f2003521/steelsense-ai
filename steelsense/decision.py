"""Turns model findings into a plant decision: PASS / REWORK / REJECT."""
from __future__ import annotations

from dataclasses import dataclass

from . import config as C
from .inference import InspectionResult


@dataclass
class Decision:
    verdict: str          # PASS | REWORK | REJECT
    severity: float       # 0..100
    reason: str


def decide(result: InspectionResult) -> Decision:
    if not result.findings:
        return Decision("PASS", 0.0, "No defect above the tuned confidence and size limits.")

    score = 0.0
    for f in result.findings:
        score += f.area_pct * C.SEVERITY_WEIGHT[f.name] * C.SCORE_SCALE
    score = round(min(score, 100.0), 1)

    worst = max(result.findings, key=lambda f: f.area_pct * C.SEVERITY_WEIGHT[f.name])
    detail = f"{worst.label}: {worst.area_pct:.2f}% of surface, {worst.regions} region(s), " \
             f"confidence {worst.max_confidence:.2f}"

    if score >= C.REJECT_SCORE:
        return Decision("REJECT", score, "Severe defect. " + detail)
    if score >= C.REWORK_SCORE:
        return Decision("REWORK", score, "Repairable defect. " + detail)
    return Decision("PASS", score, "Only minor surface marks. " + detail)
