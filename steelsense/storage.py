"""SQLite log of every inspection + operator feedback (human-in-the-loop)."""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from PIL import Image

from . import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    source TEXT,
    line TEXT,
    mode TEXT,
    verdict TEXT,
    severity REAL,
    latency_ms REAL,
    defects TEXT            -- JSON list of findings
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id TEXT,
    ts TEXT,
    correct INTEGER,        -- 1 = model was right, 0 = wrong
    true_label TEXT,        -- operator's label when the model was wrong
    note TEXT
);
"""


@contextmanager
def _conn():
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(C.DB_PATH)
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def log_inspection(result, decision, source: str = "upload", line: str = "Line-1") -> str:
    rid = uuid.uuid4().hex[:10]
    defects = [{"type": f.name, "label": f.label, "area_pct": f.area_pct,
                "regions": f.regions, "confidence": f.max_confidence} for f in result.findings]
    with _conn() as con:
        con.execute("INSERT INTO inspections VALUES (?,?,?,?,?,?,?,?,?)",
                    (rid, now(), source, line, result.mode, decision.verdict,
                     decision.severity, round(result.latency_ms, 1), json.dumps(defects)))
    # keep the image so an operator correction can be turned into training data later
    C.FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray((result.image * 255).astype(np.uint8)).save(C.FEEDBACK_DIR / f"{rid}.png")
    return rid


def add_feedback(inspection_id: str, correct: bool, true_label: str = "", note: str = "") -> None:
    with _conn() as con:
        con.execute("INSERT INTO feedback (inspection_id, ts, correct, true_label, note) VALUES (?,?,?,?,?)",
                    (inspection_id, now(), int(correct), true_label, note))


def inspections_df() -> pd.DataFrame:
    with _conn() as con:
        df = pd.read_sql_query("SELECT * FROM inspections ORDER BY ts", con)
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"])
    return df


def feedback_df() -> pd.DataFrame:
    with _conn() as con:
        return pd.read_sql_query("SELECT * FROM feedback ORDER BY ts", con)


def summary() -> dict:
    df, fb = inspections_df(), feedback_df()
    if df.empty:
        return {"total": 0}
    defects = [d for row in df["defects"] for d in json.loads(row)]
    by_type = pd.Series([d["label"] for d in defects]).value_counts().to_dict() if defects else {}
    return {
        "total": int(len(df)),
        "verdicts": df["verdict"].value_counts().to_dict(),
        "reject_rate_pct": round(100 * (df["verdict"] == "REJECT").mean(), 1),
        "defect_rate_pct": round(100 * (df["verdict"] != "PASS").mean(), 1),
        "defects_by_type": by_type,
        "avg_severity": round(float(df["severity"].mean()), 1),
        "avg_latency_ms": round(float(df["latency_ms"].mean()), 1),
        "feedback_count": int(len(fb)),
        "operator_agreement_pct": round(100 * fb["correct"].mean(), 1) if len(fb) else None,
        "retraining_queue": int((fb["correct"] == 0).sum()) if len(fb) else 0,
        "from": str(df["ts"].min()), "to": str(df["ts"].max()),
    }


def reset() -> None:
    with _conn() as con:
        con.execute("DELETE FROM inspections")
        con.execute("DELETE FROM feedback")
