"""SteelSense AI - web app (Gradio UI) + REST API (FastAPI) in one server.

Run locally:   uvicorn app:app --port 7860
UI:            http://localhost:7860
API docs:      http://localhost:7860/docs
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import gradio as gr
import pandas as pd
from fastapi import FastAPI

from steelsense import __version__, storage
from steelsense import config as C
from steelsense.api import get_inspector, router, warmup
from steelsense.decision import decide
from steelsense.report import generate_report
from steelsense.visualize import heatmap, overlay, upscale

SAMPLES = sorted(str(p) for p in C.SAMPLE_DIR.glob("*.png"))
VERDICT_STYLE = {
    "PASS": ("#16a34a", "✅ PASS"),
    "REWORK": ("#d97706", "🛠️ REWORK"),
    "REJECT": ("#dc2626", "⛔ REJECT"),
}

CSS = """
.verdict {border-radius: 10px; padding: 14px 18px; font-weight: 700;}
.verdict, .verdict * {color: #fff !important;}
.verdict .big {font-size: 26px;} .verdict .small {font-size: 13px; font-weight: 400; opacity: .95}
.kpi {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 10px 14px;}
.kpi b {font-size: 22px; display: block}
footer {display: none !important}
"""


# ---------------------------------------------------------------- shared helpers
def verdict_html(decision, latency_ms: float, mode: str) -> str:
    color, label = VERDICT_STYLE[decision.verdict]
    return (f"<div class='verdict' style='background:{color}'><div class='big'>{label}</div>"
            f"<div class='small'>Severity {decision.severity}/100 · {latency_ms:.0f} ms · {mode} mode"
            f"<br>{decision.reason}</div></div>")


def findings_table(result) -> pd.DataFrame:
    if not result.findings:
        return pd.DataFrame([{"Defect": "None", "Area %": 0, "Regions": 0, "Max conf.": "", "Mean conf.": ""}])
    return pd.DataFrame([{"Defect": f.label, "Area %": f.area_pct, "Regions": f.regions,
                          "Max conf.": f.max_confidence, "Mean conf.": f.mean_confidence}
                         for f in result.findings])


def legend_html() -> str:
    items = "".join(f"<span style='margin-right:14px'><span style='display:inline-block;width:12px;"
                    f"height:12px;background:rgb{C.COLORS[n]};border-radius:2px;margin-right:4px'></span>"
                    f"{C.CLASS_LABELS[n]}</span>" for n in C.CLASS_NAMES)
    return f"<div style='font-size:13px'>{items}</div>"


# ---------------------------------------------------------------- tab 1: inspect
def run_inspection(image, mode, line):
    if image is None:
        raise gr.Error("Upload a steel surface image or pick a sample first.")
    result = get_inspector().inspect(image, mode=mode)
    decision = decide(result)
    rid = storage.log_inspection(result, decision, source="ui", line=line)
    return (verdict_html(decision, result.latency_ms, mode),
            upscale(overlay(result)), upscale(heatmap(result)),
            findings_table(result), rid, gr.update(visible=True))


def save_feedback(rid, verdict_ok, true_label, note):
    if not rid:
        raise gr.Error("Run an inspection first.")
    storage.add_feedback(rid, verdict_ok == "Correct", "" if verdict_ok == "Correct" else true_label, note)
    msg = "Thanks! Marked as correct." if verdict_ok == "Correct" else \
        "Saved. This image is now in the retraining queue."
    return gr.update(value=f"✔️ {msg} (id {rid})", visible=True)


# ---------------------------------------------------------------- tab 2: live line
def run_line(files, mode, line, speed):
    paths = [f if isinstance(f, str) else f.name for f in (files or [])] or SAMPLES
    if not paths:
        raise gr.Error("No images to run. Upload a batch first.")
    counts = {"PASS": 0, "REWORK": 0, "REJECT": 0}
    log = []
    for i, p in enumerate(paths, 1):
        result = get_inspector().inspect(p, mode=mode)
        decision = decide(result)
        storage.log_inspection(result, decision, source="line", line=line)
        counts[decision.verdict] += 1
        log.insert(0, {"#": i, "Sheet": Path(p).stem, "Verdict": decision.verdict,
                       "Severity": decision.severity,
                       "Defects": ", ".join(f.label for f in result.findings) or "-",
                       "ms": round(result.latency_ms)})
        kpis = (f"<div style='display:flex;gap:10px'>"
                f"<div class='kpi'>Inspected<b>{i}/{len(paths)}</b></div>"
                f"<div class='kpi'>✅ Pass<b>{counts['PASS']}</b></div>"
                f"<div class='kpi'>🛠️ Rework<b>{counts['REWORK']}</b></div>"
                f"<div class='kpi'>⛔ Reject<b>{counts['REJECT']}</b></div>"
                f"<div class='kpi'>Yield<b>{100 * counts['PASS'] / i:.0f}%</b></div></div>")
        yield (upscale(overlay(result)), verdict_html(decision, result.latency_ms, mode), kpis,
               pd.DataFrame(log))
        time.sleep(max(0.0, 1.5 - speed * 0.25))


# ---------------------------------------------------------------- tab 3: analytics
def analytics():
    df = storage.inspections_df()
    stats = storage.summary()
    if df.empty:
        empty = pd.DataFrame({"x": [], "y": []})
        return "<i>No inspections yet. Run a few in the Inspect or Live Line tab.</i>", empty, empty, empty
    agree = "-" if stats["operator_agreement_pct"] is None else f"{stats['operator_agreement_pct']}%"
    kpi = (f"<div style='display:flex;gap:10px;flex-wrap:wrap'>"
           f"<div class='kpi'>Total sheets<b>{stats['total']}</b></div>"
           f"<div class='kpi'>Defect rate<b>{stats['defect_rate_pct']}%</b></div>"
           f"<div class='kpi'>Reject rate<b>{stats['reject_rate_pct']}%</b></div>"
           f"<div class='kpi'>Avg latency<b>{stats['avg_latency_ms']} ms</b></div>"
           f"<div class='kpi'>Operator agreement<b>{agree}</b></div>"
           f"<div class='kpi'>Retraining queue<b>{stats['retraining_queue']}</b></div></div>")
    verdicts = df["verdict"].value_counts().rename_axis("Verdict").reset_index(name="Sheets")
    defects = [d["label"] for row in df["defects"] for d in json.loads(row)]
    by_type = (pd.Series(defects).value_counts().rename_axis("Defect").reset_index(name="Detections")
               if defects else pd.DataFrame({"Defect": [], "Detections": []}))
    trend = df.assign(n=range(1, len(df) + 1))
    trend["Rolling defect rate %"] = (trend["verdict"] != "PASS").rolling(10, min_periods=1).mean() * 100
    return kpi, verdicts, by_type, trend[["n", "Rolling defect rate %"]]


def make_report():
    md, engine = generate_report(storage.summary())
    path = C.DATA_DIR / "qc_report.md"
    path.write_text(md, encoding="utf-8")
    return md, f"Engine: **{engine}**", str(path)


def reset_data():
    storage.reset()
    return analytics()


# ---------------------------------------------------------------- UI
def build_ui() -> gr.Blocks:
    with gr.Blocks(title="SteelSense AI") as demo:
        gr.Markdown(
            f"# 🔬 SteelSense AI  <small style='font-size:14px'>v{__version__}</small>\n"
            "Pixel-level steel surface defect inspection · U-Net (EfficientNet-B3 + B4) ensemble · "
            "ONNX Runtime on CPU · REST API at [`/docs`](/docs)")
        with gr.Row():
            mode = gr.Radio(["accurate", "fast"], value="accurate", label="Inference mode",
                            info="accurate = B3+B4 ensemble with 4-view TTA · fast = B3 only")
            line = gr.Dropdown(["Line-1", "Line-2", "Line-3"], value="Line-1", label="Production line")

        with gr.Tab("🔍 Inspect"):
            with gr.Row():
                with gr.Column(scale=2):
                    inp = gr.Image(type="pil", label="Steel sheet image (any size, resized to 800×128)",
                                   height=200)
                    if SAMPLES:
                        gr.Examples(SAMPLES, inputs=inp, label="Sample sheets")
                    btn = gr.Button("Inspect", variant="primary")
                with gr.Column(scale=3):
                    verdict = gr.HTML()
                    table = gr.Dataframe(label="Findings", interactive=False)
            gr.HTML(legend_html())
            out_overlay = gr.Image(label="Defect masks + bounding boxes", height=290)
            out_heat = gr.Image(label="Confidence heatmap (where the model is sure / unsure)", height=290)
            rid = gr.State("")
            with gr.Group(visible=False) as fb_box:
                gr.Markdown("**Operator review** · your feedback builds the retraining dataset")
                with gr.Row():
                    ok = gr.Radio(["Correct", "Wrong"], value="Correct", label="Was the AI decision right?")
                    true_label = gr.Dropdown(["Clean (false alarm)"] + list(C.CLASS_LABELS.values())
                                             + ["Wrong defect area"], label="If wrong, what is it really?")
                    note = gr.Textbox(label="Note (optional)")
                fb_btn = gr.Button("Submit review")
                fb_msg = gr.Markdown(visible=False)
            btn.click(run_inspection, [inp, mode, line], [verdict, out_overlay, out_heat, table, rid, fb_box])
            fb_btn.click(save_feedback, [rid, ok, true_label, note], fb_msg)

        with gr.Tab("🏭 Live Line"):
            gr.Markdown("Simulates a camera on the rolling line: sheets arrive one by one and are "
                        "auto-sorted. Upload a batch, or leave empty to use the sample sheets.")
            with gr.Row():
                files = gr.File(file_count="multiple", file_types=["image"], label="Batch of sheet images")
                speed = gr.Slider(1, 6, value=4, step=1, label="Line speed")
            start = gr.Button("▶ Start line", variant="primary")
            kpis = gr.HTML()
            with gr.Row():
                live_img = gr.Image(label="Current sheet", height=290, scale=3)
                live_verdict = gr.HTML()
            live_log = gr.Dataframe(label="Sorting log (latest first)", interactive=False)
            start.click(run_line, [files, mode, line, speed], [live_img, live_verdict, kpis, live_log])

        with gr.Tab("📊 Analytics"):
            refresh = gr.Button("Refresh")
            kpi_html = gr.HTML()
            with gr.Row():
                v_plot = gr.BarPlot(x="Verdict", y="Sheets", title="Verdicts", color="Verdict",
                                    color_map={"PASS": "#16a34a", "REWORK": "#d97706", "REJECT": "#dc2626"},
                                    y_lim=[0, None], sort=["PASS", "REWORK", "REJECT"])
                t_plot = gr.BarPlot(x="Defect", y="Detections", title="Detections by defect type",
                                    y_lim=[0, None])
            trend_plot = gr.LinePlot(x="n", y="Rolling defect rate %", title="Rolling defect rate (last 10 sheets)",
                                     x_title="Sheet #", y_lim=[0, 100])
            with gr.Accordion("Danger zone", open=False):
                reset_btn = gr.Button("Clear all inspection data", variant="stop")
            refresh.click(analytics, None, [kpi_html, v_plot, t_plot, trend_plot])
            reset_btn.click(reset_data, None, [kpi_html, v_plot, t_plot, trend_plot])
            demo.load(analytics, None, [kpi_html, v_plot, t_plot, trend_plot])

        with gr.Tab("📝 QC Report"):
            gr.Markdown("Generates a shift report from all logged inspections. Uses an LLM (Groq / Gemini) "
                        "when an API key is configured, otherwise a rule-based template.")
            rep_btn = gr.Button("Generate shift report", variant="primary")
            engine = gr.Markdown()
            rep = gr.Markdown()
            rep_file = gr.File(label="Download report (.md)")
            rep_btn.click(make_report, None, [rep, engine, rep_file])

        with gr.Tab("ℹ️ About"):
            gr.Markdown(Path(C.ROOT / "docs" / "about.md").read_text(encoding="utf-8")
                        if (C.ROOT / "docs" / "about.md").exists() else "")
    return demo


@asynccontextmanager
async def lifespan(_app: FastAPI):
    warmup()          # load the ONNX models before the first request
    yield


app = FastAPI(title="SteelSense AI API", version=__version__, lifespan=lifespan,
              description="Steel surface defect segmentation and PASS / REWORK / REJECT decisions.")
app.include_router(router)


app = gr.mount_gradio_app(app, build_ui(), path="/", css=CSS, theme=gr.themes.Soft(primary_hue="blue"),
                          footer_links=["api"])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
