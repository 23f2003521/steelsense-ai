---
title: SteelSense AI
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# 🔬 SteelSense AI: Pixel-Level Steel Surface Defect Inspection

[![CI](https://github.com/23f2003521/steelsense-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/23f2003521/steelsense-ai/actions)
![Python](https://img.shields.io/badge/python-3.11-blue)
![ONNX Runtime](https://img.shields.io/badge/inference-ONNX%20Runtime-orange)
![License](https://img.shields.io/badge/license-MIT-green)

**Live demo:** https://f2003521--steelsense-ai-web.ap-south.modal.run
(serverless - the first request after an idle period takes ~10 s to load the models, then ~0.8 s per inspection)

SteelSense AI is an end-to-end visual inspection system for steel sheets. It finds surface defects, marks
**exactly which pixels** they cover (4 defect types), and turns that into a production decision:
**PASS / REWORK / REJECT**. Operators can correct the AI, and every correction goes into a retraining queue.

![Inspect](docs/screenshots/inspect.png)

## Why this project

Manual inspection of steel coils is slow and inconsistent, and most "AI inspection" demos stop at a
classification label. A plant needs to know **what** the defect is, **where** it is, **how big** it is, and
**what to do** with the sheet. SteelSense covers that full loop:

| Step | What happens |
|---|---|
| 1. Detect | U-Net segmentation (EfficientNet-B3 + B4 ensemble, 4-view test-time augmentation) |
| 2. Measure | Per-defect area %, number of regions, bounding boxes, confidence |
| 3. Decide | Configurable severity rules → PASS / REWORK / REJECT |
| 4. Explain | Confidence heatmap shows where the model is sure or unsure |
| 5. Learn | Operator feedback stored for active-learning retraining |
| 6. Report | LLM-written shift QC report (Groq / Gemini), with an offline template fallback |
| 7. Integrate | REST API (`/api/inspect`) for a PLC, MES or camera gateway |

## Features

- **🔍 Inspect:** upload a sheet image and get the defect masks, bounding boxes, heatmap, findings table and verdict.
- **🏭 Live Line:** simulates a camera on the rolling line. Sheets arrive one by one and are auto-sorted, with live yield KPIs.
- **📊 Analytics:** defect rate, reject rate, latency, defect mix, rolling defect trend and operator agreement.
- **🧑‍🔧 Human-in-the-loop:** operators mark decisions right or wrong; wrong ones are queued with their images for retraining.
- **📝 QC Report:** one click generates a shift report for the production manager.
- **⚡ Two speed modes:** `accurate` (ensemble + TTA, ~1 s/sheet on 2 CPU cores) or `fast` (B3 only, ~110 ms/sheet).
- **🔌 REST API** with OpenAPI docs at `/docs`.

## Architecture

```mermaid
flowchart LR
    CAM[Camera / Upload / API client] --> PRE[Preprocess<br/>grey → 800×128, ImageNet norm]
    PRE --> B3[U-Net EfficientNet-B3<br/>ONNX]
    PRE --> B4[U-Net EfficientNet-B4<br/>ONNX]
    B3 --> TTA[4-view TTA + ensemble average]
    B4 --> TTA
    TTA --> PP[Per-class threshold + min-area<br/>tuned on validation]
    PP --> DEC[Severity rules<br/>PASS / REWORK / REJECT]
    DEC --> UI[Gradio UI]
    DEC --> API[FastAPI /api]
    DEC --> DB[(SQLite log)]
    DB --> ANA[Analytics + LLM QC report]
    UI -- operator feedback --> DB
    DB -- wrong cases --> RQ[Retraining queue]
```

## Model results (validation, 1,140 images × 4 classes)

Score = 0.7 × Dice on defective pairs + 0.3 × accuracy on clean pairs.

| Model | Score | Dice | Defect/no-defect F1 |
|---|---|---|---|
| U-Net from scratch (baseline) | 0.547 | 0.463 | 0.523 |
| U-Net + EfficientNet-B3 | 0.736 | 0.641 | 0.845 |
| U-Net + EfficientNet-B4 | 0.737 | 0.642 | 0.842 |
| **B3 + B4 ensemble + TTA + tuned post-processing** | **0.742** | **0.642** | **0.872** |

Per-class Dice: Type A 0.47 · Type B 0.39 · Type C 0.65 · Type D 0.78. Large defects (>5k px) reach 0.82 Dice;
small defects (<1k px) are the main weakness (0.43).

**Training details:** 10,253 training images, BCE + Tversky loss (α = 0.3, β = 0.7, so missed defects cost more than
false alarms), class-balanced sampling for the rare Type B, AdamW with separate encoder/decoder learning rates,
mixed precision, early stopping, experiment tracking with Weights & Biases.

## Production engineering

- **PyTorch → ONNX:** the deployed app needs only `onnxruntime` (no PyTorch, no GPU). The max logit difference vs PyTorch is
  below 0.04, so the masks are the same.
- **Configurable business rules** in `steelsense/config.py`: severity weight per defect type and the REWORK / REJECT limits
  can be changed by a QC engineer without retraining.
- **Graceful degradation:** with no LLM key, the report uses a rule-based template.
- **Docker + CI:** GitHub Actions runs lint and unit tests on every push.

## Run locally

```bash
git clone https://github.com/23f2003521/steelsense-ai.git
cd steelsense-ai
pip install -r requirements.txt

# The two ONNX files (~123 MB) are not in git. Put unet_b3.onnx and
# unet_b4.onnx in models/, or point the app at any host serving them:
# export STEELSENSE_MODEL_URL=https://<host>/path   (expects <url>/unet_b3.onnx etc.)

uvicorn app:app --port 7860
# UI:  http://localhost:7860
# API: http://localhost:7860/docs
```

Optional, for an AI-written QC report: `export GROQ_API_KEY=...` or `export GEMINI_API_KEY=...`

### Docker

```bash
docker build -t steelsense .
docker run -p 7860:7860 -e STEELSENSE_MODEL_URL=... steelsense
```

## API example

```bash
curl -F "file=@samples/9RTFD4BN9Q.png" "http://localhost:7860/api/inspect?mode=accurate"
```

```json
{
  "inspection_id": "e4bc37d1ad",
  "verdict": "REJECT",
  "severity": 100.0,
  "reason": "Severe defect. Type D: 23.75% of surface, 1 region(s), confidence 1.00",
  "latency_ms": 1038.1,
  "defects": [{"label": "Type D", "area_pct": 23.747, "regions": 1, "max_confidence": 1.0, "...": "..."}]
}
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Model status |
| `/api/inspect` | POST | Inspect one image (`mode=accurate|fast`, `return_overlay=true` for a PNG) |
| `/api/feedback` | POST | Operator correction |
| `/api/stats` | GET | Shift statistics |
| `/api/report` | GET | QC report (Markdown) |

## Project structure

```
steelsense-ai/
├── app.py                  # Gradio UI + FastAPI in one server
├── steelsense/
│   ├── config.py           # model settings, tuned post-processing, business rules
│   ├── inference.py        # ONNX engine: preprocessing, TTA, ensemble, post-processing
│   ├── decision.py         # PASS / REWORK / REJECT logic
│   ├── visualize.py        # overlays and heatmaps
│   ├── storage.py          # SQLite inspection log + feedback
│   ├── report.py           # LLM / template QC report
│   └── api.py              # REST endpoints
├── scripts/export_onnx.py  # .pth (PyTorch) → .onnx
├── notebooks/              # training notebook (Kaggle)
├── tests/                  # pytest
├── samples/                # demo images
├── Dockerfile
└── .github/workflows/ci.yml
```

## Limitations and next steps

- Small defects (<1k px) and the rare Type B are the weakest; more labelled data from the retraining queue would help most.
- Defect types are anonymised in the dataset (Type A-D), so the severity weights are example values.
- Next: INT8 quantisation for edge devices, a retraining pipeline that consumes the feedback queue, and multi-camera support.

## Author

**Preeti Maurya**, B.Tech CSE · [LinkedIn](https://www.linkedin.com/in/preeti-maurya-186366295) · [GitHub](https://github.com/23f2003521)
