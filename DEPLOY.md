# Deploy guide

The two ONNX models (~123 MB) are not stored in git (`.gitignore` excludes `models/*.onnx`).
Each deploy target below either bakes them into the image or downloads them from
`STEELSENSE_MODEL_URL` at startup.

`app.py` exposes a FastAPI instance with the Gradio UI mounted at `/`, so any ASGI host can serve it.

## Modal (current live deployment, free tier)

Serverless, scales to zero, no card required. Keeps the full B3+B4 ensemble with 4-view TTA at 2 GB RAM.

```bash
pip install modal
modal setup                     # one-time browser auth
modal deploy modal_app.py
```

Live: https://f2003521--steelsense-ai-web.ap-south.modal.run

`modal_app.py` is a thin wrapper - it does not modify the app. It handles:

* `copy=True` on `models/` so the 123 MB of weights are baked into the image instead of
  re-downloaded on every cold start.
* `STEELSENSE_DATA_DIR=/tmp/data` - the container filesystem is read-only outside `/tmp`, and
  `steelsense/storage.py` opens a SQLite db under this path. Inspection history is therefore
  **ephemeral** and resets when the container scales down.
* `@modal.concurrent(max_inputs=20)` - Gradio's frontend issues several requests at once
  (config, SSE queue, predict). Without it they serialise and the UI appears to hang.
* `apt_install("libglib2.0-0")` - `opencv-python-headless` still needs it on slim images.
* `region="in"` and `routing_region="ap-south"` - the default routing edge is `us-east`,
  which cost ~1.2 s per round trip from India. Gradio makes several round trips per
  interaction, so this dominated latency far more than the ~0.8 s of actual inference.
  Moving both the compute and the routing edge cut a warm request from 1.27 s to 0.12 s.
  Note `routing_region` only accepts `us-west`, `us-east`, `eu-west`, `ap-south`, and
  changing it requires `modal app stop` before redeploying.

On Windows, run `modal deploy` with `PYTHONUTF8=1`; the CLI's progress output otherwise
crashes on the cp1252 console encoding.

## Google Cloud Run

`scripts/deploy_cloudrun.sh` is ready to use. It needs an **open billing account** - the always-free
tier still requires one attached, and a project-level `billingEnabled: true` is not sufficient if the
billing account itself reports `open: false` (Artifact Registry will fail with `BILLING_DISABLED`).

```bash
gcloud auth login
gcloud config set project <PROJECT_ID>
bash scripts/deploy_cloudrun.sh
```

The Dockerfile `CMD` honours `$PORT` (which Cloud Run sets to 8080) and falls back to 7860 locally.

## Hugging Face Spaces

**No longer possible on the free tier.** Creating a Space with `sdk: docker` or `sdk: gradio`
returns HTTP 402: *"hosting Gradio and Docker Spaces on free cpu-basic requires a PRO
subscription."* Only `sdk: static` is free, which cannot run uvicorn. With a PRO subscription the
Dockerfile works unmodified - it already runs as user 1000 and exposes 7860.

## Any Docker host

```bash
docker build -t steelsense-ai .
docker run -p 7860:7860 -v "$PWD/models:/app/models" steelsense-ai
```

Optional for AI-written QC reports (falls back to a deterministic template without them):
`GROQ_API_KEY` or `GEMINI_API_KEY`.
