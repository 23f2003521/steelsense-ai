"""Deploy SteelSense AI on Modal (serverless, scales to zero).

    pip install modal
    modal setup                      # one-time browser auth
    modal deploy modal_app.py        # prints the public URL

app.py already exposes a FastAPI instance with the Gradio UI mounted at "/",
so Modal can serve it directly as an ASGI app - no changes to app.py needed.
"""
from pathlib import Path

import modal

ROOT = Path(__file__).parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    # opencv-python-headless still wants libglib at import time on slim images
    .apt_install("libglib2.0-0")
    .pip_install_from_requirements(ROOT / "requirements.txt")
    .env({
        # Cloud filesystems are read-only outside /tmp; storage.py opens a
        # SQLite db under this path (see steelsense/config.py).
        "STEELSENSE_DATA_DIR": "/tmp/data",
        "GRADIO_ANALYTICS_ENABLED": "False",
        "PYTHONUNBUFFERED": "1",
    })
    # copy=True bakes these into the image so the 123 MB of ONNX weights are
    # not re-uploaded on every cold start. config.py derives ROOT from the
    # package location, so the layout under /root must mirror the repo.
    .add_local_file(ROOT / "app.py", "/root/app.py", copy=True)
    .add_local_dir(ROOT / "steelsense", "/root/steelsense", copy=True)
    .add_local_dir(ROOT / "models", "/root/models", copy=True)
    .add_local_dir(ROOT / "samples", "/root/samples", copy=True)
    .add_local_file(ROOT / "docs" / "about.md", "/root/docs/about.md", copy=True)
)

app = modal.App("steelsense-ai", image=image)


@app.function(
    cpu=2.0,
    memory=2048,          # both U-Nets load eagerly in DefectInspector.__init__
    timeout=600,
    # Run close to the users. From India, us-east costs ~1.2 s per round trip,
    # and Gradio makes several per interaction - that dominated total latency
    # far more than the ~0.8 s of actual inference.
    region="in",
    routing_region="ap-south",  # default is us-east, which was the bigger latency source
    scaledown_window=900,  # stay warm 15 min so repeat visits skip the cold start
    max_containers=2,
    # Snapshot the container after the models are loaded so a cold start
    # restores memory instead of rebuilding both ONNX sessions.
    enable_memory_snapshot=True,
)
# Gradio's frontend issues several requests at once (config, SSE queue,
# predict). Without this they serialise and the UI appears to hang.
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    import sys

    sys.path.insert(0, "/root")
    from app import app as fastapi_app  # noqa: E402  (import inside container)

    return fastapi_app
