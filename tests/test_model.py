"""End-to-end tests with the real ONNX models (skipped if models/ is empty)."""
import pytest

from steelsense import config as C

pytestmark = pytest.mark.skipif(
    not all((C.MODEL_DIR / f).exists() for f in C.MODEL_FILES.values()),
    reason="ONNX models not available")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    C.DATA_DIR = tmp_path_factory.mktemp("data")
    C.DB_PATH = C.DATA_DIR / "t.db"
    C.FEEDBACK_DIR = C.DATA_DIR / "fb"
    from fastapi.testclient import TestClient

    from app import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/api/health").json()["status"] == "ok"


@pytest.mark.parametrize("sample,expected", [
    ("9RTFD4BN9Q.png", "REJECT"),   # large Type D defect
    ("Q3QCMXYVQA.png", "REJECT"),   # large Type D defect
    ("000HAM628W.png", "PASS"),     # faint edge defect, below the safe threshold
])
def test_inspect_samples(client, sample, expected):
    with open(C.SAMPLE_DIR / sample, "rb") as fh:
        body = client.post("/api/inspect", files={"file": (sample, fh, "image/png")}).json()
    assert body["verdict"] == expected


def test_fast_mode_and_overlay(client):
    with open(C.SAMPLE_DIR / "9RTFD4BN9Q.png", "rb") as fh:
        body = client.post("/api/inspect?mode=fast&return_overlay=true",
                           files={"file": ("x.png", fh, "image/png")}).json()
    assert body["defects"][0]["label"] == "Type D"
    assert len(body["overlay_png_base64"]) > 1000


def test_bad_file(client):
    r = client.post("/api/inspect", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400
