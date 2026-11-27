import io
import threading
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import settings
from app.main import app
from app.services import style_transfer


def _png_bytes(size: tuple[int, int] = (32, 24), color: tuple[int, int, int] = (120, 80, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(settings, "OUTPUT_DIR", str(output_dir))
    style_transfer._JOB_STATUS.clear()
    with TestClient(app) as test_client:
        yield test_client
    style_transfer._JOB_STATUS.clear()


def _wait_for_job(client: TestClient, job_id: str, timeout: float = 3.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = client.get(f"/style/status/{job_id}")
        assert res.status_code == 200
        data = res.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.02)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")


def test_health_endpoint(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert isinstance(body["cuda_available"], bool)
    assert body["device"] in ("cpu", "cuda")


def test_cors_allows_only_local_origins(client: TestClient):
    ok = client.get("/health", headers={"Origin": "http://localhost:8000"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8000"
    assert ok.headers.get("access-control-allow-credentials") != "true"

    blocked = client.get("/health", headers={"Origin": "https://untrusted.example"})
    assert "access-control-allow-origin" not in blocked.headers


def test_transfer_rejects_unsupported_extension_415(client: TestClient):
    res = client.post(
        "/style/transfer",
        files={
            "content_image": ("notes.txt", b"plain text", "text/plain"),
            "style_image": ("style.png", _png_bytes(), "image/png"),
        },
    )
    assert res.status_code == 415


def test_transfer_rejects_blank_filename_400(client: TestClient):
    res = client.post(
        "/style/transfer",
        files={
            "content_image": ("   ", _png_bytes(), "image/png"),
            "style_image": ("style.png", _png_bytes(), "image/png"),
        },
    )
    assert res.status_code == 400


def test_transfer_rejects_corrupted_image_400_and_cleans_up(client: TestClient, tmp_path):
    res = client.post(
        "/style/transfer",
        files={
            "content_image": ("content.png", _png_bytes(), "image/png"),
            "style_image": ("broken.png", b"not real png data", "image/png"),
        },
    )
    assert res.status_code == 400
    uploads = list((tmp_path / "uploads").glob("*"))
    assert uploads == []


def test_transfer_rejects_oversized_image_413(client: TestClient, monkeypatch):
    monkeypatch.setattr(settings, "MAX_IMAGE_SIZE_MB", 1)
    too_big = b"0" * (1024 * 1024 + 1)
    res = client.post(
        "/style/transfer",
        files={
            "content_image": ("big.png", too_big, "image/png"),
            "style_image": ("style.png", _png_bytes(), "image/png"),
        },
    )
    assert res.status_code == 413


def test_transfer_lifecycle_queued_to_completed_and_download(client: TestClient, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    received = {}

    monkeypatch.setattr(style_transfer, "_load_image", lambda path, max_size=512: path)

    def fake_run(device, content_img, style_img, iterations, style_weight, content_weight):
        received["params"] = (iterations, style_weight, content_weight)
        started.set()
        release.wait(timeout=2.0)
        return received["params"]

    monkeypatch.setattr(style_transfer, "_run_style_transfer", fake_run)
    monkeypatch.setattr(
        style_transfer,
        "_tensor_to_image",
        lambda tensor: Image.new("RGB", (32, 24), color=(15, 90, 140)),
    )

    submit = client.post(
        "/style/transfer",
        files={
            "content_image": ("content.png", _png_bytes(), "image/png"),
            "style_image": ("style.png", _png_bytes(), "image/png"),
        },
        data={"iterations": "5", "style_weight": "500000", "content_weight": "2.5"},
    )
    assert submit.status_code == 202
    payload = submit.json()
    job_id = payload["job_id"]
    assert payload["status"] == "queued"

    assert started.wait(timeout=2.0)
    pending_download = client.get(f"/style/result/{job_id}")
    assert pending_download.status_code == 409

    release.set()
    final_status = _wait_for_job(client, job_id)
    assert final_status["status"] == "completed"
    assert final_status["error"] is None
    assert received["params"] == (5, 500000.0, 2.5)

    result = client.get(f"/style/result/{job_id}")
    assert result.status_code == 200
    assert result.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(result.content)) as output_img:
        assert output_img.size == (32, 24)


def test_transfer_lifecycle_queued_to_failed(client: TestClient, monkeypatch):
    monkeypatch.setattr(style_transfer, "_load_image", lambda path, max_size=512: path)

    def failing_run(*args, **kwargs):
        raise RuntimeError("synthetic worker failure")

    monkeypatch.setattr(style_transfer, "_run_style_transfer", failing_run)

    submit = client.post(
        "/style/transfer",
        files={
            "content_image": ("content.png", _png_bytes(), "image/png"),
            "style_image": ("style.png", _png_bytes(), "image/png"),
        },
        data={"iterations": "3"},
    )
    assert submit.status_code == 202
    job_id = submit.json()["job_id"]

    final_status = _wait_for_job(client, job_id)
    assert final_status["status"] == "failed"
    assert "synthetic worker failure" in final_status["error"]

    result = client.get(f"/style/result/{job_id}")
    assert result.status_code == 409


def test_status_and_result_unknown_job_return_404(client: TestClient):
    assert client.get("/style/status/unknown-id").status_code == 404
    assert client.get("/style/result/unknown-id").status_code == 404


def test_frontend_index_exposes_content_weight_and_local_scripts_only(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    assert "content-weight-input" in res.text
    assert res.text.count("<script") == 1
    assert '<script src="app.js"></script>' in res.text

