import asyncio
import io

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image

from app.core.config import settings
from app.core.validators import validate_file_size, validate_image, validate_image_bytes
from app.routers.style import _save_upload
from app.services.style_transfer import _scaled_dimensions


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (24, 16)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(40, 110, 180)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("filename", ["photo.jpg", "PHOTO.JPEG", "art.png", "sample.webp"])
def test_validate_image_accepts_allowed_extensions(filename: str):
    upload = UploadFile(file=io.BytesIO(b"data"), filename=filename)
    validate_image(upload)


@pytest.mark.parametrize("filename", [None, "", "   "])
def test_validate_image_missing_filename_raises_400(filename):
    upload = UploadFile(file=io.BytesIO(b"data"), filename=filename)
    with pytest.raises(HTTPException) as exc:
        validate_image(upload)
    assert exc.value.status_code == 400


def test_save_upload_missing_filename_raises_400(tmp_path):
    upload = UploadFile(file=io.BytesIO(b"data"), filename=None)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(_save_upload(upload, str(tmp_path)))
    assert exc.value.status_code == 400


@pytest.mark.parametrize("filename", ["notes.txt", "no_extension", "image.gif", "script.py"])
def test_validate_image_unsupported_extension_raises_415(filename: str):
    upload = UploadFile(file=io.BytesIO(b"data"), filename=filename)
    with pytest.raises(HTTPException) as exc:
        validate_image(upload)
    assert exc.value.status_code == 415


def test_validate_file_size_accepts_within_limit_and_rejects_over_limit():
    limit = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    validate_file_size(1024)
    validate_file_size(limit)

    with pytest.raises(HTTPException) as exc:
        validate_file_size(limit + 1)
    assert exc.value.status_code == 413


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_validate_image_bytes_accepts_real_images(fmt: str):
    validate_image_bytes(_make_image_bytes(fmt=fmt))


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\x89PNG\r\n\x1a\ncorrupt"])
def test_validate_image_bytes_rejects_invalid_or_empty_payload(payload: bytes):
    with pytest.raises(HTTPException) as exc:
        validate_image_bytes(payload)
    assert exc.value.status_code == 400


def test_validate_image_bytes_rejects_unsupported_format():
    # A BMP is a valid image, but BMP is not in the allowed formats.
    with pytest.raises(HTTPException) as exc:
        validate_image_bytes(_make_image_bytes(fmt="BMP"))
    assert exc.value.status_code == 415


def test_validate_image_bytes_rejects_truncated_image():
    # Valid PNG header, pixel data cut off: verify() alone would let it
    # through, the full decode must catch it.
    full = _make_image_bytes(fmt="PNG", size=(64, 64))
    with pytest.raises(HTTPException) as exc:
        validate_image_bytes(full[: len(full) // 2])
    assert exc.value.status_code == 400


def test_scaled_dimensions_preserves_aspect_ratio():
    assert _scaled_dimensions(1024, 512, 512) == (512, 256)
    assert _scaled_dimensions(512, 1024, 512) == (256, 512)
    assert _scaled_dimensions(300, 200, 512) == (300, 200)
    assert _scaled_dimensions(2000, 1, 512) == (512, 1)
