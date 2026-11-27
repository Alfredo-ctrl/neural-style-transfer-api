import io

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.config import settings

# Pillow format name for each allowed extension.
_FORMATS_BY_EXTENSION = {"jpg": "JPEG", "jpeg": "JPEG", "png": "PNG", "webp": "WEBP"}


def validate_image(file: UploadFile) -> None:
    if not file.filename or not file.filename.strip():
        raise HTTPException(status_code=400, detail="Missing filename.")
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Allowed: {settings.ALLOWED_EXTENSIONS}",
        )


def validate_file_size(size_bytes: int) -> None:
    limit = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    if size_bytes > limit:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {settings.MAX_IMAGE_SIZE_MB} MB limit.",
        )


def validate_image_bytes(content: bytes) -> None:
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    try:
        with Image.open(io.BytesIO(content)) as img:
            # The real format, not the filename extension: a BMP renamed
            # to .png is still a BMP.
            if img.format not in _FORMATS_BY_EXTENSION.values():
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported image format '{img.format}'. "
                    f"Allowed: {sorted(settings.ALLOWED_EXTENSIONS)}",
                )
            img.verify()
        # verify() only checks headers, it never decodes the pixels: a
        # file with valid headers and broken pixel data would fail later
        # inside the style transfer instead of here. Decode it for real.
        with Image.open(io.BytesIO(content)) as img:
            img.load()
    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
        SyntaxError,
        EOFError,
    ) as exc:
        # verify()/load() raise more than the usual suspects on damaged
        # files (SyntaxError on bad PNG chunks, EOFError on truncated
        # files): all of them mean a bad upload, not a server error.
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc
