# Neural Style Transfer API

A local, experimental FastAPI and PyTorch service for applying neural style transfer to images. It includes a web workbench and a REST API for submitting jobs, polling status, and downloading PNG results.

![NST Engine workbench](assets/nst-workbench.png)

## What It Does

- Accepts a content image and a style reference image (`jpg`, `jpeg`, `png`, `webp`).
- Validates uploaded files with extension checks, size limits, and `Image.verify()` before saving.
- Runs a VGG19-based neural style transfer pipeline (content loss, Gram matrix style loss, L-BFGS optimization) while preserving image aspect ratio.
- Runs jobs asynchronously in a single background worker thread so HTTP requests return immediately.
- Serves a browser workbench for local testing and Swagger UI at `/docs`.

## Project Structure

```text
neural-style-transfer-api/
  app/
    core/
      config.py
      validators.py
    routers/
      health.py
      style.py
    services/
      style_transfer.py
    __init__.py
    main.py
  assets/
    nst-workbench.png
  frontend/
    index.html
    style.css
    app.js
  tests/
    conftest.py
    test_api.py
    test_validators.py
  .env.example
  .gitignore
  Dockerfile
  LICENSE
  README.md
  requirements.txt
  requirements-dev.txt
  server.py
```

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Service health and CUDA status |
| POST | `/style/transfer` | Submit a style transfer job |
| GET | `/style/status/{job_id}` | Check job status |
| GET | `/style/result/{job_id}` | Download the stylized PNG |
| GET | `/docs` | Swagger UI |

## Setup

Create and activate a virtual environment:

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

Windows (Command Prompt):

```bat
python -m venv venv
venv\Scripts\activate
```

Install dependencies and start the server:

```bash
pip install -r requirements.txt
python server.py
```

Open:

```text
http://localhost:8000
```

## Configuration

Environment variables can be placed in `.env` (see `.env.example`).

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `UPLOAD_DIR` | `uploads` | Uploaded image folder |
| `OUTPUT_DIR` | `outputs` | Generated result folder |
| `STYLE_ITERATIONS` | `300` | Optimization iterations |
| `STYLE_WEIGHT` | `1000000` | Style loss weight |
| `CONTENT_WEIGHT` | `1` | Content loss weight |
| `MAX_IMAGE_SIZE_MB` | `10` | Upload size limit |

## Docker

```bash
docker build -t nst-api .
docker run -p 8000:8000 nst-api
```

The Docker image pre-downloads VGG19 ImageNet weights during build so the first request does not trigger a model download.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

## Limitations & Notes

- **Local / experimental service:** This project is built for local experimentation, not for multi-user hosting.
- **In-memory job state:** Job statuses live in an in-memory dictionary (`_JOB_STATUS`), so jobs do not persist across server restarts.
- **No automatic cleanup:** Files written to `uploads/` and `outputs/` stay on disk until removed manually.
- **Sequential worker:** Style transfer runs inside a single-worker `ThreadPoolExecutor` (`max_workers=1`) to avoid concurrent CPU/GPU memory spikes.
- **First local run:** Without Docker, the first style transfer downloads VGG19 weights (~550 MB). CPU execution works but takes noticeably longer than CUDA depending on image size and iterations.

## Author

Alfredo Ramos Olivan

## License

MIT — see [LICENSE](LICENSE).
