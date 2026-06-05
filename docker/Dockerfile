# ─────────────────────────────────────────────────────────────────────────────
# nopaddle — PaddleOCR-grade document parsing, minus PaddlePaddle, minus PyTorch.
#
# This image serves the FastAPI app (nopaddle.server.main:app) with the all-machine ONNX
# stack: ONNX layout detection + the ONNX VLM port for math/tables/figures, plus
# the born-digital text-layer fast path for prose. No torch, no paddle, no GPU
# runtime required — it runs anywhere python:3.12-slim runs.
#
# Build context is the *repo root* (one dir up), so build with:
#     docker build -f docker/Dockerfile -t nopaddle .
# or just `docker compose build` from this directory (compose sets context: ..).
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim

# ── OS deps ──────────────────────────────────────────────────────────────────
# Kept deliberately minimal:
#   * libglib2.0-0 — opencv-python-headless still links libgthread/libglib at
#     import time even in the headless build. (libGL is NOT needed for headless
#     cv2, so we don't install it.)
# PyMuPDF ships self-contained manylinux wheels (its own MuPDF), so it needs no
# extra system libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Quieter, snappier Python; unbuffered logs for `docker logs`.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# ── install ──────────────────────────────────────────────────────────────────
# Copy the project metadata + source, then install the package with the ONNX
# (all-machine VLM) and serve (FastAPI/uvicorn) extras. The FastAPI service
# lives at nopaddle/server/, so the single nopaddle/ copy covers it.
COPY pyproject.toml README.md LICENSE ./
COPY nopaddle ./nopaddle

RUN pip install --no-cache-dir ".[onnx,serve]"

# ── model cache ──────────────────────────────────────────────────────────────
# Models (layout detector + VLM) are pulled from the Hugging Face Hub on first
# use and cached here. Mount a volume at /models (see docker-compose.yml) to
# persist downloads across container restarts and avoid re-fetching on every run.
ENV MODEL_CACHE_DIR=/models \
    HF_HOME=/models/hf \
    NOPADDLE_RUNTIME=onnx
RUN mkdir -p /models
VOLUME ["/models"]

# ── serve ────────────────────────────────────────────────────────────────────
EXPOSE 8000

CMD ["uvicorn", "nopaddle.server.main:app", "--host", "0.0.0.0", "--port", "8000"]
