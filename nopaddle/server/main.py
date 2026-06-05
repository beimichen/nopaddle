"""
FastAPI service for nopaddle.

A thin, self-hostable HTTP wrapper around :func:`nopaddle.parse_pdf`. It exists
to make the "self-hostable FastAPI/Docker" and "low memory" selling points
concrete:

  * ``GET  /healthz``  — liveness probe.
  * ``GET  /info``     — platform + default-runtime summary.
  * ``POST /parse``    — multipart PDF upload -> parsed document (JSON, or
                         Markdown with ``?format=markdown``).

After every parse the VLM backend + layout detector are dropped from the
process-wide cache (:func:`nopaddle.models.release_ingestion_models`) so a
long-running server idles at near-zero GPU/RAM between requests. That behavior
is toggleable with ``NOPADDLE_RELEASE_AFTER_REQUEST`` (default on) for
deployments that would rather keep weights warm and trade RAM for latency.

``nopaddle`` itself is imported lazily inside the request handlers so this
module imports cleanly even when the parser's heavy optional deps (PyMuPDF,
onnxruntime, the ONNX VLM) are not installed — handy for ``--reload`` dev and
for generating the OpenAPI schema in CI.
"""

from __future__ import annotations

import gc
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from .schemas import HealthResponse

logger = logging.getLogger("nopaddle.app")

# Cap upload size so a hostile or fat-fingered client can't OOM the box. The
# whole upload is buffered to a tempfile, so this is a real ceiling, not a hint.
MAX_UPLOAD_BYTES = int(os.getenv("NOPADDLE_MAX_UPLOAD_BYTES", str(512 * 1024 * 1024)))
# Chunk size for the streamed copy from the upload to the tempfile.
_COPY_CHUNK = 1024 * 1024


def _env_flag(name: str, default: bool) -> bool:
    """Parse a boolean-ish environment variable."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def _release_after_request() -> bool:
    """Whether to free the VLM/detector after each request (default: yes)."""
    return _env_flag("NOPADDLE_RELEASE_AFTER_REQUEST", True)


def create_app() -> FastAPI:
    """Build and return the FastAPI application."""
    app = FastAPI(
        title="nopaddle",
        version=_safe_version(),
        description=(
            "PaddleOCR-grade document parsing, minus PaddlePaddle, minus PyTorch. "
            "Upload a PDF to /parse."
        ),
        license_info={
            "name": "Apache-2.0",
            "url": "https://www.apache.org/licenses/LICENSE-2.0",
        },
    )

    @app.get("/healthz", response_model=HealthResponse, tags=["meta"])
    def healthz() -> HealthResponse:
        """Liveness probe. Cheap — does not touch the parser or any model."""
        return HealthResponse(status="ok")

    @app.get("/info", tags=["meta"])
    def info() -> dict[str, Any]:
        """Platform + default-runtime summary (``models.get_runtime_info()``)."""
        from nopaddle import models  # lazy: keeps import light if deps absent

        return models.get_runtime_info()

    @app.post("/parse", tags=["parse"])
    async def parse(
        file: UploadFile = File(..., description="A PDF document to parse."),
        format: str = Query(
            "json",
            description="Response format: 'json' (full IR) or 'markdown'.",
            pattern="^(json|markdown)$",
        ),
        runtime: str = Query(
            "auto",
            description="VLM runtime: auto | onnx | api | none.",
        ),
        quantization: str | None = Query(
            None,
            description="ONNX VLM precision: fp32 | q8 | q4 | quint8 "
            "(default: $NOPADDLE_ONNX_QUANT or q8).",
            pattern="^(fp32|q8|q4|quint8)$",
        ),
        model: str | None = Query(
            None,
            description="API VLM model (runtime=api): a curated vision model id.",
            pattern=r"^(gemini-2\.5-flash-lite|gemini-2\.5-flash|gemini-2\.5-pro|"
            r"gpt-4o-mini|gpt-5\.4-mini|gpt-4o|gpt-5\.5)$",
        ),
        concurrency: int | None = Query(
            None, ge=1, le=64,
            description="Max VLM regions per page to process concurrently "
            "(thread-safe backends only; default 1).",
        ),
        max_pages: int = Query(
            1200, ge=1, le=10_000, description="Maximum pages to parse."
        ),
    ) -> JSONResponse:
        """Parse an uploaded PDF and return its parsed representation.

        The upload is streamed to a tempfile, parsed with
        :func:`nopaddle.parse_pdf`, and the tempfile is removed afterward. With
        ``?format=markdown`` the body is ``{"markdown": ...}``; otherwise it is
        the full document IR wrapped in a small envelope.
        """
        import nopaddle  # lazy: parser deps only loaded when actually parsing

        _validate_pdf_upload(file)
        tmp_path = await _spool_upload_to_tempfile(file)

        try:
            try:
                extra = {"concurrency": concurrency} if concurrency is not None else {}
                doc = nopaddle.parse_pdf(
                    tmp_path, runtime=runtime, max_pages=max_pages,
                    quantization=quantization, model=model,
                    source_name=file.filename,  # keep the original name, not the tempfile
                    **extra,
                )
            except FileNotFoundError as exc:  # missing model / bad path
                logger.exception("parse_pdf: resource not found")
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            except ValueError as exc:  # bad runtime, unparseable PDF, etc.
                logger.exception("parse_pdf: invalid input")
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("parse_pdf failed")
                raise HTTPException(
                    status_code=500, detail=f"parse failed: {exc}"
                ) from exc

            if format == "markdown":
                return JSONResponse(content={
                    "filename": doc.metadata.get("filename"),
                    "markdown": doc.to_markdown(),
                })

            doc_dict = doc.to_dict()
            num_pages = len(doc_dict.get("pages", []))
            num_regions = sum(
                len(p.get("regions", [])) for p in doc_dict.get("pages", [])
            )
            return JSONResponse(
                content={
                    "filename": doc_dict.get("metadata", {}).get("filename"),
                    "num_pages": num_pages,
                    "num_regions": num_regions,
                    "document": doc_dict,
                }
            )
        finally:
            _cleanup_tempfile(tmp_path)
            if _release_after_request():
                _release_models()

    return app


# ── helpers ──────────────────────────────────────────────────────────────────
def _safe_version() -> str:
    """Best-effort package version for the OpenAPI doc; never fails at import."""
    try:
        from nopaddle import __version__

        return __version__
    except Exception:  # pragma: no cover - deps may be absent
        return "0"


def _validate_pdf_upload(file: UploadFile) -> None:
    """Reject obviously-wrong uploads (missing/empty/non-PDF) early."""
    if file is None or not file.filename:
        raise HTTPException(status_code=400, detail="no file uploaded")
    name_ok = file.filename.lower().endswith(".pdf")
    type_ok = (file.content_type or "").lower() in (
        "application/pdf",
        "application/x-pdf",
        "application/octet-stream",  # some clients send this for binary uploads
    )
    if not (name_ok or type_ok):
        raise HTTPException(
            status_code=400,
            detail="expected a PDF upload (.pdf / application/pdf)",
        )


async def _spool_upload_to_tempfile(file: UploadFile) -> Path:
    """Stream the upload to a private ``.pdf`` tempfile, enforcing the size cap.

    Returns the tempfile path. The caller owns cleanup. Raises 413 if the
    upload exceeds :data:`MAX_UPLOAD_BYTES`.
    """
    fd, tmp_name = tempfile.mkstemp(suffix=".pdf", prefix="nopaddle_")
    tmp_path = Path(tmp_name)
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(_COPY_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"upload exceeds {MAX_UPLOAD_BYTES} bytes",
                    )
                out.write(chunk)
    except HTTPException:
        _cleanup_tempfile(tmp_path)
        raise
    except Exception as exc:  # pragma: no cover - defensive
        _cleanup_tempfile(tmp_path)
        raise HTTPException(status_code=400, detail=f"could not read upload: {exc}") from exc
    finally:
        await file.close()

    if total == 0:
        _cleanup_tempfile(tmp_path)
        raise HTTPException(status_code=400, detail="uploaded file is empty")
    return tmp_path


def _cleanup_tempfile(path: Path | None) -> None:
    """Remove the tempfile, ignoring a missing file."""
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:  # pragma: no cover - best effort
        logger.debug("failed to remove tempfile %s", path, exc_info=True)


def _release_models() -> None:
    """Drop the VLM + detector from the cache and collect (low-memory mode)."""
    try:
        from nopaddle import models

        models.release_ingestion_models()
        gc.collect()
    except Exception:  # pragma: no cover - best effort, never fail a response
        logger.debug("release_ingestion_models failed", exc_info=True)


# Module-level app instance for ``uvicorn nopaddle.server.main:app``.
app = create_app()


def run() -> None:
    """Console-script entry point (``nopaddle-serve``): boot uvicorn.

    Host/port via ``NOPADDLE_HOST`` / ``NOPADDLE_PORT`` (default 0.0.0.0:8000).
    """
    import os

    import uvicorn  # lazy: only needed for the [serve] extra

    uvicorn.run(
        "nopaddle.server.main:app",
        host=os.getenv("NOPADDLE_HOST", "0.0.0.0"),
        port=int(os.getenv("NOPADDLE_PORT", "8000")),
    )


__all__ = ["app", "create_app", "run"]
