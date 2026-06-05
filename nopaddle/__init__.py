"""
nopaddle — PaddleOCR-grade document parsing, minus PaddlePaddle, minus PyTorch.

Quick start:

    from nopaddle import parse_pdf
    doc = parse_pdf("paper.pdf")          # auto-selects a runtime
    print(doc.to_markdown())

Runtimes:
    "auto"  -> "onnx" (the platform-agnostic local backend; runs anywhere)
    "onnx"  -> onnxruntime backend (all machines, torch- and transformers-free)
    "api"   -> hosted commercial VLM (OpenAI / Gemini)   [optional]
    "none"  -> layout + born-digital text layer only (no VLM weights)
"""

from pathlib import Path

from .backends.api_backend import ApiModel
from .backends.errors import (
    ApiErrorKind,
    FatalBackendError,
    TransientBackendError,
    VlmBackendError,
)
from .config import DEFAULT_CONCURRENCY, RENDER_SCALE, select_runtime
from .ir import BBox, Page, ParsedDocument, Region
from .parsers.pdf_parser import PdfParser

__version__ = "0.1.0"

__all__ = [
    "parse_pdf",
    "make_parser",
    "PdfParser",
    "ParsedDocument",
    "Page",
    "Region",
    "BBox",
    "ApiModel",
    "VlmBackendError",
    "TransientBackendError",
    "FatalBackendError",
    "ApiErrorKind",
    "__version__",
]


def make_parser(
    runtime: str = "auto",
    *,
    backend=None,
    quantization: str | None = None,
    model: str | None = None,
    image_output_dir: str | Path | None = None,
    render_scale: float = RENDER_SCALE,
    concurrency: int = DEFAULT_CONCURRENCY,
    **backend_kwargs,
) -> PdfParser:
    """Build a :class:`PdfParser` with a VLM backend chosen by ``runtime``.

    ``runtime="none"`` (or ``"layout-only"``) returns a parser with no VLM —
    born-digital prose + figure bboxes still work; math/tables/scanned regions
    become bbox-only placeholders. An explicit ``backend=`` overrides ``runtime``.

    ``quantization`` selects the ONNX VLM precision (``"fp32"`` | ``"q8"`` |
    ``"q4"`` | ``"quint8"``); it is ignored by other runtimes. When omitted it
    falls back to ``$NOPADDLE_ONNX_QUANT`` then ``"q8"``. The backend downloads
    and loads the matching ONNX graphs from the Hub on first use.

    ``model`` selects the hosted vision model for ``runtime="api"`` (a value from
    :class:`~nopaddle.ApiModel`, e.g. ``"gemini-2.5-flash-lite"``); ignored by
    other runtimes.
    """
    common = dict(
        image_output_dir=image_output_dir, render_scale=render_scale,
        concurrency=concurrency,
    )

    if backend is not None:
        return PdfParser(backend=backend, **common)

    if runtime in (None, "none", "layout-only"):
        return PdfParser(backend=None, **common)

    rt = select_runtime(runtime)
    backend = _instantiate_backend(rt, backend_kwargs, quantization, model)
    return PdfParser(backend=backend, **common)


def _instantiate_backend(
    rt: str, kwargs: dict, quantization: str | None = None, model: str | None = None
):
    """Import + construct the VLM backend for a resolved runtime name.

    ``quantization`` is forwarded only to the ONNX backend and ``model`` only to
    the API backend (each is that backend's selectable knob); others ignore them.
    """
    if rt == "onnx":
        from .backends.onnx_backend import OnnxVlmBackend
        if quantization is not None:
            kwargs = {**kwargs, "quantization": quantization}
        return OnnxVlmBackend(**kwargs)
    if rt == "api":
        from .backends.api_backend import ApiVlmBackend
        if model is not None:
            kwargs = {**kwargs, "model": model}
        return ApiVlmBackend(**kwargs)
    raise ValueError(f"unknown runtime {rt!r}")  # pragma: no cover


def parse_pdf(
    pdf_path: str | Path,
    *,
    runtime: str = "auto",
    max_pages: int = 1200,
    quantization: str | None = None,
    model: str | None = None,
    source_name: str | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    image_output_dir: str | Path | None = None,
    backend=None,
    **backend_kwargs,
) -> ParsedDocument:
    """Parse a PDF into a :class:`ParsedDocument`. Frees the VLM when done.

    ``quantization`` selects the ONNX VLM precision; ``model`` selects the hosted
    vision model for ``runtime="api"``. ``source_name`` is the display name
    recorded in ``doc.metadata["filename"]`` (use it when ``pdf_path`` is a
    tempfile so the original name survives). See :func:`make_parser`.
    """
    parser = make_parser(
        runtime, backend=backend, quantization=quantization, model=model,
        concurrency=concurrency, image_output_dir=image_output_dir, **backend_kwargs,
    )
    try:
        return parser.parse_pdf(Path(pdf_path), max_pages=max_pages, source_name=source_name)
    finally:
        parser.release()
