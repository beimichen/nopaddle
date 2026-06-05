"""Concurrency tests for per-page VLM region processing (model-free, no network).

A thread-tracking fake backend records peak parallelism; the layout detector is
stubbed to emit N VLM-bound (table) regions so we can drive concurrency.
"""

import threading
import time

import fitz  # PyMuPDF
import pytest

from nopaddle.backends.base import GenResult, VlmBackend
from nopaddle.backends.errors import ApiErrorKind, FatalBackendError
from nopaddle.parsers import pdf_parser
from nopaddle.parsers.pdf_parser import PdfParser


def _make_pdf(path):
    doc = fitz.open()
    page = doc.new_page()
    # Enough text to clear the born-digital gate (tables still route to the VLM).
    page.insert_text((72, 72), "born digital page with plenty of real text here. " * 4)
    doc.save(str(path))
    doc.close()


class _StubDetector:
    """Emits N 'table' detections (each routes to the VLM), at distinct bboxes."""

    def __init__(self, n):
        self._n = n

    def detect(self, img, pdf_width=None, pdf_height=None):
        dets = []
        for i in range(self._n):
            y0 = 50 + i * 60
            dets.append({
                "class": "table", "confidence": 0.9,
                "bbox": {"x_min": 40, "y_min": y0, "x_max": 400, "y_max": y0 + 40},
                "bbox_normalized": {"x_min": 80, "y_min": 100 + i, "x_max": 800, "y_max": 140 + i},
                "element_type": "table", "prompt": "Table Recognition:",
                "visual": False, "skip": False, "read_order": i, "polygon_points": [],
            })
        return dets


class _TrackingBackend(VlmBackend):
    """Concurrent-safe backend that records peak simultaneous generate() calls."""
    name = "track"
    concurrent_safe = True

    def __init__(self, delay=0.05):
        self.delay = delay
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.calls = 0

    def generate(self, image, prompt, params):
        with self._lock:
            self.active += 1
            self.calls += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        return GenResult(text="| a | b |", num_tokens=1)


class _SequentialOnlyBackend(_TrackingBackend):
    concurrent_safe = False  # a non-thread-safe backend


class _FatalBackend(VlmBackend):
    name = "fatal"
    concurrent_safe = True

    def generate(self, image, prompt, params):
        raise FatalBackendError("boom", kind=ApiErrorKind.AUTHENTICATION, provider="t")


def _parse(path, backend, concurrency, monkeypatch, n):
    monkeypatch.setattr(pdf_parser, "get_pp_doclayout_detector", lambda *a, **k: _StubDetector(n))
    return PdfParser(backend=backend, concurrency=concurrency).parse_pdf(path)


def test_runs_in_parallel_within_the_limit(tmp_path, monkeypatch):
    pdf = tmp_path / "x.pdf"
    _make_pdf(pdf)
    be = _TrackingBackend()
    doc = _parse(pdf, be, 4, monkeypatch, n=8)
    assert be.calls == 8
    assert 1 < be.max_active <= 4  # genuinely parallel, but capped at the limit
    assert len([r for r in doc.pages[0].regions if r.element_type == "table"]) == 8


def test_order_preserved_vs_sequential(tmp_path, monkeypatch):
    pdf = tmp_path / "x.pdf"
    _make_pdf(pdf)
    seq = _parse(pdf, _TrackingBackend(0.0), 1, monkeypatch, n=6)
    con = _parse(pdf, _TrackingBackend(0.0), 6, monkeypatch, n=6)
    seq_bboxes = [(r.bbox.x_min, r.bbox.y_min) for r in seq.pages[0].regions]
    con_bboxes = [(r.bbox.x_min, r.bbox.y_min) for r in con.pages[0].regions]
    assert seq_bboxes == con_bboxes and len(seq_bboxes) == 6  # concurrency must not reorder


def test_non_thread_safe_backend_stays_sequential(tmp_path, monkeypatch):
    pdf = tmp_path / "x.pdf"
    _make_pdf(pdf)
    be = _SequentialOnlyBackend()
    _parse(pdf, be, 8, monkeypatch, n=6)
    assert be.max_active == 1  # a non-thread-safe backend is never parallelized


def test_concurrency_one_is_sequential(tmp_path, monkeypatch):
    pdf = tmp_path / "x.pdf"
    _make_pdf(pdf)
    be = _TrackingBackend()
    _parse(pdf, be, 1, monkeypatch, n=5)
    assert be.max_active == 1


def test_fatal_in_one_region_aborts_the_parse(tmp_path, monkeypatch):
    pdf = tmp_path / "x.pdf"
    _make_pdf(pdf)
    with pytest.raises(FatalBackendError):
        _parse(pdf, _FatalBackend(), 4, monkeypatch, n=6)
