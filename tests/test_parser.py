"""
Model-free unit tests for ``nopaddle/parsers/pdf_parser.py``.

These tests exercise the born-digital text-layer fast path and the no-backend
placeholder path WITHOUT the real ONNX layout detector and without any VLM:

* a tiny born-digital PDF is generated inline with PyMuPDF (fitz),
* ``_text_layer_extract`` is tested directly against the PDF text layer,
* ``_parse_page`` (via ``parse_pdf``) is tested with the layout detector
  monkeypatched to a hand-built stub, so no model weights / network are needed.

Self-contained: every fixture is built inline. No conftest.py is used.
"""

import fitz  # PyMuPDF
import pytest

from nopaddle.parsers import pdf_parser
from nopaddle.parsers.pdf_parser import PdfParser, _text_layer_extract

# ── Inline fixtures ─────────────────────────────────────────────────────────

# The text we insert into the born-digital PDF, and the insertion point (PDF
# points). insert_text places the baseline of the first line at the given point,
# so the glyphs sit ABOVE that y when read top-down in PDF space — but fitz's
# get_text clip uses the glyph bboxes, which extend a little above and below the
# baseline. We build a generous clip rect around the insertion point.
_INSERT_TEXT = "Hello born digital world. This is a paragraph of real text."
_INSERT_XY = (72.0, 72.0)

# The render scale used throughout (matches the task's instructions: bbox_px is
# in render pixels, so PDF-point coords are multiplied by this).
_SCALE = 2.0


def _make_born_digital_pdf(path):
    """Create a one-page born-digital PDF with a known text line at (72, 72).

    The page is padded with enough repeated text that the page's total
    text-layer character count comfortably exceeds BORN_DIGITAL_MIN_CHARS (100),
    so ``_parse_page`` takes the born-digital route.
    """
    doc = fitz.open()  # new empty PDF
    page = doc.new_page()  # default Letter size (~612 x 792 pt)
    x, y = _INSERT_XY
    page.insert_text((x, y), _INSERT_TEXT)
    # Pad with extra lines further down the page so the whole-page text layer is
    # well over the 100-char born-digital gate. These lines sit OUTSIDE the clip
    # rect we test against, so they don't pollute the targeted extraction.
    for i in range(1, 8):
        page.insert_text((x, y + 40 * i), f"Filler line number {i} padding text content here.")
    doc.save(str(path))
    doc.close()


def _text_clip_bbox_px(scale=_SCALE):
    """Render-pixel bbox dict covering the known first text line.

    insert_text draws the line with its baseline at (72, 72) PDF points. The
    glyphs extend a few points above (cap height) and below (descenders) the
    baseline, and rightward across the line width. We build a generous box in
    PDF points around that, then convert to render pixels by * scale.
    """
    x, y = _INSERT_XY
    # PDF-point clip: a few points above the baseline through a bit below it,
    # and wide enough to cover the whole line.
    px0 = x - 2.0
    py0 = y - 12.0          # above the baseline (cap height)
    px1 = x + 320.0         # well past the end of the ~58-char line
    py1 = y + 6.0           # below the baseline (descenders)
    return {
        "x_min": int(px0 * scale),
        "y_min": int(py0 * scale),
        "x_max": int(px1 * scale),
        "y_max": int(py1 * scale),
    }


# ── Stub detector ───────────────────────────────────────────────────────────


class _StubDetector:
    """Stand-in for PPDocLayoutDetector returning a fixed detection list.

    Mirrors the public ``detect(image, pdf_width=, pdf_height=)`` signature and
    the exact detection-dict shape consumed by ``PdfParser._parse_page``.
    """

    def __init__(self, detections):
        self._detections = detections

    def detect(self, img, pdf_width=None, pdf_height=None):
        # Return fresh copies so tag_heading_body_overlaps' in-place mutation
        # doesn't leak across repeated calls / tests.
        return [dict(d) for d in self._detections]


def _text_detection(scale=_SCALE):
    """One 'text'-class detection covering the known first line."""
    bbox_px = _text_clip_bbox_px(scale)
    # bbox_normalized: 0..1000 scale. Exact values don't matter for the
    # text-layer path (it uses det['bbox'] in render px), but must be present
    # and valid so BBox construction succeeds.
    bbox_norm = {"x_min": 100, "y_min": 100, "x_max": 900, "y_max": 130}
    return {
        "class": "text",
        "confidence": 0.9,
        "bbox": bbox_px,
        "bbox_normalized": bbox_norm,
        "element_type": "text",
        "prompt": "OCR:",
        "visual": False,
        "skip": False,
        "read_order": 0,
        "polygon_points": [],
    }


def _table_detection():
    """One 'table'-class detection (routes to the VLM placeholder path)."""
    bbox_px = {"x_min": 100, "y_min": 400, "x_max": 500, "y_max": 700}
    bbox_norm = {"x_min": 160, "y_min": 500, "x_max": 820, "y_max": 880}
    return {
        "class": "table",
        "confidence": 0.85,
        "bbox": bbox_px,
        "bbox_normalized": bbox_norm,
        "element_type": "table",
        "prompt": "Table Recognition:",
        "visual": False,
        "skip": False,
        "read_order": 1,
        "polygon_points": [],
    }


# ── Tests ────────────────────────────────────────────────────────────────────


def test_text_layer_extract_reads_born_digital_text(tmp_path):
    """``_text_layer_extract`` pulls the real text under a render-pixel bbox."""
    pdf = tmp_path / "born.pdf"
    _make_born_digital_pdf(pdf)

    doc = fitz.open(str(pdf))
    try:
        page = doc[0]
        bbox_px = _text_clip_bbox_px(_SCALE)
        text = _text_layer_extract(page, bbox_px, scale=_SCALE)
    finally:
        doc.close()

    assert "born digital" in text
    # Should be the targeted line, not the filler lines further down the page.
    assert "Hello born digital world" in text
    assert "Filler line number" not in text


def test_parse_page_text_layer_path_no_placeholder(tmp_path, monkeypatch):
    """Full parse: a born-digital text region is read from the text layer.

    With the layout detector stubbed to return one 'text' detection and the
    page carrying a real text layer, the resulting Region must be element_type
    'text' with the born-digital content, and must NOT be a vlm_pending
    placeholder (the text-layer path handled it).
    """
    pdf = tmp_path / "born.pdf"
    _make_born_digital_pdf(pdf)

    stub = _StubDetector([_text_detection(_SCALE)])
    monkeypatch.setattr(
        pdf_parser, "get_pp_doclayout_detector", lambda *a, **k: stub
    )

    parser = PdfParser(backend=None, render_scale=_SCALE)
    parsed = parser.parse_pdf(pdf)

    assert len(parsed.pages) == 1
    page = parsed.pages[0]
    assert len(page.regions) >= 1

    text_regions = [r for r in page.regions if r.element_type == "text"]
    assert text_regions, "expected at least one text Region from the text layer"

    # The born-digital content was detected and extracted.
    joined = " ".join(r.content for r in text_regions)
    assert "born digital" in joined

    # No region is a VLM placeholder — the text-layer path handled this region.
    for r in page.regions:
        meta = r.metadata or {}
        assert not meta.get("vlm_pending"), (
            "text-layer region must not be a vlm_pending placeholder"
        )

    # And the region is tagged as text-layer-sourced (extra correctness check).
    assert any((r.metadata or {}).get("source") == "text_layer" for r in text_regions)


def test_parse_page_non_text_detection_becomes_placeholder(tmp_path, monkeypatch):
    """A non-text (table) detection with backend=None → vlm_pending placeholder."""
    pdf = tmp_path / "born.pdf"
    _make_born_digital_pdf(pdf)

    stub = _StubDetector([_table_detection()])
    monkeypatch.setattr(
        pdf_parser, "get_pp_doclayout_detector", lambda *a, **k: stub
    )

    parser = PdfParser(backend=None, render_scale=_SCALE)
    parsed = parser.parse_pdf(pdf)

    assert len(parsed.pages) == 1
    page = parsed.pages[0]
    assert len(page.regions) == 1

    region = page.regions[0]
    # Table placeholder: _placeholder_type maps 'Table Recognition:' -> 'table'.
    assert region.element_type == "table"
    assert region.content == ""
    assert region.metadata is not None
    assert region.metadata.get("vlm_pending") is True
    assert region.metadata.get("prompt") == "Table Recognition:"
    assert region.metadata.get("layout_class") == "table"


def test_parse_page_mixed_text_and_table(tmp_path, monkeypatch):
    """Mixed page: born-digital text region is content-filled, table is pending.

    Guards the routing contract end-to-end: the text-layer path and the
    no-backend placeholder path coexist on one page.
    """
    pdf = tmp_path / "born.pdf"
    _make_born_digital_pdf(pdf)

    stub = _StubDetector([_text_detection(_SCALE), _table_detection()])
    monkeypatch.setattr(
        pdf_parser, "get_pp_doclayout_detector", lambda *a, **k: stub
    )

    parser = PdfParser(backend=None, render_scale=_SCALE)
    parsed = parser.parse_pdf(pdf)

    page = parsed.pages[0]

    # Exactly one table placeholder, pending the VLM.
    tables = [r for r in page.regions if r.element_type == "table"]
    assert len(tables) == 1
    assert (tables[0].metadata or {}).get("vlm_pending") is True
    assert tables[0].content == ""

    # The text region carries real born-digital content and is NOT pending.
    text_regions = [r for r in page.regions if r.element_type == "text"]
    assert text_regions
    assert any("born digital" in r.content for r in text_regions)
    for r in text_regions:
        assert not (r.metadata or {}).get("vlm_pending")


def test_document_metadata_filename_source_and_page_count(tmp_path, monkeypatch):
    """doc.metadata carries filename + source + page_count; source_name overrides."""
    pdf = tmp_path / "born.pdf"
    _make_born_digital_pdf(pdf)
    stub = _StubDetector([_text_detection(_SCALE)])
    monkeypatch.setattr(pdf_parser, "get_pp_doclayout_detector", lambda *a, **k: stub)
    parser = PdfParser(backend=None, render_scale=_SCALE)

    # Default: filename = the path's basename; source = the path; page_count set.
    parsed = parser.parse_pdf(pdf)
    assert parsed.metadata["filename"] == "born.pdf"
    assert parsed.metadata["source"] == str(pdf)
    assert parsed.metadata["page_count"] == 1
    # Page numbers are present, 1-based.
    assert parsed.pages[0].page_number == 1

    # source_name overrides the recorded name (e.g. a server tempfile upload),
    # so the ORIGINAL filename survives instead of the tempfile path.
    parsed2 = parser.parse_pdf(pdf, source_name="original-upload.pdf")
    assert parsed2.metadata["filename"] == "original-upload.pdf"
    assert parsed2.metadata["source"] == "original-upload.pdf"


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
