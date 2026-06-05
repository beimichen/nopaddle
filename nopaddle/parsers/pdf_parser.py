"""
PDF parser core — runtime-agnostic.

Pipeline per page:
1. Render the page to an image (PyMuPDF, ``RENDER_SCALE``x).
2. PP-DocLayoutV3 (ONNX) detects layout regions + reading order.
3. Route each region:
     * born-digital TEXT regions  -> read straight from the PDF text layer (fast, exact)
     * figures / charts           -> bbox-only visual region (no VLM)
     * math / tables / scanned    -> the VLM backend (``self.backend``)
4. Mend (strip duplicated headings, dedupe overlapping bodies), associate
   captions, and assemble a ``ParsedDocument``.

This module imports NO inference runtime. The VLM call goes through a
``VlmBackend`` (see ``nopaddle.backends.base``). With ``backend=None`` the
born-digital + figure paths still work and VLM-bound regions become bbox-only
placeholders — so a born-digital PDF parses fully with zero model weights
beyond the (tiny, ONNX) layout detector.

All the repetition/loop/heading/dedup post-processing below is pure Python and
identical across backends — it is the cross-platform quality layer.
"""

import logging
import re
import time
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from ..backends.base import GenParams, VlmBackend
from ..backends.errors import FatalBackendError, TransientBackendError
from ..config import BORN_DIGITAL_MIN_CHARS, DEFAULT_CONCURRENCY, RENDER_SCALE
from ..ir import BBox, Page, ParsedDocument, Region
from ..layout.overlap import tag_heading_body_overlaps
from ..models import get_pp_doclayout_detector
from .region_output import (
    _text_to_elements,
    associate_captions,
    create_visual_element,
    parse_formula_output,
    parse_ocr_output,
    parse_table_output,
)

logger = logging.getLogger(__name__)

# Task-specific prompts (official PaddleOCR-VL format).
PROMPTS = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
}

# Max tokens per VLM prompt type. OCR is high because dense academic-paper
# regions truncate mid-word at lower budgets; the context window is 16384.
_MAX_TOKENS = {
    "OCR:": 4096,
    "Table Recognition:": 2048,
    "Formula Recognition:": 512,
}

# ── PDF text-layer hybrid extraction ───────────────────────────────────────
# Born-digital PDFs carry a clean text layer. TEXT-class regions are read from
# the layer (~1 ms, exact, no OCR loop/weld) instead of the VLM. The layout
# detector still runs on the rendered image (bbox + class + reading order); only
# the per-region EXTRACTION method changes. Math/tables/figures stay on the VLM.
# Routing is per-page and data-driven (the born-digital gate below), never a flag.
#
# These are the actual PP-DocLayoutV3 class names (== ID2LABEL values).
TEXT_LAYER_CLASSES = frozenset({
    "text", "doc_title", "paragraph_title", "abstract",
    "reference", "reference_content", "footnote", "figure_title",
    "aside_text",
})

# Inward inset (PDF points) applied to a region's clip rect before reading the
# text layer, to avoid pulling glyphs from an adjacent overlapping region.
_TEXTLAYER_INSET_PT = 1.0


def _text_layer_extract(page: "fitz.Page", bbox_px: dict, scale: float) -> str:
    """Read the PDF text layer under a detector bbox.

    ``bbox_px`` is in rendered-image pixels (page rasterized at ``scale``x);
    divide by ``scale`` for PDF points. A small inward inset trims cross-region
    bleed. ``sort=False`` keeps the PDF's native text-stream order — the correct
    reading order for born-digital pages (``sort=True`` geometrically re-sorts
    glyphs and interleaves adjacent columns into word-salad). ``TEXT_DEHYPHENATE``
    rejoins words the PDF broke across lines with a hard hyphen ("promi-\\nnent"
    -> "prominent") while keeping genuine compound hyphens ("self-consistency").
    """
    x0 = bbox_px["x_min"] / scale
    y0 = bbox_px["y_min"] / scale
    x1 = bbox_px["x_max"] / scale
    y1 = bbox_px["y_max"] / scale
    inset = _TEXTLAYER_INSET_PT
    rect = fitz.Rect(x0 + inset, y0 + inset, x1 - inset, y1 - inset)
    if rect.is_empty or rect.width <= 0 or rect.height <= 0:
        rect = fitz.Rect(x0, y0, x1, y1)
    return page.get_text(
        "text", clip=rect, sort=False,
        flags=fitz.TEXTFLAGS_TEXT | fitz.TEXT_DEHYPHENATE,
    )


# ── Crop padding ────────────────────────────────────────────────────────────
_CROP_PADDING = 0.02  # page-relative default (text/title/etc.)

# Formula crops must NOT use the page-relative pad: PP-DocLayoutV3's
# display_formula boxes are tight and sit only a few px from adjacent prose, so a
# page-relative pad drags prose into the crop and the "Formula Recognition:"
# prompt welds it into \begin{aligned} (the shred). A tight fixed pad keeps the
# equation intact while excluding neighbour lines.
_FORMULA_CLASSES = frozenset({
    "formula", "display_formula", "inline_formula", "formula_number",
})
_FORMULA_CROP_PAD_PX = (8, 2)  # (x, y) at the 2.0x page-render scale


# ── Repetition-collapse retry ladder ────────────────────────────────────────
# The model occasionally locks into a short token cycle and burns max_tokens on
# garbage. Each attempt that fails detection escalates: wider window, stronger
# penalty, then stochastic sampling to break deterministic attractors. Expressed
# as backend-neutral params; each backend translates them.
_INITIAL_VLM_PARAMS = {
    "repetition_penalty": 1.05,
    "repetition_context_size": 128,
    "temperature": 0.0,
    "top_p": 1.0,
}
_RETRY_LADDER = [
    {"repetition_penalty": 1.10, "repetition_context_size": 128, "temperature": 0.0,  "top_p": 1.0},
    {"repetition_penalty": 1.15, "repetition_context_size": 128, "temperature": 0.05, "top_p": 1.0},
    {"repetition_penalty": 1.20, "repetition_context_size": 128, "temperature": 0.30, "top_p": 0.9},
]

# Hard decode-time block on any token completing an already-emitted n-gram (vs
# the soft, windowed repetition_penalty above). n in TOKENS (~1.3 tokens/word),
# so 12 ~= an 8-9 word verbatim span. Table Recognition is EXEMPT (cells/rows
# repeat legitimately). Applied in the ONNX backend's own sampler.
_NO_REPEAT_NGRAM_SIZE = {
    "OCR:": 12,
    "Formula Recognition:": 12,
    "Table Recognition:": None,
}

# Per-prompt thresholds for the suffix-loop detector. Tables legitimately
# contain repeating short strings, so they need longer fragments / more copies.
_LOOP_DETECTION_THRESHOLDS = {
    "OCR:":                 {"min_unit_len": 1, "min_copies": 3, "max_unit_len": 30},
    "Formula Recognition:": {"min_unit_len": 1, "min_copies": 3, "max_unit_len": 30},
    "Table Recognition:":   {"min_unit_len": 3, "min_copies": 4, "max_unit_len": 30},
}


def _detect_repetition_loop(text: str, prompt_text: str) -> tuple[int, str] | None:
    """Detect a degenerate repeating suffix in ``text``.

    Finds the smallest unit ``u`` such that ``text`` ends in ``u`` repeated at
    least ``min_copies`` times. Returns ``(cut_index, unit)`` where
    ``text[:cut_index]`` is the salvageable prefix, else ``None``.
    """
    # Don't rstrip: trailing whitespace can be part of the repeating unit.
    tail = text
    if not tail:
        return None

    cfg = _LOOP_DETECTION_THRESHOLDS.get(prompt_text, _LOOP_DETECTION_THRESHOLDS["OCR:"])
    min_unit_len = cfg["min_unit_len"]
    min_copies = cfg["min_copies"]
    max_unit_len = cfg["max_unit_len"]

    for unit_len in range(min_unit_len, max_unit_len + 1):
        if unit_len * min_copies > len(tail):
            break
        unit = tail[-unit_len:]
        if not tail.endswith(unit * min_copies):
            continue
        cut = len(tail)
        while cut >= unit_len and tail[cut - unit_len:cut] == unit:
            cut -= unit_len
        return (cut, unit)

    return None


# ── Intra-region duplicate-span collapse ────────────────────────────────────
# OCR VLMs sometimes re-emit a span verbatim mid-generation (a one-off repeat
# that doesn't hit max_tokens and isn't in the suffix, so the loop ladder above
# never sees it). Observed on a sizable fraction of PDF prose regions. This is a
# model-agnostic post-pass backstop. Tables are exempt (cells/rows repeat).
_REPEAT_COLLAPSE_MIN_WORDS: dict[str, int | None] = {
    "OCR:": 4,
    "Formula Recognition:": 4,
    "Table Recognition:": None,  # exempt
}
_REPEAT_COLLAPSE_MAX_SPAN = 80

# Non-adjacent (loop-back) repeat collapse — tuned much more conservatively
# (high word floor + a prose gate), because a non-adjacent verbatim repeat is
# far more likely legitimate than an adjacent one (table rows, hyperparams).
_NONADJ_REPEAT_MIN_WORDS = 8
_NONADJ_REPEAT_MAX_GAP = 40  # tokens between the two copies


def _is_prose_span(tokens: list[str]) -> bool:
    """True when a span is natural-language prose SAFE to dedup non-adjacently
    (i.e. not a table row or equation, whose verbatim recurrence is legit data).
    """
    if any("|" in t for t in tokens):  # table row
        return False
    mathy = sum(1 for t in tokens if ("\\" in t or "{" in t or "}" in t or "=" in t))
    if mathy > len(tokens) * 0.25:  # equation-bearing
        return False
    words = sum(1 for t in tokens if re.match(r"[A-Za-z]{2,}", t))
    return words >= max(3, len(tokens) // 2)


def _collapse_nonadjacent_prose_repeats(text: str) -> str:
    """Remove the later copy of a verbatim prose span (>= ``_NONADJ_REPEAT_MIN_WORDS``
    words) that recurs after a gap of 1..``_NONADJ_REPEAT_MAX_GAP`` tokens.
    Keeps ``[A][gap]``, drops the duplicate ``[A]``. Prose-gated; loops to stable.
    """
    removed = 0
    while True:
        toks = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        n = len(toks)
        found = None
        for i in range(n):
            kmax = min((n - i) // 2, _REPEAT_COLLAPSE_MAX_SPAN)
            for k in range(kmax, _NONADJ_REPEAT_MIN_WORDS - 1, -1):
                span = [toks[i + a][0] for a in range(k)]
                if not _is_prose_span(span):
                    continue
                for j in range(i + k + 1, min(i + k + 1 + _NONADJ_REPEAT_MAX_GAP, n - k + 1)):
                    if all(toks[i + a][0] == toks[j + a][0] for a in range(k)):
                        found = (i, k, j)
                        break
                if found:
                    break
            if found:
                break
        if not found:
            break
        i, k, j = found
        prev_end = toks[j - 1][2]        # end char of the token before copy B
        copyb_end = toks[j + k - 1][2]   # end char of copy B's last token
        text = text[:prev_end] + text[copyb_end:]
        removed += k
    if removed:
        logger.info("collapsed %d non-adjacent duplicated tokens (mid-gen loop-back)", removed)
    return text


def _collapse_repeated_spans(text: str, prompt_text: str) -> str:
    """Collapse immediately-adjacent verbatim word-span repeats (``S S -> S``)
    anywhere in ``text``, preserving the surviving copy's spacing. Word-level so
    the inter-copy separator doesn't defeat the match; loops to stable. No-op for
    Table Recognition output and when no repeat >= the per-type threshold exists.
    """
    min_words = _REPEAT_COLLAPSE_MIN_WORDS.get(prompt_text, _REPEAT_COLLAPSE_MIN_WORDS["OCR:"])
    if min_words is None or not text:
        return text

    removed_total = 0
    while True:
        toks = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        n = len(toks)
        found = None
        for i in range(n):
            kmax = min((n - i) // 2, _REPEAT_COLLAPSE_MAX_SPAN)
            for k in range(kmax, min_words - 1, -1):  # largest span first
                if all(toks[i + a][0] == toks[i + k + a][0] for a in range(k)):
                    found = (i, k)
                    break
            if found:
                break
        if not found:
            break
        i, k = found
        gap_start = toks[i + k - 1][2]       # end char of copy-A's last token
        copyb_end = toks[i + 2 * k - 1][2]   # end char of copy-B's last token
        text = text[:gap_start] + text[copyb_end:]
        removed_total += k

    if removed_total:
        logger.info("%s: collapsed %d duplicated tokens (intra-region repeat)",
                    prompt_text, removed_total)
    return _collapse_nonadjacent_prose_repeats(text)


# ── Heading-prefix stripping + body-on-body dedup ───────────────────────────
def _normalize_for_prefix_match(s: str) -> str:
    """Lowercase + collapse whitespace, for tolerant prefix comparison."""
    return " ".join(s.lower().split())


def _find_prefix_cut(body: str, heading: str) -> int | None:
    """Index in ``body`` where the heading prefix ends (whitespace/case
    tolerant). Returns None if no clean cut found.
    """
    head_norm = _normalize_for_prefix_match(heading)
    if not head_norm:
        return None
    acc: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i].isspace():
            i += 1
        token_start = i
        while i < n and not body[i].isspace():
            i += 1
        token = body[token_start:i].lower()
        if not token:
            break
        acc.append(token)
        joined = " ".join(acc)
        if joined == head_norm:
            return i
        if not head_norm.startswith(joined):
            return None
    return None


def _strip_heading_prefixes(
    detections: list[dict],
    elements: list[Region],
    det_to_elem_idxs: dict[int, list[int]],
    page_num: int,
) -> None:
    """Strip a duplicated heading prefix from each body region whose detection
    overlapped a heading detection (per ``tag_heading_body_overlaps``). Mutates
    ``elements`` in place.
    """
    if not detections or not elements:
        return

    for det_idx, det in enumerate(detections):
        overlap_idxs = det.get("heading_overlap_indices") or []
        if not overlap_idxs:
            continue
        body_elem_idxs = det_to_elem_idxs.get(det_idx) or []
        if not body_elem_idxs:
            continue

        heading_texts: list[str] = []
        for h_idx in overlap_idxs:
            for he_idx in det_to_elem_idxs.get(h_idx, []):
                content = (elements[he_idx].content or "").strip()
                if content:
                    heading_texts.append(content)
        if not heading_texts:
            continue

        for be_idx in body_elem_idxs:
            body_elem = elements[be_idx]
            body_text = body_elem.content or ""
            if not body_text.strip():
                continue
            body_norm = _normalize_for_prefix_match(body_text)
            for head_text in heading_texts:
                head_norm = _normalize_for_prefix_match(head_text)
                if not head_norm:
                    continue
                if body_norm.startswith(head_norm):
                    cut = _find_prefix_cut(body_text, head_text)
                    if cut is None or cut <= 0:
                        continue
                    new_content = body_text[cut:].lstrip(" \t\n\r:.,;-—")
                    if new_content:
                        logger.info(
                            "Page %d: stripped heading prefix from body region "
                            "(det=%d, head_det=%s, %d->%d chars)",
                            page_num, det_idx, overlap_idxs,
                            len(body_text), len(new_content),
                        )
                        body_elem.content = new_content
                    break


_BODY_DEDUPE_IOU_THRESHOLD = 0.5
_BODY_DEDUPE_LCP_RATIO = 0.95
_BODY_ELEMENT_TYPES = frozenset({"text", "section_header"})


def _bbox_iou_elem(a: BBox, b: BBox) -> float:
    """IoU between two region bboxes (0-1000 normalized)."""
    ix1 = max(a.x_min, b.x_min)
    iy1 = max(a.y_min, b.y_min)
    ix2 = min(a.x_max, b.x_max)
    iy2 = min(a.y_max, b.y_max)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0, a.x_max - a.x_min) * max(0, a.y_max - a.y_min)
    area_b = max(0, b.x_max - b.x_min) * max(0, b.y_max - b.y_min)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _longest_common_prefix_length(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _dedupe_overlapping_bodies(elements: list[Region], page_num: int) -> list[Region]:
    """Drop body-text regions that are truncated duplicates of another body
    region on the same page (bbox IoU >= 0.5 AND one content is a >=95%-LCP
    prefix of the other). Returns a NEW filtered list.
    """
    if len(elements) < 2:
        return list(elements)

    body_indices = [
        i for i, e in enumerate(elements)
        if e.element_type in _BODY_ELEMENT_TYPES and (e.content or "").strip()
    ]
    if len(body_indices) < 2:
        return list(elements)

    dropped: set = set()
    for ii, i in enumerate(body_indices):
        if i in dropped:
            continue
        e_i = elements[i]
        norm_i = _normalize_for_prefix_match(e_i.content)
        if not norm_i:
            continue
        for j in body_indices[ii + 1:]:
            if j in dropped:
                continue
            e_j = elements[j]
            if _bbox_iou_elem(e_i.bbox, e_j.bbox) < _BODY_DEDUPE_IOU_THRESHOLD:
                continue
            norm_j = _normalize_for_prefix_match(e_j.content)
            if not norm_j:
                continue
            if len(norm_i) <= len(norm_j):
                short_n, long_n, short_idx, long_idx = norm_i, norm_j, i, j
            else:
                short_n, long_n, short_idx, long_idx = norm_j, norm_i, j, i

            lcp = _longest_common_prefix_length(short_n, long_n)
            lcp_ratio = lcp / len(short_n) if short_n else 0.0
            if lcp_ratio < _BODY_DEDUPE_LCP_RATIO:
                continue

            logger.info(
                "Page %d: deduped overlapping body region (IoU>=%.2f, LCP=%.2f): "
                "kept idx=%d (%d chars), dropped idx=%d (%d chars)",
                page_num, _BODY_DEDUPE_IOU_THRESHOLD, lcp_ratio,
                long_idx, len(elements[long_idx].content),
                short_idx, len(elements[short_idx].content),
            )
            dropped.add(short_idx)
            if short_idx == i:
                break

    if not dropped:
        return list(elements)
    return [e for idx, e in enumerate(elements) if idx not in dropped]


class PdfParser:
    """Runtime-agnostic PDF parser: layout detection + text-layer fast path +
    a swappable VLM backend.

    Args:
        backend: a ``VlmBackend`` for math/table/figure/scanned regions. If
            None, those regions become bbox-only placeholders (the born-digital
            text path + figure bboxes still work with no model weights).
        image_output_dir: optional dir to dump rendered page PNGs (debugging).
        render_scale: page rasterization factor (default ``RENDER_SCALE``).
        concurrency: max VLM-bound regions to process at once within a page
            (1 = sequential). Applied only when the backend is thread-safe
            (the ONNX/API backends); a non-thread-safe backend stays sequential.
    """

    def __init__(
        self,
        backend: VlmBackend | None = None,
        *,
        image_output_dir: Path | None = None,
        render_scale: float = RENDER_SCALE,
        concurrency: int = DEFAULT_CONCURRENCY,
    ):
        self.backend = backend
        self.render_scale = float(render_scale)
        self.concurrency = max(1, int(concurrency))
        self.image_output_dir = (
            Path(image_output_dir).expanduser().resolve()
            if image_output_dir is not None else None
        )

    # ── Public API ──────────────────────────────────────────────────────────
    def parse_pdf(
        self,
        pdf_path: Path,
        max_pages: int = 1200,
        page_callback=None,
        resume_from_page: int = 0,
        source_name: str | None = None,
    ) -> ParsedDocument:
        # ``source_name`` is the display name to record (e.g. an uploaded
        # filename) when ``pdf_path`` is a tempfile; defaults to the path's name.
        pdf_path = Path(pdf_path)
        logger.info("Parsing PDF: %s", pdf_path)
        start = time.time()

        if self.backend is not None:
            self.backend.load()

        doc = fitz.open(str(pdf_path))
        try:
            total_pages = min(len(doc), max_pages)
            pages: list[Page] = []
            for page_idx in range(resume_from_page, total_pages):
                page = self._parse_page(doc, page_idx)
                pages.append(page)
                if page_callback:
                    page_callback(page_idx + 1, page, total_pages)
        finally:
            doc.close()

        elapsed = time.time() - start
        logger.info("Parsed %d pages in %.1fs (%.2fs/page)",
                    len(pages), elapsed, elapsed / max(len(pages), 1))
        return ParsedDocument(pages=pages, metadata={
            "filename": source_name or pdf_path.name,
            "source": source_name or str(pdf_path),
            "page_count": len(pages),
        })

    def release(self) -> None:
        """Free the VLM backend's weights (no-op if backend is None)."""
        if self.backend is not None:
            self.backend.release()

    # ── Per-page ─────────────────────────────────────────────────────────────
    def _parse_page(self, doc: "fitz.Document", page_num: int) -> Page:
        """Parse one page (0-based ``page_num``)."""
        page = doc[page_num]
        page_rect = page.rect
        page_width = int(page_rect.width)
        page_height = int(page_rect.height)

        mat = fitz.Matrix(self.render_scale, self.render_scale)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

        if self.image_output_dir is not None:
            self.image_output_dir.mkdir(parents=True, exist_ok=True)
            try:
                img.save(self.image_output_dir / f"page_{page_num + 1:04d}.png", format="PNG")
            except Exception as e:  # pragma: no cover
                logger.warning("Failed to save page image: %s", e)

        page_start = time.time()
        try:
            detector = get_pp_doclayout_detector()
            detections = detector.detect(img, pdf_width=page_width, pdf_height=page_height)
            tag_heading_body_overlaps(detections)
            logger.info("Page %d: layout detected %d regions in %.0fms",
                        page_num + 1, len(detections), (time.time() - page_start) * 1000)
        except Exception as e:
            logger.warning("Layout detection failed on page %d: %s; "
                           "falling back to full-page OCR", page_num + 1, e)
            detections = []

        elements: list[Region] = []
        det_to_elem_idxs: dict[int, list[int]] = {}

        # Born-digital gate (data-driven). Born-digital pages route TEXT regions
        # to the PDF text layer; scanned/sparse pages stay on the VLM. The gate
        # only DIVERTS work, never blocks the VLM path.
        born_digital = False
        scale = self.render_scale
        textlayer_regions = 0
        if detections:
            scale = pix.width / page_rect.width if page_rect.width else self.render_scale
            try:
                layer_chars = len(page.get_text().strip())
            except Exception as e:
                logger.warning("Page %d: text-layer probe failed (%s); using VLM",
                               page_num + 1, e)
                layer_chars = 0
            born_digital = layer_chars >= BORN_DIGITAL_MIN_CHARS
            logger.info("Page %d: born_digital=%s (text-layer chars=%d)",
                        page_num + 1, born_digital, layer_chars)

        if detections:
            # Phase 1: classify detections. Cheap results (figure bbox /
            # born-digital text-layer prose) are produced now; VLM-bound regions
            # are queued so Phase 2 can run them concurrently. Keyed by det index.
            results: dict[int, list[Region]] = {}
            vlm_jobs: list[tuple] = []  # (det_idx, bbox_px, bbox, cls_name, prompt, conf)
            for det_idx, det in enumerate(detections):
                cls_name = det["class"]
                conf = det["confidence"]
                bbox_norm = det["bbox_normalized"]
                bbox = BBox(
                    x_min=bbox_norm["x_min"], y_min=bbox_norm["y_min"],
                    x_max=bbox_norm["x_max"], y_max=bbox_norm["y_max"],
                )
                prompt = det["prompt"]

                if det["visual"]:  # figure/chart: bbox only, no VLM
                    results[det_idx] = [create_visual_element(bbox, page_num + 1, conf)]
                    continue
                if prompt is None:  # skip class
                    continue

                # Born-digital text region: read from the PDF text layer (no VLM).
                if born_digital and cls_name in TEXT_LAYER_CLASSES:
                    try:
                        layer_text = _text_layer_extract(page, det["bbox"], scale)
                    except Exception as e:
                        logger.warning("Page %d: text-layer extract failed for %s "
                                       "(det=%d): %s; falling back to VLM crop",
                                       page_num + 1, cls_name, det_idx, e)
                        layer_text = ""
                    if layer_text.strip():
                        elems = _text_to_elements(layer_text, bbox, page_num + 1, cls_name, conf)
                        if elems:
                            results[det_idx] = elems
                        textlayer_regions += 1
                        continue

                # VLM-bound region (math/table/scanned text / empty text-layer).
                vlm_jobs.append((det_idx, det["bbox"], bbox, cls_name, prompt, conf))

            # Phase 2: run the VLM jobs — concurrently when enabled + thread-safe.
            results.update(self._run_vlm_jobs(img, vlm_jobs, page_num + 1))

            # Phase 3: assemble elements in detection (reading) order.
            for det_idx in range(len(detections)):
                regions = results.get(det_idx)
                if not regions:
                    continue
                pre_count = len(elements)
                elements.extend(regions)
                det_to_elem_idxs[det_idx] = list(range(pre_count, len(elements)))

            # Mend: strip duplicated headings, then dedupe overlapping bodies.
            _strip_heading_prefixes(detections, elements, det_to_elem_idxs, page_num + 1)
            elements = _dedupe_overlapping_bodies(elements, page_num + 1)

            if born_digital:
                logger.info("Page %d: text-layer hybrid extracted %d/%d regions "
                            "from the PDF text layer (rest -> VLM)",
                            page_num + 1, textlayer_regions, len(detections))
        else:
            # No layout detections -> full-page OCR (VLM only).
            if self.backend is not None:
                try:
                    text = self._vlm_extract(img, "OCR:")
                except TransientBackendError as e:
                    logger.warning("Page %d full-page OCR degraded: %s", page_num + 1, e)
                    text = ""
                if text.strip():
                    elements.extend(
                        parse_ocr_output(text, BBox(0, 0, 1000, 1000),
                                         page_num + 1, "plain_text", 0.5)
                    )

        elements = associate_captions(elements)

        logger.info("Page %d: %d regions in %.1fs",
                    page_num + 1, len(elements), time.time() - page_start)
        img.close()
        return Page(
            page_number=page_num + 1,
            width=page_width,
            height=page_height,
            regions=elements,
        )

    # ── VLM region extraction ────────────────────────────────────────────────
    def _run_vlm_jobs(self, img, jobs, page) -> dict[int, list[Region]]:
        """Run queued VLM region jobs -> ``{det_idx: regions}``, optionally concurrently.

        Concurrency kicks in only when ``self.concurrency > 1``, there is more than
        one job, and the backend is thread-safe (``concurrent_safe``), so a
        non-thread-safe backend always runs sequentially. ``FatalBackendError`` propagates
        (aborting the parse); ``TransientBackendError`` is already handled inside
        :meth:`_extract_vlm_region` (degraded placeholder).
        """
        out: dict[int, list[Region]] = {}
        if not jobs:
            return out

        concurrent = (
            self.concurrency > 1
            and len(jobs) > 1
            and self.backend is not None
            and getattr(self.backend, "concurrent_safe", False)
        )
        if not concurrent:
            for det_idx, bbox_px, bbox, cls_name, prompt, conf in jobs:
                regions = self._extract_vlm_region(img, bbox_px, bbox, cls_name, prompt, page, conf)
                if regions:
                    out[det_idx] = regions
            return out

        from concurrent.futures import ThreadPoolExecutor, as_completed
        workers = min(self.concurrency, len(jobs))
        logger.info("Page %d: %d VLM regions, up to %d concurrent", page, len(jobs), workers)
        ex = ThreadPoolExecutor(max_workers=workers)
        futures = {
            ex.submit(self._extract_vlm_region, img, bbox_px, bbox, cls_name, prompt, page, conf): det_idx
            for det_idx, bbox_px, bbox, cls_name, prompt, conf in jobs
        }
        try:
            for fut in as_completed(futures):
                regions = fut.result()  # a FatalBackendError re-raises here → abort parse
                if regions:
                    out[futures[fut]] = regions
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        ex.shutdown(wait=True)
        return out

    def _extract_vlm_region(
        self,
        img: Image.Image,
        bbox_px: dict,
        bbox: BBox,
        cls_name: str,
        prompt: str,
        page: int,
        conf: float,
    ) -> list[Region] | None:
        """Extract one VLM-bound region. With no backend, returns a bbox-only
        placeholder so the layout structure is still visible.
        """
        if self.backend is None:
            return [Region(
                element_type=_placeholder_type(prompt, cls_name),
                content="",
                bbox=bbox,
                page=page,
                confidence=conf,
                metadata={"vlm_pending": True, "prompt": prompt, "layout_class": cls_name},
            )]

        crop = self._crop_region(img, bbox_px, region_class=cls_name)
        try:
            if prompt == "Table Recognition:":
                text = self._vlm_extract(crop, prompt)
                return [parse_table_output(text, bbox, page, conf)]

            if prompt == "Formula Recognition:":
                text = self._vlm_extract(crop, prompt)

                def _salvage(bbox_inner, page_inner, _crop=crop):
                    # Re-issue the same crop via OCR: when Formula Recognition
                    # emits the \mathrm{}-per-letter pathology on mis-classified
                    # prose. bbox/page args unused (crop already in hand).
                    del bbox_inner, page_inner
                    try:
                        return self._vlm_extract(_crop, "OCR:")
                    except FatalBackendError:
                        raise  # never swallow a config/billing error
                    except Exception as e:
                        logger.warning("Formula salvage OCR call failed: %s", e)
                        return None

                elem = parse_formula_output(text, bbox, page, conf, salvage_callback=_salvage)
                if elem.element_type == "text" and not elem.content:
                    return None  # drop empty-salvage placeholder
                return [elem]

            # OCR: prompt — text, titles, captions, footnotes, etc.
            text = self._vlm_extract(crop, prompt)
            return parse_ocr_output(text, bbox, page, cls_name, conf)
        except FatalBackendError:
            raise  # config/billing/bad-request — abort; every region would fail alike
        except TransientBackendError as e:
            # Retries exhausted for THIS region — degrade it, keep the document going.
            logger.warning("Page %d %s region degraded after retries: %s", page, cls_name, e)
            return [Region(
                element_type=_placeholder_type(prompt, cls_name),
                content="",
                bbox=bbox, page=page, confidence=conf,
                metadata={"vlm_error": e.code, "vlm_status": e.status,
                          "prompt": prompt, "layout_class": cls_name},
            )]
        finally:
            crop.close()

    def _crop_region(
        self, img: Image.Image, bbox_px: dict, region_class: str | None = None,
    ) -> Image.Image:
        """Crop a region with padding. Formula classes get a tight fixed pad to
        avoid dragging adjacent prose into the crop (the prose-weld shred)."""
        w, h = img.width, img.height
        if region_class in _FORMULA_CLASSES:
            pad_x, pad_y = _FORMULA_CROP_PAD_PX
        else:
            pad_x = int(w * _CROP_PADDING)
            pad_y = int(h * _CROP_PADDING)
        x_min = max(0, bbox_px["x_min"] - pad_x)
        y_min = max(0, bbox_px["y_min"] - pad_y)
        x_max = min(w, bbox_px["x_max"] + pad_x)
        y_max = min(h, bbox_px["y_max"] + pad_y)
        return img.crop((x_min, y_min, x_max, y_max))

    def _vlm_extract(self, image: Image.Image, prompt_text: str) -> str:
        """Run the VLM backend on a region with a repetition-collapse retry
        ladder. Healthy regions return on the first attempt; only a region that
        hits max_tokens AND shows a repeating suffix triggers escalating
        retries. After all retries fail, the salvageable prefix is returned.
        """
        assert self.backend is not None  # guarded by caller
        max_tokens = _MAX_TOKENS.get(prompt_text, 1024)
        ngram_size = _NO_REPEAT_NGRAM_SIZE.get(prompt_text, _NO_REPEAT_NGRAM_SIZE["OCR:"])

        attempts = [_INITIAL_VLM_PARAMS, *_RETRY_LADDER]
        last_text = ""
        last_loop: tuple[int, str] | None = None
        last_gen_tokens = 0
        total_start = time.time()

        for attempt_idx, params in enumerate(attempts):
            start = time.time()
            gp = GenParams(max_tokens=max_tokens, no_repeat_ngram_size=ngram_size, **params)
            result = self.backend.generate(image, prompt_text, gp)
            elapsed = time.time() - start

            text = result.text
            gen_tokens = result.num_tokens
            hit_limit = result.hit_limit(max_tokens)
            loop = _detect_repetition_loop(text, prompt_text) if hit_limit else None

            last_text, last_gen_tokens, last_loop = text, gen_tokens, loop

            if not hit_limit:
                if attempt_idx > 0:
                    logger.info("VLM %s recovered on retry %d (%.1fs, %d chars)",
                                prompt_text, attempt_idx, elapsed, len(text))
                return _collapse_repeated_spans(text, prompt_text)

            if loop is None:
                logger.warning("VLM %s hit max_tokens without detectable loop "
                               "(max_tokens=%d, gen_tokens=%d, len=%d)",
                               prompt_text, max_tokens, gen_tokens, len(text))
                return _collapse_repeated_spans(text, prompt_text)

            cut, unit = loop
            logger.warning("VLM %s collapse on attempt %d/%d (unit=%r, cut=%d/%d, "
                           "gen_tokens=%d, %.1fs)", prompt_text, attempt_idx + 1,
                           len(attempts), unit, cut, len(text), gen_tokens, elapsed)

        cut, unit = last_loop  # set whenever we exit the loop here
        salvaged = last_text[:cut]
        logger.error("VLM %s collapse unrecoverable after %d attempts (unit=%r, "
                     "salvaged %d/%d chars, gen_tokens=%d, total %.1fs)",
                     prompt_text, len(attempts), unit, len(salvaged),
                     len(last_text), last_gen_tokens, time.time() - total_start)
        return _collapse_repeated_spans(salvaged, prompt_text)


def _placeholder_type(prompt: str, cls_name: str) -> str:
    """Element type for a no-backend placeholder region."""
    if prompt == "Table Recognition:":
        return "table"
    if prompt == "Formula Recognition:":
        return "formula"
    return "text"


__all__ = ["PdfParser"]
