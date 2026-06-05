"""Cross-class overlap detection for PP-DocLayoutV3 detections.

The official postprocessor handles within-class deduplication via the model's
top-k + per-query design. Cross-class overlap (e.g. paragraph_title bbox
overlapping body text bbox) is left to downstream — that's our job.

This module annotates detections with overlap relationships so the parser's
heading-strip mending pass (in pdf_parser.py) can drop heading text
duplicated at the start of a body region.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


# Heading-like classes that, when overlapping a body region, signal the body
# region is likely going to OCR with the heading text inlined at its start.
_HEADING_CLASSES = frozenset({
    "paragraph_title", "doc_title", "figure_title",
})

# Body-text classes whose OCR'd content may need heading-prefix stripping
# when overlapped by a heading-class detection.
_BODY_TEXT_CLASSES = frozenset({
    "text", "content", "abstract", "aside_text",
    "reference", "reference_content",
})


def _bbox_iou(a: dict[str, int], b: dict[str, int]) -> float:
    """Standard axis-aligned IoU. Both inputs are
    {'x_min','y_min','x_max','y_max'} pixel-coord dicts.
    """
    ax1, ay1, ax2, ay2 = a["x_min"], a["y_min"], a["x_max"], a["y_max"]
    bx1, by1, bx2, by2 = b["x_min"], b["y_min"], b["x_max"], b["y_max"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _heading_inside_body_ratio(heading: dict[str, int],
                                body: dict[str, int]) -> float:
    """Fraction of the heading's area that sits inside the body bbox.
    Useful when a heading is wholly contained in a larger body region —
    IoU stays low (because body is much larger) but containment is high.
    """
    hx1, hy1, hx2, hy2 = heading["x_min"], heading["y_min"], heading["x_max"], heading["y_max"]
    bx1, by1, bx2, by2 = body["x_min"], body["y_min"], body["x_max"], body["y_max"]
    ix1, iy1 = max(hx1, bx1), max(hy1, by1)
    ix2, iy2 = min(hx2, bx2), min(hy2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_h = max(0, hx2 - hx1) * max(0, hy2 - hy1)
    return float(inter / area_h) if area_h > 0 else 0.0


def tag_heading_body_overlaps(
    detections: list[dict[str, Any]],
    iou_threshold: float = 0.10,
    containment_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Annotate body-text detections that overlap a heading detection.

    For each body-text detection, find heading detections that either:
      (a) have IoU >= ``iou_threshold`` with the body bbox, OR
      (b) have ``containment_threshold`` of their area inside the body bbox.

    The body detection gets an extra field ``heading_overlap_indices`` —
    list of detection indices (positions in the input list) of overlapping
    headings. Empty list when there is no overlap. Also adds the field on
    heading detections (always empty) so the schema is uniform.

    Mutates and returns the same list. Idempotent on repeat calls when
    inputs haven't changed (overwrites the field).

    Args:
        detections: list of detection dicts as produced by
            ``PPDocLayoutDetector.detect()``.
        iou_threshold: minimum IoU to flag as overlap.
        containment_threshold: minimum heading-inside-body ratio to flag
            as overlap (catches the small-heading-inside-large-body case
            where IoU is low but containment is high).
    Returns:
        The same list with each detection annotated.
    """
    n = len(detections)
    # Initialize all detections with empty list so callers can rely on the field.
    for det in detections:
        det["heading_overlap_indices"] = []

    if n < 2:
        return detections

    # Index heading-class detections by position.
    heading_idxs = [
        i for i, d in enumerate(detections)
        if d.get("class") in _HEADING_CLASSES
    ]
    if not heading_idxs:
        return detections

    for i, body in enumerate(detections):
        if body.get("class") not in _BODY_TEXT_CLASSES:
            continue
        body_bbox = body["bbox"]
        flagged: list[int] = []
        for h_idx in heading_idxs:
            head = detections[h_idx]
            head_bbox = head["bbox"]
            iou = _bbox_iou(head_bbox, body_bbox)
            contained = _heading_inside_body_ratio(head_bbox, body_bbox)
            if iou >= iou_threshold or contained >= containment_threshold:
                flagged.append(h_idx)
                logger.debug(
                    "Cross-class overlap: %s detection %d overlaps "
                    "%s detection %d (IoU=%.3f, containment=%.3f)",
                    body["class"], i, head["class"], h_idx, iou, contained,
                )
        if flagged:
            body["heading_overlap_indices"] = flagged

    return detections


__all__ = [
    "tag_heading_body_overlaps",
]
