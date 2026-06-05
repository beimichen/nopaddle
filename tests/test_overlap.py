"""Unit tests for nopaddle/layout/overlap.py :: tag_heading_body_overlaps().

Self-contained: builds its own detection-dict fixtures inline. No conftest,
no network, no model. The detection shape exercised here matches what
PPDocLayoutDetector.detect() emits — the only fields tag_heading_body_overlaps()
actually reads are 'class' (str) and 'bbox' ({'x_min','y_min','x_max','y_max'}),
and it writes 'heading_overlap_indices' (list[int]).
"""

from __future__ import annotations

import copy

import pytest

from nopaddle.layout.overlap import (
    _BODY_TEXT_CLASSES,
    _HEADING_CLASSES,
    _bbox_iou,
    _heading_inside_body_ratio,
    tag_heading_body_overlaps,
)


# ----------------------------------------------------------------------------
# Fixture helpers
# ----------------------------------------------------------------------------
def _bbox(x_min, y_min, x_max, y_max):
    return {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}


def _det(cls, bbox):
    """Minimal detection dict mirroring PPDocLayoutDetector.detect() shape."""
    return {
        "class": cls,
        "confidence": 0.9,
        "bbox": bbox,
        # the function never reads these, but include them so the fixture
        # is faithful to production detections.
        "bbox_normalized": dict(bbox),
        "visual": False,
    }


# ----------------------------------------------------------------------------
# Core behavior: overlapping body+heading gets tagged
# ----------------------------------------------------------------------------
def test_overlapping_body_gets_heading_index():
    # heading sits at the top, body region begins overlapping it heavily.
    heading = _det("paragraph_title", _bbox(100, 100, 400, 140))
    # body bbox starts inside the heading band and extends well below.
    body = _det("text", _bbox(100, 110, 400, 600))
    dets = [heading, body]

    result = tag_heading_body_overlaps(dets)

    # heading is index 0, body is index 1
    assert result is dets, "function should mutate and return the same list"
    assert result[1]["heading_overlap_indices"] == [0], (
        "overlapping body should be tagged with the heading's index"
    )
    # heading itself always gets an (empty) field for schema uniformity.
    assert result[0]["heading_overlap_indices"] == []


def test_overlap_via_containment_low_iou():
    # Small heading fully contained in a large body region. IoU is tiny
    # (body dwarfs the heading) but containment ratio is 1.0 -> must flag.
    body = _det("text", _bbox(0, 0, 1000, 1000))      # huge
    heading = _det("paragraph_title", _bbox(100, 100, 200, 130))  # small, inside
    dets = [body, heading]

    # Sanity: confirm this case is exactly the IoU-low / containment-high regime.
    iou = _bbox_iou(heading["bbox"], body["bbox"])
    contained = _heading_inside_body_ratio(heading["bbox"], body["bbox"])
    assert iou < 0.10, f"expected low IoU, got {iou}"
    assert contained >= 0.50, f"expected high containment, got {contained}"

    result = tag_heading_body_overlaps(dets)
    # body is index 0, heading is index 1
    assert result[0]["heading_overlap_indices"] == [1]
    assert result[1]["heading_overlap_indices"] == []


# ----------------------------------------------------------------------------
# Negative: disjoint pair must NOT be tagged
# ----------------------------------------------------------------------------
def test_disjoint_pair_not_tagged():
    heading = _det("paragraph_title", _bbox(0, 0, 300, 40))
    # body far below, no overlap at all.
    body = _det("text", _bbox(0, 500, 300, 900))
    dets = [heading, body]

    # Sanity: truly disjoint.
    assert _bbox_iou(heading["bbox"], body["bbox"]) == 0.0
    assert _heading_inside_body_ratio(heading["bbox"], body["bbox"]) == 0.0

    result = tag_heading_body_overlaps(dets)
    assert result[1]["heading_overlap_indices"] == []
    assert result[0]["heading_overlap_indices"] == []


# ----------------------------------------------------------------------------
# Both: one overlapping body + one disjoint body against the same heading
# ----------------------------------------------------------------------------
def test_mixed_overlapping_and_disjoint_bodies():
    heading = _det("paragraph_title", _bbox(100, 100, 400, 140))   # idx 0
    body_over = _det("text", _bbox(100, 110, 400, 600))            # idx 1 overlaps
    body_far = _det("text", _bbox(100, 700, 400, 950))             # idx 2 disjoint
    dets = [heading, body_over, body_far]

    result = tag_heading_body_overlaps(dets)

    assert result[1]["heading_overlap_indices"] == [0]
    assert result[2]["heading_overlap_indices"] == []
    assert result[0]["heading_overlap_indices"] == []


# ----------------------------------------------------------------------------
# Threshold boundary behavior
# ----------------------------------------------------------------------------
def test_iou_threshold_just_below_does_not_flag():
    # Construct a body/heading pair whose IoU is strictly below the default
    # 0.10 threshold AND whose containment is below 0.50, so neither rule fires.
    # heading: 100x100 area; body: a region overlapping only a thin sliver.
    heading = _det("paragraph_title", _bbox(0, 0, 100, 100))   # area 10000
    # Overlap only the bottom-right 10x10 corner -> inter=100.
    # heading area 10000, body area large -> IoU ~ tiny, containment = 100/10000=0.01
    body = _det("text", _bbox(90, 90, 1000, 1000))
    dets = [heading, body]

    iou = _bbox_iou(heading["bbox"], body["bbox"])
    contained = _heading_inside_body_ratio(heading["bbox"], body["bbox"])
    assert iou < 0.10
    assert contained < 0.50

    result = tag_heading_body_overlaps(dets)
    assert result[1]["heading_overlap_indices"] == []


def test_custom_iou_threshold_can_flag_a_sliver():
    # Same thin-sliver geometry, but a permissive iou_threshold of 0.0
    # combined with containment still below 0.5 — IoU is > 0 so it flags
    # only when threshold drops to <= the actual IoU.
    heading = _det("paragraph_title", _bbox(0, 0, 100, 100))
    body = _det("text", _bbox(90, 90, 1000, 1000))
    actual_iou = _bbox_iou(heading["bbox"], body["bbox"])
    assert actual_iou > 0.0

    dets = [heading, body]
    # threshold strictly below actual IoU -> flags
    result = tag_heading_body_overlaps(
        copy.deepcopy(dets), iou_threshold=actual_iou - 1e-9
    )
    assert result[1]["heading_overlap_indices"] == [0]

    # threshold strictly above actual IoU -> does not flag (containment also low)
    result2 = tag_heading_body_overlaps(
        copy.deepcopy(dets), iou_threshold=actual_iou + 1e-3
    )
    assert result2[1]["heading_overlap_indices"] == []


def test_containment_threshold_boundary():
    # Heading exactly half inside the body. containment_threshold default 0.50
    # is inclusive (>=), so half-inside should flag at default.
    body = _det("text", _bbox(0, 0, 1000, 1000))
    # heading 100 wide, 100 tall; place so exactly half its area is inside body.
    # body covers x in [0,1000]; put heading x in [-50, 50] -> half its width
    # is outside (negative x). __post_init__ clamping is on the IR BBox, NOT on
    # these raw detection dicts, so we keep raw negative coords here to control
    # the ratio precisely. inter x = [0,50], heading x = [-50,50] width 100,
    # inter width 50 -> half. y fully inside.
    heading = _det("paragraph_title", _bbox(-50, 100, 50, 200))
    contained = _heading_inside_body_ratio(heading["bbox"], body["bbox"])
    assert contained == pytest.approx(0.5)

    result = tag_heading_body_overlaps([body, heading])
    assert result[0]["heading_overlap_indices"] == [1], (
        "containment == 0.50 should flag (threshold is inclusive >=)"
    )

    # Now push containment below threshold: only 1/4 inside.
    heading2 = _det("paragraph_title", _bbox(-75, 100, 25, 200))  # inter width 25
    contained2 = _heading_inside_body_ratio(heading2["bbox"], body["bbox"])
    assert contained2 == pytest.approx(0.25)
    result2 = tag_heading_body_overlaps([body, heading2])
    assert result2[0]["heading_overlap_indices"] == []


# ----------------------------------------------------------------------------
# Class gating: only heading classes flag, only body classes get flagged
# ----------------------------------------------------------------------------
def test_non_body_class_overlapping_heading_not_tagged():
    # A 'table' (not in _BODY_TEXT_CLASSES) overlapping a heading must NOT be
    # tagged — the function only annotates body-text classes.
    heading = _det("paragraph_title", _bbox(100, 100, 400, 140))
    table = _det("table", _bbox(100, 110, 400, 600))  # overlaps but wrong class
    dets = [heading, table]

    result = tag_heading_body_overlaps(dets)
    assert result[1]["heading_overlap_indices"] == []


def test_body_overlapping_non_heading_not_tagged():
    # A body overlapping another body-class (not a heading class) -> no flag,
    # because the candidate must be a heading class to be considered.
    body_a = _det("text", _bbox(100, 100, 400, 300))
    body_b = _det("text", _bbox(100, 250, 400, 600))  # overlaps body_a
    dets = [body_a, body_b]

    result = tag_heading_body_overlaps(dets)
    assert result[0]["heading_overlap_indices"] == []
    assert result[1]["heading_overlap_indices"] == []


def test_multiple_headings_overlapping_single_body():
    # Two heading detections both overlapping one large body -> both indices.
    h0 = _det("paragraph_title", _bbox(0, 0, 1000, 30))     # idx 0
    h1 = _det("doc_title", _bbox(0, 40, 1000, 80))          # idx 1
    body = _det("text", _bbox(0, 0, 1000, 1000))            # idx 2, contains both
    dets = [h0, h1, body]

    result = tag_heading_body_overlaps(dets)
    assert sorted(result[2]["heading_overlap_indices"]) == [0, 1]


# ----------------------------------------------------------------------------
# Edge cases: empty / single / no-heading inputs
# ----------------------------------------------------------------------------
def test_empty_input_returns_empty():
    assert tag_heading_body_overlaps([]) == []


def test_single_detection_gets_empty_field():
    dets = [_det("text", _bbox(0, 0, 100, 100))]
    result = tag_heading_body_overlaps(dets)
    assert result[0]["heading_overlap_indices"] == []


def test_no_heading_class_all_empty():
    body_a = _det("text", _bbox(0, 0, 100, 300))
    body_b = _det("text", _bbox(0, 250, 100, 600))  # overlaps but neither is heading
    result = tag_heading_body_overlaps([body_a, body_b])
    assert all(d["heading_overlap_indices"] == [] for d in result)


def test_idempotent_on_repeat_calls():
    heading = _det("paragraph_title", _bbox(100, 100, 400, 140))
    body = _det("text", _bbox(100, 110, 400, 600))
    dets = [heading, body]

    first = tag_heading_body_overlaps(dets)
    snapshot = first[1]["heading_overlap_indices"][:]
    # Re-run on the same (already-annotated) list — field is overwritten, not appended.
    second = tag_heading_body_overlaps(first)
    assert second[1]["heading_overlap_indices"] == snapshot == [0]


# ----------------------------------------------------------------------------
# Guard: the class constants actually contain what the tests assume
# ----------------------------------------------------------------------------
def test_class_constants_sanity():
    assert "paragraph_title" in _HEADING_CLASSES
    assert "doc_title" in _HEADING_CLASSES
    assert "text" in _BODY_TEXT_CLASSES
    # the two sets must be disjoint, otherwise a detection could be both
    assert _HEADING_CLASSES.isdisjoint(_BODY_TEXT_CLASSES)


# ----------------------------------------------------------------------------
# Helper functions directly
# ----------------------------------------------------------------------------
def test_bbox_iou_identical_is_one():
    b = _bbox(0, 0, 100, 100)
    assert _bbox_iou(b, dict(b)) == pytest.approx(1.0)


def test_bbox_iou_disjoint_is_zero():
    assert _bbox_iou(_bbox(0, 0, 10, 10), _bbox(50, 50, 60, 60)) == 0.0


def test_containment_full_inside_is_one():
    small = _bbox(10, 10, 20, 20)
    big = _bbox(0, 0, 100, 100)
    assert _heading_inside_body_ratio(small, big) == pytest.approx(1.0)


def test_containment_zero_area_heading_safe():
    # Degenerate zero-area heading must not divide by zero.
    degenerate = _bbox(10, 10, 10, 10)
    big = _bbox(0, 0, 100, 100)
    assert _heading_inside_body_ratio(degenerate, big) == 0.0
