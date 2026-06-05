"""Unit tests for nopaddle/layout/postprocess.py (PP-DocLayoutV3 postprocessor).

Self-contained: builds small synthetic numpy tensors inline. Requires numpy +
cv2 only (both present in the test venv). No network, no model downloads, no
shared conftest.

The synthetic strategy:
  * Fill ``logits`` with a strongly-negative baseline so sigmoid(baseline) ≈ 0
    for every (query, class) pair, then poke a couple of (query, class) cells
    with high logits. Top-k (k=NUM_QUERIES) gathers those high cells plus a
    sea of near-zero ones; thresholding then keeps only the high ones.
  * Boxes are normalized cxcywh; we pick exact center/size so the decoded xyxy
    is predictable.
  * Masks are mostly a solid block for the surviving queries so polygon
    extraction has something to work on; everything else is empty.
  * order_logits is constructed so the reading-order rank between the two
    surviving queries is deterministic and known.
"""

from __future__ import annotations

import numpy as np
import pytest

from nopaddle.layout.postprocess import (
    ID2LABEL,
    INPUT_H,
    INPUT_W,
    MASK_H,
    MASK_W,
    NUM_CLASSES,
    NUM_QUERIES,
    _compute_order_seq,
    _decode_boxes,
    _select_topk,
    _sigmoid,
    post_process_layout_detection,
)

# cv2 is a hard requirement of the module (polygon extraction). The test venv
# has it, but guard so a missing-cv2 environment skips cleanly rather than
# erroring at collection.
cv2 = pytest.importorskip("cv2")

# A large-magnitude logit so sigmoid saturates to ~1; a very negative one so
# sigmoid ≈ 0. 12.0 → sigmoid ≈ 0.99999; -12.0 → ≈ 6e-6.
HIGH = 12.0
LOW = -12.0


# --------------------------------------------------------------------------
# Helpers to build deterministic synthetic model outputs.
# --------------------------------------------------------------------------
def _base_logits() -> np.ndarray:
    """(NUM_QUERIES, NUM_CLASSES) all strongly negative → all scores ≈ 0."""
    return np.full((NUM_QUERIES, NUM_CLASSES), LOW, dtype=np.float32)


def _base_boxes() -> np.ndarray:
    """(NUM_QUERIES, 4) tiny boxes near origin — irrelevant unless selected."""
    boxes = np.zeros((NUM_QUERIES, 4), dtype=np.float32)
    boxes[:, 0] = 0.01  # cx
    boxes[:, 1] = 0.01  # cy
    boxes[:, 2] = 0.01  # w
    boxes[:, 3] = 0.01  # h
    return boxes


def _empty_masks() -> np.ndarray:
    """(NUM_QUERIES, MASK_H, MASK_W) all strongly negative → empty after binarize."""
    return np.full((NUM_QUERIES, MASK_H, MASK_W), LOW, dtype=np.float32)


def _solid_mask_for_box(box_cxcywh, target_h, target_w) -> np.ndarray:
    """Build a single (MASK_H, MASK_W) logit map solid inside the box region."""
    m = np.full((MASK_H, MASK_W), LOW, dtype=np.float32)
    cx, cy, w, h = box_cxcywh
    x1 = (cx - 0.5 * w) * target_w
    y1 = (cy - 0.5 * h) * target_h
    x2 = (cx + 0.5 * w) * target_w
    y2 = (cy + 0.5 * h) * target_h
    sw = MASK_W / float(target_w)
    sh = MASK_H / float(target_h)
    mx1 = int(np.clip(round(x1 * sw), 0, MASK_W))
    mx2 = int(np.clip(round(x2 * sw), 0, MASK_W))
    my1 = int(np.clip(round(y1 * sh), 0, MASK_H))
    my2 = int(np.clip(round(y2 * sh), 0, MASK_H))
    m[my1:my2, mx1:mx2] = HIGH
    return m


def _order_logits_chain(order_pairs) -> np.ndarray:
    """Build order_logits where query a precedes query b for each (a, b).

    The upstream rank rule (replicated in _compute_order_seq) gives an earlier
    rank to queries that "win" more pairwise comparisons. Setting
    order_logits[a, b] high (and [b, a] low) pushes b after a. We start from a
    neutral matrix (zeros) and write strong signals only for the pairs we care
    about. Self-comparisons stay neutral.
    """
    o = np.zeros((NUM_QUERIES, NUM_QUERIES), dtype=np.float32)
    for a, b in order_pairs:
        o[a, b] = HIGH
        o[b, a] = LOW
    return o


# --------------------------------------------------------------------------
# Module-constant sanity (cheap guards so the rest of the suite is meaningful).
# --------------------------------------------------------------------------
def test_module_constants_are_sane():
    assert NUM_QUERIES == 300
    assert NUM_CLASSES == 25
    assert MASK_H == 200 and MASK_W == 200
    assert INPUT_H == 800 and INPUT_W == 800
    # ID2LABEL must cover every class index exactly once.
    assert set(ID2LABEL.keys()) == set(range(NUM_CLASSES))
    assert all(isinstance(v, str) and v for v in ID2LABEL.values())


def test_sigmoid_monotonic_and_bounded():
    x = np.array([-50.0, -1.0, 0.0, 1.0, 50.0], dtype=np.float32)
    y = _sigmoid(x)
    assert np.all(y >= 0.0) and np.all(y <= 1.0)
    assert np.all(np.diff(y) > 0)            # strictly increasing
    assert abs(float(y[2]) - 0.5) < 1e-6     # sigmoid(0) == 0.5
    assert float(y[0]) < 1e-6                 # saturates low
    assert float(y[-1]) > 1.0 - 1e-6          # saturates high


# --------------------------------------------------------------------------
# _decode_boxes: cxcywh-normalized → xyxy in target pixel coords.
# --------------------------------------------------------------------------
def test_decode_boxes_center_box():
    # A box centered at image center, half the width/height.
    target_h, target_w = 400, 600
    boxes = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
    out = _decode_boxes(boxes, target_h, target_w)
    x1, y1, x2, y2 = out[0]
    # cx=0.5, w=0.5 → x1 = (0.5-0.25)*600 = 150 ; x2 = (0.75)*600 = 450
    assert np.isclose(x1, 150.0)
    assert np.isclose(x2, 450.0)
    # cy=0.5, h=0.5 → y1 = 0.25*400 = 100 ; y2 = 0.75*400 = 300
    assert np.isclose(y1, 100.0)
    assert np.isclose(y2, 300.0)
    # x2 > x1, y2 > y1 (properly ordered corners).
    assert x2 > x1 and y2 > y1


def test_decode_boxes_full_image():
    target_h, target_w = 1000, 800
    boxes = np.array([[0.5, 0.5, 1.0, 1.0]], dtype=np.float32)
    out = _decode_boxes(boxes, target_h, target_w)
    x1, y1, x2, y2 = out[0]
    assert np.isclose(x1, 0.0) and np.isclose(y1, 0.0)
    assert np.isclose(x2, 800.0) and np.isclose(y2, 1000.0)


# --------------------------------------------------------------------------
# _select_topk: sigmoid + top-k over flattened (Q×C).
# --------------------------------------------------------------------------
def test_select_topk_recovers_planted_peaks():
    logits = _base_logits()
    # Plant two peaks: query 7 → class 21 (table); query 42 → class 6 (doc_title).
    logits[7, 21] = HIGH
    logits[42, 6] = HIGH

    scores, labels, query_idx = _select_topk(logits)
    assert scores.shape == (NUM_QUERIES,)
    assert labels.shape == (NUM_QUERIES,)
    assert query_idx.shape == (NUM_QUERIES,)

    # Scores are sorted descending (the function sorts the top-k).
    assert np.all(np.diff(scores) <= 1e-6)

    # The two planted peaks are the two highest scores and decode to the
    # correct (query, class) pairs.
    top_pairs = {(int(query_idx[0]), int(labels[0])),
                 (int(query_idx[1]), int(labels[1]))}
    assert top_pairs == {(7, 21), (42, 6)}
    assert float(scores[0]) > 0.99 and float(scores[1]) > 0.99
    # The third-ranked score is a near-zero baseline cell.
    assert float(scores[2]) < 1e-3


def test_select_topk_index_math_is_consistent():
    # The (query, label) decode must satisfy flat_idx = query*C + label, i.e.
    # label == flat % C and query == flat // C. Plant a single peak and check.
    logits = _base_logits()
    q, c = 13, 17
    logits[q, c] = HIGH
    scores, labels, query_idx = _select_topk(logits)
    assert int(query_idx[0]) == q
    assert int(labels[0]) == c
    assert 0 <= int(labels[0]) < NUM_CLASSES
    assert 0 <= int(query_idx[0]) < NUM_QUERIES


# --------------------------------------------------------------------------
# _compute_order_seq: pairwise order logits → per-query rank.
# --------------------------------------------------------------------------
def test_compute_order_seq_is_permutation():
    rng = np.random.default_rng(0)
    order_logits = rng.standard_normal((NUM_QUERIES, NUM_QUERIES)).astype(np.float32)
    seq = _compute_order_seq(order_logits[None, ...])[0]
    assert seq.shape == (NUM_QUERIES,)
    # A valid ranking is a permutation of 0..NUM_QUERIES-1.
    assert sorted(seq.tolist()) == list(range(NUM_QUERIES))


def test_compute_order_seq_respects_pairwise_signal():
    # Make query A strongly precede query B; A's rank must be < B's rank.
    a, b = 5, 200
    order_logits = _order_logits_chain([(a, b)])
    seq = _compute_order_seq(order_logits[None, ...])[0]
    assert seq[a] < seq[b]


# --------------------------------------------------------------------------
# Full pipeline: post_process_layout_detection.
# --------------------------------------------------------------------------
def _single_detection_inputs(target_h, target_w, score_logit, box_cxcywh,
                             cls_idx, query):
    logits = _base_logits()
    logits[query, cls_idx] = score_logit
    boxes = _base_boxes()
    boxes[query] = np.asarray(box_cxcywh, dtype=np.float32)
    masks = _empty_masks()
    masks[query] = _solid_mask_for_box(box_cxcywh, target_h, target_w)
    order = np.zeros((NUM_QUERIES, NUM_QUERIES), dtype=np.float32)
    return logits, boxes, masks, order


def test_single_high_confidence_detection_survives():
    target_h, target_w = 800, 800
    cls_idx, query = 21, 7  # table
    box = (0.5, 0.5, 0.4, 0.3)  # centered
    logits, boxes, masks, order = _single_detection_inputs(
        target_h, target_w, HIGH, box, cls_idx, query)

    dets = post_process_layout_detection(
        logits, boxes, masks, order,
        target_size=(target_h, target_w), threshold=0.5)

    assert len(dets) == 1
    d = dets[0]
    assert d["class_idx"] == cls_idx
    assert d["label"] == ID2LABEL[cls_idx] == "table"
    assert d["score"] > 0.99
    # Box decoded to xyxy and is inside target bounds.
    x1, y1, x2, y2 = d["bbox"]
    assert 0 <= x1 < x2 <= target_w
    assert 0 <= y1 < y2 <= target_h
    # Expected decode for cx=cy=0.5, w=0.4, h=0.3 at 800x800:
    #   x1 = (0.5-0.2)*800 = 240, x2 = (0.5+0.2)*800 = 560
    #   y1 = (0.5-0.15)*800 = 280, y2 = (0.5+0.15)*800 = 520
    assert abs(x1 - 240) <= 1 and abs(x2 - 560) <= 1
    assert abs(y1 - 280) <= 1 and abs(y2 - 520) <= 1
    # read_order present, compact (single detection → 0).
    assert d["read_order"] == 0
    # polygon present and non-empty.
    poly = d["polygon_points"]
    assert isinstance(poly, np.ndarray)
    assert poly.ndim == 2 and poly.shape[1] == 2 and len(poly) >= 4


def test_low_confidence_detection_is_filtered():
    target_h, target_w = 800, 800
    # Score logit of 0.0 → sigmoid 0.5; choose a threshold above it so it is
    # dropped. Use a single planted (slightly-positive) cell that still sits
    # below the threshold.
    cls_idx, query = 6, 11  # doc_title
    box = (0.5, 0.5, 0.4, 0.3)
    logits, boxes, masks, order = _single_detection_inputs(
        target_h, target_w, 0.0, box, cls_idx, query)  # sigmoid(0)=0.5

    dets = post_process_layout_detection(
        logits, boxes, masks, order,
        target_size=(target_h, target_w), threshold=0.9)
    # 0.5 < 0.9 → nothing survives.
    assert dets == []


def test_threshold_separates_high_from_low():
    """One strong, one weak detection: only the strong one survives a mid threshold."""
    target_h, target_w = 800, 800
    logits = _base_logits()
    boxes = _base_boxes()
    masks = _empty_masks()

    # Strong: query 3 → class 21 (table), logit HIGH → sigmoid ≈ 1.
    strong_q, strong_c = 3, 21
    strong_box = (0.3, 0.3, 0.2, 0.2)
    logits[strong_q, strong_c] = HIGH
    boxes[strong_q] = strong_box
    masks[strong_q] = _solid_mask_for_box(strong_box, target_h, target_w)

    # Weak: query 9 → class 6 (doc_title), logit 1.0 → sigmoid ≈ 0.731.
    weak_q, weak_c = 9, 6
    weak_box = (0.7, 0.7, 0.2, 0.2)
    logits[weak_q, weak_c] = 1.0
    boxes[weak_q] = weak_box
    masks[weak_q] = _solid_mask_for_box(weak_box, target_h, target_w)

    order = np.zeros((NUM_QUERIES, NUM_QUERIES), dtype=np.float32)

    # threshold 0.9: only strong survives.
    dets_hi = post_process_layout_detection(
        logits, boxes, masks, order, target_size=(target_h, target_w),
        threshold=0.9)
    assert len(dets_hi) == 1
    assert dets_hi[0]["class_idx"] == strong_c
    assert dets_hi[0]["label"] == "table"

    # threshold 0.5: both survive.
    dets_lo = post_process_layout_detection(
        logits, boxes, masks, order, target_size=(target_h, target_w),
        threshold=0.5)
    assert len(dets_lo) == 2
    surviving_classes = {d["class_idx"] for d in dets_lo}
    assert surviving_classes == {strong_c, weak_c}


def test_two_detections_read_order_follows_order_logits():
    """Two strong detections; reading order is dictated by order_logits."""
    target_h, target_w = 800, 800
    logits = _base_logits()
    boxes = _base_boxes()
    masks = _empty_masks()

    q_first, c_first = 50, 6     # doc_title, should be read FIRST
    q_second, c_second = 10, 22  # text, should be read SECOND

    box_first = (0.5, 0.2, 0.6, 0.1)
    box_second = (0.5, 0.6, 0.6, 0.3)

    logits[q_first, c_first] = HIGH
    logits[q_second, c_second] = HIGH
    boxes[q_first] = box_first
    boxes[q_second] = box_second
    masks[q_first] = _solid_mask_for_box(box_first, target_h, target_w)
    masks[q_second] = _solid_mask_for_box(box_second, target_h, target_w)

    # Force q_first to precede q_second in reading order.
    order = _order_logits_chain([(q_first, q_second)])

    dets = post_process_layout_detection(
        logits, boxes, masks, order, target_size=(target_h, target_w),
        threshold=0.5)

    assert len(dets) == 2
    # Returned in reading order ascending.
    assert dets[0]["read_order"] == 0
    assert dets[1]["read_order"] == 1
    # The first returned detection is q_first's class.
    assert dets[0]["class_idx"] == c_first
    assert dets[0]["label"] == "doc_title"
    assert dets[1]["class_idx"] == c_second
    assert dets[1]["label"] == "text"
    # read_order values are a compact 0..N-1 set.
    assert sorted(d["read_order"] for d in dets) == [0, 1]


def test_no_detections_above_threshold_returns_empty():
    target_h, target_w = 800, 800
    logits = _base_logits()  # everything sigmoid ≈ 0
    boxes = _base_boxes()
    masks = _empty_masks()
    order = np.zeros((NUM_QUERIES, NUM_QUERIES), dtype=np.float32)
    dets = post_process_layout_detection(
        logits, boxes, masks, order, target_size=(target_h, target_w),
        threshold=0.5)
    assert dets == []


def test_label_maps_through_id2label_for_each_class():
    """Spot-check that the emitted label always equals ID2LABEL[class_idx]."""
    target_h, target_w = 800, 800
    for cls_idx in (0, 5, 15, 21, 22, 24):  # spread across the table
        query = 7
        box = (0.5, 0.5, 0.3, 0.3)
        logits, boxes, masks, order = _single_detection_inputs(
            target_h, target_w, HIGH, box, cls_idx, query)
        dets = post_process_layout_detection(
            logits, boxes, masks, order, target_size=(target_h, target_w),
            threshold=0.5)
        assert len(dets) == 1
        assert dets[0]["class_idx"] == cls_idx
        assert dets[0]["label"] == ID2LABEL[cls_idx]


def test_bbox_clamped_to_target_bounds_when_box_exceeds_image():
    """A box extending beyond the image must be clamped into [0, target]."""
    target_h, target_w = 800, 800
    # cx near right edge with large width → x2 > target_w before clamping.
    cls_idx, query = 21, 4
    box = (0.95, 0.95, 0.4, 0.4)  # x2 ≈ (0.95+0.2)*800 = 920 > 800
    logits, boxes, masks, order = _single_detection_inputs(
        target_h, target_w, HIGH, box, cls_idx, query)
    dets = post_process_layout_detection(
        logits, boxes, masks, order, target_size=(target_h, target_w),
        threshold=0.5)
    assert len(dets) == 1
    x1, y1, x2, y2 = dets[0]["bbox"]
    assert 0 <= x1 <= target_w
    assert 0 <= y1 <= target_h
    assert 0 <= x2 <= target_w
    assert 0 <= y2 <= target_h
    # Right/bottom edges should be clamped exactly to the bound.
    assert x2 == target_w
    assert y2 == target_h


def test_detection_dict_has_full_contract():
    """Every emitted dict carries the documented keys with sane types."""
    target_h, target_w = 600, 900
    cls_idx, query = 21, 8
    box = (0.5, 0.5, 0.5, 0.5)
    logits, boxes, masks, order = _single_detection_inputs(
        target_h, target_w, HIGH, box, cls_idx, query)
    dets = post_process_layout_detection(
        logits, boxes, masks, order, target_size=(target_h, target_w),
        threshold=0.5)
    assert len(dets) == 1
    d = dets[0]
    assert set(d.keys()) == {
        "class_idx", "label", "score", "bbox", "polygon_points", "read_order"
    }
    assert isinstance(d["class_idx"], int)
    assert isinstance(d["label"], str)
    assert isinstance(d["score"], float)
    assert isinstance(d["bbox"], tuple) and len(d["bbox"]) == 4
    assert all(isinstance(v, int) for v in d["bbox"])
    assert isinstance(d["polygon_points"], np.ndarray)
    assert isinstance(d["read_order"], int)


def test_non_square_target_decodes_with_correct_aspect():
    """Box decode must use target_h for y and target_w for x independently."""
    target_h, target_w = 1000, 500
    cls_idx, query = 22, 1
    box = (0.5, 0.5, 1.0, 1.0)  # full image
    logits, boxes, masks, order = _single_detection_inputs(
        target_h, target_w, HIGH, box, cls_idx, query)
    dets = post_process_layout_detection(
        logits, boxes, masks, order, target_size=(target_h, target_w),
        threshold=0.5)
    assert len(dets) == 1
    x1, y1, x2, y2 = dets[0]["bbox"]
    assert x1 == 0 and x2 == target_w   # 0 .. 500
    assert y1 == 0 and y2 == target_h   # 0 .. 1000


def test_determinism_repeated_runs_identical():
    """Same inputs → byte-identical detection list across runs (no randomness)."""
    target_h, target_w = 800, 800
    logits = _base_logits()
    boxes = _base_boxes()
    masks = _empty_masks()
    for q, c, b in [(3, 21, (0.3, 0.3, 0.2, 0.2)),
                    (40, 6, (0.7, 0.7, 0.2, 0.2))]:
        logits[q, c] = HIGH
        boxes[q] = b
        masks[q] = _solid_mask_for_box(b, target_h, target_w)
    order = _order_logits_chain([(3, 40)])

    def run():
        return post_process_layout_detection(
            np.array(logits), np.array(boxes), np.array(masks),
            np.array(order), target_size=(target_h, target_w), threshold=0.5)

    d1 = run()
    d2 = run()
    assert len(d1) == len(d2) == 2
    for a, b in zip(d1, d2, strict=True):
        assert a["class_idx"] == b["class_idx"]
        assert a["label"] == b["label"]
        assert abs(a["score"] - b["score"]) < 1e-9
        assert a["bbox"] == b["bbox"]
        assert a["read_order"] == b["read_order"]
        assert np.array_equal(a["polygon_points"], b["polygon_points"])


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
