"""Postprocessor for PP-DocLayoutV3 (instance-segmentation, 4-output schema).

Numpy + cv2 port of
``transformers.models.pp_doclayout_v3.image_processing_pp_doclayout_v3.PPDocLayoutV3ImageProcessor.post_process_object_detection``.

This module is torch-free by design (the project venv excludes torch on
purpose; see PYTHON_BUNDLING_GUIDE.md). All math is numpy; polygon
extraction uses cv2 — already in our requirements.

Inputs (per page):
    logits:       (300, 25)        sigmoid → per-class probability
    pred_boxes:   (300, 4)         normalized cx, cy, w, h
    out_masks:    (300, 200, 200)  raw mask logits, sigmoid → binary mask
    order_logits: (300, 300)       pairwise reading-order logits

Output (per page): list of detection dicts in reading order, each
    {
      "class_idx": int,
      "label": str,           # ID2LABEL[class_idx]
      "score": float,
      "bbox": (x_min, y_min, x_max, y_max)  in target image coords (ints),
      "polygon_points": np.ndarray of shape (K, 2)  in target image coords (ints),
      "read_order": int,      # 0-based rank in reading order
    }

The single page corresponds to the model's batch dim 0; the function
operates on per-batch slices, so callers can extend to multi-page batches.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    _CV2_AVAILABLE = False
    logger.warning("cv2 not available — PP-DocLayoutV3 postprocessing disabled")


# 25 classes from PaddlePaddle/PP-DocLayoutV3_safetensors config.json (id2label).
# 2026-05-26 fix: this dict was previously transcribed from the model's
# Hugging Face config.json, which is buggy — it collapses 5 distinct
# class indices (5/15, 8/9, 12/13, 22/23) into 4 base names. The
# authoritative ``inference.yml`` shipped alongside the ONNX file has
# the correct labels and is what the PaddlePaddle paper documents. We
# now use those correct labels.
#
# Five formerly-collapsed pairs were:
#   5  display_formula  vs  15 inline_formula
#   8  footer           vs  9  footer_image
#   12 header           vs  13 header_image
#   22 text             vs  23 vertical_text
#
# The most impactful collapse was 5 ≡ 15: both ``display_formula`` (block
# equations) and ``inline_formula`` (inline math symbols within prose
# like ``$C_i$``) were routed through ``Formula Recognition:``. Inline
# math symbols produce the ``\mathrm{}`` letter-spacing pathology
# documented in PADDLEOCR_VL_PARSER_QUALITY_FIXES.md §2.1 when given
# to that prompt. See PP_DOCLAYOUT_LABEL_BUG.md for the full forensics.
ID2LABEL = {
    0: "abstract", 1: "algorithm", 2: "aside_text", 3: "chart", 4: "content",
    5: "display_formula", 6: "doc_title", 7: "figure_title",
    8: "footer", 9: "footer_image", 10: "footnote", 11: "formula_number",
    12: "header", 13: "header_image", 14: "image", 15: "inline_formula",
    16: "number", 17: "paragraph_title", 18: "reference",
    19: "reference_content", 20: "seal", 21: "table",
    22: "text", 23: "vertical_text", 24: "vision_footnote",
}

NUM_CLASSES = 25
NUM_QUERIES = 300

# Mask spatial size produced by the head (model emits this regardless of
# input resolution because the mask head operates on a fixed feature pyramid).
MASK_H = 200
MASK_W = 200

# Default model input size (matches preprocessor_config.json).
INPUT_H = 800
INPUT_W = 800


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid.
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _compute_order_seq(order_logits: np.ndarray) -> np.ndarray:
    """Replicates ``_get_order_seqs`` from the upstream image processor.

    Args:
        order_logits: shape (B, Q, Q)
    Returns:
        order_seq: shape (B, Q), int — rank of each query in reading order
        (0 = first, Q-1 = last).
    """
    order_scores = _sigmoid(order_logits.astype(np.float32))
    B, Q, _ = order_scores.shape

    # Sum over upper triangle (excluding diagonal) along axis 1:
    #   triu_part[b, j] = sum_{i<j} order_scores[b, i, j]
    triu_part = np.triu(order_scores, k=1).sum(axis=1)
    # Sum over lower triangle (excluding diagonal) of (1 - transpose) along axis 1:
    #   tril_part[b, j] = sum_{i>j} (1 - order_scores[b, j, i])
    transposed = np.transpose(order_scores, (0, 2, 1))
    tril_part = np.tril(1.0 - transposed, k=-1).sum(axis=1)
    order_votes = triu_part + tril_part  # (B, Q)

    order_pointers = np.argsort(order_votes, axis=1, kind="stable")  # (B, Q)
    order_seq = np.empty_like(order_pointers)
    ranks = np.broadcast_to(np.arange(Q, dtype=order_pointers.dtype),
                            (B, Q))
    np.put_along_axis(order_seq, order_pointers, ranks, axis=1)
    return order_seq


def _decode_boxes(pred_boxes: np.ndarray, target_h: int,
                  target_w: int) -> np.ndarray:
    """Convert normalized (cx, cy, w, h) to (x1, y1, x2, y2) in target coords.

    Args:
        pred_boxes: shape (Q, 4)
        target_h, target_w: target image size in pixels
    Returns:
        boxes: shape (Q, 4) float32 in target-image pixel coords
    """
    cx = pred_boxes[:, 0]
    cy = pred_boxes[:, 1]
    w = pred_boxes[:, 2]
    h = pred_boxes[:, 3]
    x1 = (cx - 0.5 * w) * target_w
    y1 = (cy - 0.5 * h) * target_h
    x2 = (cx + 0.5 * w) * target_w
    y2 = (cy + 0.5 * h) * target_h
    return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)


def _select_topk(logits: np.ndarray, num_top_queries: int = NUM_QUERIES,
                 num_classes: int = NUM_CLASSES):
    """Sigmoid + top-k over flattened (Q × C) score matrix.

    Args:
        logits: shape (Q, C)
    Returns:
        scores: (num_top_queries,) float32
        labels: (num_top_queries,) int32  — class index 0..C-1
        query_idx: (num_top_queries,) int32  — query slot 0..Q-1
    """
    Q, C = logits.shape
    scores_2d = _sigmoid(logits.astype(np.float32))
    flat = scores_2d.reshape(-1)  # (Q*C,)
    if num_top_queries >= flat.size:
        top_idx = np.argsort(-flat, kind="stable")[:num_top_queries]
    else:
        # argpartition for unsorted top-k, then sort within
        partition_idx = np.argpartition(-flat, num_top_queries - 1)[:num_top_queries]
        top_idx = partition_idx[np.argsort(-flat[partition_idx], kind="stable")]
    top_scores = flat[top_idx]
    labels = (top_idx % num_classes).astype(np.int32)
    query_idx = (top_idx // num_classes).astype(np.int32)
    return top_scores, labels, query_idx


def _extract_polygon_for_box(box_xyxy: np.ndarray, mask: np.ndarray,
                             scale_w_to_mask: float, scale_h_to_mask: float,
                             epsilon_ratio: float = 0.004,
                             sharp_angle_thresh: float = 45.0
                             ) -> np.ndarray:
    """Crop the per-query mask within the box, resize to box size, find the
    largest contour, simplify to a polygon, refine sharp angles.

    Args:
        box_xyxy: (4,) box in TARGET image coords
        mask: (MASK_H, MASK_W) binary mask in mask-feature coords
        scale_w_to_mask: mask_width / target_width (= 200 / target_w usually
            equal to MASK_W / target_w; mirror of upstream's
            ``scale_ratio[0] / 4`` because target_w = INPUT_W and MASK_W = INPUT_W/4)
        scale_h_to_mask: same for height
    Returns:
        polygon: (K, 2) int32. Falls back to the rectangle corners if the
        mask is empty or the simplified polygon has fewer than 4 vertices.
    """
    x_min, y_min, x_max, y_max = box_xyxy.astype(np.int32)
    box_w = int(x_max - x_min)
    box_h = int(y_max - y_min)

    rect = np.array([
        [x_min, y_min], [x_max, y_min],
        [x_max, y_max], [x_min, y_max],
    ], dtype=np.int32)

    if box_w <= 0 or box_h <= 0:
        return rect

    # Crop mask in mask-coordinate space.
    mh, mw = mask.shape
    xs = (int(round(x_min * scale_w_to_mask)),
          int(round(x_max * scale_w_to_mask)))
    ys = (int(round(y_min * scale_h_to_mask)),
          int(round(y_max * scale_h_to_mask)))
    x_start, x_end = np.clip(xs, 0, mw)
    y_start, y_end = np.clip(ys, 0, mh)
    cropped = mask[y_start:y_end, x_start:x_end]
    if cropped.size == 0 or np.sum(cropped) == 0:
        return rect

    # Resize cropped mask to box-pixel size.
    resized = cv2.resize(cropped.astype(np.uint8), (box_w, box_h),
                         interpolation=cv2.INTER_NEAREST)
    polygon = _mask_to_polygon(resized, epsilon_ratio=epsilon_ratio,
                               sharp_angle_thresh=sharp_angle_thresh)
    if polygon is None or len(polygon) < 4:
        return rect

    polygon = polygon + np.array([x_min, y_min], dtype=polygon.dtype)
    return polygon.astype(np.int32)


def _mask_to_polygon(mask: np.ndarray, epsilon_ratio: float,
                     sharp_angle_thresh: float) -> np.ndarray | None:
    """Find the largest external contour, simplify with approxPolyDP,
    then refine concave sharp angles. Returns Kx2 int polygon or None.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    epsilon = epsilon_ratio * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    polygon = approx.squeeze()
    polygon = np.atleast_2d(polygon)
    if polygon.shape[1] != 2:
        return None
    return _refine_sharp_concave_angles(polygon, sharp_angle_thresh)


def _refine_sharp_concave_angles(poly: np.ndarray,
                                 sharp_angle_thresh: float) -> np.ndarray:
    """Replicates ``extract_custom_vertices`` from the upstream impl.

    For each vertex, if the interior angle is concave AND close to
    ``sharp_angle_thresh`` (within 1 degree), replace the vertex with one
    pushed outward along the bisector. Otherwise keep as-is.
    """
    poly = np.asarray(poly, dtype=np.float64)
    n = len(poly)
    out: list = []
    for i in range(n):
        prev_pt = poly[(i - 1) % n]
        cur = poly[i]
        nxt = poly[(i + 1) % n]
        v1 = prev_pt - cur
        v2 = nxt - cur
        # 2D cross product z-component; sign signals concave/convex
        # (depends on contour orientation; upstream uses < 0 as the trigger).
        cross_z = v1[1] * v2[0] - v1[0] * v2[1]
        if cross_z < 0:
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 0 and n2 > 0:
                angle_cos = float(np.clip(np.dot(v1, v2) / (n1 * n2),
                                          -1.0, 1.0))
                angle = float(np.degrees(np.arccos(angle_cos)))
                if abs(angle - sharp_angle_thresh) < 1.0:
                    bisector = v1 / n1 + v2 / n2
                    bn = float(np.linalg.norm(bisector))
                    if bn > 0:
                        bisector = bisector / bn
                        step = (n1 + n2) / 2.0
                        new_pt = cur + bisector * step
                        out.append(new_pt)
                        continue
        out.append(cur)
    return np.array(out, dtype=np.float64)


def post_process_layout_detection(
    logits: np.ndarray,
    pred_boxes: np.ndarray,
    out_masks: np.ndarray,
    order_logits: np.ndarray,
    target_size: tuple[int, int],
    threshold: float = 0.5,
) -> list[dict]:
    """Run the full postprocessor for a single page.

    Args:
        logits: (300, 25)
        pred_boxes: (300, 4)
        out_masks: (300, 200, 200)
        order_logits: (300, 300)
        target_size: (height, width) of the original image, in pixels
        threshold: keep detections with score >= threshold (default 0.5
            matches upstream)
    Returns:
        list of detection dicts in reading-order ascending. May be empty.
    """
    if not _CV2_AVAILABLE:
        raise RuntimeError(
            "cv2 is required for PP-DocLayoutV3 postprocessing"
        )

    target_h, target_w = target_size

    # 1) Order seq across all 300 queries (computed BEFORE topk gather).
    order_seq_per_query = _compute_order_seq(order_logits[None, ...])[0]
    # shape (300,)

    # 2) Decode boxes from cxcywh → xyxy in target coords.
    boxes = _decode_boxes(pred_boxes, target_h, target_w)  # (300, 4)

    # 3) Topk (multi-class detection: one query may contribute multiple
    #    class predictions; keep top NUM_QUERIES = 300 across all (q, c) pairs).
    scores, labels, query_idx = _select_topk(logits)
    # scores, labels, query_idx all shape (300,)

    # 4) Gather boxes / masks / order_seq by query_idx.
    boxes = boxes[query_idx]                          # (300, 4)
    masks_logits = out_masks[query_idx]               # (300, 200, 200)
    order_seq = order_seq_per_query[query_idx]        # (300,)

    # 5) Threshold.
    keep = scores >= threshold
    if not np.any(keep):
        return []
    scores = scores[keep]
    labels = labels[keep]
    boxes = boxes[keep]
    masks_logits = masks_logits[keep]
    order_seq = order_seq[keep]

    # 6) Sort kept detections by reading-order rank.
    order_perm = np.argsort(order_seq, kind="stable")
    scores = scores[order_perm]
    labels = labels[order_perm]
    boxes = boxes[order_perm]
    masks_logits = masks_logits[order_perm]
    order_seq = order_seq[order_perm]

    # 7) Binarize masks at the same threshold (upstream uses `> threshold`
    #    on sigmoid logits).
    mask_probs = _sigmoid(masks_logits.astype(np.float32))
    masks_bin = (mask_probs > threshold).astype(np.uint8)

    # 8) Extract polygon for each kept detection.
    scale_w_to_mask = MASK_W / float(target_w)
    scale_h_to_mask = MASK_H / float(target_h)

    # Renumber order_seq to compact 0..N-1 within the kept set.
    compact_order = np.argsort(np.argsort(order_seq, kind="stable"),
                               kind="stable")

    detections: list[dict] = []
    for i in range(len(scores)):
        polygon = _extract_polygon_for_box(
            boxes[i], masks_bin[i],
            scale_w_to_mask=scale_w_to_mask,
            scale_h_to_mask=scale_h_to_mask,
        )
        x1, y1, x2, y2 = boxes[i].astype(np.int32).tolist()
        # Clamp to image bounds.
        x1 = max(0, min(target_w, x1))
        y1 = max(0, min(target_h, y1))
        x2 = max(0, min(target_w, x2))
        y2 = max(0, min(target_h, y2))
        cls_idx = int(labels[i])
        detections.append({
            "class_idx": cls_idx,
            "label": ID2LABEL.get(cls_idx, f"unknown_{cls_idx}"),
            "score": float(scores[i]),
            "bbox": (x1, y1, x2, y2),
            "polygon_points": polygon,
            "read_order": int(compact_order[i]),
        })
    return detections


__all__ = [
    "post_process_layout_detection",
    "ID2LABEL",
    "NUM_CLASSES",
    "NUM_QUERIES",
    "MASK_H",
    "MASK_W",
    "INPUT_H",
    "INPUT_W",
]
