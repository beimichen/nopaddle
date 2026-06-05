"""
PP-DocLayoutV3 ONNX detector for document layout analysis.

Instance-segmentation model (Jan 2026 release) with reading order, designed to
pair with PaddleOCR-VL for per-region content extraction.

Model: Bei0001/PP-DocLayoutV3-ONNX (~138 MB, four-tensor schema).
Source: PaddlePaddle/PP-DocLayoutV3_safetensors, exported via
torch.onnx.export(dynamo=True), opset 18.

Input:  pixel_values shape (B, 3, 800, 800), float32, rescaled by 1/255
        (mean=[0,0,0], std=[1,1,1] per preprocessor_config.json — both no-ops).
Outputs: logits (B, 300, 25), pred_boxes (B, 300, 4),
         out_masks (B, 300, 200, 200), order_logits (B, 300, 300).

Postprocessing is delegated to ``pp_doclayout_postprocess`` — a numpy + cv2
port of the official transformers postprocessor. The detector returns the
same dict shape we used for the legacy alex-dinh export, with one new field:
``polygon_points`` (cv2-extracted contour from the segmentation mask).
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .postprocess import (
    ID2LABEL,
    INPUT_H,
    INPUT_W,
    post_process_layout_detection,
)

logger = logging.getLogger(__name__)

try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ONNXRUNTIME_AVAILABLE = False
    logger.warning("onnxruntime not available — PP-DocLayoutV3 detection disabled")

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False


# Layout classes the new model emits (from preprocessor_config.json id2label).
# Kept exposed for callers that want the raw label list.
LABELS = [ID2LABEL[i] for i in range(len(ID2LABEL))]

# Classes that should be dropped (irrelevant for knowledge extraction).
# 2026-05-26: ``inline_formula`` added — the math symbol in a prose
# paragraph (e.g. the ``$C_i$`` inside "We define $C_i$ as the
# negative average log-probability") is already captured by the
# surrounding ``text`` bbox's OCR pass. A separate Formula Recognition
# call on a tiny inline region produces only the ``\mathrm{}``
# letter-spacing pathology documented in PADDLEOCR_VL_PARSER_QUALITY_FIXES.md
# §2.1. See PP_DOCLAYOUT_LABEL_BUG.md for the full forensics.
SKIP_CLASSES = frozenset({
    "footer", "header", "number", "seal",
    "inline_formula",
})

# Visual element classes — keep bbox only, no VLM call. Added
# ``footer_image`` and ``header_image`` (formerly collapsed into
# footer/header which were skipped, so coincidentally we had the
# right routing; now with correct labels we route them deliberately
# to the picture path so downstream image storage / chunking can
# decide what to do with them).
VISUAL_CLASSES = frozenset({"image", "chart", "footer_image", "header_image"})

# Layout class → VLM prompt for per-region OCR (keys must come from ID2LABEL).
PROMPT_MAP: dict[str, str | None] = {
    "abstract": "OCR:",
    "algorithm": "OCR:",
    "aside_text": "OCR:",
    "chart": None,
    "content": "OCR:",
    "display_formula": "Formula Recognition:",
    "doc_title": "OCR:",
    "figure_title": "OCR:",
    "footer": None,
    "footer_image": None,
    "footnote": "OCR:",
    "formula_number": "OCR:",
    "header": None,
    "header_image": None,
    "image": None,
    "inline_formula": None,  # skip: surrounding text bbox covers it
    "number": None,
    "paragraph_title": "OCR:",
    "reference": "OCR:",
    "reference_content": "OCR:",
    "seal": None,
    "table": "Table Recognition:",
    "text": "OCR:",
    "vertical_text": "OCR:",
    "vision_footnote": "OCR:",
}

# Per-class confidence-threshold overrides. Classes not listed inherit
# the scalar ``conf_threshold`` constructor argument (default 0.3).
#
# Why this exists: the layout model classifies inline-math-bearing
# prose paragraphs as ``formula`` at scores routinely in the 0.3-0.5
# band, sending them through Formula Recognition: which emits letter-
# spaced ``\mathrm{}`` shards (see PADDLEOCR_VL_PARSER_QUALITY_FIXES.md
# §2.1). Tightening the formula threshold to 0.55 rejects the worst
# of these mis-classifications at source — high-confidence formulas
# (real equations) routinely score >0.7, so 0.55 is a conservative
# floor that loses few true positives.
#
# Other classes keep the default 0.3 because their false-positive cost
# is much lower: a mis-classified text region just becomes a slightly-
# wrong text element, not a destructive `\mathrm{}` shred.
#
# To override at runtime, pass a ``per_class_thresholds`` dict to
# ``PPDocLayoutDetector(...)``. The override merges with these
# defaults; passing an empty dict disables the formula override
# (back-compat for tests that need the old behavior).
DEFAULT_PER_CLASS_THRESHOLDS: dict[str, float] = {
    # 2026-05-26: renamed from "formula" → "display_formula" after the
    # ID2LABEL fix (PP_DOCLAYOUT_LABEL_BUG.md). The threshold still
    # serves the same purpose: drop low-confidence block-formula
    # detections that are typically inline-math-bearing prose
    # paragraphs misclassified as math. ``inline_formula`` deliberately
    # has NO threshold here because it's in SKIP_CLASSES — its VLM
    # call is skipped entirely so the threshold is irrelevant; we
    # keep the default 0.3 scalar floor so the bbox is still emitted
    # for forensics + reading-order continuity.
    "display_formula": 0.55,
}

# 2026-05-26: P4 (aspect-ratio heuristic for formula regions) was
# implemented behind a feature flag and removed after empirical smoke
# testing showed it contributed nothing useful. P2's per-class
# confidence threshold (formula: 0.55, above) already filters the
# low-confidence pathological detections that P4 was designed to
# catch. At 4× line-height multiplier P4 false-positived on real
# multi-line aligned equations (e.g. the GRPO objective in the
# DeepSeek paper); at 5× and 6× it produced zero downgrades on the
# same corpus. Net contribution: zero positive, non-zero regression
# risk. Removed entirely to shrink the codebase surface area.
# See docs/architecture/PADDLEOCR_VL_PARSER_QUALITY_FIXES.md §4 P4.


# Layout class → DoclingElement type.
ELEMENT_TYPE_MAP: dict[str, str] = {
    "abstract": "text",
    "algorithm": "code",
    "aside_text": "text",
    "chart": "picture",
    "content": "text",
    "display_formula": "formula",
    "doc_title": "title",
    "figure_title": "caption",
    "footer": "text",
    "footer_image": "picture",
    "footnote": "footnote",
    "formula_number": "text",
    "header": "text",
    "header_image": "picture",
    "image": "picture",
    # inline_formula is in SKIP_CLASSES — its bbox is dropped before
    # any element is created (see `detect()` skip handling). Mapped
    # to "text" defensively in case future code paths bypass the
    # skip and still need an element type.
    "inline_formula": "text",
    "number": "text",
    "paragraph_title": "section_header",
    "reference": "text",
    "reference_content": "text",
    "seal": "text",
    "table": "table",
    "text": "text",
    "vertical_text": "text",
    "vision_footnote": "footnote",
}


class PPDocLayoutDetector:
    """
    PP-DocLayoutV3 ONNX detector (instance-segmentation, four-output schema).

    Features:
    - 25 layout classes (model id2label) with reading order
    - Polygon points from instance-segmentation masks
    - ONNX Runtime CPU inference, ~480 ms/page on Apple Silicon
    """

    def __init__(
        self,
        model_path: Path,
        conf_threshold: float = 0.3,
        per_class_thresholds: dict[str, float] | None = None,
    ):
        """
        Args:
            model_path: Path to the ONNX model file.
            conf_threshold: Scalar threshold applied by the underlying
                postprocessor — drops detections below this score
                regardless of class. Default 0.3.
            per_class_thresholds: Optional per-class override applied
                AFTER the postprocessor. When None (default), uses
                ``DEFAULT_PER_CLASS_THRESHOLDS`` (currently
                ``{'formula': 0.55}``). Pass ``{}`` to disable all
                overrides and rely solely on ``conf_threshold``. Per-class
                values are clamped to ``[conf_threshold, 1.0]`` — a
                threshold lower than ``conf_threshold`` would be a
                no-op because the postprocessor already filtered those
                detections out.
        """
        if not ONNXRUNTIME_AVAILABLE:
            raise RuntimeError(
                "onnxruntime is required for PP-DocLayoutV3. "
                "Install with: pip install onnxruntime"
            )
        if not _CV2_AVAILABLE:
            raise RuntimeError(
                "cv2 is required for PP-DocLayoutV3 postprocessing. "
                "Install with: pip install opencv-python"
            )

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"PP-DocLayoutV3 model not found: {model_path}")

        self.conf_threshold = conf_threshold
        # Resolve per-class thresholds. Caller-supplied wins; otherwise
        # use the module-level defaults.
        resolved = (
            dict(per_class_thresholds)
            if per_class_thresholds is not None
            else dict(DEFAULT_PER_CLASS_THRESHOLDS)
        )
        # Clamp each value to [conf_threshold, 1.0]. A per-class value
        # below the scalar floor would be a no-op (already filtered
        # out by the postprocessor); a value above 1.0 makes no sense.
        self.per_class_thresholds: dict[str, float] = {
            cls: max(conf_threshold, min(1.0, float(t)))
            for cls, t in resolved.items()
        }
        if self.per_class_thresholds:
            logger.info(
                "PP-DocLayoutV3 per-class confidence overrides: %s "
                "(scalar floor=%.2f)",
                self.per_class_thresholds, conf_threshold,
            )
        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [i.name for i in self._session.get_inputs()]
        self._output_names = [o.name for o in self._session.get_outputs()]
        if "pixel_values" not in self._input_names:
            raise RuntimeError(
                f"Unexpected ONNX inputs {self._input_names}; expected 'pixel_values'. "
                "This detector expects the four-output schema; the legacy "
                "alex-dinh (300,7) export is not supported."
            )
        logger.info("PP-DocLayoutV3 (instance-seg) loaded from %s", model_path)

    def detect(
        self,
        image: Image.Image,
        pdf_width: float | None = None,
        pdf_height: float | None = None,
    ) -> list[dict[str, Any]]:
        """Detect layout regions in a page image.

        Args:
            image: PIL Image (RGB) of the rendered page.
            pdf_width / pdf_height: kept for API compatibility — not used by
                the new schema (bboxes already come back in input image
                pixel coords).

        Returns:
            List of detections in reading-order ascending. Each dict:
            {
                'class': str,            # ID2LABEL value, e.g. 'text', 'paragraph_title'
                'confidence': float,
                'bbox': {'x_min': int, 'y_min': int, 'x_max': int, 'y_max': int},
                'bbox_normalized': {'x_min': int, ...},  # 0-1000 scale of input image
                'polygon_points': List[Tuple[int, int]],  # contour in input image coords
                'read_order': int,
                'prompt': str | None,    # VLM prompt or None for visual/skip
                'element_type': str,     # DoclingElement type
                'skip': bool,            # True if should be skipped
                'visual': bool,          # True if visual element (bbox only)
            }
        """
        img_array = np.asarray(image.convert("RGB"))
        orig_h, orig_w = img_array.shape[:2]

        # Preprocess: resize to 800x800 with BICUBIC (the official preprocessor
        # uses torchvision resize approximating cv2.INTER_CUBIC), rescale by
        # 1/255, transpose HWC→CHW, add batch dim.
        resized = cv2.resize(
            img_array, (INPUT_W, INPUT_H), interpolation=cv2.INTER_CUBIC,
        )
        pixel_values = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)
        pixel_values = pixel_values[np.newaxis, ...]  # (1, 3, 800, 800)

        # Forward pass: 4 output tensors.
        outs = self._session.run(self._output_names,
                                 {"pixel_values": pixel_values})
        out_by_name = dict(zip(self._output_names, outs, strict=True))
        logits = out_by_name["logits"][0]                # (300, 25)
        pred_boxes = out_by_name["pred_boxes"][0]        # (300, 4)
        out_masks = out_by_name["out_masks"][0]          # (300, 200, 200)
        order_logits = out_by_name["order_logits"][0]    # (300, 300)

        # Postprocess to detection records — coords come back in the input
        # image space (orig_w x orig_h after we passed target_size below).
        raw_dets = post_process_layout_detection(
            logits=logits,
            pred_boxes=pred_boxes,
            out_masks=out_masks,
            order_logits=order_logits,
            target_size=(orig_h, orig_w),
            threshold=float(self.conf_threshold),
        )

        # Shape detection records into the public API.
        detections: list[dict[str, Any]] = []
        for det in raw_dets:
            label = det["label"]
            if label in SKIP_CLASSES:
                continue

            x_min, y_min, x_max, y_max = det["bbox"]
            # Clamp again defensively (postprocess already clamps but keep
            # belt-and-braces; cheap).
            x_min = max(0, min(orig_w, int(x_min)))
            y_min = max(0, min(orig_h, int(y_min)))
            x_max = max(0, min(orig_w, int(x_max)))
            y_max = max(0, min(orig_h, int(y_max)))

            if x_max <= x_min or y_max <= y_min:
                # Degenerate detection — drop.
                continue

            norm_x_min = int(round(x_min / orig_w * 1000))
            norm_y_min = int(round(y_min / orig_h * 1000))
            norm_x_max = int(round(x_max / orig_w * 1000))
            norm_y_max = int(round(y_max / orig_h * 1000))

            polygon = det["polygon_points"]
            polygon_list = [
                (int(p[0]), int(p[1])) for p in np.asarray(polygon)
            ]

            detections.append({
                'class': label,
                'confidence': det["score"],
                'bbox': {
                    'x_min': x_min, 'y_min': y_min,
                    'x_max': x_max, 'y_max': y_max,
                },
                'bbox_normalized': {
                    'x_min': norm_x_min, 'y_min': norm_y_min,
                    'x_max': norm_x_max, 'y_max': norm_y_max,
                },
                'polygon_points': polygon_list,
                'read_order': det["read_order"],
                'prompt': PROMPT_MAP.get(label),
                'element_type': ELEMENT_TYPE_MAP.get(label, 'text'),
                'skip': label in SKIP_CLASSES,
                'visual': label in VISUAL_CLASSES,
            })

        return self._apply_per_class_thresholds(detections)

    def _apply_per_class_thresholds(
        self,
        detections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Filter detections by per-class confidence overrides.

        Detections whose class has an override in ``self.per_class_thresholds``
        must score at or above that override (which is itself clamped at or
        above the scalar ``conf_threshold``). Classes without an override
        keep whatever the postprocessor admitted.

        No-op when ``self.per_class_thresholds`` is empty.

        Why a separate pass rather than feeding into the postprocessor:
        the upstream ``post_process_layout_detection`` only accepts a
        single scalar threshold, so the per-class logic lives here. The
        cost is ~25 dict lookups per page, far below the ONNX inference
        cost (~500 ms/page).
        """
        if not self.per_class_thresholds:
            return detections
        kept: list[dict[str, Any]] = []
        dropped_by_class: dict[str, int] = {}
        for d in detections:
            cls = d['class']
            min_conf = self.per_class_thresholds.get(cls)
            if min_conf is None or d['confidence'] >= min_conf:
                kept.append(d)
                continue
            dropped_by_class[cls] = dropped_by_class.get(cls, 0) + 1
        if dropped_by_class:
            logger.debug(
                "PP-DocLayoutV3 per-class filter dropped: %s",
                dropped_by_class,
            )
        return kept


__all__ = [
    "PPDocLayoutDetector",
    "LABELS",
    "SKIP_CLASSES",
    "VISUAL_CLASSES",
    "PROMPT_MAP",
    "ELEMENT_TYPE_MAP",
]
