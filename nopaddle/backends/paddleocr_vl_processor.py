"""
Self-contained PaddleOCR-VL preprocessor + tokenizer wrapper.

A faithful, **torch-free and transformers-free** re-implementation of the model's
``image_processing_paddleocr_vl.py`` + ``processing_paddleocr_vl.py`` (Apache-2.0,
PaddlePaddle Authors) — the only allowed imports here are ``numpy``, ``PIL``,
the Rust ``tokenizers`` library, and stdlib. It turns one PIL image + one task
prompt (``"OCR:"`` / ``"Table Recognition:"`` / ``"Formula Recognition:"``) into
exactly the three arrays the ONNX graphs consume:

  * ``pixel_values``    FLOAT[1, num_patches, 3, 14, 14]
  * ``image_grid_thw``  INT64[1, 3]   ([t, grid_h, grid_w], t==1)
  * ``input_ids``       INT64[1, num_tokens]  (image token id 100295 repeated N×)

The numpy preprocessing has been validated byte-for-image against the reference
HF ``AutoProcessor`` (``trust_remote_code``) — see ``tests/test_onnx_backend.py``
and the validation notes in the PR. The SigLIP/NaViT preprocessing is the patch
that historically diverges between re-implementations, so the math below is a
line-by-line port of the source, not a paraphrase.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

# ── processor_config.json constants (PaddleOCR-VL-1.5) ──────────────────────
PATCH_SIZE = 14
MERGE_SIZE = 2
TEMPORAL_PATCH_SIZE = 1
FACTOR = PATCH_SIZE * MERGE_SIZE  # 28
MIN_PIXELS = 112896
MAX_PIXELS = 1003520
RESCALE_FACTOR = 1.0 / 255.0
IMAGE_MEAN = 0.5
IMAGE_STD = 0.5

# config.json
IMAGE_TOKEN_ID = 100295  # == tokenizer id of "<|IMAGE_PLACEHOLDER|>"

# chat_template.jinja literals
CLS_TOKEN = "<|begin_of_sentence|>"
IMAGE_START = "<|IMAGE_START|>"
IMAGE_PLACEHOLDER = "<|IMAGE_PLACEHOLDER|>"
IMAGE_END = "<|IMAGE_END|>"
EOS_TOKEN = "</s>"


def smart_resize(
    height: int,
    width: int,
    factor: int = FACTOR,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Port of ``smart_resize`` from ``image_processing_paddleocr_vl.py``.

    Returns ``(h_bar, w_bar)`` — both multiples of ``factor`` — keeping the
    aspect ratio as close as possible while clamping total pixels into
    ``[min_pixels, max_pixels]``.
    """
    if height < factor:
        width = round((width * factor) / height)
        height = factor
    if width < factor:
        height = round((height * factor) / width)
        width = factor

    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            "absolute aspect ratio must be smaller than 200, got "
            f"{max(height, width) / min(height, width)}"
        )

    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def preprocess_image(image: Image.Image) -> tuple[np.ndarray, np.ndarray, int]:
    """Preprocess one PIL image into ``(pixel_values, image_grid_thw, num_image_tokens)``.

    ``pixel_values`` is FLOAT32 ``[1, num_patches, 3, 14, 14]`` (a leading batch
    dim is added for the vision encoder). ``image_grid_thw`` is INT64 ``[1, 3]``.
    ``num_image_tokens`` is ``grid_h * grid_w // (merge_size ** 2)`` — the count
    of merged image tokens spliced into the text stream.
    """
    # 1) RGB. PIL .size is (w, h); the source uses (height, width).
    image = image.convert("RGB")
    w, h = image.size
    height, width = h, w

    # 2) target (multiple-of-28) dimensions
    h_bar, w_bar = smart_resize(height, width, FACTOR, MIN_PIXELS, MAX_PIXELS)

    # 3) BICUBIC resize. PIL .resize wants (width, height). The reference does a
    #    numpy-array resize via transformers.image_transforms.resize, which under
    #    the hood converts to PIL, resizes with the same BICUBIC filter, and
    #    converts back — so resizing the PIL image directly is equivalent.
    image = image.resize((w_bar, h_bar), Image.Resampling.BICUBIC)
    arr = np.asarray(image, dtype=np.float32)  # HWC, [0, 255]

    # 4) rescale + per-channel normalize (mean=std=0.5)
    arr = arr * RESCALE_FACTOR
    arr = (arr - IMAGE_MEAN) / IMAGE_STD

    # 5) HWC -> CHW, then patchify exactly as the source _preprocess.
    arr = arr.transpose(2, 0, 1)  # (3, h_bar, w_bar)
    patches = arr[np.newaxis, ...]  # (1, 3, h_bar, w_bar) — temporal=1, no tile
    channel = patches.shape[1]
    grid_t = patches.shape[0] // TEMPORAL_PATCH_SIZE  # == 1
    grid_h = h_bar // PATCH_SIZE
    grid_w = w_bar // PATCH_SIZE
    patches = patches.reshape(
        grid_t,
        TEMPORAL_PATCH_SIZE,
        channel,
        grid_h,
        PATCH_SIZE,
        grid_w,
        PATCH_SIZE,
    )
    patches = patches.transpose(0, 3, 5, 2, 1, 4, 6)
    flatten_patches = patches.reshape(
        grid_t * grid_h * grid_w, channel, PATCH_SIZE, PATCH_SIZE
    )

    pixel_values = np.ascontiguousarray(
        flatten_patches[np.newaxis, ...], dtype=np.float32
    )  # (1, num_patches, 3, 14, 14)
    image_grid_thw = np.array([[grid_t, grid_h, grid_w]], dtype=np.int64)
    num_image_tokens = (grid_t * grid_h * grid_w) // (MERGE_SIZE * MERGE_SIZE)
    return pixel_values, image_grid_thw, num_image_tokens


def build_prompt(prompt: str, num_image_tokens: int) -> str:
    """Build the chat-templated string for one image + one task prompt.

    Mirrors ``chat_template.jinja`` (user turn: image block then text, then a
    newline, then the assistant generation prompt) with the processor's
    placeholder expansion (one ``<|IMAGE_PLACEHOLDER|>`` -> ``N`` copies).
    """
    return (
        CLS_TOKEN
        + "User: "
        + IMAGE_START
        + (IMAGE_PLACEHOLDER * num_image_tokens)
        + IMAGE_END
        + prompt
        + "\n"
        + "Assistant:\n"
    )


@dataclass
class ProcessedInputs:
    """Everything the ONNX decode loop needs for one (image, prompt)."""

    pixel_values: np.ndarray  # FLOAT32 [1, num_patches, 3, 14, 14]
    image_grid_thw: np.ndarray  # INT64 [1, 3]
    input_ids: np.ndarray  # INT64 [1, num_tokens]
    num_image_tokens: int


class PaddleOCRVLProcessor:
    """Torch/transformers-free processor: ``(image, prompt) -> ProcessedInputs``.

    Wraps the Rust ``tokenizers`` library (``Tokenizer.from_file``) plus the
    numpy/PIL image pipeline above. The ``<|...|>`` markers are added tokens in
    the vocab, so they tokenize to single ids with ``add_special_tokens=False``.
    """

    def __init__(self, tokenizer_path: str):
        from tokenizers import Tokenizer  # onnx extra: tokenizers>=0.20

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.image_token_id = IMAGE_TOKEN_ID
        eos = self.tokenizer.token_to_id(EOS_TOKEN)
        if eos is None:  # pragma: no cover - defensive; vocab always has </s>
            raise ValueError(f"tokenizer is missing the eos token {EOS_TOKEN!r}")
        self.eos_token_id = eos

    def __call__(self, image: Image.Image, prompt: str) -> ProcessedInputs:
        pixel_values, image_grid_thw, n = preprocess_image(image)
        text = build_prompt(prompt, n)
        enc = self.tokenizer.encode(text, add_special_tokens=False)
        ids = enc.ids
        n_img_ids = sum(1 for i in ids if i == self.image_token_id)
        if n_img_ids != n:  # pragma: no cover - guards a tokenizer/template drift
            raise ValueError(
                f"image-token count mismatch: tokenized {n_img_ids} ids == "
                f"{self.image_token_id} but preprocessor expects {n}. The chat "
                "template or tokenizer special tokens are out of sync."
            )
        input_ids = np.array([ids], dtype=np.int64)
        return ProcessedInputs(
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            input_ids=input_ids,
            num_image_tokens=n,
        )

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode generated token ids back to text."""
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


__all__ = [
    "PaddleOCRVLProcessor",
    "ProcessedInputs",
    "preprocess_image",
    "smart_resize",
    "build_prompt",
    "IMAGE_TOKEN_ID",
    "EOS_TOKEN",
]
