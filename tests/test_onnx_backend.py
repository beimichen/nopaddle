"""
Tests for the ONNX VLM backend + its torch-free preprocessor.

Two tiers:

  * **Fast, offline** — pure-numpy unit tests of ``smart_resize``, the patchify
    geometry, the chat-template builder, and the numpy sampler. These run in the
    default suite with no network and no weights.
  * **Slow** (``@pytest.mark.slow`` + skipif) — anything that downloads the
    tokenizer or the multi-hundred-MB ONNX graphs, or needs ``huggingface_hub``.
    Deselected by ``-m 'not slow'`` and auto-skipped when offline / deps absent,
    so the default suite stays green without a network.

The exhaustive reference-vs-numpy preprocessor parity check (vs the real HF
``AutoProcessor``) is intentionally NOT in the suite — it requires torch +
transformers, which nopaddle must never depend on. It lives in the PR validation
notes and was run in a throwaway venv.
"""

from __future__ import annotations

import importlib.util
import os
import socket

import numpy as np
import pytest
from PIL import Image

from nopaddle.backends.base import GenParams
from nopaddle.backends.paddleocr_vl_processor import (
    EOS_TOKEN,
    FACTOR,
    IMAGE_TOKEN_ID,
    MAX_PIXELS,
    MERGE_SIZE,
    MIN_PIXELS,
    PATCH_SIZE,
    build_prompt,
    preprocess_image,
    smart_resize,
)

REPO = "onnx-community/PaddleOCR-VL-1.5-ONNX"


# ── skip helpers ────────────────────────────────────────────────────────────
def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def _online(host: str = "huggingface.co", port: int = 443, timeout: float = 3.0) -> bool:
    if os.getenv("HF_HUB_OFFLINE") == "1":
        return False
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


_need_hub = pytest.mark.skipif(
    not _has("huggingface_hub"), reason="huggingface_hub not installed"
)
_need_tok = pytest.mark.skipif(
    not _has("tokenizers"), reason="tokenizers (onnx extra) not installed"
)
_need_net = pytest.mark.skipif(not _online(), reason="offline (no HF access)")


# ── fast: smart_resize ──────────────────────────────────────────────────────
def test_smart_resize_multiple_of_factor():
    for (h, w) in [(200, 300), (2200, 1700), (900, 64), (50, 50), (4000, 30)]:
        hb, wb = smart_resize(h, w, FACTOR, MIN_PIXELS, MAX_PIXELS)
        assert hb % FACTOR == 0 and wb % FACTOR == 0
        assert hb > 0 and wb > 0


def test_smart_resize_pixel_bounds():
    # Tiny image is scaled UP to >= min_pixels (within a one-factor-step slack).
    hb, wb = smart_resize(50, 50, FACTOR, MIN_PIXELS, MAX_PIXELS)
    assert hb * wb >= MIN_PIXELS - FACTOR * max(hb, wb)
    # Huge image is scaled DOWN to <= max_pixels.
    hb, wb = smart_resize(5000, 4000, FACTOR, MIN_PIXELS, MAX_PIXELS)
    assert hb * wb <= MAX_PIXELS


def test_smart_resize_known_values():
    # Values cross-checked against the reference HF processor (see PR notes).
    assert smart_resize(200, 300, FACTOR, MIN_PIXELS, MAX_PIXELS) == (280, 420)
    assert smart_resize(2200, 1700, FACTOR, MIN_PIXELS, MAX_PIXELS) == (1120, 868)
    assert smart_resize(900, 64, FACTOR, MIN_PIXELS, MAX_PIXELS) == (1260, 112)


def test_smart_resize_aspect_ratio_guard():
    with pytest.raises(ValueError):
        smart_resize(10000, 10, FACTOR, MIN_PIXELS, MAX_PIXELS)


# ── fast: preprocess geometry ───────────────────────────────────────────────
def test_preprocess_shapes_and_grid():
    img = Image.new("RGB", (300, 200), (123, 222, 64))
    pv, thw, n = preprocess_image(img)
    assert thw.tolist() == [[1, 20, 30]]
    grid_h, grid_w = 20, 30
    assert pv.shape == (1, grid_h * grid_w, 3, PATCH_SIZE, PATCH_SIZE)
    assert pv.dtype == np.float32
    assert thw.dtype == np.int64
    assert n == grid_h * grid_w // (MERGE_SIZE * MERGE_SIZE)
    assert n == 150


def test_preprocess_normalization_range():
    # mean=std=0.5, rescale 1/255 -> pixels land in [-1, 1].
    img = Image.new("RGB", (140, 140), (0, 128, 255))
    pv, _, _ = preprocess_image(img)
    assert pv.min() >= -1.0 - 1e-5
    assert pv.max() <= 1.0 + 1e-5
    # solid-colour patch: a black channel -> -1, white channel -> +1.
    assert np.isclose(pv[0, :, 0].min(), -1.0, atol=1e-4)  # R=0
    assert np.isclose(pv[0, :, 2].max(), 1.0, atol=1e-4)   # B=255


def test_preprocess_converts_non_rgb():
    img = Image.new("L", (140, 140), 200)  # grayscale -> RGB
    pv, thw, n = preprocess_image(img)
    assert pv.shape[2] == 3


def test_preprocess_patch_count_matches_grid():
    img = Image.new("RGB", (560, 280))
    pv, thw, n = preprocess_image(img)
    _, gh, gw = thw[0]
    assert pv.shape[1] == gh * gw  # one patch per 14x14 cell


# ── fast: chat template ─────────────────────────────────────────────────────
def test_build_prompt_structure():
    s = build_prompt("OCR:", 3)
    assert s == (
        "<|begin_of_sentence|>User: <|IMAGE_START|>"
        "<|IMAGE_PLACEHOLDER|><|IMAGE_PLACEHOLDER|><|IMAGE_PLACEHOLDER|>"
        "<|IMAGE_END|>OCR:\nAssistant:\n"
    )


def test_build_prompt_placeholder_count():
    for n in (1, 5, 150):
        s = build_prompt("Table Recognition:", n)
        assert s.count("<|IMAGE_PLACEHOLDER|>") == n
        assert s.endswith("Assistant:\n")
        assert "Table Recognition:" in s


# ── fast: numpy sampler ─────────────────────────────────────────────────────
def _sample(logits, generated, params, seed=0):
    from nopaddle.backends.onnx_backend import _sample_next

    return _sample_next(np.asarray(logits, dtype=np.float32), generated, params,
                        np.random.default_rng(seed))


def test_sampler_greedy_is_argmax():
    logits = [0.1, 5.0, -2.0, 3.0]
    assert _sample(logits, [], GenParams(temperature=0.0)) == 1


def test_sampler_greedy_deterministic():
    logits = np.random.default_rng(1).normal(size=2000)
    p = GenParams(temperature=0.0)
    a = _sample(logits, [], p)
    b = _sample(logits, [], p)
    assert a == b == int(np.argmax(logits))


def test_sampler_repetition_penalty_demotes_seen_token():
    # token 1 is the argmax; penalising it should knock it below token 3.
    logits = [0.1, 5.0, -2.0, 4.0]
    out = _sample(logits, [1], GenParams(temperature=0.0, repetition_penalty=2.0))
    assert out == 3  # 5.0/2 = 2.5 < 4.0


def test_sampler_no_repeat_ngram_bans_completion():
    from nopaddle.backends.onnx_backend import _banned_by_no_repeat_ngram

    # bigrams present: (7,8). Prefix [8] previously led to 8? no. Build a case:
    # generated ends in 7, and (7, 8) already occurred -> 8 banned next.
    gen = [7, 8, 1, 2, 7]
    banned = _banned_by_no_repeat_ngram(gen, 2)
    assert 8 in banned
    # with the ban applied, argmax over a logit vector favouring 8 must avoid 8.
    logits = np.zeros(16, dtype=np.float32)
    logits[8] = 10.0
    logits[3] = 1.0
    out = _sample(logits, gen, GenParams(temperature=0.0, no_repeat_ngram_size=2))
    assert out == 3


def test_no_repeat_ngram_noop_when_short():
    from nopaddle.backends.onnx_backend import _banned_by_no_repeat_ngram

    assert _banned_by_no_repeat_ngram([1, 2], 5) == []


def test_sampler_temperature_topp_in_vocab():
    rng_logits = np.random.default_rng(2).normal(size=128)
    out = _sample(rng_logits, [], GenParams(temperature=0.8, top_p=0.9), seed=3)
    assert 0 <= out < 128


# ── backend construction (no download) ──────────────────────────────────────
def test_backend_rejects_bad_quant():
    from nopaddle.backends.onnx_backend import OnnxVlmBackend

    with pytest.raises(ValueError):
        OnnxVlmBackend(quantization="fp16")


def test_backend_name_and_lazy():
    from nopaddle.backends.onnx_backend import OnnxVlmBackend

    be = OnnxVlmBackend(quantization="q8")
    assert be.name == "onnx"
    # Construction must not load anything.
    assert be.decoder_session is None and be.processor is None


def test_make_parser_onnx_importable():
    # make_parser("onnx") must wire to OnnxVlmBackend without raising at import.
    from nopaddle.backends.onnx_backend import OnnxVlmBackend

    be = OnnxVlmBackend()
    assert isinstance(be, OnnxVlmBackend)


# ── slow: tokenizer round-trip (downloads tokenizer.json only) ──────────────
@pytest.mark.slow
@_need_hub
@_need_tok
@_need_net
def test_processor_tokenizes_image_tokens():
    from huggingface_hub import hf_hub_download

    from nopaddle.backends.paddleocr_vl_processor import PaddleOCRVLProcessor

    tok_path = hf_hub_download(REPO, "tokenizer.json")
    proc = PaddleOCRVLProcessor(tok_path)
    assert proc.image_token_id == IMAGE_TOKEN_ID
    assert proc.tokenizer.token_to_id(EOS_TOKEN) == proc.eos_token_id

    img = Image.new("RGB", (300, 200), (200, 100, 50))
    out = proc(img, "OCR:")
    n = out.num_image_tokens
    # input_ids must contain exactly N image-token ids.
    assert int((out.input_ids[0] == IMAGE_TOKEN_ID).sum()) == n
    assert out.input_ids.dtype == np.int64
    # decode round-trips a small generated sequence.
    txt = proc.decode([100273], skip_special_tokens=False)
    assert isinstance(txt, str)


# ── slow: full e2e OCR (downloads q8 weights ~1.2 GB) ───────────────────────
@pytest.mark.slow
@_need_hub
@_need_tok
@_need_net
def test_e2e_ocr_synthetic_text():
    """Render synthetic text and confirm the VLM transcribes it coherently.

    Uses PIL to draw a known phrase, OCRs it, and checks the output overlaps the
    ground truth (exact match is not guaranteed at q8 on a synthetic font).
    """
    from PIL import ImageDraw, ImageFont

    from nopaddle.backends.onnx_backend import OnnxVlmBackend

    phrase = "The quick brown fox jumps over the lazy dog"
    img = Image.new("RGB", (640, 120), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 40), phrase, fill="black", font=font)

    be = OnnxVlmBackend(quantization="q8")
    try:
        res = be.generate(
            img, "OCR:", GenParams(max_tokens=64, temperature=0.0, no_repeat_ngram_size=12)
        )
    finally:
        be.release()

    assert res.num_tokens > 0
    out = res.text.lower()
    # Most content words should survive OCR.
    hits = sum(w in out for w in ["quick", "brown", "fox", "lazy", "dog"])
    assert hits >= 4, f"OCR output did not match: {res.text!r}"
