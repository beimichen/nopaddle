"""
ONNX VLM backend — the all-machine deliverable.

Runs ``onnx-community/PaddleOCR-VL-1.5-ONNX`` (Apache-2.0) on **raw
onnxruntime** with a host-side 3-graph decode loop, so the VLM path stays
**torch-free AND transformers-free**. Only the Rust ``tokenizers`` library is
reused (via :mod:`nopaddle.backends.paddleocr_vl_processor`); image
preprocessing is a numpy/PIL port of the model's SigLIP/NaViT processor.

Three ONNX graphs, orchestrated here:

  1. ``vision_encoder``  pixel_values + image_grid_thw -> image_embeds[N, 1024]
  2. ``embedding``       input_ids -> inputs_embeds[1, S, 1024]
  3. ``decoder``         inputs_embeds + attention_mask + past_kv -> logits, present_kv

The ``image_embeds`` are scattered into ``inputs_embeds`` at the positions where
``input_ids == image_token_id`` (100295). Decode is greedy/sampled with a numpy
sampler (temperature, top_p, repetition_penalty, no_repeat_ngram_size) driven by
:class:`GenParams`. KV-cache makes decode O(n).

Quantization variants (``quantization`` ctor arg): ``fp32`` (best fidelity, ~3.6
GB, requires the ``.onnx.data`` sidecars), ``q8`` (default, ~1.2 GB), ``q4``
(smallest, fidelity-degraded), ``quint8``. The embedding graph has no quantized
variant and is always loaded fp32 (~424 MB).
"""

from __future__ import annotations

import gc
import logging
import os

import numpy as np
from PIL import Image

from .base import GenParams, GenResult, VlmBackend

logger = logging.getLogger(__name__)

DEFAULT_ONNX_REPO = "onnx-community/PaddleOCR-VL-1.5-ONNX"

# config.json: 18 layers, 2 KV heads, head_dim 128.
NUM_LAYERS = 18
NUM_KV_HEADS = 2
HEAD_DIM = 128

# Per-quant ONNX filenames for the vision encoder + decoder. The embedding graph
# has no quantized variant — it is always the fp32 one (+ its .data sidecar).
_VISION_FILE = {
    "fp32": "onnx/vision_encoder.onnx",
    "q8": "onnx/vision_encoder_q8.onnx",
    "q4": "onnx/vision_encoder_q4.onnx",
    "quint8": "onnx/vision_encoder_q8.onnx",  # no quint8 vision variant; reuse q8
}
_DECODER_FILE = {
    "fp32": "onnx/decoder.onnx",
    "q8": "onnx/decoder_q8.onnx",
    "q4": "onnx/decoder_q4.onnx",
    "quint8": "onnx/decoder_quint8.onnx",
}
# Graphs that ship an external-data sidecar (fp32 weights live in .onnx.data).
_SIDECAR = {
    "onnx/vision_encoder.onnx": "onnx/vision_encoder.onnx.data",
    "onnx/decoder.onnx": "onnx/decoder.onnx.data",
    "onnx/embedding.onnx": "onnx/embedding.onnx.data",
}


# ── numpy sampling helpers ──────────────────────────────────────────────────
def _apply_repetition_penalty(
    logits: np.ndarray, generated: list[int], penalty: float
) -> None:
    """In-place HF repetition penalty over already-generated ids.

    logit /= penalty if logit > 0 else logit *= penalty.
    """
    if penalty == 1.0 or not generated:
        return
    ids = np.fromiter(set(generated), dtype=np.int64)
    sel = logits[ids]
    pos = sel > 0
    sel[pos] /= penalty
    sel[~pos] *= penalty
    logits[ids] = sel


def _banned_by_no_repeat_ngram(
    generated: list[int], ngram_size: int
) -> list[int]:
    """Tokens that would complete an n-gram already present in ``generated``.

    HF ``no_repeat_ngram_size`` semantics: the prefix is the last
    ``ngram_size - 1`` generated tokens; any token that has previously followed
    that exact prefix is banned for the next step.
    """
    if ngram_size <= 0 or len(generated) < ngram_size:
        return []
    prefix = tuple(generated[-(ngram_size - 1):]) if ngram_size > 1 else ()
    banned: set = set()
    # Scan every n-gram already fully present in `generated`.
    for start in range(len(generated) - ngram_size + 1):
        gram = generated[start:start + ngram_size]
        if tuple(gram[:-1]) == prefix:
            banned.add(gram[-1])
    return list(banned)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def _sample_next(
    logits: np.ndarray, generated: list[int], params: GenParams, rng: np.random.Generator
) -> int:
    """Pick the next token id from the final-position logits per ``GenParams``.

    Deterministic greedy argmax when ``temperature <= 0``; otherwise temperature
    + nucleus (top_p) sampling. Repetition penalty and no_repeat_ngram are
    applied first (both deterministic).
    """
    logits = logits.astype(np.float64, copy=True)

    if params.repetition_penalty and params.repetition_penalty != 1.0:
        _apply_repetition_penalty(logits, generated, params.repetition_penalty)

    if params.no_repeat_ngram_size:
        banned = _banned_by_no_repeat_ngram(generated, params.no_repeat_ngram_size)
        if banned:
            logits[np.asarray(banned, dtype=np.int64)] = -np.inf

    if params.temperature is None or params.temperature <= 0:
        return int(np.argmax(logits))

    logits = logits / params.temperature
    probs = _softmax(logits)

    top_p = params.top_p if params.top_p is not None else 1.0
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cum = np.cumsum(sorted_probs)
        # Keep the smallest nucleus whose cumulative mass >= top_p (>=1 token).
        cutoff = int(np.searchsorted(cum, top_p)) + 1
        keep = order[:cutoff]
        mask = np.zeros_like(probs)
        mask[keep] = probs[keep]
        s = mask.sum()
        probs = mask / s if s > 0 else probs

    return int(rng.choice(len(probs), p=probs))


class OnnxVlmBackend(VlmBackend):
    """Cross-platform ONNX VLM backend (raw onnxruntime, torch/transformers-free)."""

    name = "onnx"
    concurrent_safe = True  # onnxruntime InferenceSession.run() is thread-safe

    def __init__(
        self,
        model_repo: str = DEFAULT_ONNX_REPO,
        quantization: str | None = None,
        providers: list[str] | None = None,
        seed: int | None = None,
        **kwargs,
    ):
        # Precedence: explicit arg > $NOPADDLE_ONNX_QUANT > "q8".
        quantization = quantization or os.getenv("NOPADDLE_ONNX_QUANT", "q8")
        if quantization not in _DECODER_FILE:
            raise ValueError(
                f"unknown quantization {quantization!r}; "
                f"choose from {sorted(_DECODER_FILE)}"
            )
        self.model_repo = model_repo
        self.quantization = quantization
        self.providers = providers
        self._rng = np.random.default_rng(seed)

        self.vision_session = None
        self.embedding_session = None
        self.decoder_session = None
        self.processor = None

    # ── lifecycle ──────────────────────────────────────────────────────────
    def _resolve_providers(self) -> list[str]:
        if self.providers is not None:
            return self.providers
        try:
            import onnxruntime as ort

            avail = set(ort.get_available_providers())
        except Exception:  # pragma: no cover - ort always importable here
            avail = set()
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    def _download(self, filename: str) -> str:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(self.model_repo, filename)
        # Co-download the external-data sidecar so ort can load fp32 weights.
        if filename in _SIDECAR:
            hf_hub_download(self.model_repo, _SIDECAR[filename])
        return path

    def load(self) -> None:
        """Download (HF cache) + open the 3 ONNX sessions + tokenizer. Idempotent."""
        if self.decoder_session is not None:
            return

        import onnxruntime as ort

        providers = self._resolve_providers()
        logger.info(
            "Loading PaddleOCR-VL ONNX (%s, quant=%s, providers=%s)",
            self.model_repo, self.quantization, providers,
        )

        vision_path = self._download(_VISION_FILE[self.quantization])
        decoder_path = self._download(_DECODER_FILE[self.quantization])
        embedding_path = self._download("onnx/embedding.onnx")
        tokenizer_path = self._download("tokenizer.json")

        so = ort.SessionOptions()
        so.log_severity_level = 3  # warnings+ only

        self.vision_session = ort.InferenceSession(
            vision_path, sess_options=so, providers=providers
        )
        self.embedding_session = ort.InferenceSession(
            embedding_path, sess_options=so, providers=providers
        )
        self.decoder_session = ort.InferenceSession(
            decoder_path, sess_options=so, providers=providers
        )

        from .paddleocr_vl_processor import PaddleOCRVLProcessor

        self.processor = PaddleOCRVLProcessor(tokenizer_path)
        logger.info("PaddleOCR-VL ONNX backend loaded")

    def release(self) -> None:
        """Drop sessions + tokenizer so memory can be reclaimed."""
        self.vision_session = None
        self.embedding_session = None
        self.decoder_session = None
        self.processor = None
        gc.collect()
        logger.info("PaddleOCR-VL ONNX backend released")

    # ── inference ──────────────────────────────────────────────────────────
    def _embed_ids(self, input_ids: np.ndarray) -> np.ndarray:
        """input_ids INT64[1, S] -> inputs_embeds FLOAT[1, S, 1024]."""
        (out,) = self.embedding_session.run(
            ["embeddings"], {"input_ids": input_ids.astype(np.int64)}
        )
        return out

    def _empty_past(self) -> dict[str, np.ndarray]:
        zero = np.zeros((1, NUM_KV_HEADS, 0, HEAD_DIM), dtype=np.float32)
        past: dict[str, np.ndarray] = {}
        for i in range(NUM_LAYERS):
            past[f"past_key_values.{i}.key"] = zero
            past[f"past_key_values.{i}.value"] = zero
        return past

    @staticmethod
    def _present_to_past(present: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            f"past_key_values.{i}.{kv}": present[f"present.{i}.{kv}"]
            for i in range(NUM_LAYERS)
            for kv in ("key", "value")
        }

    def _decoder_outputs(self):
        """Ordered output names: logits + present.{i}.{key,value} for i in 0..17."""
        names = ["logits"]
        for i in range(NUM_LAYERS):
            names.append(f"present.{i}.key")
            names.append(f"present.{i}.value")
        return names

    def generate(
        self, image: Image.Image, prompt: str, params: GenParams
    ) -> GenResult:
        """Run the VLM on one region image with one task prompt.

        Preprocesses the image, splices image embeddings into the token-embed
        stream at the image-token positions, then runs a KV-cached decode loop
        with a numpy sampler. Returns raw text + generated-token count; the
        parser core owns the retry ladder + post-processing.
        """
        self.load()

        proc = self.processor(image, prompt)
        input_ids = proc.input_ids  # [1, S]
        n_image = proc.num_image_tokens

        # 1) token embeddings + 2) image embeddings
        inputs_embeds = self._embed_ids(input_ids)  # [1, S, 1024]
        (image_embeds,) = self.vision_session.run(
            ["image_embeds"],
            {
                "pixel_values": proc.pixel_values.astype(np.float32),
                "image_grid_thw": proc.image_grid_thw.astype(np.int64),
            },
        )  # [N, 1024]

        # 3) scatter image embeds into the text stream at image-token positions
        positions = np.where(input_ids[0] == self.processor.image_token_id)[0]
        if positions.shape[0] != n_image or image_embeds.shape[0] != n_image:
            raise RuntimeError(
                "image-embedding scatter mismatch: "
                f"{positions.shape[0]} placeholder positions, "
                f"{image_embeds.shape[0]} vision rows, expected {n_image}."
            )
        inputs_embeds[0, positions, :] = image_embeds.astype(inputs_embeds.dtype)

        seq_len = input_ids.shape[1]
        output_names = self._decoder_outputs()

        # ── prefill ──
        attention_mask = np.ones((1, seq_len), dtype=np.int64)
        feeds = {
            "inputs_embeds": inputs_embeds.astype(np.float32),
            "attention_mask": attention_mask,
            **self._empty_past(),
        }
        outputs = self.decoder_session.run(output_names, feeds)
        logits = outputs[0]
        present = dict(zip(output_names[1:], outputs[1:], strict=True))
        next_logits = logits[0, -1, :]

        eos_id = self.processor.eos_token_id
        max_tokens = params.max_tokens
        generated: list[int] = []

        # ── decode loop ──
        while len(generated) < max_tokens:
            next_id = _sample_next(next_logits, generated, params, self._rng)
            if next_id == eos_id:
                break
            generated.append(next_id)
            if len(generated) >= max_tokens:
                break

            step_ids = np.array([[next_id]], dtype=np.int64)
            step_embeds = self._embed_ids(step_ids)  # [1, 1, 1024]
            attention_mask = np.concatenate(
                [attention_mask, np.ones((1, 1), dtype=np.int64)], axis=1
            )
            feeds = {
                "inputs_embeds": step_embeds.astype(np.float32),
                "attention_mask": attention_mask,
                **self._present_to_past(present),
            }
            outputs = self.decoder_session.run(output_names, feeds)
            logits = outputs[0]
            present = dict(zip(output_names[1:], outputs[1:], strict=True))
            next_logits = logits[0, -1, :]

        text = self.processor.decode(generated, skip_special_tokens=True)
        return GenResult(text=text, num_tokens=len(generated))


__all__ = ["OnnxVlmBackend", "DEFAULT_ONNX_REPO"]
