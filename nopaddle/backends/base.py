"""
VLM backend contract.

The parser core is written against this interface ONLY — it never imports a
runtime. A backend turns ``(cropped region image, prompt)`` into text. Two
implementations ship:

  * ``OnnxVlmBackend``  — all machines (raw onnxruntime; platform-agnostic)
  * ``ApiVlmBackend``   — a hosted commercial VLM (OpenAI / Gemini; optional)

The parser may also run with ``backend=None``, in which case VLM-bound regions
(math/tables/figures/scanned text) are emitted as bbox-only placeholders. The
born-digital text-layer fast path needs no backend at all.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

from PIL import Image


@dataclass
class GenParams:
    """Backend-neutral generation parameters for a single VLM call.

    The parser builds these (a base call + an escalating retry ladder) and each
    backend translates them into its own runtime's knobs. Backends ignore fields
    they don't support (e.g. a windowed ``repetition_context_size``).
    """
    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    # Hard decode-time block on completing an already-seen n-gram (applied in the
    # ONNX backend's sampler). None disables.
    no_repeat_ngram_size: int | None = None
    # Optional sliding window for repetition_penalty; backends that don't apply a
    # windowed penalty ignore it.
    repetition_context_size: int | None = None


@dataclass
class GenResult:
    """Result of one VLM generate call."""
    text: str
    num_tokens: int = 0

    def hit_limit(self, max_tokens: int) -> bool:
        """True if generation stopped because it ran out of token budget."""
        return bool(self.num_tokens) and self.num_tokens >= max_tokens


class VlmBackend(abc.ABC):
    """A swappable vision-language backend: ``(image, prompt) -> text``."""

    #: Short identifier, e.g. "onnx" / "api".
    name: str = "base"

    #: True if ``generate()`` is safe to call from multiple threads at once. The
    #: parser parallelizes a page's VLM regions only for concurrent-safe backends
    #: (the ONNX + API backends are; a non-thread-safe one sets this False).
    concurrent_safe: bool = False

    def load(self) -> None:  # noqa: B027 — optional override hook, intentionally empty
        """Warm up / load weights. Optional; default is a no-op (lazy load)."""

    @abc.abstractmethod
    def generate(self, image: Image.Image, prompt: str, params: GenParams) -> GenResult:
        """Run the VLM on one region image with one task prompt.

        ``prompt`` is the raw task prompt (e.g. ``"OCR:"``); the backend is
        responsible for building its own chat template / image-token wiring.
        """
        raise NotImplementedError

    def release(self) -> None:  # noqa: B027 — optional override hook, intentionally empty
        """Free weights / caches. Optional; default is a no-op."""


__all__ = ["GenParams", "GenResult", "VlmBackend"]
