"""
API VLM backend — hosted, OpenAI-compatible vision models (optional, paid).

Sends a cropped region image + a task prompt to a hosted multimodal LLM via the
OpenAI-compatible Chat Completions API, and returns the text. One ``openai``
client serves every provider — only base_url / key / model and a couple of
per-model quirks differ.

Model selection is RESTRICTED to a curated, vision-capable allow-list
(:class:`ApiModel`); the **provider is inferred from the chosen model**, so an
invalid provider/model pairing is unrepresentable. A guarded *custom* path (an
explicit ``base_url`` + model + key) reaches self-hosted / third-party
OpenAI-compatible vision endpoints (OpenRouter, Together, a local vLLM,
DeepSeek-VL, ...) — vision support there is the caller's responsibility.

DeepSeek's *hosted* API (api.deepseek.com) is text-only — no image input — so it
is intentionally absent from the allow-list; reach DeepSeek-VL via the custom
path against a host that actually serves it.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import random
import time
from dataclasses import dataclass
from enum import Enum

from PIL import Image

from .base import GenParams, GenResult, VlmBackend
from .errors import ApiErrorKind, FatalBackendError, TransientBackendError

logger = logging.getLogger(__name__)

_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"


class ApiModel(str, Enum):
    """Curated, vision-capable, currently-available hosted models (2026-06).

    These are the only models surfaced by default; the provider, endpoint, and
    per-model quirks are derived from the registry below. (Just constants —
    update as provider lineups shift.)
    """
    # ── Google Gemini (OpenAI-compatible endpoint) ──
    GEMINI_25_FLASH_LITE = "gemini-2.5-flash-lite"   # cheap default
    GEMINI_25_FLASH = "gemini-2.5-flash"             # dense tables / formulas
    GEMINI_25_PRO = "gemini-2.5-pro"                 # premium (thinking can't be disabled)
    # ── OpenAI ──
    GPT_4O_MINI = "gpt-4o-mini"                      # cheapest
    GPT_5_4_MINI = "gpt-5.4-mini"                    # best price/accuracy mini
    GPT_4O = "gpt-4o"                                # reliable workhorse
    GPT_5_5 = "gpt-5.5"                              # premium / hardest crops


@dataclass(frozen=True)
class _ModelSpec:
    provider: str                  # "openai" | "gemini"
    base_url: str | None           # None = OpenAI default endpoint
    key_envs: tuple[str, ...]      # API-key env vars, first one set wins
    reasoning_effort: str | None   # sent via extra_body, or None to omit
    image_detail: str | None       # image_url 'detail' (OpenAI only), or None


# Gemini 2.5 Flash/Flash-Lite support reasoning_effort="none" (suppress the
# hidden thinking budget that would otherwise eat max tokens → empty output).
# 2.5 Pro can NOT disable thinking, so we omit it there.
_REGISTRY: dict[ApiModel, _ModelSpec] = {
    ApiModel.GEMINI_25_FLASH_LITE: _ModelSpec("gemini", _GEMINI_BASE, ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "none", None),
    ApiModel.GEMINI_25_FLASH:      _ModelSpec("gemini", _GEMINI_BASE, ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "none", None),
    ApiModel.GEMINI_25_PRO:        _ModelSpec("gemini", _GEMINI_BASE, ("GEMINI_API_KEY", "GOOGLE_API_KEY"), None, None),
    ApiModel.GPT_4O_MINI:          _ModelSpec("openai", None, ("OPENAI_API_KEY",), None, "high"),
    ApiModel.GPT_5_4_MINI:         _ModelSpec("openai", None, ("OPENAI_API_KEY",), None, "high"),
    ApiModel.GPT_4O:               _ModelSpec("openai", None, ("OPENAI_API_KEY",), None, "high"),
    ApiModel.GPT_5_5:              _ModelSpec("openai", None, ("OPENAI_API_KEY",), None, "high"),
}

_MODEL_VALUES = frozenset(m.value for m in ApiModel)
DEFAULT_MODEL = ApiModel.GEMINI_25_FLASH_LITE.value


def _first_env(names: tuple[str, ...]) -> str | None:
    for n in names:
        v = os.getenv(n)
        if v:
            return v
    return None


# Substrings that mark a 429/400 as a BILLING/quota problem (FATAL), not a
# retryable rate limit. OpenAI uses code "insufficient_quota"; Gemini funnels
# credits-depleted / per-day-exhausted into RESOURCE_EXHAUSTED message text.
_QUOTA_MARKERS = (
    "insufficient_quota", "prepayment credits", "credits are depleted",
    "exceeded your current quota", "check your plan and billing",
    "per_day", "perday", "daily limit",
)


def _err_body(exc) -> tuple[str, str, str]:
    """Return (gemini_status, lowercased_message, error_code) from an API error body."""
    body = getattr(exc, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(err, dict):
        err = {}
    return (
        str(err.get("status") or ""),
        str(err.get("message") or exc or "").lower(),
        str(err.get("code") or ""),
    )


def _parse_retry_after(response) -> float | None:
    """Seconds to wait from Retry-After / retry-after-ms headers, if present."""
    if response is None:
        return None
    try:
        headers = response.headers
    except Exception:  # pragma: no cover - defensive
        return None
    ms = headers.get("retry-after-ms")
    if ms:
        try:
            return float(ms) / 1000.0
        except ValueError:
            pass
    ra = headers.get("retry-after")
    if ra:
        try:
            return float(ra)
        except ValueError:
            return None
    return None


def _backoff(attempt: int, retry_after: float | None) -> float:
    if retry_after is not None:
        return min(float(retry_after), 8.0)
    return min(0.5 * (2 ** attempt), 8.0) + random.uniform(0.0, 0.25)


def classify(exc, provider: str = "VLM"):
    """Map an ``openai`` SDK exception to a Transient/Fatal backend error.

    HTTP status alone is insufficient for 429 (rate-limit vs quota/credits) and
    400 (bad payload vs Gemini billing-not-enabled): the provider body decides.
    Works for OpenAI and Gemini (the OpenAI-compatible shim surfaces Gemini's
    canonical ``status`` + message in ``exc.body``).
    """
    import openai

    # No HTTP response → network/timeout. Always transient.
    if isinstance(exc, openai.APITimeoutError):
        return TransientBackendError(
            f"{provider} request timed out. Retrying; raise the timeout or shrink "
            "the crop if it persists.",
            kind=ApiErrorKind.TIMEOUT, provider=provider, cause=exc)
    if isinstance(exc, openai.APIConnectionError):
        return TransientBackendError(
            f"Could not reach {provider} (network error). Retrying; check "
            "connectivity/DNS/proxy if it persists.",
            kind=ApiErrorKind.CONNECTION, provider=provider, cause=exc)
    if not isinstance(exc, openai.APIStatusError):
        return FatalBackendError(
            f"Unexpected {provider} error: {exc}",
            kind=ApiErrorKind.UNKNOWN, provider=provider, cause=exc)

    status = exc.status_code
    g_status, g_msg, b_code = _err_body(exc)
    code = (getattr(exc, "code", None) or b_code or "").lower()
    response = getattr(exc, "response", None)
    try:
        should_retry = response.headers.get("x-should-retry") if response is not None else None
    except Exception:  # pragma: no cover - defensive
        should_retry = None

    if should_retry == "false":
        return FatalBackendError(
            f"{provider} signaled no-retry ({status}).",
            kind=ApiErrorKind.BAD_REQUEST, provider=provider, cause=exc)

    # 429 — the load-bearing split. Same exception class; body decides.
    if status == 429:
        if code == "insufficient_quota" or any(m in g_msg for m in _QUOTA_MARKERS):
            return FatalBackendError(
                f"{provider} quota/credits exhausted. This is a BILLING problem — "
                "add credits or raise your plan/quota; retrying will not help.",
                kind=ApiErrorKind.INSUFFICIENT_QUOTA, provider=provider, cause=exc)
        err = TransientBackendError(
            f"{provider} rate-limited (429). Backing off and retrying; reduce "
            "concurrency if it persists.",
            kind=ApiErrorKind.RATE_LIMIT, provider=provider, cause=exc)
        err.retry_after = _parse_retry_after(response)
        return err

    # 400 — Gemini hides "billing not enabled" as 400 FAILED_PRECONDITION.
    if status == 400:
        if g_status == "FAILED_PRECONDITION":
            return FatalBackendError(
                f"{provider}: billing is not enabled for this key/project (or the "
                "free tier is unavailable in your region). Enable billing in "
                "Google AI Studio.",
                kind=ApiErrorKind.BILLING_NOT_ENABLED, provider=provider, cause=exc)
        return FatalBackendError(
            f"{provider} rejected the request (400): malformed params or oversized "
            "image/context. Fix the payload; retrying will not help.",
            kind=ApiErrorKind.BAD_REQUEST, provider=provider, cause=exc)

    if status == 401:
        return FatalBackendError(
            f"{provider} authentication failed (401): the API key is missing, "
            "invalid, or expired. Check the configured key.",
            kind=ApiErrorKind.AUTHENTICATION, provider=provider, cause=exc)
    if status == 403:
        if "cachedcontent not found" in g_msg:
            return TransientBackendError(
                f"{provider} stale cache handle (403); recreate cache and retry.",
                kind=ApiErrorKind.STALE_CACHE, provider=provider, cause=exc)
        return FatalBackendError(
            f"{provider} denied access (403): unsupported region, or the key lacks "
            "permission for this model.",
            kind=ApiErrorKind.PERMISSION_DENIED, provider=provider, cause=exc)
    if status == 404:
        return FatalBackendError(
            f"{provider}: model or endpoint not found (404). The model id or "
            "base_url is wrong/retired. Fix the model id.",
            kind=ApiErrorKind.NOT_FOUND, provider=provider, cause=exc)
    if status == 422:
        return FatalBackendError(
            f"{provider} could not process the request (422). Fix the request content.",
            kind=ApiErrorKind.UNPROCESSABLE, provider=provider, cause=exc)

    # Transient by status: explicit retry directive, 408/409, or any 5xx.
    if should_retry == "true" or status in (408, 409) or status >= 500:
        kind = (
            ApiErrorKind.SERVICE_UNAVAILABLE if status == 503
            else ApiErrorKind.REQUEST_TIMEOUT if status == 408
            else ApiErrorKind.CONFLICT if status == 409
            else ApiErrorKind.SERVER_ERROR
        )
        return TransientBackendError(
            f"{provider} transient server error ({status}). Retrying with backoff.",
            kind=kind, provider=provider, cause=exc)

    return FatalBackendError(
        f"{provider} error ({status}): {exc}",
        kind=ApiErrorKind.UNKNOWN, provider=provider, cause=exc)


# PaddleOCR-VL's terse task tokens ("OCR:", "Table Recognition:") are
# MODEL-SPECIFIC — that model was trained on them. General-purpose VLMs don't
# understand them (Gemini reads "Table Recognition:" as a request for bounding-
# box object detection and returns box_2d JSON). So the API backend translates
# each task into an explicit natural-language instruction.
_API_PROMPTS = {
    "OCR:": (
        "Transcribe ALL text in this image exactly as it appears, preserving "
        "reading order and line breaks. Return ONLY the transcribed text — no "
        "commentary, no code fences."
    ),
    "Table Recognition:": (
        "Convert the table in this image into GitHub-Flavored Markdown (pipe rows "
        "with a header separator row). Preserve every cell's text exactly. Return "
        "ONLY the Markdown table — no commentary, no code fences."
    ),
    "Formula Recognition:": (
        "Transcribe the mathematical expression in this image as a single line of "
        "LaTeX. Return ONLY the LaTeX — no surrounding $ delimiters, no commentary."
    ),
}


def _strip_fences(text: str) -> str:
    """Strip a leading/trailing Markdown code fence the model may wrap output in."""
    t = text.strip()
    if t.startswith("```"):
        nl = t.find("\n")
        t = t[nl + 1:] if nl != -1 else t[3:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


class ApiVlmBackend(VlmBackend):
    """Hosted vision-LLM backend over the OpenAI-compatible Chat API."""

    name = "api"
    concurrent_safe = True  # openai client is thread-safe; calls are network-bound

    def __init__(
        self,
        model: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
    ):
        model = model or os.getenv("NOPADDLE_API_MODEL") or DEFAULT_MODEL
        base_url_env = os.getenv("NOPADDLE_API_BASE_URL")

        if base_url or base_url_env or model not in _MODEL_VALUES:
            # ── custom OpenAI-compatible endpoint (guarded) ──
            self.is_custom = True
            self.provider = "custom"
            self.model = model
            self.base_url = base_url or base_url_env
            if not self.base_url:
                raise ValueError(
                    f"model {model!r} is not in the curated allow-list "
                    f"({sorted(_MODEL_VALUES)}). To use a custom OpenAI-compatible "
                    "vision endpoint, also pass base_url= or set NOPADDLE_API_BASE_URL."
                )
            self._api_key = api_key or os.getenv("NOPADDLE_API_KEY") or os.getenv("OPENAI_API_KEY")
            if not self._api_key:
                raise ValueError("custom endpoint: set NOPADDLE_API_KEY (or pass api_key=).")
            self.reasoning_effort = None
            self.image_detail = None
            logger.warning(
                "ApiVlmBackend: custom endpoint %s model=%r — vision support is NOT "
                "validated for custom models.", self.base_url, model,
            )
        else:
            # ── curated model; provider inferred ──
            spec = _REGISTRY[ApiModel(model)]
            self.is_custom = False
            self.provider = spec.provider
            self.model = model
            self.base_url = spec.base_url
            self.reasoning_effort = spec.reasoning_effort
            self.image_detail = spec.image_detail
            self._api_key = api_key or _first_env(spec.key_envs)
            if not self._api_key:
                raise ValueError(
                    f"{' or '.join(spec.key_envs)} not set for model {model!r}."
                )

        self.timeout = timeout
        self._client = None

    def load(self) -> None:
        """Create the OpenAI-compatible client. Idempotent."""
        if self._client is not None:
            return
        try:
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover - dependency hint
            raise RuntimeError(
                "the API backend needs the 'openai' package: pip install 'nopaddle[api]'"
            ) from e
        # max_retries=0: we run our own retry loop in _call() so a FATAL 429
        # (insufficient_quota / depleted credits) isn't retried twice before it
        # surfaces. Genuine transient retries happen there, classified.
        self._client = OpenAI(
            api_key=self._api_key, base_url=self.base_url,
            timeout=self.timeout, max_retries=0,
        )

    def generate(self, image: Image.Image, prompt: str, params: GenParams) -> GenResult:
        self.load()

        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        image_url: dict = {"url": data_url}
        if self.image_detail:  # OpenAI only; Gemini ignores/omits
            image_url["detail"] = self.image_detail

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": _API_PROMPTS.get(prompt, prompt)},
                {"type": "image_url", "image_url": image_url},
            ],
        }]
        # Lowest-common-denominator params: temperature + max tokens only.
        # No frequency/presence penalty (corrupts repeated table cells); the
        # parser's own dedup post-passes handle repetition.
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": params.temperature,
            "max_completion_tokens": params.max_tokens,
        }
        if self.reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}

        resp = self._call(kwargs)
        choice = resp.choices[0]
        text = _strip_fences(choice.message.content or "")
        usage = getattr(resp, "usage", None)
        num_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        # finish_reason=="length" → truncated; signal hit_limit to the parser's
        # retry ladder even if usage is missing.
        if getattr(choice, "finish_reason", None) == "length":
            num_tokens = max(num_tokens, params.max_tokens)
        return GenResult(text=text, num_tokens=num_tokens)

    def _call(self, kwargs: dict, max_retries: int = 2):
        """``create()`` with our own transient-retry loop (client has max_retries=0).

        FATAL errors raise immediately; TRANSIENT errors retry with backoff
        (honoring Retry-After), then raise once exhausted so the parser can
        degrade just this region.
        """
        import openai
        attempt = 0
        while True:
            try:
                return self._client.chat.completions.create(**kwargs)
            except openai.OpenAIError as exc:
                err = classify(exc, self.provider)
                if isinstance(err, FatalBackendError) or attempt >= max_retries:
                    raise err from exc
                time.sleep(_backoff(attempt, err.retry_after))
                attempt += 1

    def release(self) -> None:
        self._client = None


__all__ = ["ApiVlmBackend", "ApiModel", "DEFAULT_MODEL", "classify"]
