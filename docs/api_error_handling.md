# ApiVlmBackend Error Handling Design

## 1) Taxonomy Table

The load-bearing rule: **never classify a 429 (or a 400) by HTTP status alone.** For OpenAI read `e.code`/`e.type`; for Gemini (OpenAI-compat shim) read `e.body['error']['status']` + `e.body['error']['message']`. ([openai _exceptions.py](https://github.com/openai/openai-python/blob/main/src/openai/_exceptions.py), [Gemini troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting), [Google API error model / AIP-193](https://google.aip.dev/193))

| Failure | Class | openai SDK exception | Disambiguator (field to read) |
|---|---|---|---|
| Network/DNS/TLS/reset (no response) | TRANSIENT | `APIConnectionError` | no `status_code`; `isinstance` |
| Client timeout | TRANSIENT | `APITimeoutError` (⊂ APIConnectionError) | `isinstance(e, APITimeoutError)` |
| 400 invalid_request / oversized image / context_length / Gemini `INVALID_ARGUMENT` | FATAL | `BadRequestError` (400) | `status==400` & body status `INVALID_ARGUMENT` |
| 400 Gemini `FAILED_PRECONDITION` (billing not enabled / free tier not in region) | FATAL | `BadRequestError` (400) | `status==400` **AND** `body['error']['status']=='FAILED_PRECONDITION'` |
| 401 invalid/missing/expired key | FATAL | `AuthenticationError` (401) | `status==401` |
| 403 region unsupported / key lacks scope / Gemini `PERMISSION_DENIED` | FATAL | `PermissionDeniedError` (403) | `status==403` (see Gemini stale-cache exception in §note) |
| 404 model_not_found / wrong base_url | FATAL | `NotFoundError` (404) | `status==404` |
| 408 server request timeout | TRANSIENT | `APIStatusError` (408) | `status==408` (SDK auto-retries) |
| 409 conflict / lock timeout | TRANSIENT | `ConflictError` (409) | `status==409` (SDK auto-retries) |
| 422 semantically unprocessable | FATAL | `UnprocessableEntityError` (422) | `status==422` (SDK does **not** retry) |
| **429 rate limit (RPM/TPM)** | **TRANSIENT** | `RateLimitError` (429) | **OpenAI:** `e.code=='rate_limit_exceeded'` · **Gemini:** body status `RESOURCE_EXHAUSTED` with per-minute metric / no billing language; honor `Retry-After` |
| **429 quota / credits depleted** | **FATAL** | `RateLimitError` (429) — **same class** | **OpenAI:** `e.code=='insufficient_quota'` · **Gemini:** `RESOURCE_EXHAUSTED` + message has `'prepayment credits'`/`'depleted'`/`'exceeded your current quota'`/per-day metric |
| 500 INTERNAL | TRANSIENT | `InternalServerError` (≥500) | `status>=500` (see large-input note) |
| 503 UNAVAILABLE / overloaded | TRANSIENT | `InternalServerError` (503) | `status==503` |
| 504 DEADLINE_EXCEEDED | TRANSIENT | `InternalServerError` (504) | `status==504` (oversized prompt if recurring) |
| any non-2xx fallback | by status | `APIStatusError` | `{408,409,429,≥500}`→TRANSIENT else FATAL |
| `x-should-retry` header present | OVERRIDE | — | `true`→retry, `false`→fail-fast, **overrides all above** ([_base_client.py](https://github.com/openai/openai-python/blob/main/src/openai/_base_client.py)) |

The two FATAL/TRANSIENT collisions are **429 RESOURCE_EXHAUSTED** (rate-limit vs credits) and **400** (bad payload vs Gemini billing). Both halves of each pair surface as the **same** exception class — only the body distinguishes them. ([OpenAI error-codes](https://platform.openai.com/docs/guides/error-codes), [OpenAI 429 quota thread](https://community.openai.com/t/error-code-429-you-exceeded-your-current-quota-please-check-your-plan-and-billing-details/649547), [Gemini prepayment-credits-depleted thread](https://discuss.ai.google.dev/t/gemini-api-tier-1-postpay-project-still-returns-prepayment-credits-are-depleted/165579))

## 2) Exception Design

Backend-neutral hierarchy so mlx/onnx backends raise the *same* types — the parser never imports `openai`.

```python
# nopaddle/vlm/errors.py  — backend-neutral

class VlmBackendError(Exception):
    """Base. Carries an actionable user_message + machine-readable code."""
    def __init__(self, user_message: str, *, code: str, provider: str = "VLM",
                 status: int | None = None, cause: Exception | None = None):
        super().__init__(user_message)
        self.user_message = user_message
        self.code = code            # e.g. "insufficient_quota", "model_not_found"
        self.provider = provider
        self.status = status
        self.__cause__ = cause

class TransientBackendError(VlmBackendError):
    """Retryable: SDK retries exhausted OR a non-OpenAI backend hiccup.
    Parser: log, emit placeholder region, continue the document."""
    retry_after: float | None = None

class FatalBackendError(VlmBackendError):
    """Unrecoverable config/billing/bad-request. Parser: abort the whole parse."""
```

`classify()` — branch on `status_code`, then second-level branch the body for 400 and 429. ([_exceptions.py](https://github.com/openai/openai-python/blob/main/src/openai/_exceptions.py), [Gemini openai-compat](https://ai.google.dev/gemini-api/docs/openai))

```python
# nopaddle/vlm/openai_classify.py
import openai

# Gemini funnels billing into 429 RESOURCE_EXHAUSTED and 400 FAILED_PRECONDITION;
# its message strings are the only machine signal through the compat shim.
_QUOTA_MARKERS = ("insufficient_quota", "prepayment credits", "credits are depleted",
                  "exceeded your current quota", "check your plan and billing",
                  "per_day", "perday", "daily limit", "billing")

def _body(e):
    b = getattr(e, "body", None) or {}
    err = b.get("error", b) if isinstance(b, dict) else {}
    return (err.get("status") or "", (err.get("message") or "").lower())

def classify(e: Exception, provider: str = "VLM") -> VlmBackendError:
    P = lambda m, code, **k: (m, code, k)  # readability

    # 1) No response → network/timeout. Always transient.
    if isinstance(e, openai.APITimeoutError):
        return TransientBackendError(f"{provider} request timed out client-side. "
            "Retrying; raise timeout or shrink the image/prompt if it persists.",
            code="timeout", provider=provider, cause=e)
    if isinstance(e, openai.APIConnectionError):
        return TransientBackendError(f"Could not reach {provider} (network error). "
            "Retrying; check connectivity/DNS/proxy if it persists.",
            code="connection", provider=provider, cause=e)

    if not isinstance(e, openai.APIStatusError):
        return FatalBackendError(f"Unexpected {provider} error: {e}",
            code="unknown", provider=provider, cause=e)

    status = e.status_code
    g_status, g_msg = _body(e)
    oa_code = (getattr(e, "code", None) or "").lower()

    # 2) Server's explicit retry directive overrides everything.
    hdr = (e.response.headers.get("x-should-retry") if e.response is not None else None)
    if hdr == "false":
        return FatalBackendError(f"{provider} signaled no-retry (x-should-retry=false).",
            code="no_retry", provider=provider, status=status, cause=e)
    if hdr == "true":
        return TransientBackendError(f"{provider} signaled retry (x-should-retry=true).",
            code="should_retry", provider=provider, status=status, cause=e)

    # 3) 429 SPLIT — the load-bearing branch. Same class, body decides.
    if status == 429:
        is_quota = (oa_code == "insufficient_quota"
                    or any(m in g_msg for m in _QUOTA_MARKERS))
        if is_quota:
            return FatalBackendError(
                f"{provider} quota/credits exhausted (insufficient_quota / "
                "depleted prepayment credits). This is a BILLING problem — add "
                "credits or raise the plan/quota. Retrying will not help.",
                code="insufficient_quota", provider=provider, status=429, cause=e)
        err = TransientBackendError(
            f"{provider} rate-limited (429). Backing off and retrying; "
            "reduce concurrency if it persists across the batch.",
            code="rate_limit", provider=provider, status=429, cause=e)
        err.retry_after = _parse_retry_after(e.response)  # retry-after-ms > retry-after > date
        return err

    # 4) 400 SPLIT — Gemini billing-not-enabled hides as 400 FAILED_PRECONDITION.
    if status == 400:
        if g_status == "FAILED_PRECONDITION":
            return FatalBackendError(
                f"{provider}: billing is not enabled for this key/project (or free "
                "tier unavailable in your region). Enable billing in Google AI Studio.",
                code="billing_not_enabled", provider=provider, status=400, cause=e)
        return FatalBackendError(
            f"{provider} rejected the request as invalid (400): malformed params or "
            "oversized image/context. Fix the payload; retrying will not help.",
            code="bad_request", provider=provider, status=400, cause=e)

    # 5) Other deterministic 4xx → FATAL with specific messages.
    if status == 401:
        return FatalBackendError(f"{provider} auth failed (401): API key is missing, "
            "invalid, or expired. Check the configured key.",
            code="auth", provider=provider, status=401, cause=e)
    if status == 403:
        # Gemini stale-cache 403 ('CachedContent not found') is recoverable; treat transient.
        if "cachedcontent not found" in g_msg:
            return TransientBackendError(f"{provider} stale cache handle (403). "
                "Recreate cache and retry.", code="stale_cache",
                provider=provider, status=403, cause=e)
        return FatalBackendError(f"{provider} denied access (403): unsupported region "
            "or the key lacks permission for this model. Fix key perms or region.",
            code="permission", provider=provider, status=403, cause=e)
    if status == 404:
        return FatalBackendError(f"{provider}: model or endpoint not found (404). The "
            "model id or base_url is wrong/retired/not enabled. Fix the model id.",
            code="model_not_found", provider=provider, status=404, cause=e)
    if status == 422:
        return FatalBackendError(f"{provider} could not process the request (422): "
            "well-formed but semantically invalid. Fix the request content.",
            code="unprocessable", provider=provider, status=422, cause=e)

    # 6) Transient-by-status: 408, 409, >=500.
    if status in (408, 409) or status >= 500:
        return TransientBackendError(f"{provider} transient server/conflict error "
            f"({status}). Retrying with backoff; reduce request size if a >=500 "
            "recurs on the same large input.", code=f"http_{status}",
            provider=provider, status=status, cause=e)

    # 7) Fallback: unknown 4xx → fatal.
    return FatalBackendError(f"{provider} error (HTTP {status}). Failing fast.",
        code=f"http_{status}", provider=provider, status=status, cause=e)
```

Key correctness point: `insufficient_quota` and `rate_limit_exceeded` are **both** `openai.RateLimitError(429)` — you must read `e.code`/body, not the class or status. ([_exceptions.py](https://github.com/openai/openai-python/blob/main/src/openai/_exceptions.py))

## 3) Handling Policy

**Backend (`ApiVlmBackend`) — per call:**
- Let the SDK auto-retry the genuinely transient set (408/409/429/≥500, connection, timeout) with its built-in exponential backoff + `Retry-After` honoring. ([SDK README](https://github.com/openai/openai-python/blob/main/README.md))
- **But** set `max_retries=0` (or low) on the OpenAI client and run your own short retry loop, because the SDK auto-retries *every* 429 — including the unrecoverable `insufficient_quota`/credits-depleted — and would burn 2 backed-off attempts before surfacing it. ([_base_client.py `_should_retry`](https://github.com/openai/openai-python/blob/main/src/openai/_base_client.py), [_constants.py `DEFAULT_MAX_RETRIES=2`](https://github.com/openai/openai-python/blob/main/src/openai/_constants.py))

```python
def call(self, request, *, max_retries=2):
    attempt = 0
    while True:
        try:
            return self._client.chat.completions.create(**request)  # client max_retries=0
        except openai.OpenAIError as e:
            err = classify(e, self.provider_name)
            if isinstance(err, FatalBackendError):
                raise err                       # fail fast — never retry
            if attempt >= max_retries:
                raise err                       # transient, retries exhausted
            sleep(_backoff(attempt, err.retry_after))  # 0.5*2^n capped 8s + jitter
            attempt += 1
```

**Parser — per region (backend-neutral; same try/except works for mlx/onnx):**

```python
for region in regions:
    try:
        region.text = backend.call(build_request(region))
    except FatalBackendError as e:
        raise   # ABORT the whole parse immediately — surface e.user_message
    except TransientBackendError as e:
        log.warning("region %s degraded after retries: %s", region.id, e.code)
        region.text = PLACEHOLDER          # e.g. "[VLM unavailable for this region]"
        region.degraded = True
        continue                            # keep processing the rest of the document
```

- **FATAL** (bad key, quota/credits, model_not_found, permission, billing, bad payload, 422): no per-region degrade — every region will fail identically, so abort the whole parse once with the actionable message. Wasting the rest of the document on a guaranteed-failing config error is pure cost.
- **TRANSIENT** (only after SDK + local retries are exhausted): one region is degraded with a placeholder; the document still completes. A transient blip on region 3 shouldn't kill the parse.
- Because the parser only catches `Transient/FatalBackendError`, the **mlx** and **onnx** backends raise the same two types (e.g. OOM → Transient, unsupported-op/missing-weights → Fatal) and the parser logic is unchanged.

## 4) User-Facing Messages (common FATAL cases)

These are the strings to surface verbatim (the backend already obfuscates raw SDK detail to logs per project policy):

- **Missing / invalid / expired key (401):**
  `"{provider} authentication failed: the API key is missing, invalid, or expired. Check the configured key (e.g. OPENAI_API_KEY / GEMINI_API_KEY). Retrying will not help."` ([OpenAI error-codes](https://platform.openai.com/docs/guides/error-codes), [Gemini troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting))

- **Quota / credits depleted (429 `insufficient_quota` / Gemini `RESOURCE_EXHAUSTED` depleted):**
  `"{provider} quota or prepaid credits are exhausted. This is a BILLING problem, not pacing — add credits / raise the project quota / check the plan. Retrying with backoff will NOT recover it; the parse is aborted. Switch providers or top up to continue."` ([OpenAI 429 quota thread](https://community.openai.com/t/error-code-429-you-exceeded-your-current-quota-please-check-your-plan-and-billing-details/649547), [Gemini credits-depleted thread](https://discuss.ai.google.dev/t/gemini-api-tier-1-postpay-project-still-returns-prepayment-credits-are-depleted/165579))

- **Model not found / wrong endpoint (404):**
  `"{provider}: model or endpoint not found. The model id may be wrong/retired/not enabled for this account, or base_url points at the wrong API. Fix the model id (and base_url for the Gemini OpenAI-compat endpoint). Retrying will not help."` ([OpenAI error-codes](https://platform.openai.com/docs/guides/error-codes))

- **Permission / region (403):**
  `"{provider} denied access: this region/country is unsupported, or the API key lacks permission for this model/project. Fix key permissions or routing. Retrying will not help."` ([OpenAI error-codes](https://platform.openai.com/docs/guides/error-codes), [Gemini troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting))

- **Gemini billing not enabled (400 `FAILED_PRECONDITION`):**
  `"Gemini: billing is not enabled for this key/project, or the free tier is unavailable in your region. Enable billing in Google AI Studio. This is a one-time config fix — the region is unusable until then."` ([Gemini troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting))

- **Bad request / oversized image (400 `INVALID_ARGUMENT`) & 422:**
  `"{provider} rejected the request as invalid: malformed parameters or an oversized image/context. This is a code/config bug in how the VLM request is built — fix the payload (downscale the image / reduce the prompt). Retrying unchanged will not help."` ([OpenAI error-codes](https://platform.openai.com/docs/guides/error-codes), [Gemini troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting))
