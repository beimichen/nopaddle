"""Error taxonomy + graceful-handling tests for the API backend (offline).

Builds real ``openai`` SDK exceptions (so the isinstance branches in classify()
are genuinely exercised) and a mocked client; no network.
"""

import httpx
import pytest
from PIL import Image

from nopaddle.backends.api_backend import ApiVlmBackend, classify
from nopaddle.backends.base import VlmBackend
from nopaddle.backends.errors import (
    ApiErrorKind,
    FatalBackendError,
    TransientBackendError,
)

# These tests build real ``openai`` SDK exceptions to exercise classify(); the
# package ships only with the optional [api] extra. Skip the whole module
# cleanly when it's absent instead of erroring during collection.
openai = pytest.importorskip("openai")


# ── builders for real openai exceptions ──
def _resp(status, headers=None):
    req = httpx.Request("POST", "https://api.test/v1/chat/completions")
    return httpx.Response(status, headers=headers or {}, request=req)


def _status(cls, status, *, body=None, headers=None):
    return cls("err", response=_resp(status, headers), body=body)


def _gbody(status=None, message="", code=None):
    err = {}
    if status:
        err["status"] = status
    if message:
        err["message"] = message
    if code:
        err["code"] = code
    return {"error": err}


# ── the enum is self-describing ──
def test_kind_str_includes_status():
    assert str(ApiErrorKind.RATE_LIMIT) == "RATE_LIMIT (429)"
    assert str(ApiErrorKind.INSUFFICIENT_QUOTA) == "INSUFFICIENT_QUOTA (429)"
    assert str(ApiErrorKind.CONNECTION) == "CONNECTION"
    # the two 429s are distinct members, not aliases
    assert ApiErrorKind.RATE_LIMIT is not ApiErrorKind.INSUFFICIENT_QUOTA
    assert ApiErrorKind.RATE_LIMIT.transient and not ApiErrorKind.INSUFFICIENT_QUOTA.transient


# ── network / timeout → transient ──
def test_timeout_and_connection_are_transient():
    req = httpx.Request("POST", "https://api.test/v1/x")
    assert isinstance(classify(openai.APITimeoutError(request=req)), TransientBackendError)
    conn = openai.APIConnectionError(message="boom", request=req)
    assert classify(conn).kind is ApiErrorKind.CONNECTION


# ── the 429 split (both providers) ──
def test_429_openai_rate_limit_is_transient():
    e = _status(openai.RateLimitError, 429, body=_gbody(code="rate_limit_exceeded",
                                                        message="Rate limit reached, slow down"))
    out = classify(e, "openai")
    assert isinstance(out, TransientBackendError) and out.kind is ApiErrorKind.RATE_LIMIT


def test_429_openai_insufficient_quota_is_fatal():
    e = _status(openai.RateLimitError, 429, body=_gbody(code="insufficient_quota",
                                                        message="You exceeded your current quota"))
    out = classify(e, "openai")
    assert isinstance(out, FatalBackendError) and out.kind is ApiErrorKind.INSUFFICIENT_QUOTA


def test_429_gemini_credits_depleted_is_fatal():
    # exactly the live-smoke case
    e = _status(openai.RateLimitError, 429,
                body=_gbody("RESOURCE_EXHAUSTED", "Your prepayment credits are depleted."))
    out = classify(e, "gemini")
    assert isinstance(out, FatalBackendError) and out.kind is ApiErrorKind.INSUFFICIENT_QUOTA


def test_429_gemini_rpm_rate_limit_is_transient():
    e = _status(openai.RateLimitError, 429,
                body=_gbody("RESOURCE_EXHAUSTED", "Resource exhausted: requests per minute."))
    assert isinstance(classify(e, "gemini"), TransientBackendError)


# ── the 400 split (Gemini billing-not-enabled) ──
def test_400_gemini_failed_precondition_is_fatal_billing():
    e = _status(openai.BadRequestError, 400,
                body=_gbody("FAILED_PRECONDITION", "billing not enabled"))
    out = classify(e, "gemini")
    assert isinstance(out, FatalBackendError) and out.kind is ApiErrorKind.BILLING_NOT_ENABLED


def test_400_plain_bad_request_is_fatal():
    e = _status(openai.BadRequestError, 400, body=_gbody("INVALID_ARGUMENT", "bad image"))
    assert classify(e).kind is ApiErrorKind.BAD_REQUEST


# ── other deterministic statuses ──
def test_auth_permission_notfound_unprocessable_are_fatal():
    assert isinstance(classify(_status(openai.AuthenticationError, 401)), FatalBackendError)
    assert classify(_status(openai.PermissionDeniedError, 403)).kind is ApiErrorKind.PERMISSION_DENIED
    assert classify(_status(openai.NotFoundError, 404)).kind is ApiErrorKind.NOT_FOUND
    assert classify(_status(openai.UnprocessableEntityError, 422)).kind is ApiErrorKind.UNPROCESSABLE


def test_gemini_stale_cache_403_is_transient():
    e = _status(openai.PermissionDeniedError, 403, body=_gbody(message="CachedContent not found"))
    out = classify(e, "gemini")
    assert isinstance(out, TransientBackendError) and out.kind is ApiErrorKind.STALE_CACHE


def test_5xx_and_408_409_are_transient():
    assert isinstance(classify(_status(openai.InternalServerError, 500)), TransientBackendError)
    assert classify(_status(openai.InternalServerError, 503)).kind is ApiErrorKind.SERVICE_UNAVAILABLE
    assert isinstance(classify(_status(openai.APIStatusError, 408)), TransientBackendError)
    assert isinstance(classify(_status(openai.ConflictError, 409)), TransientBackendError)


def test_x_should_retry_false_overrides_to_fatal():
    e = _status(openai.InternalServerError, 500, headers={"x-should-retry": "false"})
    assert isinstance(classify(e), FatalBackendError)


# ── the backend retry loop ──
class _RaisingClient:
    def __init__(self, exc, n_fail):
        self.calls = 0
        outer = self

        class _Comp:
            def create(self, **kw):
                outer.calls += 1
                if outer.calls <= n_fail:
                    raise exc
                msg = type("M", (), {"content": "ok"})()
                ch = type("C", (), {"message": msg, "finish_reason": "stop"})()
                return type("R", (), {"choices": [ch], "usage": type("U", (), {"completion_tokens": 1})()})()
        class _Chat:
            completions = _Comp()
        self.chat = _Chat()


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *a, **k: None)


def _backend(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    return ApiVlmBackend(model="gemini-2.5-flash-lite")


def test_call_retries_transient_then_succeeds(monkeypatch):
    b = _backend(monkeypatch)
    b._client = _RaisingClient(_status(openai.InternalServerError, 503), n_fail=2)
    b._call({"x": 1})  # 1 initial + 2 retries = 3 calls; 3rd succeeds
    assert b._client.calls == 3


def test_call_fatal_not_retried(monkeypatch):
    b = _backend(monkeypatch)
    b._client = _RaisingClient(_status(openai.AuthenticationError, 401), n_fail=99)
    with pytest.raises(FatalBackendError):
        b._call({"x": 1})
    assert b._client.calls == 1  # never retried


def test_call_transient_exhausted_raises(monkeypatch):
    b = _backend(monkeypatch)
    b._client = _RaisingClient(_status(openai.InternalServerError, 500), n_fail=99)
    with pytest.raises(TransientBackendError):
        b._call({"x": 1}, max_retries=2)
    assert b._client.calls == 3  # initial + 2 retries


# ── parser: fatal aborts, transient degrades ──
class _BoomBackend(VlmBackend):
    name = "boom"

    def __init__(self, exc):
        self._exc = exc

    def generate(self, image, prompt, params):
        raise self._exc


def _region_args():
    img = Image.new("RGB", (60, 30), "white")
    from nopaddle.ir import BBox
    bbox_px = {"x_min": 5, "y_min": 5, "x_max": 55, "y_max": 25}
    return img, bbox_px, BBox(50, 80, 900, 400)


def test_parser_aborts_on_fatal():
    from nopaddle import PdfParser
    fatal = FatalBackendError("no key", kind=ApiErrorKind.AUTHENTICATION, provider="gemini")
    p = PdfParser(backend=_BoomBackend(fatal))
    img, bbox_px, bbox = _region_args()
    with pytest.raises(FatalBackendError):
        p._extract_vlm_region(img, bbox_px, bbox, "table", "Table Recognition:", 1, 0.9)


def test_parser_degrades_on_transient():
    from nopaddle import PdfParser
    trans = TransientBackendError("rl", kind=ApiErrorKind.RATE_LIMIT, provider="gemini")
    p = PdfParser(backend=_BoomBackend(trans))
    img, bbox_px, bbox = _region_args()
    out = p._extract_vlm_region(img, bbox_px, bbox, "table", "Table Recognition:", 1, 0.9)
    assert len(out) == 1
    assert out[0].element_type == "table"
    assert out[0].content == ""
    assert out[0].metadata["vlm_error"] == "rate_limit"
