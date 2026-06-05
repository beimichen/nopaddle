"""ApiVlmBackend tests: offline (the OpenAI client is mocked; no network).

A fake client is injected as ``backend._client``, so ``load()`` never opens a
real connection. Most tests (registry, key resolution, prompt translation) need
no third-party package; the few that drive the ``generate()`` request path go
through ``_call()``, which imports ``openai`` for its exception types, so they
``pytest.importorskip("openai")`` and skip without the optional [api] extra.
"""

import pytest
from PIL import Image

from nopaddle import make_parser
from nopaddle.backends.api_backend import _REGISTRY, ApiModel, ApiVlmBackend
from nopaddle.backends.base import GenParams


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Isolate from the developer's real provider env vars."""
    for v in (
        "NOPADDLE_API_BASE_URL", "NOPADDLE_API_MODEL", "NOPADDLE_API_KEY",
        "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(v, raising=False)


# ── a minimal fake of the openai client surface ──
class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content, finish):
        self.message = _Msg(content)
        self.finish_reason = finish


class _Usage:
    def __init__(self, n):
        self.completion_tokens = n


class _Resp:
    def __init__(self, content, finish, n):
        self.choices = [_Choice(content, finish)]
        self.usage = _Usage(n)


class _FakeClient:
    """Records the create() kwargs into ``sink`` and returns a canned response."""
    def __init__(self, resp, sink):
        outer = self

        class _Completions:
            def create(self, **kwargs):
                sink.update(kwargs)
                return outer._resp
        class _Chat:
            completions = _Completions()
        self._resp = resp
        self.chat = _Chat()


def _img():
    return Image.new("RGB", (32, 16), "white")


# ── registry / enum ──
def test_registry_covers_every_enum_value():
    assert set(_REGISTRY) == set(ApiModel)


def test_provider_inferred_from_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    g = ApiVlmBackend(model="gemini-2.5-flash-lite")
    assert g.provider == "gemini"
    assert g.base_url.endswith("/v1beta/openai/")
    assert g.reasoning_effort == "none"
    assert g.image_detail is None

    monkeypatch.setenv("OPENAI_API_KEY", "k2")
    o = ApiVlmBackend(model="gpt-4o")
    assert o.provider == "openai"
    assert o.base_url is None
    assert o.image_detail == "high"
    assert o.reasoning_effort is None


def test_gemini_pro_does_not_disable_thinking(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert ApiVlmBackend(model="gemini-2.5-pro").reasoning_effort is None


# ── key resolution / defaults ──
def test_missing_key_raises():
    with pytest.raises(ValueError):
        ApiVlmBackend(model="gemini-2.5-flash-lite")


def test_google_api_key_fallback(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k")  # GEMINI_API_KEY unset
    assert ApiVlmBackend(model="gemini-2.5-flash-lite")._api_key == "k"


def test_default_model_is_gemini_flash_lite(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert ApiVlmBackend().model == "gemini-2.5-flash-lite"


def test_env_model_override(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("NOPADDLE_API_MODEL", "gpt-4o")
    assert ApiVlmBackend().model == "gpt-4o"


# ── custom path ──
def test_unlisted_model_without_base_url_raises():
    with pytest.raises(ValueError):
        ApiVlmBackend(model="some/unlisted-model")


def test_custom_endpoint(monkeypatch):
    b = ApiVlmBackend(model="deepseek-vl", base_url="https://openrouter.ai/api/v1", api_key="k")
    assert b.is_custom and b.provider == "custom" and b.model == "deepseek-vl"


# ── generate() request shape + parsing ──
def test_generate_gemini_request_and_parse(monkeypatch):
    pytest.importorskip("openai")  # generate() -> _call() needs openai exception types
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    b = ApiVlmBackend(model="gemini-2.5-flash-lite")
    sink: dict = {}
    b._client = _FakeClient(_Resp("H_i = -\\sum p", "stop", 7), sink)

    res = b.generate(_img(), "Formula Recognition:", GenParams(max_tokens=256, temperature=0.0))

    assert res.text == "H_i = -\\sum p"
    assert res.num_tokens == 7 and not res.hit_limit(256)
    assert sink["model"] == "gemini-2.5-flash-lite"
    assert sink["max_completion_tokens"] == 256
    assert sink["temperature"] == 0.0
    assert "frequency_penalty" not in sink  # never sent
    content = sink["messages"][0]["content"]
    # PaddleOCR-VL's terse token is translated to an explicit instruction for
    # general VLMs (Gemini reads "Formula Recognition:" / "Table Recognition:"
    # literally — the latter triggers object detection).
    assert content[0]["type"] == "text"
    assert "LaTeX" in content[0]["text"]
    assert "Formula Recognition:" not in content[0]["text"]
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "detail" not in content[1]["image_url"]            # gemini: no detail
    assert sink["extra_body"] == {"reasoning_effort": "none"}  # flash-lite thinking off


def test_table_prompt_translated_to_markdown_instruction(monkeypatch):
    pytest.importorskip("openai")  # generate() -> _call() needs openai exception types
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    b = ApiVlmBackend(model="gemini-2.5-flash-lite")
    sink: dict = {}
    b._client = _FakeClient(_Resp("| a | b |", "stop", 3), sink)
    b.generate(_img(), "Table Recognition:", GenParams(max_tokens=256))
    sent = sink["messages"][0]["content"][0]["text"]
    assert "Markdown" in sent and "Table Recognition:" not in sent  # translated, not bare token


def test_strip_code_fences():
    from nopaddle.backends.api_backend import _strip_fences
    assert _strip_fences("```json\n{x}\n```") == "{x}"
    assert _strip_fences("```\n| a |\n| b |\n```") == "| a |\n| b |"
    assert _strip_fences("```markdown\n| h |\n```") == "| h |"
    assert _strip_fences("plain text") == "plain text"


def test_generate_openai_detail_and_no_reasoning(monkeypatch):
    pytest.importorskip("openai")  # generate() -> _call() needs openai exception types
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    b = ApiVlmBackend(model="gpt-4o-mini")
    sink: dict = {}
    b._client = _FakeClient(_Resp("partial text", "length", 256), sink)

    res = b.generate(_img(), "OCR:", GenParams(max_tokens=256))

    assert res.hit_limit(256)  # finish_reason == "length"
    content = sink["messages"][0]["content"]
    assert content[1]["image_url"]["detail"] == "high"  # openai detail
    assert "extra_body" not in sink                     # no reasoning_effort for 4o-mini


# ── wiring through make_parser ──
def test_make_parser_api_threads_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    parser = make_parser("api", model="gemini-2.5-flash")
    assert parser.backend.model == "gemini-2.5-flash"


def test_make_parser_api_rejects_unlisted_model():
    with pytest.raises(ValueError):
        make_parser("api", model="not-a-real-model")
