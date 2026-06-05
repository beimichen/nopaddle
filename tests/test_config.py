"""Unit tests for nopaddle/config.py.

Offline + deterministic: with MLX removed, "auto" always resolves to "onnx"
(the platform-agnostic backend), so no host-CPU mocking is needed.
"""

import importlib

import pytest

from nopaddle import config


# ── select_runtime: explicit, valid values ──────────────────────────────────
@pytest.mark.parametrize("name", ["onnx", "api"])
def test_select_runtime_explicit_valid(name):
    assert config.select_runtime(name) == name


@pytest.mark.parametrize(
    "raw,expected",
    [("  onnx  ", "onnx"), ("API", "api"), ("\tApI\n", "api")],
)
def test_select_runtime_normalizes_case_and_whitespace(raw, expected):
    assert config.select_runtime(raw) == expected


def test_mlx_is_no_longer_valid():
    """MLX was removed — selecting it must fail like any unknown runtime."""
    with pytest.raises(ValueError):
        config.select_runtime("mlx")


# ── select_runtime: auto / None / empty → onnx ──────────────────────────────
def test_auto_none_empty_resolve_to_onnx(monkeypatch):
    monkeypatch.delenv("NOPADDLE_RUNTIME", raising=False)
    assert config.select_runtime("auto") == "onnx"
    assert config.select_runtime(None) == "onnx"
    assert config.select_runtime("  AUTO  ") == "onnx"
    assert config.select_runtime("") == "onnx"  # falsy → auto → onnx


# ── select_runtime: invalid ─────────────────────────────────────────────────
def test_bogus_raises_with_choice_in_message():
    with pytest.raises(ValueError) as exc_info:
        config.select_runtime("teapot")
    assert "teapot" in str(exc_info.value)


# ── select_runtime: env var ─────────────────────────────────────────────────
def test_env_var_honoured_and_normalized(monkeypatch):
    monkeypatch.setenv("NOPADDLE_RUNTIME", "  API ")
    assert config.select_runtime() == "api"
    assert config.select_runtime(None) == "api"


def test_env_bogus_raises(monkeypatch):
    monkeypatch.setenv("NOPADDLE_RUNTIME", "nonsense")
    with pytest.raises(ValueError):
        config.select_runtime()


def test_explicit_arg_overrides_env(monkeypatch):
    monkeypatch.setenv("NOPADDLE_RUNTIME", "api")
    assert config.select_runtime("onnx") == "onnx"


def test_env_set_to_auto_resolves_to_onnx(monkeypatch):
    monkeypatch.setenv("NOPADDLE_RUNTIME", "auto")
    assert config.select_runtime() == "onnx"


def test_valid_runtimes_tuple():
    assert config.VALID_RUNTIMES == ("onnx", "api")


# ── module-level constants ──────────────────────────────────────────────────
def test_constant_defaults_and_types():
    assert config.BORN_DIGITAL_MIN_CHARS == 100
    assert config.RENDER_SCALE == 2.0
    assert config.DEFAULT_MAX_PAGES == 1200
    assert config.DEFAULT_CONCURRENCY == 1
    assert isinstance(config.BORN_DIGITAL_MIN_CHARS, int)
    assert not isinstance(config.BORN_DIGITAL_MIN_CHARS, bool)
    assert isinstance(config.RENDER_SCALE, float)
    assert isinstance(config.DEFAULT_CONCURRENCY, int)


def test_constants_read_from_env_on_import(monkeypatch):
    monkeypatch.setenv("NOPADDLE_BORN_DIGITAL_MIN_CHARS", "250")
    monkeypatch.setenv("NOPADDLE_RENDER_SCALE", "3.5")
    monkeypatch.setenv("NOPADDLE_DEFAULT_MAX_PAGES", "42")
    monkeypatch.setenv("NOPADDLE_CONCURRENCY", "7")
    reloaded = importlib.reload(config)
    try:
        assert reloaded.BORN_DIGITAL_MIN_CHARS == 250
        assert reloaded.RENDER_SCALE == 3.5
        assert reloaded.DEFAULT_MAX_PAGES == 42
        assert reloaded.DEFAULT_CONCURRENCY == 7
    finally:
        for v in (
            "NOPADDLE_BORN_DIGITAL_MIN_CHARS", "NOPADDLE_RENDER_SCALE",
            "NOPADDLE_DEFAULT_MAX_PAGES", "NOPADDLE_CONCURRENCY",
        ):
            monkeypatch.delenv(v, raising=False)
        importlib.reload(config)


def test_constants_env_garbage_falls_back(monkeypatch):
    monkeypatch.setenv("NOPADDLE_BORN_DIGITAL_MIN_CHARS", "not-an-int")
    monkeypatch.setenv("NOPADDLE_RENDER_SCALE", "huge")
    reloaded = importlib.reload(config)
    try:
        assert reloaded.BORN_DIGITAL_MIN_CHARS == 100
        assert reloaded.RENDER_SCALE == 2.0
    finally:
        monkeypatch.delenv("NOPADDLE_BORN_DIGITAL_MIN_CHARS", raising=False)
        monkeypatch.delenv("NOPADDLE_RENDER_SCALE", raising=False)
        importlib.reload(config)
