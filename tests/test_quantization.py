"""Quantization-selection plumbing for the ONNX backend (offline — no download).

These construct the backend only (download/session creation happens lazily in
``load()``), so they need no network or model weights.
"""

import pytest

from nopaddle import make_parser


def _quant(parser):
    return parser.backend.quantization


def test_explicit_kwarg():
    assert _quant(make_parser("onnx", quantization="q4")) == "q4"
    assert _quant(make_parser("onnx", quantization="fp32")) == "fp32"
    assert _quant(make_parser("onnx", quantization="quint8")) == "quint8"


def test_default_is_q8():
    assert _quant(make_parser("onnx")) == "q8"


def test_env_var_sets_default(monkeypatch):
    monkeypatch.setenv("NOPADDLE_ONNX_QUANT", "fp32")
    assert _quant(make_parser("onnx")) == "fp32"


def test_explicit_kwarg_overrides_env(monkeypatch):
    monkeypatch.setenv("NOPADDLE_ONNX_QUANT", "fp32")
    assert _quant(make_parser("onnx", quantization="q4")) == "q4"


def test_invalid_quantization_raises():
    with pytest.raises(ValueError):
        make_parser("onnx", quantization="not-a-quant")


def test_quantization_harmless_for_no_vlm_runtime():
    # 'none' has no backend; passing quantization must not error.
    parser = make_parser("none", quantization="fp32")
    assert parser.backend is None
