"""
Tiny, env-driven settings.

No heavy deps here — just stdlib + a lazy ``models`` import. Two jobs:

  * ``select_runtime(runtime)`` — resolve the backend to use ("onnx"/"api"),
    defaulting to the platform-agnostic ONNX backend when "auto"/None is given.
  * a handful of module-level tunables read once from the environment, so a fork
    or a deployment can nudge behaviour without touching code.

Override any constant with the matching ``NOPADDLE_*`` env var.
"""

import os

# Valid backend identifiers (see nopaddle/backends/).
VALID_RUNTIMES = ("onnx", "api")


# ── helpers ─────────────────────────────────────────────────────────────────
def _env_int(name: str, default: int) -> int:
    """Read an int from the environment, falling back to ``default``."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    """Read a float from the environment, falling back to ``default``."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# ── tunables ────────────────────────────────────────────────────────────────
#: Min chars of extractable text on a page before its prose is read straight
#: from the PDF text layer (the born-digital fast path) instead of the VLM.
BORN_DIGITAL_MIN_CHARS: int = _env_int("NOPADDLE_BORN_DIGITAL_MIN_CHARS", 100)

#: Page->image render scale. 2.0 ≈ 144 DPI: enough detail for the VLM on
#: math/tables/figures without blowing up memory.
RENDER_SCALE: float = _env_float("NOPADDLE_RENDER_SCALE", 2.0)

#: Safety cap on pages parsed per document.
DEFAULT_MAX_PAGES: int = _env_int("NOPADDLE_DEFAULT_MAX_PAGES", 1200)

#: Max VLM-bound regions processed concurrently WITHIN a page (1 = sequential).
#: Helps the network-bound API backend most; applied only to thread-safe backends.
DEFAULT_CONCURRENCY: int = _env_int("NOPADDLE_CONCURRENCY", 1)


# ── runtime selection ───────────────────────────────────────────────────────
def select_runtime(runtime: str | None = None) -> str:
    """Resolve the VLM backend identifier to use.

    Resolution order:
      1. an explicit ``runtime`` argument ("onnx" / "api"),
      2. the ``NOPADDLE_RUNTIME`` env var,
      3. "auto".

    "auto" (or None) resolves to "onnx" — the platform-agnostic local backend
    that runs on any OS/CPU. Raises ``ValueError`` for anything outside
    ``VALID_RUNTIMES``.
    """
    choice = runtime or os.getenv("NOPADDLE_RUNTIME") or "auto"
    choice = choice.strip().lower()

    if choice == "auto":
        return "onnx"

    if choice not in VALID_RUNTIMES:
        raise ValueError(
            f"Unknown runtime {choice!r}; expected one of "
            f"{', '.join(VALID_RUNTIMES)} (or 'auto')."
        )
    return choice


__all__ = [
    "VALID_RUNTIMES",
    "BORN_DIGITAL_MIN_CHARS",
    "RENDER_SCALE",
    "DEFAULT_MAX_PAGES",
    "DEFAULT_CONCURRENCY",
    "select_runtime",
]
