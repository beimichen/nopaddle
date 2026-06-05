"""
Model resolution + a tiny process-wide cache.

Models are pulled from the Hugging Face Hub on first use and cached on disk.
There is no bundled-resource / app-private path here (that was EXAMI-specific);
everything resolves to a single cache root you can point anywhere with
``MODEL_CACHE_DIR``.

Two things the parser actually needs live here:
  * ``resolve_model_dir(repo)``        — download (if needed) + return a local dir
  * ``get_pp_doclayout_detector()``    — cached PP-DocLayoutV3 ONNX detector

Plus small cache/runtime helpers used by the FastAPI worker to free the VLM
between requests (the low-memory selling point).
"""

import logging
import os
import platform
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Process-wide singleton cache (detector + active VLM backend live here).
_MODEL_CACHE: dict[str, Any] = {}

# HF repos. Override with env vars so a fork can point at its own mirror.
LAYOUT_REPO = os.getenv("NOPADDLE_LAYOUT_REPO", "Bei0001/PP-DocLayoutV3-ONNX")
LAYOUT_ONNX_FILE = os.getenv("NOPADDLE_LAYOUT_ONNX_FILE", "PP-DocLayoutV3.onnx")


# ── repo-id <-> dir-name ────────────────────────────────────────────────────
def sanitize_model_id(model_id: str) -> str:
    """``org/name`` -> ``org--name`` (a filesystem-safe cache dir name)."""
    sanitized = model_id.replace("/", "--").replace("\\", "--")
    if ".." in sanitized or sanitized.startswith("."):
        raise ValueError(f"Invalid model id after sanitization: {sanitized!r}")
    return sanitized


def unsanitize_model_id(sanitized: str) -> str:
    """``org--name`` -> ``org/name``."""
    return sanitized.replace("--", "/")


# ── cache root + download ───────────────────────────────────────────────────
def _cache_root() -> Path:
    """Where downloaded models live. ``MODEL_CACHE_DIR`` wins; else XDG cache."""
    env = os.getenv("MODEL_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    base = os.getenv("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "nopaddle" / "models"


def resolve_model_dir(repo_id: str) -> Path:
    """Return a local dir for ``repo_id``, downloading from HF Hub on first use.

    ``repo_id`` may be a real HF id (``org/name``) or the sanitized form
    (``org--name``) — both are accepted. The download is a full
    ``snapshot_download`` into ``<cache_root>/<org--name>``; a
    ``.download_complete`` marker makes subsequent calls offline + instant.
    """
    sanitized = repo_id if "/" not in repo_id else sanitize_model_id(repo_id)
    real_id = unsanitize_model_id(sanitized)
    dest = _cache_root() / sanitized
    marker = dest / ".download_complete"
    if marker.exists():
        return dest

    try:
        from huggingface_hub import snapshot_download  # lazy: optional at import
    except ImportError as e:  # pragma: no cover - dependency hint
        raise RuntimeError(
            f"huggingface_hub is required to download {real_id!r}. "
            "Install it, or pre-populate MODEL_CACHE_DIR. (pip install huggingface_hub)"
        ) from e

    logger.info("Downloading %s -> %s", real_id, dest)
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=real_id,
        local_dir=str(dest),
        token=os.getenv("HF_TOKEN"),  # only needed for gated/private repos
    )
    marker.touch()
    return dest


# ── PP-DocLayoutV3 detector (cached) ────────────────────────────────────────
def get_pp_doclayout_detector(model_path: Path | None = None):
    """Return the cached PP-DocLayoutV3 ONNX detector (downloads on first use)."""
    cache_key = "pp_doclayout_detector"
    if cache_key not in _MODEL_CACHE:
        if model_path is None:
            model_path = resolve_model_dir(LAYOUT_REPO) / LAYOUT_ONNX_FILE
        from .layout.detector import PPDocLayoutDetector  # lazy
        logger.info("Loading PP-DocLayoutV3 detector from %s", model_path)
        _MODEL_CACHE[cache_key] = PPDocLayoutDetector(
            model_path=model_path, conf_threshold=0.3,
        )
    return _MODEL_CACHE[cache_key]


# ── cache management (used by the FastAPI worker) ───────────────────────────
# Keys the parse path populates. release_ingestion_models() pops exactly these.
_INGESTION_CACHE_KEYS = ("pp_doclayout_detector", "vlm_backend")


def release_ingestion_models() -> dict[str, bool]:
    """Drop the detector + VLM backend from the cache so weights can be freed.

    Useful in a long-running server to release the VLM between requests. The
    caller should ``gc.collect()`` afterwards (the backend's own ``release()``
    drops its sessions/weights). Returns a per-key freed-status map.
    """
    released: dict[str, bool] = {}
    for key in _INGESTION_CACHE_KEYS:
        obj = _MODEL_CACHE.pop(key, None)
        released[key] = obj is not None
        if obj is not None and hasattr(obj, "release"):
            try:
                obj.release()
            except Exception:  # pragma: no cover - best effort
                logger.debug("release() failed for %s", key, exc_info=True)
    if any(released.values()):
        logger.info("released: %s", [k for k, v in released.items() if v])
    return released


def clear_model_cache() -> None:
    """Clear the entire model cache (tests / hard reset)."""
    logger.info("clearing model cache (%d entries)", len(_MODEL_CACHE))
    _MODEL_CACHE.clear()


def get_runtime_info() -> dict[str, Any]:
    """Platform + default-runtime summary."""
    return {
        "platform": platform.system(),
        "machine": platform.machine(),
        "default_runtime": "onnx",
    }


def get_cache_info() -> dict[str, Any]:
    """What's currently cached + runtime info."""
    return {
        "cached_models": list(_MODEL_CACHE.keys()),
        "count": len(_MODEL_CACHE),
        "runtime_info": get_runtime_info(),
    }
