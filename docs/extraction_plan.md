# Standalone OSS Extraction Plan: PaddleOCR-VL Document Parser

> Working repo name: **`nopaddle`** (alt: `notanotherocr`). The Python import package is named **`nopaddle`** throughout below; rename in one place (`pyproject.toml` + the top-level dir) if the final name differs.

The closure is exactly **7 source files / 4404 LOC** (2 entry points + 5 deps, one of which — `models.py` — enters via only 2 symbols). It is **DB-free, Supabase-free, torch-free, paddle-free**. The only real engineering work is the **MLX→ONNX VLM port** (Section D); everything else is copy/slim/rename. The layout detector and the born-digital text-layer fast path are **already portable and ship working before the VLM port lands**.

---

## A) COPY MANIFEST

Source root: `/Users/beimichen/git/exami/workers/`. Destination root: `nopaddle/` (the import package).

| # | Source file (EXAMI) | → Destination (new repo) | Action | Note |
|---|---|---|---|---|
| 1 | `ingest/paddleocr_vl_mlx.py` | `nopaddle/parsers/pdf_parser.py` (core) **+** `nopaddle/backends/mlx_backend.py` (MLX bits) | **REWRITE (split)** | Split into a runtime-agnostic `PdfParser` core + a `MlxVlmBackend`. Core keeps page loop, layout detect, crop, born-digital gate, all dedup/heading/loop post-passes. Drop dead `VISUAL_CLASSES` import (line 33; `det['visual']` is read instead). |
| 2 | `ingest/markdown_to_docling.py` | `nopaddle/parsers/region_output.py` | **SLIM** | Keep the live per-region helpers: `parse_ocr_output`, `parse_table_output`, `parse_formula_output`, `create_visual_element`, `associate_captions`, `_text_to_elements`, `_parse_text_blocks`, the formula pathology/weld detectors (`_is_pathological_formula_output`, `_has_welded_prose`, `_has_bare_prose_in_env`), `_otsl_to_markdown`, `_repair_parser_artifacts`, `_MIDSENTENCE_BREAK_RE`. **Drop** the test-only full-page path: `parse_full_page_output`, `_in_spans`, `_remove_spans`, and the full-page-only regexes (`_HEADING_RE`, `_CODE_FENCE_RE`, `_UL_ITEM_RE`, `_OL_ITEM_RE`, `_TABLE_RE`, `_DISPLAY_MATH_RE`, `_LATEX_DISPLAY_RE`, `_IMAGE_REF_RE`). Keep `_parse_text_blocks` (shared). |
| 3 | `common/docling_format.py` | `nopaddle/ir.py` | **COPY-AS-IS + RENAME** | Pure stdlib dataclasses, zero deps. Rename classes: `DoclingDocument→ParsedDocument`, `DoclingPage→Page`, `DoclingElement→Region`, `BoundingBox→BBox`. Keep coord-fixing `__post_init__`, `to_dict/from_dict/to_json`. Optionally drop the ASR `start_time/end_time/words` key-migration in `from_dict` (parser never emits it; harmless to keep). |
| 4 | `common/pp_doclayout_detector.py` | `nopaddle/layout/detector.py` | **COPY-AS-IS** | ONNX + numpy + cv2, torch-free. Only change: its model-resolution helper now calls the slimmed `resolve_model_dir` (see #7). Keep `PROMPT_MAP`, `ELEMENT_TYPE_MAP`, `SKIP_CLASSES`, `VISUAL_CLASSES`, `DEFAULT_PER_CLASS_THRESHOLDS`, `conf_threshold=0.3`. |
| 5 | `common/pp_doclayout_postprocess.py` | `nopaddle/layout/postprocess.py` | **COPY-AS-IS** | Leaf module, numpy+cv2 port of the HF postprocessor, zero coupling. No edits. |
| 6 | `common/pp_doclayout_overlap.py` | `nopaddle/layout/overlap.py` | **COPY-AS-IS** | Pure stdlib. Only `tag_heading_body_overlaps` is public-consumed; keep internal helpers as-is. |
| 7 | `common/models.py` (≈938 LOC) | `nopaddle/models.py` (≈120 LOC) | **SLIM (delete ~85%)** | Keep ONLY `resolve_model_dir` (REWRITE → HF Hub download), `get_pp_doclayout_detector` (REWRITE path block), `is_apple_silicon`, `sanitize_model_id`/`unsanitize_model_id`, `_MODEL_CACHE`, `clear_model_cache`, `get_cache_info`, `get_runtime_info`, retargeted `release_ingestion_models`. Delete everything else (Section B). |
| — | `backends/` (new) | `nopaddle/backends/base.py` | **NET-NEW** | Abstract `VlmBackend` with `_generate(image, prompt, params) -> GenResult`, plus shared `GenResult(text, num_tokens, hit_limit)`. |
| — | `backends/` (new) | `nopaddle/backends/onnx_backend.py` | **NET-NEW** | The ONNX VLM backend (Section D). The all-machine deliverable. |
| — | (new) | `nopaddle/backends/api_backend.py` | **NET-NEW (later)** | Optional commercial-VLM fallback (selling point #4); only for math/table/figure regions. Phase 6. |

### Explicitly NOT copied (dead / out of scope)
- `ingest/_deprecated_granite_docling_mlx.py`, `ingest/_deprecated_granite_docling_onnx.py` — deprecated predecessors.
- `common/yolo_detector.py` — superseded by PP-DocLayoutV3.
- `services/model_manifest.py`, `services/vlm_download_service.py` — Supabase/manifest sync; replaced by direct public-HF download.
- All of `src-tauri/` (`manifest_sync.rs`, `supabase_config.rs`) — Rust desktop/Supabase layer.
- `markdown_to_docling.parse_full_page_output` + full-page helpers — test-only.
- From `models.py`: `ModelRegistry`, `get_document_parser`'s RuntimeError branch, `get_yolo_detector`, `get_qwen_vlm_session`, `reload_vlm_session`, `get_user_vlm_preference`, `resolve_vlm_model_path`, `update_vlm_preference`, and all 7 `resolve_*` model resolvers for other EXAMI pipelines.

---

## B) SEVERING PLAN

Every EXAMI coupling lives in `common/models.py` plus a handful of constants/imports. There is **no DB/Supabase client in the runtime closure** — "severing Supabase" means *not porting* `model_manifest.py`/`vlm_download_service.py`/`src-tauri`, and replacing path-lookup with a direct public-HF-Hub download.

### B0. Dead imports & constants (trivial)
- `pdf_parser.py`: delete `from common.pp_doclayout_detector import VISUAL_CLASSES` (line 33, unused).
- Move backend repo ids to per-backend module constants:
  - `MlxVlmBackend.MODEL_REPO = "mlx-community/PaddleOCR-VL-1.5-8bit"`
  - `OnnxVlmBackend.MODEL_REPO = "AXERA-TECH/PaddleOCR-VL-1.5"` (or our own HF mirror)
  - `detector.LAYOUT_REPO = "Bei0001/PP-DocLayoutV3-ONNX"` (or mirror) as a module constant.

### B1. `resolve_model_dir` — rewrite as HF-Hub download + local cache
Replace the 3-tier EXAMI lookup (TAURI_RESOURCE_PATH / `src-tauri` dev tree / `~/.exami`) with one pure-Python resolver against **public HF Hub**:

```python
import os
from pathlib import Path

def _cache_root() -> Path:
    env = os.getenv("MODEL_CACHE_DIR")
    if env:
        return Path(env)
    base = os.getenv("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base) / "nopaddle" / "models"

def sanitize_model_id(repo_id: str) -> str:    # "org/name" -> "org--name"
    return repo_id.replace("/", "--")

def unsanitize_model_id(name: str) -> str:     # "org--name" -> "org/name"
    return name.replace("--", "/")

def resolve_model_dir(model_name: str) -> Path:
    """model_name is the SANITIZED repo id (slash -> '--')."""
    dest = _cache_root() / model_name
    if (dest / ".download_complete").exists():
        return dest
    from huggingface_hub import snapshot_download  # lazy
    snapshot_download(
        repo_id=unsanitize_model_id(model_name),
        local_dir=str(dest),
        token=os.getenv("HF_TOKEN"),      # optional; only if a chosen repo is gated
        resume_download=True,
    )
    (dest / ".download_complete").touch()
    return dest
```
- No Supabase, no download token, no manifest, no `~/.exami`, no Tauri env.
- Keep `huggingface_hub` import lazy so module import never hard-fails offline; if the model is already cached, no network call happens.

### B2. `get_pp_doclayout_detector` — reuse the new resolver
```python
LAYOUT_REPO = sanitize_model_id("Bei0001/PP-DocLayoutV3-ONNX")  # module const

def get_pp_doclayout_detector():
    if "pp_doclayout_detector" not in _MODEL_CACHE:
        model_path = resolve_model_dir(LAYOUT_REPO) / "PP-DocLayoutV3.onnx"
        from .layout.detector import PPDocLayoutDetector  # lazy
        _MODEL_CACHE["pp_doclayout_detector"] = PPDocLayoutDetector(
            str(model_path), conf_threshold=0.3
        )
    return _MODEL_CACHE["pp_doclayout_detector"]
```
Drop the TAURI branch and the `Bei0001--…` hardcoded `~/.exami` path; both collapse into the resolver.

### B3. Delete the unrelated-model registry (trivial, bulk)
Remove from `models.py`: `resolve_scibert_chunk_gate`, `resolve_span_role_classifier`, `resolve_pn_filter_dir`, `resolve_concept_verifier_modernbert_dir`, `resolve_merge_verifier_deberta`, `resolve_topic_extractor`, `resolve_text_structure_labeler_adapter`, `get_yolo_detector`, the whole `ModelRegistry` class, `get_user_vlm_preference`, `resolve_vlm_model_path`, `update_vlm_preference`, `get_qwen_vlm_session`, `reload_vlm_session`. All reference `Bei0001/*` repos and EXAMI-only subsystems; none are on the closure call path. This also removes every remaining `~/.exami/config.json` / `.registry.json` reference.

### B4. Platform gate (BLOCKER #1) — runtime selection instead of raise
Replace `get_document_parser`'s "raise RuntimeError on non-Mac" with a backend factory:
```python
def make_parser(runtime: str | None = None, **kw) -> PdfParser:
    runtime = runtime or os.getenv("NOPADDLE_RUNTIME", "auto")
    if runtime == "auto":
        runtime = "mlx" if is_apple_silicon() else "onnx"
    if runtime == "mlx":
        from .backends.mlx_backend import MlxVlmBackend   # lazy
        backend = MlxVlmBackend(**kw)
    elif runtime == "onnx":
        from .backends.onnx_backend import OnnxVlmBackend  # lazy
        backend = OnnxVlmBackend(**kw)
    elif runtime == "api":
        from .backends.api_backend import ApiVlmBackend    # lazy
        backend = ApiVlmBackend(**kw)
    else:
        raise ValueError(f"unknown runtime {runtime!r}")
    return PdfParser(backend=backend)
```
MLX import stays lazy (already is); Docker default is `onnx`.

### B5. Parser-level MLX hard-binding (BLOCKER) — backend split
In `pdf_parser.py`:
- The `__init__` Darwin/arm64 gate and the `import mlx_vlm` requirement move **into `MlxVlmBackend`** only.
- `_load_model`/`release_model`/`_vlm_extract` become `backend.load()`/`backend.release()`/`backend.generate(...)` calls on the abstract `VlmBackend`.
- The hand-rolled `make_no_repeat_ngram_processor`, `_NO_REPEAT_NGRAM_SIZE` wiring, `mx.clear_cache()`, and `_RETRY_LADDER` MLX param **names** move into `MlxVlmBackend`. The retry *escalation logic* (which rung to try when a region hits max_tokens AND loops) stays in the core and is expressed as backend-neutral `GenParams` the backend translates.
- **Stays in the core (model-agnostic, ports verbatim):** born-digital gate, `_text_layer_extract`, `_text_to_elements`, `_detect_repetition_loop`, `_collapse_repeated_spans`, `_collapse_nonadjacent_prose_repeats`, `_is_prose_span`, `_strip_heading_prefixes`, `_dedupe_overlapping_bodies`, all bbox/IoU/LCP helpers, salvage re-issue orchestration.

### B6. `release_ingestion_models` — keep, retarget (selling point #3)
Useful in a long-running FastAPI worker to free the VLM between requests. Keep `release_ingestion_models`, `clear_model_cache`, `get_cache_info`; retarget the cache keys to whatever the slimmed factory caches (`pp_doclayout_detector` + the active VLM backend). For MLX it calls `backend.release()` (which still does `mx.clear_cache()`); for ONNX it `del`s the session + `gc.collect()`.

### B7. ASR vestige (trivial, optional)
`ir.py` `from_dict`: optionally drop the `start_time/end_time/words → metadata` migration. Low priority; leaving it in is harmless.

**Net dependency surface after severing:** `huggingface_hub` (download), `onnxruntime`+`numpy`+`opencv-python` (layout), `PyMuPDF`+`pillow` (parser/fast-path), and the VLM backend lib (`mlx-vlm` on Mac / `onnxruntime-genai` or `optimum[onnxruntime]`+`transformers` elsewhere). **No torch, no paddlepaddle, no Supabase.**

---

## C) PROPOSED REPO LAYOUT

```
nopaddle/
├── README.md
├── LICENSE                         # Apache-2.0 (matches PaddleOCR/transformers ecosystem)
├── pyproject.toml                  # PEP 621; extras: [mlx], [onnx], [api], [serve], [dev]
├── .gitignore
├── .dockerignore
├── .github/
│   └── workflows/
│       ├── ci.yml                  # lint + unit tests (CPU/ONNX path only — no MLX runner)
│       └── docker.yml              # build & push image on tag
│
├── nopaddle/                       # the import package
│   ├── __init__.py                 # exposes parse_pdf(), make_parser(), ParsedDocument
│   ├── models.py                   # SLIM: resolve_model_dir (HF Hub) + get_pp_doclayout_detector + cache helpers
│   ├── ir.py                       # ParsedDocument/Page/Region/BBox (was docling_format)
│   ├── config.py                   # env-driven settings (MODEL_CACHE_DIR, NOPADDLE_RUNTIME, thresholds)
│   ├── parsers/
│   │   ├── __init__.py
│   │   ├── pdf_parser.py           # PdfParser core (page loop, born-digital gate, dedup, salvage)
│   │   └── region_output.py        # per-region parse_* helpers + formula pathology/weld + OTSL + captions
│   ├── layout/
│   │   ├── __init__.py
│   │   ├── detector.py             # PPDocLayoutDetector (ONNX)
│   │   ├── postprocess.py          # numpy/cv2 postprocessor
│   │   └── overlap.py              # tag_heading_body_overlaps
│   └── backends/
│       ├── __init__.py
│       ├── base.py                 # VlmBackend ABC + GenParams + GenResult
│       ├── mlx_backend.py          # Apple Silicon (mlx-vlm) — extra [mlx]
│       ├── onnx_backend.py         # all-machine (onnxruntime-genai / optimum) — extra [onnx]
│       └── api_backend.py          # optional commercial VLM fallback — extra [api]
│
├── app/                            # FastAPI service (selling point #5)
│   ├── __init__.py
│   ├── main.py                     # app factory, /parse, /healthz, /info
│   ├── schemas.py                  # pydantic request/response models (mirror ir.py)
│   └── settings.py                 # uvicorn/worker config, per-request VLM release toggle
│
├── docker/
│   ├── Dockerfile                  # python:3.12-slim, onnx extra, opencv-python-headless, no torch
│   └── docker-compose.yml         # optional GPU/CPU variants, model-cache volume mount
│
├── tests/
│   ├── conftest.py
│   ├── fixtures/                   # tiny born-digital + scanned sample PDFs (a few pages)
│   ├── test_ir.py                  # round-trip to_dict/from_dict
│   ├── test_postprocess.py         # box decode / topk / order_seq on synthetic tensors
│   ├── test_overlap.py
│   ├── test_dedup.py               # loop detect / collapse / heading strip / body dedup (pure-py)
│   ├── test_region_output.py       # OTSL, formula pathology, captions, _text_to_elements
│   ├── test_text_layer.py          # born-digital routing on a fixture PDF (no VLM needed)
│   ├── test_layout_onnx.py         # detector on a fixture page (needs layout model download; marked slow)
│   └── test_parity.py              # MLX vs ONNX A/B (marked slow, opt-in via env)
│
├── examples/
│   ├── parse_pdf.py                # CLI-ish: parse a PDF, dump JSON/markdown
│   ├── serve_local.sh             # uvicorn app.main:app
│   └── curl_parse.sh              # POST a PDF to /parse
│
└── docs/
    ├── architecture.md            # the backend-split / text-layer-hybrid story
    ├── onnx_port.md               # Section D made permanent
    └── benchmarks.md              # speed/memory vs Mistral/Pixtral, born-digital wins
```

### `pyproject.toml` extras (sketch)
```toml
[project]
name = "nopaddle"
requires-python = ">=3.10"
dependencies = [
  "PyMuPDF", "pillow", "numpy>=2.0", "opencv-python-headless",
  "onnxruntime>=1.23", "huggingface_hub",
]
[project.optional-dependencies]
mlx   = ["mlx", "mlx-vlm"]                                   # Apple Silicon only
onnx  = ["onnxruntime-genai", "transformers>=5.1,<5.3"]     # all-machine VLM; torch-free
api   = ["httpx"]                                           # commercial fallback
serve = ["fastapi", "uvicorn[standard]", "python-multipart"]
dev   = ["pytest", "ruff", "mypy"]
[project.scripts]
nopaddle = "nopaddle.__main__:main"   # `nopaddle file.pdf -o out.json`
```
- Use **`opencv-python-headless`** (no GUI libs) for the Docker/server case.
- Pin `transformers<5.3` (the no-torch recursion constraint from the layout postprocessor era still applies).

### README skeleton
1. One-line pitch + the 5 selling points.
2. Quickstart: `pip install nopaddle[onnx]` → `python -m nopaddle file.pdf`.
3. Runtimes table (mlx / onnx / api) and when each is auto-selected.
4. The born-digital fast path explained (why it's 2.9× faster, 287→48 VLM calls).
5. Docker / FastAPI usage.
6. Model sources (layout + VLM HF repos), `MODEL_CACHE_DIR`, `HF_TOKEN` (optional).
7. Benchmarks vs Mistral/Pixtral-class.
8. License + acknowledgements (PaddleOCR-VL, PP-DocLayoutV3).

---

## D) ONNX CONVERSION PLAN FOR THE VLM (the hard part)

Goal: a portable `OnnxVlmBackend` that replaces `mlx-vlm` and runs on CPU/CUDA everywhere, keeping byte-for-byte-comparable parse output to the MLX path. The layout detector is already ONNX — **no work there**.

### D0. Sequencing — repo is useful BEFORE this lands
Ship in this order so value arrives early:
1. **Stage-0 (no VLM):** layout detect + born-digital text-layer hybrid only. On born-digital pages, text/title/abstract/reference/footnote regions already come from the PDF text layer (PyMuPDF) — **no VLM needed**. The repo parses born-digital prose torch-free, all-machine, on day one. Math/table/figure regions are emitted as bbox-only placeholders (or routed to the API backend if configured).
2. **Stage-1:** add `OnnxVlmBackend` for math/table/figure + scanned pages.
3. **Stage-2:** parity-validate ONNX vs MLX, flip Docker default to onnx.

### D1. Source weights & export approach (pick in this priority order)
1. **Reuse an existing ONNX export.** `AXERA-TECH/PaddleOCR-VL-1.5` (the manifest's `not_macos` entry) and/or community ONNX exports. Cheapest path — validate I/O schema, mirror to our HF org. **Try this first.**
2. **`optimum.exporters.onnx` from the HF PyTorch checkpoint** (`PaddlePaddle/PaddleOCR-VL` transformers weights). PaddleOCR-VL is a NaViT/ERNIE-class VLM; vision-encoder + decoder may need a custom `optimum` export config (KV-cache, vision tower split). Export to a vision encoder + decoder-with-past graph set.
3. **Manual `torch.onnx.export(dynamo=True, opset>=18)`** (same recipe PP-DocLayoutV3 used) if optimum lacks a config. Most work; last resort.

**Inference runtime choice for the backend:**
- **Primary: `onnxruntime-genai` (`og`)** — purpose-built for ONNX LLM/VLM decode loops: `og.Model` + `og.MultiModalProcessor` + `og.GeneratorParams` + `og.Generator` step loop, with **built-in** `no_repeat_ngram_size`, `repetition_penalty`, `temperature`, `top_p`, `max_length`. This makes the MLX-only repeat-suppression turnkey.
- **Fallback: `optimum.onnxruntime.ORTModelForVision2Seq` + HF `transformers.generate`** — `generate(no_repeat_ngram_size=12, repetition_penalty=…, do_sample=…, temperature=…, top_p=…, max_new_tokens=…)`. Also turnkey, but heavier generate loop.

Whichever runtime, expose it behind `OnnxVlmBackend._generate(image, prompt, params) -> GenResult` so the core never sees runtime details.

### D2. Reproducing the MLX-only behaviors on ONNX

| MLX-only behavior (current) | ONNX equivalent | Notes |
|---|---|---|
| Hand-rolled `make_no_repeat_ngram_processor` (the trickiest bit) | **Delete it.** Use `no_repeat_ngram_size=12` (OCR/Formula) / omit for Table, via `og.GeneratorParams` or `transformers.generate`. | The in-file comment that "mlx_vlm exposes no logits_processor" is moot on ONNX — both runtimes ship it natively. |
| `_NO_REPEAT_NGRAM_SIZE = {OCR:12, Formula:12, Table:None}` | Map to a backend-neutral `GenParams.no_repeat_ngram` per prompt; backend translates. | Table stays exempt (rows/cells legitimately repeat). |
| `mlx_vlm.load` / `generate` / `utils.load_config` / `prompt_utils.apply_chat_template` | `og.Model`+`og.MultiModalProcessor` (or `ORTModelForVision2Seq`+`AutoProcessor`); `AutoConfig`; `AutoProcessor.apply_chat_template` + `processor(images=, text=)`. | Build the same `messages=[{role:user, content:[{image},{text:prompt}]}]`. |
| `_RETRY_LADDER`/`_INITIAL_VLM_PARAMS` MLX param names (`repetition_penalty`, `repetition_context_size`, `temperature`, `top_p`) | Same numeric values → generate kwargs. The 4-rung escalation logic **ports unchanged** (it just sets kwargs). | `repetition_context_size` has no direct og/HF equivalent — drop it; `repetition_penalty` + `no_repeat_ngram_size` cover it. |
| `result.text` / `result.generation_tokens` | `tokenizer.decode(output_ids)` + `len(output_ids)`; `hit_limit = len(output_ids) >= max_tokens`. | Wrap in `GenResult(text, num_tokens, hit_limit)`. |
| Per-prompt `_MAX_TOKENS` (OCR 4096 / Table 2048 / Formula 512, default 1024) | Pass straight as `max_length`/`max_new_tokens` per prompt. | Unchanged; keep the dict in the core. |
| `mx.clear_cache()` in `release_model` | `del session/model; gc.collect()`; `torch.cuda.empty_cache()` only if a CUDA EP is in use. | No Metal cache off-Mac. |
| Darwin/arm64 platform gate | Removed; backend selection via `NOPADDLE_RUNTIME`. | — |

**Everything else already ports verbatim** (pure Python, stays in the core as the cross-platform backstop): `_detect_repetition_loop` + thresholds, `_collapse_repeated_spans`, `_collapse_nonadjacent_prose_repeats`, `_is_prose_span`, all heading/body dedup, `_is_pathological_formula_output` + Rule-F weld + `OCR:` salvage re-issue, `_otsl_to_markdown`, `associate_captions`, and the **entire born-digital text-layer hybrid** (PyMuPDF only).

### D3. Expected pitfalls
- **Multimodal processor mismatch.** PaddleOCR-VL's image preprocessing (resize/normalize/patchify, image-token insertion in the chat template) must match the export. If `og.MultiModalProcessor` lacks a config for this model, fall back to HF `AutoProcessor` + `ORTModelForVision2Seq`. **Validate the processor before trusting decode output.**
- **KV-cache / decoder-with-past export.** Without `past_key_values` the decode loop is O(n²) and slow; ensure the export produces a with-past graph. This is the most common export failure.
- **OTSL/table tokens.** PaddleOCR-VL emits OTSL tags (`<fcel>` etc.); confirm the ONNX tokenizer round-trips them (special-token preservation). `_otsl_to_markdown` depends on exact tags.
- **`no_repeat_ngram_size` availability.** Some `onnxruntime-genai` builds omit it — keep a custom `LogitsProcessor` (same n-gram-table logic over a numpy/ORT tensor) as a fallback so behavior never silently regresses.
- **Quantization drift.** An int8 ONNX VLM may regress on dense math/small formulas. Keep an fp16/fp32 option; let the parity test (D4) decide. (Mirror EXAMI's learned lesson that int8 hurt the merge-verifier recall — don't assume int8 is free.)
- **opset/runtime version pinning.** Pin `onnxruntime`/`onnxruntime-genai` and the export opset; cv2 must be pinned too (it's a hard runtime dep that was unpinned in EXAMI).
- **Sampling determinism.** MLX retry rungs use `temp` up to 0.30 + `top_p 0.9`; ONNX `do_sample=True` with a fixed seed for reproducible parity runs.

### D4. Parity validation (A/B against MLX)
- **Harness:** `tests/test_parity.py` (opt-in, `NOPADDLE_PARITY=1`). On Apple Silicon, parse a fixed corpus (born-digital academic + 1 scanned + table-heavy + formula-heavy) with both `MlxVlmBackend` and `OnnxVlmBackend`; diff at the **Region level** (element_type, normalized bbox, content).
- **Metrics:** per-region content **normalized edit distance** (lowercased, whitespace-collapsed) — target median ≤ 0.02 on OCR regions; **exact match** on OTSL→markdown table structure (cell grid identical); **formula** judged by `_is_pathological_formula_output` not firing more on ONNX than MLX; **born-digital regions must be byte-identical** (they don't touch the VLM at all — a free invariant and a great smoke test).
- **Loop/dedup regression check:** assert ONNX produces **no more** detected repetition loops than MLX on the same corpus (validates `no_repeat_ngram_size=12` ≈ the hand-rolled processor).
- **Speed/memory baseline:** record VLM-call count, wall time, peak RSS per backend; publish in `docs/benchmarks.md`. The born-digital win (287→48 VLM calls, ~2.9×) is backend-independent and should reproduce on both.
- **Gate to flip default:** ONNX becomes Docker default only when (a) born-digital byte-identical, (b) OCR median edit-distance ≤ 0.02, (c) table grid exact-match ≥ 95%, (d) no loop regression.

---

## E) PHASED ROADMAP

Each milestone is independently shippable.

**M0 — Scaffold (0.5 day).** Empty repo, `pyproject.toml` with extras, package skeleton (Section C), CI (lint + pure-Python tests), Apache-2.0 LICENSE, README pitch. No code moved yet.

**M1 — Port the torch-free core, no VLM (1–2 days).** Copy `ir.py` (renamed), `layout/{detector,postprocess,overlap}.py`, slim `models.py` to the HF-Hub resolver (Section B1/B2). Copy `region_output.py` (drop full-page path). Port the `PdfParser` core with the born-digital text-layer hybrid and all pure-Python dedup, but **VLM regions emit bbox-only placeholders**. Unit tests for IR round-trip, postprocess (synthetic tensors), overlap, dedup, region_output, and born-digital routing on a fixture PDF. **Deliverable:** born-digital prose parsing works all-machine, torch-free. This already serves selling points #1 (layout), #2 (born-digital speed), #3 (low memory).

**M2 — MLX backend behind the abstraction (1 day, Apple-Silicon dev only).** Implement `backends/base.py` + `backends/mlx_backend.py` from the existing MLX code, wire `make_parser(runtime="mlx")`. Restores full parsing on Mac and gives us the **parity reference** for M4. Verifies the backend seam is correct.

**M3 — ONNX VLM backend (HIGH RISK ⚠️, 3–6 days).** Source/export the ONNX VLM (D1), implement `onnx_backend.py` on `onnxruntime-genai` (fallback optimum+transformers), delete the hand-rolled processor in favor of native `no_repeat_ngram_size`. **Highest-risk item:** depends on a working PaddleOCR-VL ONNX export with KV-cache + a correct multimodal processor. Mitigation: try existing AXERA-TECH export first; keep the custom n-gram fallback.

**M4 — Parity validation & default flip (HIGH RISK ⚠️, 1–2 days).** Run `test_parity.py` (D4) MLX-vs-ONNX on the fixed corpus; tune quantization/sampling until the flip-gate passes. **Risk:** ONNX quant may regress on dense math/small formulas — may force fp16 (bigger model, more memory) or a targeted API fallback for formula regions. Flip Docker default to onnx once gates pass.

**M5 — FastAPI + Docker (1–2 days).** `app/main.py` (`POST /parse` multipart → ParsedDocument JSON/markdown, `/healthz`, `/info`), per-request VLM release via `release_ingestion_models` (selling point #3 in a long-running worker), `docker/Dockerfile` (slim, headless-cv2, onnx extra, no torch), compose with a model-cache volume. **Deliverable:** self-hostable endpoint (selling point #5).

**M6 — Optional commercial-VLM fallback (1–2 days).** `backends/api_backend.py` (`runtime="api"`) plugged into the **same `_generate` seam**, routed only to the math/table/figure minority and the `OCR:` salvage re-issue — born-digital prose stays free/local. Document cost model vs Mistral/Pixtral (selling point #4).

**M7 — Polish & first OSS release (1–2 days).** Benchmarks doc (born-digital wins, speed/memory vs Mistral/Pixtral), `docs/onnx_port.md`, examples, CLI entry point, version `0.1.0`, publish to PyPI + GHCR image. Tag release.

### Highest-risk items (flagged)
1. **M3 — the ONNX VLM export itself** (KV-cache + correct multimodal processor for PaddleOCR-VL). Everything else is mechanical; this is the one true unknown. Buy down early by validating the AXERA-TECH export's I/O schema in M0/M1 spare time.
2. **M4 — ONNX quantization parity on math/tables.** Int8 may regress dense formulas; budget for fp16 or a formula-only API fallback.
3. **Repeat-suppression equivalence (M3/M4).** `no_repeat_ngram_size=12` must match the hand-rolled processor's behavior; keep the custom processor as a fallback and assert no loop-regression in parity tests before deleting it.
