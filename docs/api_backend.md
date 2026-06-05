# nopaddle `ApiVlmBackend` — Restricted Vision-Model Enum Recommendation

## 1. DeepSeek verdict — definitive

**DeepSeek's hosted API (`api.deepseek.com`) does NOT accept image input as of 2026-06. It is text-only. Do not offer it as a vision/OCR option.**

Reconciling the "V4 is multimodal" observation:

- The claim is **true for the open-weights model and its benchmarks** (DeepSeek-V4, MIT weights, released 2026-04-24, marketed as "native multimodal training"). It is **false for the hosted chat endpoint** you'd actually call from `ApiVlmBackend`.
- The official **create-chat-completion schema** defines message `content` as a **plain string** for system/user/assistant roles — there is no `image_url` content part and no array-of-parts content. There is no `image_url` example anywhere in the official API docs. ([create-chat-completion](https://api-docs.deepseek.com/api/create-chat-completion))
- The official **list-models** endpoint and **pricing** page expose only `deepseek-v4-flash` and `deepseek-v4-pro` (plus deprecated `deepseek-chat`/`deepseek-reasoner`) — none documented as accepting image input. ([list-models](https://api-docs.deepseek.com/api/list-models), [pricing](https://api-docs.deepseek.com/quick_start/pricing))
- **`deepseek-vision-preview` does not exist** — it appears only in AI-generated search summaries (hallucinated). Never add it to the enum.

> Note: the existing repo `deepseek.ts` provider (`https://api.deepseek.com/v1/chat/completions`, `deepseek-chat`) is a **text** path for `llm_v2` and is unrelated to OCR. Do not extend it to images.

**Action: exclude DeepSeek from the vision enum.** If a DeepSeek key is configured, the image path should hard-error: *"DeepSeek's hosted API is text-only as of 2026-06; pick an OpenAI or Gemini vision model."* Re-verify before any future release.

## 2. Curated model enum

Small, vetted, vision-capable, currently-available models. Preview ids excluded (they churn).

```python
from enum import Enum

class ApiModel(str, Enum):
    # ── Google Gemini (OpenAI-compatible endpoint) ──
    GEMINI_25_FLASH_LITE = "gemini-2.5-flash-lite"   # DEFAULT (cheap)
    GEMINI_25_FLASH      = "gemini-2.5-flash"        # quality step-up
    GEMINI_25_PRO        = "gemini-2.5-pro"          # premium fallback

    # ── OpenAI ──
    GPT_4O_MINI   = "gpt-4o-mini"    # cheapest
    GPT_5_4_MINI  = "gpt-5.4-mini"   # DEFAULT (best price/accuracy mini)
    GPT_4O        = "gpt-4o"         # quality workhorse
    GPT_5_5       = "gpt-5.5"        # premium / hardest crops

# id -> (provider, base_url, key_env, is_default_for_provider)
MODEL_REGISTRY = {
    ApiModel.GEMINI_25_FLASH_LITE: ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", True),
    ApiModel.GEMINI_25_FLASH:      ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", False),
    ApiModel.GEMINI_25_PRO:        ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", False),
    ApiModel.GPT_4O_MINI:          ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", False),
    ApiModel.GPT_5_4_MINI:         ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", True),
    ApiModel.GPT_4O:               ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", False),
    ApiModel.GPT_5_5:              ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", False),
}
```

| Provider | Model id | Tier | Vision verified | Note |
|---|---|---|---|---|
| **Gemini** | **`gemini-2.5-flash-lite`** ★default | cheap ($0.10/$0.40 per 1M) | YES — `image_url` over OpenAI-compat | Stable/GA; matches repo `GEMINI_MODEL` default; high-volume OCR |
| Gemini | `gemini-2.5-flash` | mid ($0.30/$2.50) | YES | Best documented Flash OCR track record; dense tables/formulas |
| Gemini | `gemini-2.5-pro` | premium ($1.25–2.50 / $10–15) | YES | Hardest mixed layouts; thinking can't be disabled |
| **OpenAI** | **`gpt-5.4-mini`** ★default | mid ($0.75/$4.50) | YES — `Image: Input only` | Best price/accuracy in mini class |
| OpenAI | `gpt-4o-mini` | cheap ($0.15/$0.60) | YES | Cheapest; weakest on dense/handwritten |
| OpenAI | `gpt-4o` | mid ($2.50/$10.00) | YES | Mature, reliable vision workhorse |
| OpenAI | `gpt-5.5` | premium ($5.00/$30.00) | YES | Top accuracy; reserve for difficult crops, not bulk |

**Cheap-vs-quality:** start cheap (`gemini-2.5-flash-lite` / `gpt-4o-mini`), escalate to `gemini-2.5-flash` / `gpt-5.4-mini` for dense tables & `Formula Recognition:`, reserve `gemini-2.5-pro` / `gpt-5.5` for hardest pages.

**Deliberately excluded from the enum:**
- All DeepSeek models (text-only — §1).
- All **preview** ids (`gemini-3-flash-preview`, `gemini-3.1-pro-preview`, etc.) — unstable, churn.
- **`gemini-3.1-flash-lite`** despite GA/cheap: a [reported OCR hallucination regression vs 2.5-flash](https://discuss.ai.google.dev/t/critical-ocr-performance-regression-2-5-flash-vs-3-1-flash-lite/145361) AND thinking cannot be disabled (no `reasoning_effort="none"`). The repo already scopes 3.1-flash-lite to `merge_verify` only.
- **`gemini-3.5-flash`** ($1.50/$9.00): ~5× input cost for marginal OCR gain; thinking can't be turned off.

Sources: [OpenAI models](https://developers.openai.com/api/docs/models) ([gpt-4o](https://developers.openai.com/api/docs/models/gpt-4o), [gpt-5.4-mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini), [gpt-5.5](https://developers.openai.com/api/docs/models/gpt-5.5)), [OpenAI images-vision](https://developers.openai.com/api/docs/guides/images-vision); [Gemini models](https://ai.google.dev/gemini-api/docs/models), [Gemini OpenAI-compat](https://ai.google.dev/gemini-api/docs/openai), [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing).

## 3. Design — wiring into `ApiVlmBackend`

**Provider is inferred from the chosen model, not selected separately.** The user picks one `ApiModel`; `MODEL_REGISTRY` resolves `(provider, base_url, key_env)`. This makes invalid provider/model combinations unrepresentable.

```python
class ApiVlmBackend:
    def __init__(self, model: ApiModel):
        self.model = model
        self.provider, self.base_url, key_env, _ = MODEL_REGISTRY[model]
        key = os.environ.get(key_env)
        if not key:
            raise ConfigError(f"{key_env} not set for model {model.value}")
        self.client = OpenAI(base_url=self.base_url, api_key=key)  # OpenAI-compat for BOTH

    def recognize(self, image_bytes: bytes, task_prompt: str) -> str:
        data_url = "data:image/png;base64," + base64.b64encode(image_bytes).decode()
        ...
```

Both OpenAI and Gemini speak the **OpenAI-compatible Chat Completions** schema with `image_url` content parts (base64 data URL for the cropped region), so a single client path serves both — only `base_url`, `key_env`, and a few per-model knobs (§4) differ.

**Escape hatch — keep a guarded CUSTOM override, don't fully lock down.** Self-hosted / OpenRouter / Together / DeepSeek-VL endpoints are legitimate. Recommended shape:

- The **enum is the only thing surfaced in normal UI** (a clean dropdown of vetted, vision-capable ids).
- An **advanced/"Custom OpenAI-compatible endpoint"** path accepts `(base_url, model_id, api_key_env)` explicitly, **gated behind an advanced toggle**, with a non-blocking warning that vision support isn't validated for arbitrary models. This preserves flexibility (e.g., a future hosted DeepSeek-VL) without polluting the curated list or letting users accidentally pick a text-only model from the main UI.

This gives: safe-by-default curated enum, provider auto-inferred, plus a clearly-marked override for power users.

## 4. Per-model call quirks to encode

Common to all (OCR is deterministic transcription, not generation):

- **`temperature=0`** — deterministic transcription.
- **Omit `frequency_penalty` / `presence_penalty`** — penalizing repetition corrupts legitimately repeated tokens (table cells, numbers).
- Use **`max_completion_tokens`** (not the deprecated `max_tokens`) on OpenAI; size generously for full-region transcription.
- Send the cropped region as an `image_url` content part with a base64 **data URL**.

Provider/model-specific:

**OpenAI**
- Set **`detail:"high"`** on the `image_url` for OCR (never `"low"` — it downsamples to 512px and drops fine text). On **GPT-5.x**, prefer `detail:"original"` for small-text/dense crops (`auto` already maps to original on `gpt-5.5`). ([images-vision](https://developers.openai.com/api/docs/guides/images-vision))
- GPT-5.x are **reasoning models** — set **reasoning effort low** for plain OCR to avoid runaway output-token cost (it doesn't help transcription).

**Gemini** (OpenAI-compat endpoint)
- Set **`reasoning_effort="none"`** to suppress the hidden thinking budget — **supported ONLY on Gemini 2.5 Flash / Flash-Lite**. ([Gemini OpenAI-compat](https://ai.google.dev/gemini-api/docs/openai), [thinking](https://ai.google.dev/gemini-api/docs/thinking))
- **`gemini-2.5-pro` does NOT support `reasoning_effort="none"`** (per Google's own OpenAI-compat doc, reasoning cannot be turned off for 2.5 Pro or any Gemini 3 model) — don't send it to Pro; expect higher latency/cost there.
- Gemini has **no `detail` knob** — omit it (it's an OpenAI-only field).
- Gemini accepts the base64 data-URL `image_url` directly; no `detail` needed.

**DeepSeek** — N/A (no image path; hard-error per §1).
