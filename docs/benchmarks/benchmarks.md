## Benchmarks & cost

All accuracy numbers are **PaddleOCR-VL's own published OmniDocBench scores** (the model nopaddle wraps); we do not re-run the benchmark. Cost numbers for the API path are **estimates**; the local path is genuinely $0. See [Honest caveats](#honest-caveats).

### Accuracy — OmniDocBench v1.5 *(Overall, 0–100, **higher is better ↑**)*

`Overall` is OmniDocBench's composite document-parsing score. It blends sub-metrics with mixed directions: `TextEdit` and `Reading-Order` are normalized **edit distance, lower is better ↓**; `FormulaCDM` and `TableTEDS` are **higher is better ↑**. The headline `Overall` is higher-is-better.

| System | Overall ↑ | TextEdit ↓ | FormulaCDM ↑ | TableTEDS ↑ | ReadOrder ↓ |
|---|---|---|---|---|---|
| **PaddleOCR-VL 0.9B** *(nopaddle's model)* | **92.56** | **0.035** | **91.43** | **89.76** | **0.043** |
| MinerU2.5 (1.2B) | 90.67 | 0.047 | 88.46 | 88.22 | 0.044 |
| Gemini-2.5 Pro | 88.03 | 0.075 | 85.82 | 85.71 | 0.097 |
| Mistral OCR (`mistral-ocr-latest`) | 78.83 | 0.164 | 82.84 | 70.03 | 0.144 |
| GPT-4o | 75.02 | 0.217 | 79.70 | 67.07 | 0.148 |

PaddleOCR-VL's original 0.9B weights score **92.56 Overall** ([arXiv 2510.14528](https://arxiv.org/abs/2510.14528)). The newer same-family checkpoint **PaddleOCR-VL-1.5 reaches 94.50** ([arXiv 2601.21957, Table 2](https://arxiv.org/abs/2601.21957)). Either way the 0.9B specialist **beats Mistral OCR's 78.83 by ~13.7–15.7 points** — and the gap is widest on tables (TableTEDS **89.76 vs 70.03**) and text fidelity (TextEdit **0.035 vs 0.164**, ~4.7× fewer edits to fix). The Mistral OCR row is from the PaddleOCR team's benchmark table ([arXiv 2601.21957](https://arxiv.org/abs/2601.21957)), i.e. a competitor measuring Mistral, not Mistral's own figure. Full leaderboard incl. Gemini-3 Pro (90.33), Qwen3-VL-235B (89.15), GPT-5.2 (85.50) in the v1.5 report. Benchmark spec: [OmniDocBench](https://github.com/opendatalab/OmniDocBench).

### Cost — USD per 1,000 pages

| Path | $/1,000 pages | Per-page | How it's computed |
|---|---|---|---|
| **nopaddle local (ONNX, PaddleOCR-VL 0.9B)** | **$0.00** | $0.00 | Runs on your own hardware; no API. |
| nopaddle API — born-digital (visual-minority) | **~$0.04–0.14** | ~$0.00004–0.00014 | Only the visual minority of pages hit the VLM; born-digital text bypasses OCR. |
| nopaddle API — Gemini 2.5 Flash-Lite (full-page) | **~$0.71** | ~$0.00071 | ~1,100 img + 1,500 out tok/page (see arithmetic). Batch: ~$0.36. |
| Mistral OCR (`mistral-ocr-latest`), batch | $1.00 | $0.001 | Flat per-page, 50% batch discount. |
| Mistral OCR (`mistral-ocr-latest`), standard | $2.00 | $0.002 | Flat per-page, complexity-independent. |

**Gemini arithmetic** (full-page, [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing): Flash-Lite in $0.10 / out $0.40 per 1M tok; [258 tok / 768px tile](https://ai.google.dev/gemini-api/docs/image-understanding)):
`(1100 in × $0.10/1M) + (1500 out × $0.40/1M) = $0.00011 + $0.00060 = $0.00071/page → ~$0.71/1,000` (batch at $0.05/$0.20 → ~$0.36/1,000).

**Mistral arithmetic** ([Mistral pricing](https://mistral.ai/pricing)): OCR 3 (the current `mistral-ocr-latest`) bills **$2/1,000 standard, $1/1,000 batch**, per page regardless of resolution/content. The famous "$1/1,000" was the original March-2025 launch (OCR 2503, [announcement](https://mistral.ai/news/mistral-ocr)). Mistral's flat, complexity-independent per-page rate is its honest advantage; nopaddle's $0 local (and offline) is the headline win.

### Plot data

```
ACCURACY_JSON: {"metric":"OmniDocBench v1.5 Overall (0-100)","higher_is_better":true,"systems":["PaddleOCR-VL 0.9B (nopaddle)","MinerU2.5","Gemini-2.5 Pro","Mistral OCR","GPT-4o"],"scores":[92.56,90.67,88.03,78.83,75.02]}
```

```
COST_JSON: {"unit":"USD per 1000 pages","systems":["nopaddle local (ONNX)","nopaddle API born-digital","nopaddle API Gemini full-page","Mistral OCR (batch)","Mistral OCR (standard)"],"costs":[0.0,0.09,0.71,1.0,2.0]}
```

*(born-digital plotted at the $0.09 midpoint of the $0.04–0.14 range.)*

### Honest caveats

- **Accuracy is piggybacked, not re-run.** All OmniDocBench numbers are PaddleOCR-VL's **published** scores for the reference (PyTorch/Paddle) weights ([2510.14528](https://arxiv.org/abs/2510.14528), [2601.21957](https://arxiv.org/abs/2601.21957)). nopaddle runs the model via **ONNX locally**; quantization/export can shift accuracy slightly and we have not independently re-validated the ONNX path. Read these as *"nopaddle wraps the model that scores 92.56,"* not *"nopaddle scores 92.56."*
- **Cite the version you ship.** Original 0.9B weights → lead with **92.56** ([2510.14528](https://arxiv.org/abs/2510.14528)); PaddleOCR-VL-1.5 → **94.50** ([2601.21957](https://arxiv.org/abs/2601.21957)).
- **Metric directions.** `Overall`, `FormulaCDM`, `TableTEDS` are **higher better ↑**; `TextEdit`, `Reading-Order` are normalized **edit distance, lower better ↓** (0.035 ≈ near-perfect).
- **The Mistral OCR row is a competitor's measurement**, from the PaddleOCR team's table ([2601.21957](https://arxiv.org/abs/2601.21957)) — not Mistral's own published figure. Mistral's *self-reported* internal set claims ~94.89 Overall ([mistral.ai/news/mistral-ocr](https://mistral.ai/news/mistral-ocr)); treat vendor self-reports as claims, not neutral. Don't mix the two scales.
- **Cost for the API path is estimated**, not metered: it depends on actual image-tile count and output length per page, so real cost varies with document complexity. The **local ONNX path is genuinely $0** (your compute). Mistral's per-page rate is **official and exact** ([mistral.ai/pricing](https://mistral.ai/pricing)).
- **Version trap:** "Mistral OCR" today = **OCR 3** (Dec 2025) behind `mistral-ocr-latest`, at $2/1,000 standard — *not* the original $1/1,000 launch, and *not* the Mixtral chat model.
