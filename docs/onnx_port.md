# nopaddle ONNX backend — PaddleOCR-VL export recommendation

## 1) VERDICT — YES, a usable export exists

**Use [`onnx-community/PaddleOCR-VL-1.5-ONNX`](https://huggingface.co/onnx-community/PaddleOCR-VL-1.5-ONNX).** It is the single best candidate and the only one that clears all four hard bars *as shipped*:

- **Real graphs, both halves** — `vision_encoder.onnx` (NaViT dynamic-res, `pixel_values`+`image_grid_thw` → `image_embeds[N,1024]`), `embedding.onnx` (token-embed lookup, for image-token splicing), `decoder.onnx` (ERNIE-4.5-0.3B, 18 layers). External-data layout (small `.onnx` stub + multi-GB `.onnx.data`).
- **True KV-cache** — despite the plain `decoder.onnx` name and `config.json use_cache:false` (both red herrings), the graph was byte-parsed: **38 inputs incl. `past_key_values.0..17.{key,value}` and 37 outputs incl. `present.*`**, single merged prefill+decode graph, **0 If-nodes → O(n) decode.** This is verified, not card-claimed.
- **Full multimodal processor present** — `processing_paddleocr_vl.py`, `image_processing_paddleocr_vl.py`, `configuration_paddleocr_vl.py`, `chat_template.jinja`, `tokenizer.json`, `processor_config.json`. Image preprocessing + image-token insertion (`image_token_id=100295`) + the `OCR:` / `Table Recognition:` / `Formula Recognition:` prompt path are all covered.
- **Apache-2.0**, permissive.
- **Quantization range**: FP32 base (vision 1.76 GB + decoder 1.44 GB + embed 0.42 GB), plus `decoder_q4/q8/quint8` and `vision_encoder_q4/q8`. (Note: embedding stays FP32 and dominates the quantized footprint at 424 MB; no fp16.) File tree re-confirmed live.

**Single caveat (integration cost, not a correctness gap):** no `genai_config.json` and no canned inference code (only a sign-in-gated OpenVINO Colab), so you write the 3-graph orchestration loop yourself.

## 2) RUNNER-UP / PARTIALS

- **[`lbm364dl/PaddleOCR-VL-1.5-ONNX`](https://huggingface.co/lbm364dl/PaddleOCR-VL-1.5-ONNX)** — only repo with a `decoder_model_merged.onnx` (227 MB, validated FP32 cosine 1.0 in its README). But **INT4-only** (confirmed live: 3 inline-weight graphs, ~1 GB total, no FP32/fp16 variant; OCR fidelity at Q4 unverified — vision cos 0.96 / decoder 0.97) **and it does NOT bundle the processor `.py` files or `chat_template.jinja`** (only `auto_map` references them). Worth watching as a fallback / for its validation table; not better than onnx-community.
- **[`bakhil-aissa/PaddleOCR-VL-1.5-ONNX`](https://huggingface.co/bakhil-aissa/PaddleOCR-VL-1.5-ONNX)** — a re-edited mirror of the onnx-community lineage; **no KV-cache graph** (`use_cache:false`, plain `decoder.onnx` only) and **license UNDECLARED**. Redundant; do not adopt.
- **Cross-platform non-ONNX alternative**: [`PaddlePaddle/PaddleOCR-VL-1.5-GGUF`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5-GGUF) + llama.cpp PR [#18825](https://github.com/ggml-org/llama.cpp/pull/18825). Official, Apache-2.0, CPU/CUDA today, O(n) decode — but it is GGUF, not ONNX, so it fails the strict ONNX-runtime bar. Keep as Plan C and as the authoritative reference for NaViT/mrope/patch-positions if you ever export yourself.
- **Wrong-architecture / unusable** (flag so nobody wastes time): `monkt/paddleocr-onnx`, `marsena/paddleocr-onnx-models` (classic DBNet+CRNN CTC, not the VLM); `AXERA-TECH/PaddleOCR-VL-1.5` (`.axmodel` NPU, not ONNX); `TimmyOVO/PaddleOCR-VL-Quantization` (`.dsq` Candle); `wangjazz/...` (no processor, prefill-only); `DJSlapNutzDev/...-For-Manga-ONNX` (manga fine-tune, no general/table/formula training, no processor); `baidu/ERNIE-4.5-0.3B-PT` (LM half only, no ONNX, no vision).

## 3) IF REUSE (recommended path)

- **Repo:** `onnx-community/PaddleOCR-VL-1.5-ONNX`, `onnx/` folder.
- **What's in it:** `vision_encoder.onnx`(+`.data`), `embedding.onnx`(+`.data`), `decoder.onnx`(+`.data` with KV-cache), plus q4/q8 variants; full processor + tokenizer + `chat_template.jinja` at repo root.
- **Runtime:** **raw `onnxruntime`** (CPU `CPUExecutionProvider` / CUDA `CUDAExecutionProvider`). NOT onnxruntime-genai out of the box (no `genai_config.json`). The HF `PaddleOCRVLProcessor` (via `trust_remote_code` from this repo's bundled `.py` + chat template) handles image preprocessing, the `OCR:` / `Table Recognition:` / `Formula Recognition:` prompts, and image-token insertion.
- **First integration step for `OnnxVlmBackend`:** implement the 3-graph orchestration loop:
  1. `processor(image, prompt)` → `pixel_values`, `image_grid_thw`, `input_ids`.
  2. `vision_encoder` → `image_embeds`; `embedding` on `input_ids` → text embeds.
  3. Scatter `image_embeds` into the embed stream at `image_token_id=100295` → `inputs_embeds`.
  4. Loop `decoder` feeding `inputs_embeds`/`attention_mask` + `past_key_values.*`, reading back `present.*` each step (greedy/sampled) until EOS.
  Start on the **FP32** graphs for a correctness baseline, then drop to `*_q8`/`*_q4` and OCR-accuracy-validate before shipping.

## 4) IF EXPORT-OURSELVES (only if reuse fails accuracy)

- **Most viable DIY path:** `optimum.exporters.onnx` with **custom `OnnxConfig` subclasses** via `custom_onnx_configs={vision_encoder, embed_tokens, decoder_model, decoder_with_past_model}` + `trust_remote_code=True`, `no_post_process=True`, `with_behavior('decoder', use_past=True)`. Optimum has **no built-in `paddleocr_vl` config** (request [optimum#2421] closed *not-planned*), so this is hand-written. Blueprint: `onnx-community/LFM2-VL-450M-ONNX` (near-identical small NaViT VLM exported in exactly this layout). **onnxruntime-genai builder is NOT turnkey** — it recognizes `Ernie4_5ForCausalLM` (decoder only) but never emits a vision encoder and doesn't know `PaddleOCRVLForConditionalGeneration`/`PaddleOCRTextModel`.
- **Source checkpoint:** [`PaddlePaddle/PaddleOCR-VL-1.5`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5) (Apache-2.0, full processor + chat template; targets 1.5/1.6 which are architecturally identical).
- **#1 expected blocker:** the **NaViT dynamic-resolution vision encoder** — `image_grid_thw`-driven variable token count + `spatial_merge_size=2` makes the vision graph's sequence length data-dependent; you must define correct dynamic axes + a `DummyInputGenerator` and verify the trace doesn't bake in a fixed resolution (the exact issue that stalled #2421). Secondary: mrope/`rope_sections` (not plain RoPE) and a correct GQA (16 q / 2 kv, head_dim 128) `DummyPastKeyValuesGenerator` for the with-past graph.

## 5) DECISION

**Reuse `onnx-community/PaddleOCR-VL-1.5-ONNX`** — it is the only export with a *verified* KV-cache decoder, a full bundled processor/chat-template, Apache-2.0, and a complete fp32→q4 precision range, so the remaining work is a host-side decode loop rather than a multi-week custom NaViT/mrope ONNX export.

### Uncertainty flags
- **UNVERIFIED:** OCR fidelity of the quantized (q8/q4) variants vs FP32 — must be smoke-tested on real docs before shipping quantized.
- **UNVERIFIED:** authoring a `genai_config.json` to run under onnxruntime-genai (the *preferred* runtime) is plausible given standard past/present I/O, but unproven for this arch — raw onnxruntime is the safe target.
- **NOTE:** "likes" figures across these repos in earlier notes were download counts; adoption is low across the board, so treat all exports as niche and validate behavior against source, not cards.
