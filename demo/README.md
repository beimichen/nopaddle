---
title: nopaddle
emoji: 🚣
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.13.0
app_file: app.py
pinned: false
suggested_hardware: cpu-basic
short_description: PaddleOCR-grade PDF parsing, minus PaddlePaddle and PyTorch.
---

# nopaddle, live demo

A Gradio front end for [nopaddle](https://github.com/beimichen/nopaddle): upload a
PDF and get structured Markdown + JSON back (layout detection, the born-digital
text-layer fast path, and the ONNX VLM for math, tables, and figures).

## Deploy this as a Hugging Face Space

This folder *is* the Space. The files (`app.py`, `requirements.txt`, and this
`README.md`) belong at the **root** of the Space repo, not in a `demo/` subdir.

1. Create a Space: https://huggingface.co/new-space (SDK: **Gradio**, hardware:
   **CPU basic** is enough).
2. Copy this folder's three files to the Space repo root and push:
   ```bash
   cp demo/app.py demo/requirements.txt demo/README.md /path/to/space-repo/
   cd /path/to/space-repo && git add . && git commit -m "nopaddle demo" && git push
   ```
3. The Space builds, then runs `app.py`. The first parse downloads the ~1.2 GB
   q8 ONNX VLM from the Hub (about a minute on CPU); the parser is kept warm
   after that.

## Notes

- **Backend.** Defaults to the local **`onnx`** runtime (free, no key). To use a
  hosted model instead, set Space secrets `NOPADDLE_RUNTIME=api`,
  `NOPADDLE_API_MODEL=gemini-2.5-flash-lite`, and `GEMINI_API_KEY=...`.
- **Page cap.** The demo parses at most `NOPADDLE_DEMO_MAX_PAGES` pages (default
  5) to keep CPU runs short. Raise it via a Space variable.
- **Local run.** `pip install "nopaddle[onnx]" gradio && python app.py`.
