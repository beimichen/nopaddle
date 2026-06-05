"""Gradio 'try it live' demo for nopaddle, deployable as a Hugging Face Space.

Upload a PDF; nopaddle parses it (layout detection + the born-digital text-layer
fast path + the ONNX VLM for math/tables/figures) and returns Markdown plus the
structured JSON.

The runtime defaults to the local ONNX backend (free, no API key). The VLM
(~1.2 GB, q8) downloads from the Hub on the first parse, so the first request
takes ~a minute on a CPU Space; the parser is then kept warm and later requests
are fast. Override via env vars:

    NOPADDLE_RUNTIME=api  NOPADDLE_API_MODEL=gemini-2.5-flash-lite  GEMINI_API_KEY=...

Run locally with:  python demo/app.py
"""

import json
import os
import threading
from pathlib import Path

import gradio as gr

from nopaddle import make_parser

RUNTIME = os.getenv("NOPADDLE_RUNTIME", "onnx")
QUANT = os.getenv("NOPADDLE_ONNX_QUANT", "q8")
API_MODEL = os.getenv("NOPADDLE_API_MODEL")  # only used when RUNTIME == "api"
MAX_PAGES = int(os.getenv("NOPADDLE_DEMO_MAX_PAGES", "5"))

_parser = None
_parser_lock = threading.Lock()


def _get_parser():
    """Build the parser once and keep it warm across requests (thread-safe)."""
    global _parser
    if _parser is None:
        with _parser_lock:
            if _parser is None:  # double-checked: only the first request builds it
                _parser = make_parser(RUNTIME, quantization=QUANT, model=API_MODEL)
    return _parser


def run_parse(pdf_path: str | None) -> tuple[str, str]:
    """Parse an uploaded PDF and return (markdown, pretty-printed JSON)."""
    if not pdf_path:
        return "Upload a PDF to begin.", "{}"
    try:
        doc = _get_parser().parse_pdf(Path(pdf_path), max_pages=MAX_PAGES)
    except Exception as exc:  # surface parse errors in the UI instead of 500ing
        return f"**Parse failed:** {exc}", "{}"
    markdown = doc.to_markdown() or "_(no extractable content)_"
    data = json.dumps(doc.to_dict(), indent=2, ensure_ascii=False)
    return markdown, data


with gr.Blocks(title="nopaddle") as demo:
    gr.Markdown(
        "# nopaddle\n"
        "**PaddleOCR-grade document parsing, minus PaddlePaddle, minus PyTorch.** "
        "Upload a PDF and get structured Markdown + JSON back "
        "([source](https://github.com/beimichen/nopaddle)).\n\n"
        f"_Backend: **{RUNTIME}**. The first parse downloads the model, so give it "
        f"a minute; later ones are fast. Capped at {MAX_PAGES} pages for the demo._"
    )
    with gr.Row():
        pdf = gr.File(label="PDF", file_types=[".pdf"], type="filepath")
        run = gr.Button("Parse", variant="primary")
    with gr.Tab("Markdown"):
        md_out = gr.Markdown()
    with gr.Tab("JSON"):
        json_out = gr.Code(language="json")
    run.click(run_parse, inputs=pdf, outputs=[md_out, json_out])


if __name__ == "__main__":
    demo.launch()
