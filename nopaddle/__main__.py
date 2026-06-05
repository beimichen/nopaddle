"""CLI entry point: ``python -m nopaddle file.pdf [--format markdown]``."""

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="nopaddle",
        description="Parse a PDF into structured regions (JSON or Markdown).",
    )
    p.add_argument("pdf", type=Path, help="path to the PDF")
    p.add_argument("--runtime", default="auto",
                   choices=["auto", "onnx", "api", "none"],
                   help="VLM runtime (default: auto)")
    p.add_argument("--max-pages", type=int, default=1200)
    p.add_argument("--quantization", "--quant", default=None,
                   choices=["fp32", "q8", "q4", "quint8"],
                   help="ONNX VLM precision (default: $NOPADDLE_ONNX_QUANT or q8)")
    p.add_argument("--model", default=None,
                   help="API VLM model for --runtime api: gemini-2.5-flash-lite | "
                        "gemini-2.5-flash | gemini-2.5-pro | gpt-4o-mini | gpt-5.4-mini | "
                        "gpt-4o | gpt-5.5 (default: $NOPADDLE_API_MODEL or gemini-2.5-flash-lite)")
    p.add_argument("--concurrency", type=int, default=None,
                   help="Max VLM regions per page to run concurrently "
                        "(default: $NOPADDLE_CONCURRENCY or 1; thread-safe backends only)")
    p.add_argument("--format", default="json", choices=["json", "markdown"])
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="output file (default: stdout)")
    args = p.parse_args(argv)

    from nopaddle import parse_pdf  # lazy: keep --help fast

    extra = {"concurrency": args.concurrency} if args.concurrency is not None else {}
    doc = parse_pdf(args.pdf, runtime=args.runtime, max_pages=args.max_pages,
                    quantization=args.quantization, model=args.model, **extra)
    out = doc.to_markdown() if args.format == "markdown" else doc.to_json()

    if args.output:
        args.output.write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
