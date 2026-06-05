#!/usr/bin/env python3
"""Parse a PDF with nopaddle and print JSON or Markdown.

Examples:

    # JSON to stdout (default), auto-selected runtime
    python examples/parse_pdf.py mydoc.pdf

    # Markdown to stdout
    python examples/parse_pdf.py mydoc.pdf --format markdown

    # Force the all-machine ONNX runtime, cap pages, write to a file
    python examples/parse_pdf.py mydoc.pdf --runtime onnx --max-pages 50 -o out.md --format markdown
"""

import argparse
import sys

from nopaddle import parse_pdf


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="parse_pdf.py",
        description="Parse a PDF into structured JSON or Markdown using nopaddle.",
    )
    parser.add_argument("pdf", help="path to the PDF file to parse")
    parser.add_argument(
        "--runtime",
        choices=("auto", "mlx", "onnx", "api"),
        default="auto",
        help="VLM runtime to use (default: auto)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=1200,
        help="maximum number of pages to parse (default: 1200)",
    )
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="output format (default: json)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="output file path (default: stdout)",
    )
    args = parser.parse_args(argv)

    doc = parse_pdf(args.pdf, runtime=args.runtime, max_pages=args.max_pages)

    if args.format == "markdown":
        rendered = doc.to_markdown()
    else:
        rendered = doc.to_json()

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            if not rendered.endswith("\n"):
                fh.write("\n")
    else:
        print(rendered)

    return 0


if __name__ == "__main__":
    sys.exit(main())
