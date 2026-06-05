"""
Markdown rendering for a parsed document.

Turns a :class:`nopaddle.ir.ParsedDocument` into a single Markdown string.
Regions are assumed to already be in reading order (the layout detector +
postprocess stages establish that), so rendering is a straight top-to-bottom
walk: pages, then regions, mapping each ``region.element_type`` to its Markdown
shape.

Type mapping
------------
======================  ===========================================
element_type            Markdown
======================  ===========================================
``title``               ``# <content>``
``section_header``      ``## <content>``
``caption``             ``*<content>*`` (italic)
``footnote``            ``*<content>*`` (italic)
``formula``             ``$$<content>$$`` (block math, unless already wrapped)
``code``                fenced ``` block
``table``               content emitted verbatim (already Markdown/OTSL-converted)
``picture`` / ``figure``  ``![figure](#)`` placeholder + bbox HTML comment
everything else         the content as a paragraph
======================  ===========================================

Empty / placeholder regions (``content == ""``) are skipped: a bbox-only
picture from a backend-less run, or a dropped region, should not leave a
dangling marker in the prose.

Pure stdlib. IR types are imported only under ``TYPE_CHECKING`` so that
``ir.py``'s lazy ``from .render import document_to_markdown`` cannot form an
import cycle.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only, avoids an import cycle
    from .ir import Page, ParsedDocument, Region

__all__ = ["document_to_markdown", "page_to_markdown"]


def _is_wrapped(text: str, opener: str, closer: str) -> bool:
    """True if ``text`` already starts/ends with the given delimiters."""
    return text.startswith(opener) and text.endswith(closer) and len(text) >= len(opener) + len(closer)


def _format_formula(content: str) -> str:
    r"""Wrap a formula in ``$$...$$`` block math, unless it is already wrapped.

    Recognizes content already delimited as ``$$...$$``, ``$...$``, or a LaTeX
    math environment (``\[...\]``, ``\begin{...}...\end{...}``) and leaves it
    untouched in those cases to avoid double-wrapping.
    """
    text = content.strip()
    if not text:
        return ""
    if _is_wrapped(text, "$$", "$$"):
        return text
    if _is_wrapped(text, r"\[", r"\]"):
        return text
    if text.startswith(r"\begin{") and text.endswith("}") and r"\end{" in text:
        return text
    # A bare ``$...$`` inline formula: promote to a block so it stands alone.
    if _is_wrapped(text, "$", "$") and not text.startswith("$$"):
        text = text[1:-1].strip()
    return f"$$\n{text}\n$$"


def _format_code(content: str, metadata) -> str:
    """Render a code/algorithm block as a fenced Markdown code block."""
    lang = ""
    if isinstance(metadata, dict):
        lang = str(metadata.get("language") or metadata.get("lang") or "")
    fence = "```"
    # If the content itself contains a triple-backtick run, widen the fence so
    # the block stays balanced.
    while fence in content:
        fence += "`"
    return f"{fence}{lang}\n{content}\n{fence}"


def _format_picture(region: Region) -> str:
    """Render a figure/picture as a placeholder image link with a bbox comment."""
    bbox = region.bbox
    alt = "figure"
    if isinstance(region.metadata, dict):
        alt = str(region.metadata.get("alt") or region.metadata.get("caption") or "figure")
    coords = f"{bbox.x_min},{bbox.y_min},{bbox.x_max},{bbox.y_max}"
    # The image isn't materialized inline; emit a placeholder link plus an HTML
    # comment carrying the normalized bbox so downstream tooling can locate it.
    return f"![{alt}](#)\n<!-- figure bbox={coords} page={region.page} -->"


def region_to_markdown(region: Region) -> str:
    """Render a single region to a Markdown block, or ``""`` to skip it.

    Picture/figure regions are the one exception to the empty-content skip: a
    bbox-only picture is still meaningful, so it renders a placeholder. All
    other empty regions render to ``""`` and are dropped by the caller.
    """
    etype = (region.element_type or "text").lower()

    if etype in ("picture", "figure", "image", "chart"):
        return _format_picture(region)

    content = (region.content or "").strip()
    if not content:
        return ""

    if etype == "title":
        return f"# {content}"
    if etype == "section_header":
        return f"## {content}"
    if etype in ("caption", "footnote"):
        # Collapse internal newlines so the italic span stays on one logical line.
        return f"*{' '.join(content.split())}*"
    if etype == "formula":
        return _format_formula(content)
    if etype == "code":
        return _format_code(content, region.metadata)
    if etype == "table":
        # Already Markdown (or OTSL converted to Markdown upstream): emit as-is.
        return content

    # Default: plain prose paragraph (text, abstract, reference, ...).
    return content


def page_to_markdown(page: Page) -> str:
    """Render one page's regions to Markdown, blocks separated by blank lines."""
    blocks: list[str] = []
    for region in page.regions:
        block = region_to_markdown(region)
        if block:
            blocks.append(block)
    return "\n\n".join(blocks)


def document_to_markdown(doc: ParsedDocument) -> str:
    """Render a whole :class:`~nopaddle.ir.ParsedDocument` to a Markdown string.

    Pages are concatenated in order, each separated by a blank line. Pages that
    produce no renderable blocks contribute nothing (no stray separators).
    """
    page_blocks: list[str] = []
    for page in doc.pages:
        md = page_to_markdown(page)
        if md:
            page_blocks.append(md)
    return "\n\n".join(page_blocks)
