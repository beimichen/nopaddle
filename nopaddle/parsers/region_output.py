"""
Region-output adapter (PaddleOCR-VL text → IR Regions).

Converts PaddleOCR-VL output (Markdown/text/LaTeX) into :class:`Region`
objects for consumption by the parser core and downstream pipeline.

Per-region helpers (used for targeted VLM calls on cropped regions and for
reading the born-digital PDF text layer):

- parse_ocr_output()      → text, section_header, code, list_item, ...
- parse_table_output()    → table (OTSL or markdown pipe format)
- parse_formula_output()  → formula (with letter-spaced/weld pathology salvage)
- create_visual_element() → figure/picture placeholder
- associate_captions()    → fold caption regions into their figure/table
- _text_to_elements()     → map clean PDF-text-layer slices to Regions
"""

import logging
import re
from typing import Any, Optional

from ..ir import BBox, Region

logger = logging.getLogger(__name__)

# ── Regex patterns ───────────────────────────────────────────────────────

# Markdown heading pattern: # Heading, ## Heading, etc.
_HEADING_RE = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)

# Code fence pattern
_CODE_FENCE_RE = re.compile(r'```(?:\w*)\n(.*?)```', re.DOTALL)

# Unordered list item: - item or * item
_UL_ITEM_RE = re.compile(r'^[\-\*]\s+(.+)$', re.MULTILINE)

# Ordered list item: 1. item, 2. item
_OL_ITEM_RE = re.compile(r'^\d+\.\s+(.+)$', re.MULTILINE)

# PaddleOCR-VL artifact: the chat template injects `\n` after `Assistant:`
# (HF discussion #85), and high repetition_penalty values amplify early
# structural-token emission, so the model occasionally splits a single
# English sentence with a `\n\n` mid-content. Symptom is a paragraph break
# followed by a lowercase word — no English sentence starts that way, so
# it's a high-precision signal of a parser artifact. Heal before block
# splitting; otherwise the chunker faithfully serializes the bogus break.
_MIDSENTENCE_BREAK_RE = re.compile(r'\n\s*\n(?=[a-z])')


def _repair_parser_artifacts(text: str) -> str:
    """Heal known PaddleOCR-VL artifacts before block splitting."""
    return _MIDSENTENCE_BREAK_RE.sub(' ', text)


# ── Per-region parsing helpers ───────────────────────────────────────────


def parse_ocr_output(
    text: str,
    bbox: BBox,
    page: int,
    yolo_class: str,
    confidence: float,
) -> list[Region]:
    """Convert OCR: prompt output into Regions.

    Handles plain text and Markdown formatting from PaddleOCR-VL.
    Splits into paragraphs, detects headings, code blocks, and lists.

    Args:
        text: Raw text from PaddleOCR-VL OCR: prompt
        bbox: Bounding box of the detected region (0-1000 normalized)
        page: 1-based page number
        yolo_class: Layout class name (e.g., 'plain_text', 'title', 'footnote')
        confidence: Layout detection confidence

    Returns:
        List of Region objects
    """
    text = text.strip()
    if not text:
        return []

    # Map layout class directly for non-text types
    # Supports both YOLO (title, figure_caption) and PP-DocLayoutV3 (doc_title, figure_title)
    if yolo_class in ('title', 'doc_title'):
        return [Region(
            element_type='title',
            content=text,
            bbox=bbox,
            page=page,
            confidence=confidence,
        )]

    if yolo_class == 'paragraph_title':
        return [Region(
            element_type='section_header',
            content=text,
            bbox=bbox,
            page=page,
            confidence=confidence,
        )]

    if yolo_class in ('figure_caption', 'table_caption', 'figure_title'):
        caption_for = 'table' if yolo_class == 'table_caption' else 'figure'
        return [Region(
            element_type='caption',
            content=text,
            bbox=bbox,
            page=page,
            confidence=confidence,
            metadata={'caption_for': caption_for},
        )]

    if yolo_class in ('footnote', 'table_note'):
        return [Region(
            element_type='footnote',
            content=text,
            bbox=bbox,
            page=page,
            confidence=confidence,
        )]

    # For plain_text and list regions, parse Markdown structure
    elements = []

    # Extract code fences first (remove from text to avoid double-parsing)
    remaining = text
    code_blocks = list(_CODE_FENCE_RE.finditer(text))
    if code_blocks:
        parts = _CODE_FENCE_RE.split(text)
        # _CODE_FENCE_RE.split gives [before, captured_group1, after, ...]
        # Rebuild non-code segments and create code elements
        remaining_parts = []
        for i, part in enumerate(parts):
            if i % 2 == 0:
                remaining_parts.append(part)
            else:
                elements.append(Region(
                    element_type='code',
                    content=part.strip(),
                    bbox=bbox,
                    page=page,
                    confidence=confidence,
                ))
        remaining = '\n'.join(remaining_parts)

    # Parse remaining text into paragraphs, headings, lists
    _parse_text_blocks(remaining, bbox, page, confidence, yolo_class, elements)

    return elements if elements else [Region(
        element_type='text',
        content=text,
        bbox=bbox,
        page=page,
        confidence=confidence,
    )]


def _parse_text_blocks(
    text: str,
    bbox: BBox,
    page: int,
    confidence: float,
    yolo_class: str,
    elements: list[Region],
):
    """Parse text into paragraphs, headings, and list items."""
    # Repair known PaddleOCR-VL artifacts (mid-sentence \n\n) before splitting
    text = _repair_parser_artifacts(text)
    # Split by double newlines into blocks
    blocks = re.split(r'\n\s*\n', text.strip())

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Check for Markdown heading
        heading_match = _HEADING_RE.match(block)
        if heading_match:
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            elements.append(Region(
                element_type='section_header',
                content=heading_text,
                bbox=bbox,
                page=page,
                confidence=confidence,
                metadata={'level': level},
            ))
            # Check if there's text after the heading in the same block
            rest = block[heading_match.end():].strip()
            if rest:
                elements.append(Region(
                    element_type='text',
                    content=rest,
                    bbox=bbox,
                    page=page,
                    confidence=confidence,
                ))
            continue

        # Check for list (all lines start with - or * or N.)
        lines = block.split('\n')
        is_list = all(
            _UL_ITEM_RE.match(line.strip()) or _OL_ITEM_RE.match(line.strip())
            for line in lines if line.strip()
        )
        if is_list and yolo_class == 'list':
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # Strip the bullet/number prefix
                item_text = re.sub(r'^[\-\*]\s+', '', line)
                item_text = re.sub(r'^\d+\.\s+', '', item_text)
                elements.append(Region(
                    element_type='list_item',
                    content=item_text,
                    bbox=bbox,
                    page=page,
                    confidence=confidence,
                ))
            continue

        # Plain text paragraph
        elements.append(Region(
            element_type='text',
            content=block,
            bbox=bbox,
            page=page,
            confidence=confidence,
        ))


# ── PDF text-layer → Regions (hybrid extraction) ────────────────────────
#
# Used by the text-layer hybrid router: born-digital PDFs carry a clean text
# layer, so text-class regions are read straight from it
# (``page.get_text(clip=bbox)``) instead of being VLM-OCR'd. The text that
# arrives here is ALREADY CLEAN — no OCR loop-backs, no ``\mathrm`` pathology,
# no prose welds — so this DELIBERATELY skips ``parse_ocr_output``'s
# VLM-artifact handling (the mid-sentence ``\n\n`` heal, code-fence /
# markdown-heading parsing, repeat-collapse). It only maps the layout class →
# element_type and normalizes whitespace.

# Marker on every text-layer-sourced region's metadata, so the validation /
# telemetry passes can separate text-layer regions from VLM regions.
TEXT_LAYER_SOURCE = 'text_layer'


def _collapse_layer_whitespace(s: str) -> str:
    """Collapse every run of whitespace (incl. the PDF text layer's per-line
    ``\\n``) to a single space. Mirrors the validated A/B normalization
    (``" ".join(get_text(...).split())``): line breaks WITHIN a detected region
    are visual, not semantic, so the prose reflows to one flowing paragraph."""
    return " ".join(s.split())


def _text_to_elements(
    text: str,
    bbox: BBox,
    page: int,
    cls_name: str,
    confidence: float,
) -> list[Region]:
    """Build Region(s) from CLEAN PDF-text-layer text for one detected
    region, mapping the layout ``cls_name`` to an element_type the same way
    ``parse_ocr_output`` does — but WITHOUT any VLM-artifact handling.

    Only ever called from the text-layer router, so ``cls_name`` is one of the
    PP-DocLayoutV3 ``TEXT_LAYER_CLASSES`` (``text``, ``doc_title``,
    ``paragraph_title``, ``abstract``, ``reference``, ``reference_content``,
    ``footnote``, ``figure_title``, ``aside_text``) — the legacy-YOLO aliases
    ``parse_ocr_output`` also handles (``title``/``figure_caption``/
    ``table_caption``/``table_note``) never arrive here.

    Returns ``[]`` for empty / whitespace-only text (so the caller can fall
    through to the VLM crop path). Tags every region with
    ``metadata['source'] = 'text_layer'``.

    Args:
        text: Raw text-layer slice for the region (already extracted).
        bbox: Region bounding box (0-1000 normalized).
        page: 1-based page number.
        cls_name: PP-DocLayoutV3 layout class (e.g. ``'text'``, ``'doc_title'``).
        confidence: Layout detection confidence.
    """
    text = (text or "").strip()
    if not text:
        return []

    def _meta(extra: dict[str, Any] | None = None) -> dict[str, Any]:
        m: dict[str, Any] = {'source': TEXT_LAYER_SOURCE}
        if extra:
            m.update(extra)
        return m

    # Non-prose classes map directly (same target types as parse_ocr_output).
    if cls_name == 'doc_title':
        return [Region(
            element_type='title',
            content=_collapse_layer_whitespace(text),
            bbox=bbox, page=page, confidence=confidence, metadata=_meta(),
        )]

    if cls_name == 'paragraph_title':
        return [Region(
            element_type='section_header',
            content=_collapse_layer_whitespace(text),
            bbox=bbox, page=page, confidence=confidence, metadata=_meta(),
        )]

    if cls_name == 'figure_title':
        return [Region(
            element_type='caption',
            content=_collapse_layer_whitespace(text),
            bbox=bbox, page=page, confidence=confidence,
            metadata=_meta({'caption_for': 'figure'}),
        )]

    if cls_name == 'footnote':
        return [Region(
            element_type='footnote',
            content=_collapse_layer_whitespace(text),
            bbox=bbox, page=page, confidence=confidence, metadata=_meta(),
        )]

    # Generic prose (text, abstract, reference, reference_content, aside_text):
    # emit ONE region per detected region, collapsing the layer's per-line
    # ``\n`` to spaces. This matches the validated per-region A/B
    # (``" ".join(get_text(...).split())``) and deliberately does NOT split on
    # blank lines: ``\n\n`` in the text layer is a PyMuPDF block-separator
    # artifact, not a reliable semantic paragraph break — splitting on it
    # fragments prose and, for a container ``reference`` box covering a whole
    # list, duplicates the detector's own per-entry ``reference_content``
    # regions. Per-paragraph / per-entry granularity already comes from the
    # detector's separate regions; the downstream chunker re-segments anyway.
    # (Measured on DeepConf p11: splitting turned one reference region into 16
    # regions; one-blob keeps it at 1.) ``text`` is non-empty after the strip
    # above, so the collapse is always non-empty — no empty-guard needed.
    return [Region(
        element_type='text',
        content=_collapse_layer_whitespace(text),
        bbox=bbox, page=page, confidence=confidence, metadata=_meta(),
    )]


def parse_table_output(
    text: str,
    bbox: BBox,
    page: int,
    confidence: float,
) -> Region:
    """Convert Table Recognition: output into a table Region.

    PaddleOCR-VL outputs OTSL tags or markdown pipe-table format.
    OTSL is converted to markdown pipes so the downstream chunker
    can split by row groups with repeated headers.

    Args:
        text: Raw text from PaddleOCR-VL Table Recognition: prompt
        bbox: Bounding box of the table region
        page: 1-based page number
        confidence: Detection confidence

    Returns:
        Single Region with element_type='table'
    """
    text = text.strip()

    # Convert OTSL → markdown pipe table if OTSL tags are present
    if '<fcel>' in text or '<lcel>' in text:
        text = _otsl_to_markdown(text)

    return Region(
        element_type='table',
        content=text,
        bbox=bbox,
        page=page,
        confidence=confidence,
        metadata={'source': 'paddleocr_vl'},
    )


def _otsl_to_markdown(otsl: str) -> str:
    """Convert PaddleOCR-VL OTSL table output to markdown pipe table.

    OTSL tags:
    - <fcel> = first cell (starts a new cell)
    - <lcel> = last/continuation cell (spanning or empty continuation)
    - <ecel> = empty cell
    - <ucel> = upper cell (vertical merge continuation)
    - <xcel> = cross cell (both horizontal + vertical merge)
    - <nl>   = new row

    Example OTSL:
        <fcel>Name<fcel>Age<lcel><nl><fcel>Alice<fcel>25<lcel>

    Becomes:
        | Name | Age |
        |---|---|
        | Alice | 25 |
    """
    # Split into rows by <nl>
    rows_raw = re.split(r'<nl>', otsl)

    rows = []
    for row_str in rows_raw:
        row_str = row_str.strip()
        if not row_str:
            continue

        # Split cells by <fcel>, <lcel>, <ecel>, <ucel>, <xcel>
        # Each tag starts a new cell; text between tags is cell content
        cells = re.split(r'</?(?:fcel|lcel|ecel|ucel|xcel)>', row_str)
        # Filter out empty strings from split, then strip each cell
        cells = [c.strip() for c in cells if c.strip()]

        if cells:
            rows.append(cells)

    if not rows:
        return otsl  # Can't parse, return as-is

    # Determine column count (max cells in any row)
    num_cols = max(len(row) for row in rows)

    # Pad rows to uniform column count
    for row in rows:
        while len(row) < num_cols:
            row.append('')

    # Build markdown pipe table
    lines = []

    # First row = header
    header = '| ' + ' | '.join(rows[0]) + ' |'
    lines.append(header)

    # Separator
    separator = '|' + '|'.join(['---'] * num_cols) + '|'
    lines.append(separator)

    # Data rows
    for row in rows[1:]:
        line = '| ' + ' | '.join(row) + ' |'
        lines.append(line)

    return '\n'.join(lines)


# ── Formula Recognition pathology detection ─────────────────────────────
#
# When PP-DocLayoutV3 mis-classifies an inline-math-heavy prose paragraph
# as ``formula`` class, PaddleOCR-VL's ``Formula Recognition:`` prompt
# enters a pathological mode that wraps each letter/syllable of the
# prose in ``\\mathrm{...}`` cells inside ``\\begin{array}`` rows. The
# output looks like LaTeX but reconstructs to the original English text
# letter-by-letter (e.g. ``\\mathrm{r~a t t e n t}`` is "r attention" with
# every character spaced).
#
# This destroys the chunk for concept extraction (no model can recover
# the prose from per-letter ``\\mathrm{}`` shards). On the DeepSeek-V3
# paper ingest this accounted for 58 of 105 ``llm_empty`` chunks —
# about 25% of the entire source.
#
# The detector below identifies the pattern post-hoc so a salvage path
# can re-issue the bbox via ``OCR:`` prompt and recover the prose.

# Real-equation environments. Presence of any of these means the VLM
# correctly emitted structured math — disqualify outright.
_REAL_EQUATION_ENV_RE = re.compile(
    r'\\begin\{(equation|align|gather|eqnarray|multline|split)\*?\}'
)

# Suspect environments. Pathological output falls back to these; real
# multi-row equations also use them, so this alone is not enough.
_SUSPECT_ENV_RE = re.compile(r'\\begin\{(array|aligned)\}')

# Text-styling wrappers whose inner content we want to extract as
# readable text. ``\mathrm`` and ``\textrm`` are the load-bearing ones —
# the pathology mode wraps every per-letter cell in them. We also pull
# inner content from ``\mathbf``/``\boldsymbol`` (so symbol-vectors
# don't pad our token stream) and ``\text``/``\textup``/``\operatorname``
# (occasional pathology variants).
_TEXT_WRAPPER_RE = re.compile(
    r'\\(?:mathrm|textrm|text|mathbf|boldsymbol|textup|operatorname)\{([^{}]*)\}'
)


# Strong-structural math operators. Presence means the chunk
# definitely contains real math, so isolated pathology cells (e.g. a
# stray ``\mathrm{S o f t m a x}`` in a real equation) shouldn't flag
# the whole chunk via the looser Rules B/C. Rule A (tilde-in-cell)
# fires regardless.
_STRONG_MATH_OPS_RE = re.compile(
    r'\\(?:frac|sum|int|sqrt|prod|partial)\b|\\begin\{cases\}'
)

# Per-cell math markers — if a cell's CONTENT contains any of these
# we know it's not a pure-prose letter-spacing pathology cell. Allow
# `,`, `;`, `.`, `-` since prose pathology output keeps those.
_CELL_MATH_MARKER_RE = re.compile(r'[=+^]|\\(?:frac|sum|int|sqrt|sigma|beta|alpha|pi)\b')

# All LaTeX text-styling wrappers we've seen PaddleOCR-VL abuse for
# the letter-spaced-prose pathology pattern, plus their plausible
# variants from the same LaTeX category. Deliberately EXCLUDED:
#   - \mathbb, \mathcal, \mathfrak, \mathscr — these wrap SYMBOL
#     fonts (sets ℝ, function names ℒ, Lie algebras) where single
#     letter content is the norm and not pathology.
#   - \mathsf, \mathtt, \textsf, \texttt — academically rare in
#     PaddleOCR's training distribution; would broaden the regex
#     without observed benefit.
# Observed in the wild: \mathrm, \textrm, \operatorname, \mathbf,
#   \boldsymbol, \textup. Added defensively: \text (common modern
#   amsmath wrapper for inline text), \mathit, \textit, \textbf,
#   \textnormal (uncommon in math but plausible pathology fallbacks).
_MATHRM_CELL_RE = re.compile(
    r'\\(?:mathrm|textrm|operatorname|mathbf|boldsymbol|textup|text|mathit|textit|textbf|textnormal)'
    # Allow ONE level of nested braces in the cell content, so cells
    # like \mathrm{f o r m~T_{t o p}~} (subscript inside the cell)
    # are captured. Without this the regex stops at the first inner
    # ``{`` and the cell is skipped entirely. Two levels deep is
    # extremely rare for text-styling cells and not worth supporting.
    r'\{((?:[^{}]|\{[^{}]*\})*)\}'
)

# Rule E: bare-text-in-array detection. Match each array/aligned env
# in the chunk and examine its content for prose-like English word
# fragments NOT wrapped in any LaTeX command. Catches the pathology
# variant where the VLM dumps prose directly into array cells, e.g.
# ``\begin{array}{l} al margi\\ ch v2,ar\\ hieves a\end{array}``.
_ARRAY_ENV_RE = re.compile(
    r'\\begin\{(?:array|aligned)\}(.*?)\\end\{(?:array|aligned)\}',
    re.DOTALL,
)

# Math markers inside an array env that disqualify it from being
# considered "bare prose". Real arrays/aligned envs typically have
# at least one of these. The ``\b`` requires the LaTeX command to be
# a complete token (so substrings like "in" inside "chain" don't
# trigger).
_ENV_MATH_MARKERS_RE = re.compile(
    r'[=+^]|\\(?:frac|sum|int|sqrt|prod|partial|cdot|times|cdots|ldots'
    r'|in|leq|geq|approx|sim|min|max|log|exp'
    r'|alpha|beta|pi|sigma|theta|phi|mu|lambda|gamma|delta|epsilon|rho|tau)\b'
)

# Column-spec letters that appear in array preambles like ``{rl}``,
# ``{cc}``, ``{r l r}`` etc. We strip the preamble syntactically but
# these letters sometimes survive into the prose-token count. Treat
# them as non-prose to avoid spurious flags on real arrays.
_ARRAY_SPEC_TOKENS = frozenset({
    'rl', 'lr', 'rr', 'll', 'cc', 'rc', 'lc', 'cr', 'cl',
    'lll', 'rrr', 'ccc', 'rlr', 'lrl', 'rcl', 'lcr',
})


# ── Rule F: prose-weld shred ────────────────────────────────────────────
# A DIFFERENT failure mode from the letter-spaced ``\mathrm`` pathology
# above. PP-DocLayoutV3's ``formula`` bbox clips into the prose lines
# directly above/below the equation; the VLM OCRs that mixed crop and
# WELDS the clipped (mid-word-truncated) prose into the ``aligned``/``array``
# env — either bare after an alignment ``&`` (``&mates trace quality``,
# ``&infidence is defined as``, ``&os in the reasoning trace``) or inside an
# over-long ``\text{}`` cell (``\text{the input sequence length}``). The
# chunk ALSO contains the real equation (``C_{avg}=\frac{1}{N}\sum...``),
# so ``has_strong_math`` short-circuits and the per-env ``_ENV_MATH_MARKERS_RE``
# gate skips Rule E — which is exactly why every confidence-metric / loss /
# objective definition on these academic papers was lost to extraction.
# Real equations never trip either signal: they align at ``&=``, ``&\cmd``
# or ``&X`` (capital var / ``&g^{\prime}``), and use ``\text{}`` only for
# SHORT labels (``otherwise``, ``if``).
#
# Signal: an alignment ``&`` immediately followed by a lowercase word of
# ≥2 letters. No ``(?<!\\)`` guard: the welds frequently sit right after a
# ``\\`` row separator (``...),\\&all~warmup``), and Python ``re`` can't tell
# that row-sep ``\\&`` from a true escaped ``\&`` with fixed-length lookbehind.
# A literal ``\&`` followed by a lowercase WORD is vanishingly rare in real
# math, so we accept it rather than drop genuine welds.
_WELD_AMP_RE = re.compile(r'&([a-z]{2,})')
# That weld continuing into a second prose word — promotes a SINGLE weld
# (e.g. ``&nber of tokens``, ``&and then``) to a fire.
_WELD_AMP_PHRASE_RE = re.compile(r'&[a-z]{2,}[ .,~]+[a-z]{2,}')


def _has_welded_prose(text: str) -> bool:
    """Detect a PROSE-DOMINANT prose-weld shred (Rule F) — see block comment.

    Two deliberate scope limits keep this from re-OCR'ing real math (the
    FP-rate bar's core risk: re-OCR silently destroys structured equations):

    1. **Equation-dominance gate.** ≥2 strong-math structures
       (``\\frac``/``\\sum``/``\\int``/…/``\\begin{cases}``) means the chunk is
       an EQUATION with at most an incidental prose lead-in (e.g. the GRPO /
       KL / MTP-loss chunks: "…and then optimizes the policy model… J=…");
       re-OCR'ing those as prose would mangle the math, so we leave them.
       We salvage only where the prose IS the lost concept and the equation
       is small — exactly the confidence-metric definitions.
    2. **Bare-``&`` welds only.** We do NOT treat long ``\\text{}`` cells as
       welds — ``\\text{}`` is the legitimate way real equations label
       variables, and gating on it false-positived on genuine equations.

    Fires on: ≥2 alignment-tab prose welds, or one weld continuing into a
    following prose word.
    """
    if len(_STRONG_MATH_OPS_RE.findall(text)) >= 2:
        return False
    amp_welds = _WELD_AMP_RE.findall(text)
    if len(amp_welds) >= 2:
        return True
    if amp_welds and _WELD_AMP_PHRASE_RE.search(text):
        return True
    return False


def _is_pathological_formula_output(text: str) -> bool:
    """Detect when ``Formula Recognition:`` has wrapped prose text in
    letter-spaced ``\\mathrm{}`` cells instead of emitting real math.

    The distinguishing marker is the LaTeX non-breaking space ``~``
    *inside* a ``\\mathrm{}`` cell. Real math identifiers (``\\mathrm{RoPE}``,
    ``\\mathrm{S o f t m a x}``, ``\\mathrm{otherwise}``) are SINGLE
    tokens — they never include ``~`` (which marks word-group
    boundaries in prose, e.g. ``compressed~latent``).

    Decision rule (any one fires):

    A. ``\\mathrm{}`` / ``\\textrm{}`` cell contains BOTH ``~`` AND
       ≥3 single-character alphabetic tokens — strongest signal,
       fires alone regardless of surrounding math content.

    B. ≥3 separate ``\\mathrm{}`` / ``\\textrm{}`` cells in the chunk
       each contain ≥3 single-character alphabetic tokens (per-letter
       prose dump even without ``~``), AND the chunk has no strong
       structural math operators.

    C. A single ``\\mathrm{}`` cell with ≥8 single-letter alphabetic
       tokens AND no strong structural math operators in the chunk —
       catches pathological cells that lack ``~`` but reconstruct to
       definitely-English-length strings.

    The "no strong structural math operators" gate on rules B and C
    prevents flagging real equations that contain incidental
    ``\\mathrm{}`` function names (``Topk``, ``otherwise``, ``Sigmoid``).
    Rule A doesn't need that gate because ``~`` inside a ``\\mathrm{}``
    cell is so specific to prose pathology that even mixed chunks are
    correctly flagged.

    Known limitation: 1-2 pathological chunks with bare array text and
    no text-wrapper cell present (e.g. ``\\begin{array}{l} al margi\\\\
    ch v2,ar\\\\ hieves a\\end{array}``) escape this detector. These
    are <5% of observed pathology and the doc allows a 10% miss rate.

    Note: a real-equation env disqualifies detection outright. If the
    chunk has a real-equation env, leave it alone. Cells get checked
    regardless of what env (if any) wraps them.
    """
    # Real-equation env disqualifies outright — the VLM correctly
    # emitted structured math, leave it alone.
    if _REAL_EQUATION_ENV_RE.search(text):
        return False

    # Rule F (prose-weld shred): fire BEFORE the has_strong_math
    # short-circuit below, because the welded chunks legitimately contain
    # real math AND clipped prose — the very combination the math gates
    # were written to protect, and the reason this variant slipped through.
    if _has_welded_prose(text):
        return True

    has_strong_math = bool(_STRONG_MATH_OPS_RE.search(text))

    tilde_letter_cells = 0
    long_letter_cells = 0     # ≥8 single-letter tokens
    medium_letter_cells = 0   # ≥3 single-letter tokens
    small_letter_cells = 0    # exactly 2 single-letter tokens

    for cell in _MATHRM_CELL_RE.findall(text):
        # Skip cells that contain math markers — those are real
        # subexpressions (e.g. \mathrm{ if } s_{i,t} = 0 \mathrm{ ; }
        # is a case clause).
        if _CELL_MATH_MARKER_RE.search(cell):
            continue

        has_tilde = '~' in cell
        # Tokens after ~ → space normalization.
        tokens = cell.replace('~', ' ').split()
        single_letter = sum(1 for t in tokens if len(t) == 1 and t.isalpha())

        # Tilde-bearing cells fire Rule A at a lower bar (≥2 single
        # letters) because ``~`` is itself diagnostic: real math
        # identifiers like ``\mathrm{RoPE}`` or ``\mathrm{Softmax}``
        # never contain LaTeX non-breaking space inside the cell.
        # Letter-spaced prose like ``\mathrm{z e~}`` or
        # ``\mathrm{i s}`` (paired with neighboring cells) does.
        if has_tilde and single_letter >= 2:
            tilde_letter_cells += 1
        if single_letter == 2:
            small_letter_cells += 1
        if single_letter < 3:
            continue
        medium_letter_cells += 1
        if single_letter >= 8:
            long_letter_cells += 1

    # Rule A: any tilde-letter cell is pathology (strongest signal).
    if tilde_letter_cells >= 1:
        return True

    # Rules B/C/D: only fire when no strong structural math is present
    # in the chunk — those operators mean this is a real equation that
    # happens to contain function-name-style \mathrm{} cells.
    if has_strong_math:
        return False

    if medium_letter_cells >= 3:
        return True
    if long_letter_cells >= 1:
        return True

    # Rule D: ≥2 small letter-spaced cells (exactly 2 single letters
    # each) in the same chunk without strong math. Pattern from chunks
    # like ``\operatorname{r e}|G_{i}|\mathrm{i s}`` where the prose
    # "re ... is" has been chopped across two cells. A single 2-letter
    # cell could be a legit identifier (KL, JS) — two together in the
    # same non-math chunk almost never is.
    if small_letter_cells >= 2:
        return True

    # Rule E: bare prose-like English word fragments inside an
    # array/aligned env with no math operators. Catches the variant
    # where the VLM dumps text directly into array cells without any
    # \mathrm{}/\textrm{}/etc. wrapper. Per-env gate on math markers
    # so real arrays of math content don't fire.
    if _has_bare_prose_in_env(text):
        return True

    return False


def _has_bare_prose_in_env(text: str) -> bool:
    """Check each array/aligned env for prose-like word fragments NOT
    wrapped in any LaTeX command.

    An env is "prose-bearing" iff it contains ≥3 alphabetic tokens of
    2–10 characters after stripping LaTeX commands, row separators
    (``\\\\``), column separators (``&``), and braces — AND has no
    math operators that would mark it as real math.

    The 2–10 character constraint excludes single-letter math
    identifiers (``a``, ``b``, ``c``) on the low end and stray giant
    runs on the high end. Spec-letter tokens from array preambles
    (``rl``, ``cc``, etc.) are explicitly filtered.
    """
    for env_match in _ARRAY_ENV_RE.finditer(text):
        env_content = env_match.group(1)
        # Skip the env if it has any real-math markers — those mean
        # the cells are math expressions, not pathology prose.
        if _ENV_MATH_MARKERS_RE.search(env_content):
            continue
        # Strip wrapped-command cells, then bare commands, then
        # structural punctuation.
        cleaned = re.sub(r'\\[a-zA-Z]+\{[^{}]*\}', ' ', env_content)
        cleaned = re.sub(r'\\[a-zA-Z]+\*?', ' ', cleaned)
        cleaned = re.sub(r'\\\\', ' ', cleaned)
        cleaned = re.sub(r'[{}&]', ' ', cleaned)
        # Tokenize and count prose-like words (lowercase alphabetic,
        # 2–10 chars). Real prose fragments from the VLM's failure
        # mode are all lowercase or have natural casing; column
        # spec letters are 1–3 chars and most are filtered by the
        # spec-token blocklist.
        prose_tokens = [
            t for t in re.findall(r'[A-Za-z]{2,10}', cleaned)
            if t.lower() not in _ARRAY_SPEC_TOKENS
        ]
        if len(prose_tokens) >= 3:
            return True
    return False


def parse_formula_output(
    text: str,
    bbox: BBox,
    page: int,
    confidence: float,
    *,
    salvage_callback: Optional["FormulaSalvageCallback"] = None,
) -> Region:
    """Convert Formula Recognition: output into a Region.

    PaddleOCR-VL outputs LaTeX notation. When the layout detector
    mis-classifies inline-math prose as ``formula``, the VLM produces a
    pathological ``\\mathrm{}`` per-cell output (see
    ``_is_pathological_formula_output``). If a ``salvage_callback`` is
    provided and the output trips the pathology detector, we re-issue
    the bbox via ``OCR:`` and return a ``text`` region instead.

    Args:
        text: Raw LaTeX from PaddleOCR-VL Formula Recognition: prompt
        bbox: Bounding box of the formula region
        page: 1-based page number
        confidence: Detection confidence
        salvage_callback: Optional callback that re-runs OCR: on the same
            bbox; signature ``(bbox, page) -> str``. When omitted (most
            tests, and any legacy code path that hasn't been updated),
            detection still runs but we just log a warning instead of
            re-issuing.

    Returns:
        Single Region. element_type='formula' for normal output,
        'text' for salvaged output, or 'formula' with the original
        garbled content when salvage is requested but the callback
        returned nothing usable.
    """
    text = text.strip()

    # Strip surrounding $$ or \[ \] if present
    if text.startswith('$$') and text.endswith('$$'):
        text = text[2:-2].strip()
    elif text.startswith('\\[') and text.endswith('\\]'):
        text = text[2:-2].strip()

    if _is_pathological_formula_output(text):
        if salvage_callback is not None:
            try:
                salvaged = salvage_callback(bbox, page)
            except Exception as e:
                logger.warning(
                    "Formula salvage callback raised %s on page %d; "
                    "keeping original (likely-garbled) formula output",
                    type(e).__name__, page,
                )
                salvaged = None
            if salvaged and salvaged.strip():
                logger.info(
                    "Salvaged mis-classified formula region on page %d "
                    "via OCR: (was %d chars of \\mathrm pathology, now "
                    "%d chars of recovered prose)",
                    page, len(text), len(salvaged.strip()),
                )
                return Region(
                    element_type='text',
                    content=salvaged.strip(),
                    bbox=bbox,
                    page=page,
                    confidence=confidence,
                    metadata={'salvaged_from': 'formula_pathology'},
                )
            logger.warning(
                "Formula salvage on page %d produced empty OCR output; "
                "dropping the garbled formula region rather than emitting it",
                page,
            )
            # Mark as a dropped region by returning an empty text region
            # so caller can filter; alternatively callers can detect via
            # metadata. We choose 'text' with empty content + metadata so
            # the upstream pipeline's empty-region filter (chunker) drops
            # it cleanly.
            return Region(
                element_type='text',
                content='',
                bbox=bbox,
                page=page,
                confidence=confidence,
                metadata={'salvaged_from': 'formula_pathology', 'salvage_failed': True},
            )
        else:
            logger.warning(
                "Formula Recognition pathology detected on page %d but no "
                "salvage_callback provided; emitting garbled output unchanged. "
                "Wire salvage_callback in parse_formula_output's caller to "
                "enable recovery.",
                page,
            )

    return Region(
        element_type='formula',
        content=text,
        bbox=bbox,
        page=page,
        confidence=confidence,
    )


# Type alias for the salvage callback — kept down here so the function
# signature is the primary reference. Implemented by the parser core
# closing over the page image + VLM handle.
from collections.abc import Callable  # noqa: E402

FormulaSalvageCallback = Callable[[BBox, int], str | None]


def create_visual_element(
    bbox: BBox,
    page: int,
    confidence: float,
    caption: str = '',
) -> Region:
    """Create a picture Region from a figure detection.

    No VLM call needed — the detector provides the bbox, the image
    extraction pipeline crops and stores the visual from the PDF.

    Args:
        bbox: Bounding box of the figure region
        page: 1-based page number
        confidence: Detection confidence
        caption: Optional caption text from nearby caption detection

    Returns:
        Region with element_type='picture'
    """
    return Region(
        element_type='picture',
        content=caption,
        bbox=bbox,
        page=page,
        confidence=confidence,
        metadata={'caption': caption} if caption else None,
    )


def associate_captions(elements: list[Region]) -> list[Region]:
    """Associate caption regions with their nearest figure or table.

    Captions (figure_caption, table_caption) are matched to the nearest
    figure or table by vertical proximity. The caption text is stored in
    the figure/table's metadata.

    Args:
        elements: List of Regions (may include captions)

    Returns:
        Updated regions with captions associated and removed as standalone
    """
    captions = [e for e in elements if e.element_type == 'caption']
    if not captions:
        return elements

    targets = [
        e for e in elements
        if e.element_type in ('picture', 'table')
    ]
    if not targets:
        return elements

    used_captions = set()

    for caption in captions:
        caption_for = (caption.metadata or {}).get('caption_for', 'figure')

        # Find nearest target of matching type using edge-to-edge distance
        best_target = None
        best_dist = float('inf')
        for target in targets:
            if caption_for == 'figure' and target.element_type != 'picture':
                continue
            if caption_for == 'table' and target.element_type != 'table':
                continue

            # Edge distance: gap between adjacent edges (0 if overlapping)
            gap = max(0, caption.bbox.y_min - target.bbox.y_max,
                      target.bbox.y_min - caption.bbox.y_max)
            if gap < best_dist:
                best_dist = gap
                best_target = target

        if best_target and best_dist < 100:  # Within ~10% of page height
            if best_target.metadata is None:
                best_target.metadata = {}
            best_target.metadata['caption'] = caption.content
            if best_target.element_type == 'picture' and not best_target.content:
                best_target.content = caption.content
            used_captions.add(id(caption))

    # Remove consumed captions, keep unmatched ones as text
    result = []
    for e in elements:
        if id(e) in used_captions:
            continue
        if e.element_type == 'caption' and id(e) not in used_captions:
            e.element_type = 'text'
        result.append(e)

    return result
