"""
Unit tests for nopaddle/parsers/region_output.py — the per-region adapter that
turns PaddleOCR-VL prompt output (text / OTSL / LaTeX) into IR Region objects.

Self-contained: builds its own BBox/Region fixtures inline, no conftest, no
network, no models. Covers the live per-region helpers:

  parse_ocr_output     — plain text -> Region(s), element_type by layout class
  _text_to_elements    — clean PDF-text-layer slice -> Region(s)
  create_visual_element — bbox-only picture Region (empty content)
  parse_table_output    — OTSL / markdown table string -> 'table' Region
  parse_formula_output  — LaTeX -> 'formula'; pathology -> salvage -> 'text'
  associate_captions    — fold a caption near a figure/table
"""

from nopaddle.ir import BBox, Region
from nopaddle.parsers.region_output import (
    TEXT_LAYER_SOURCE,
    _otsl_to_markdown,
    _text_to_elements,
    associate_captions,
    create_visual_element,
    parse_formula_output,
    parse_ocr_output,
    parse_table_output,
)

# ── shared inline fixtures ───────────────────────────────────────────────


def _bbox(x_min=100, y_min=100, x_max=900, y_max=200):
    return BBox(x_min, y_min, x_max, y_max)


# ─────────────────────────────────────────────────────────────────────────
# parse_ocr_output
# ─────────────────────────────────────────────────────────────────────────


def test_parse_ocr_output_empty_returns_empty_list():
    assert parse_ocr_output("   \n  ", _bbox(), 1, "plain_text", 0.9) == []


def test_parse_ocr_output_plain_text_is_single_text_region():
    regions = parse_ocr_output("Just a flowing sentence of prose.", _bbox(), 3,
                               "plain_text", 0.88)
    assert len(regions) == 1
    r = regions[0]
    assert isinstance(r, Region)
    assert r.element_type == "text"
    assert r.content == "Just a flowing sentence of prose."
    assert r.page == 3
    assert r.confidence == 0.88


def test_parse_ocr_output_title_class_maps_to_title():
    for cls in ("title", "doc_title"):
        regions = parse_ocr_output("The Document Title", _bbox(), 1, cls, 0.95)
        assert len(regions) == 1
        assert regions[0].element_type == "title"
        assert regions[0].content == "The Document Title"


def test_parse_ocr_output_paragraph_title_maps_to_section_header():
    regions = parse_ocr_output("2. Methods", _bbox(), 2, "paragraph_title", 0.7)
    assert len(regions) == 1
    assert regions[0].element_type == "section_header"
    assert regions[0].content == "2. Methods"


def test_parse_ocr_output_figure_caption_class_emits_caption_with_metadata():
    regions = parse_ocr_output("Figure 1: overview", _bbox(), 4,
                               "figure_caption", 0.6)
    assert len(regions) == 1
    r = regions[0]
    assert r.element_type == "caption"
    assert r.metadata == {"caption_for": "figure"}


def test_parse_ocr_output_table_caption_class_marks_caption_for_table():
    regions = parse_ocr_output("Table 2: results", _bbox(), 4,
                               "table_caption", 0.6)
    assert len(regions) == 1
    assert regions[0].element_type == "caption"
    assert regions[0].metadata == {"caption_for": "table"}


def test_parse_ocr_output_footnote_class_maps_to_footnote():
    for cls in ("footnote", "table_note"):
        regions = parse_ocr_output("* see appendix", _bbox(), 5, cls, 0.5)
        assert len(regions) == 1
        assert regions[0].element_type == "footnote"


def test_parse_ocr_output_markdown_heading_becomes_section_header():
    regions = parse_ocr_output("## Background", _bbox(), 1, "plain_text", 0.9)
    headers = [r for r in regions if r.element_type == "section_header"]
    assert len(headers) == 1
    assert headers[0].content == "Background"
    # heading level captured in metadata
    assert headers[0].metadata == {"level": 2}


def test_parse_ocr_output_code_fence_becomes_code_region():
    text = "Intro line.\n\n```python\nprint('hi')\n```\n\nOutro line."
    regions = parse_ocr_output(text, _bbox(), 1, "plain_text", 0.9)
    code = [r for r in regions if r.element_type == "code"]
    text_regions = [r for r in regions if r.element_type == "text"]
    assert len(code) == 1
    assert code[0].content == "print('hi')"
    # surrounding prose preserved as text regions
    contents = " ".join(t.content for t in text_regions)
    assert "Intro line." in contents
    assert "Outro line." in contents


def test_parse_ocr_output_list_class_splits_into_list_items():
    text = "- first\n- second\n- third"
    regions = parse_ocr_output(text, _bbox(), 1, "list", 0.9)
    items = [r for r in regions if r.element_type == "list_item"]
    assert [i.content for i in items] == ["first", "second", "third"]


def test_parse_ocr_output_list_markup_in_plain_text_class_stays_text():
    # is_list parsing only fires when yolo_class == 'list'; under plain_text
    # the dashed lines remain a single text paragraph.
    text = "- first\n- second"
    regions = parse_ocr_output(text, _bbox(), 1, "plain_text", 0.9)
    assert all(r.element_type != "list_item" for r in regions)
    assert any(r.element_type == "text" for r in regions)


def test_parse_ocr_output_heals_midsentence_break_artifact():
    # A '\n\n' followed by a lowercase word is a known PaddleOCR-VL artifact;
    # it should be healed into one paragraph, not split.
    text = "The model emits a spurious break here\n\nand continues lowercase."
    regions = parse_ocr_output(text, _bbox(), 1, "plain_text", 0.9)
    text_regions = [r for r in regions if r.element_type == "text"]
    assert len(text_regions) == 1
    assert "break here and continues lowercase." in text_regions[0].content


# ─────────────────────────────────────────────────────────────────────────
# _text_to_elements (PDF text-layer path)
# ─────────────────────────────────────────────────────────────────────────


def test_text_to_elements_empty_returns_empty_list():
    assert _text_to_elements("   ", _bbox(), 1, "text", 0.9) == []
    assert _text_to_elements(None, _bbox(), 1, "text", 0.9) == []


def test_text_to_elements_collapses_internal_whitespace():
    # Per-line \n inside the text layer is visual, not semantic — collapsed.
    raw = "first line\nsecond line\n\nthird   line"
    regions = _text_to_elements(raw, _bbox(), 2, "text", 0.8)
    assert len(regions) == 1
    r = regions[0]
    assert r.element_type == "text"
    assert r.content == "first line second line third line"
    # every text-layer region is tagged with the source marker
    assert r.metadata == {"source": TEXT_LAYER_SOURCE}


def test_text_to_elements_doc_title_maps_to_title():
    regions = _text_to_elements("A Born-Digital Title", _bbox(), 1,
                                "doc_title", 0.99)
    assert len(regions) == 1
    assert regions[0].element_type == "title"
    assert regions[0].metadata["source"] == TEXT_LAYER_SOURCE


def test_text_to_elements_paragraph_title_maps_to_section_header():
    regions = _text_to_elements("Section Heading", _bbox(), 1,
                                "paragraph_title", 0.9)
    assert regions[0].element_type == "section_header"


def test_text_to_elements_figure_title_is_caption_for_figure():
    regions = _text_to_elements("Fig. 3 schematic", _bbox(), 1,
                                "figure_title", 0.7)
    assert regions[0].element_type == "caption"
    assert regions[0].metadata["caption_for"] == "figure"
    assert regions[0].metadata["source"] == TEXT_LAYER_SOURCE


def test_text_to_elements_footnote_maps_to_footnote():
    regions = _text_to_elements("1. footnote text", _bbox(), 1, "footnote", 0.6)
    assert regions[0].element_type == "footnote"


def test_text_to_elements_does_not_split_on_blank_lines():
    # Unlike the VLM OCR path, the text-layer path keeps a whole region as one
    # blob (PyMuPDF \n\n block separators are not reliable paragraph breaks).
    raw = "para one sentence.\n\npara two sentence.\n\npara three."
    regions = _text_to_elements(raw, _bbox(), 1, "text", 0.9)
    assert len(regions) == 1
    assert "para one sentence. para two sentence. para three." == regions[0].content


# ─────────────────────────────────────────────────────────────────────────
# create_visual_element
# ─────────────────────────────────────────────────────────────────────────


def test_create_visual_element_is_empty_picture_without_caption():
    bbox = _bbox(50, 50, 500, 500)
    r = create_visual_element(bbox, 7, 0.82)
    assert r.element_type == "picture"
    assert r.content == ""
    assert r.page == 7
    assert r.confidence == 0.82
    assert r.bbox is bbox
    # no caption -> metadata is None
    assert r.metadata is None


def test_create_visual_element_with_caption_stores_metadata():
    r = create_visual_element(_bbox(), 1, 0.9, caption="Figure 4: the pipeline")
    assert r.element_type == "picture"
    assert r.content == "Figure 4: the pipeline"
    assert r.metadata == {"caption": "Figure 4: the pipeline"}


# ─────────────────────────────────────────────────────────────────────────
# parse_table_output  /  _otsl_to_markdown
# ─────────────────────────────────────────────────────────────────────────


def test_parse_table_output_markdown_passthrough():
    md = "| Name | Age |\n|---|---|\n| Alice | 25 |"
    r = parse_table_output(md, _bbox(), 1, 0.9)
    assert r.element_type == "table"
    # markdown pipe input (no OTSL tags) is preserved verbatim
    assert r.content == md
    assert r.metadata == {"source": "paddleocr_vl"}


def test_parse_table_output_otsl_converted_to_markdown():
    otsl = "<fcel>Name<fcel>Age<lcel><nl><fcel>Alice<fcel>25<lcel>"
    r = parse_table_output(otsl, _bbox(), 1, 0.9)
    assert r.element_type == "table"
    # OTSL tags must be gone after conversion
    assert "<fcel>" not in r.content
    assert "<lcel>" not in r.content
    assert "<nl>" not in r.content
    # converted to a pipe table with a header separator row
    lines = r.content.splitlines()
    assert lines[0].startswith("| Name | Age")
    assert set(lines[1].replace("|", "").strip()) <= set("-")
    assert "Alice" in r.content
    assert "25" in r.content


def test_otsl_to_markdown_pads_ragged_rows_to_uniform_columns():
    # second row has fewer cells than the header -> must be padded so every
    # markdown row has the same pipe count.
    otsl = "<fcel>A<fcel>B<fcel>C<nl><fcel>x<nl>"
    md = _otsl_to_markdown(otsl)
    lines = md.splitlines()
    # header has 3 columns -> 4 pipes; padded data row must match
    assert lines[0].count("|") == lines[-1].count("|") == 4


def test_otsl_to_markdown_unparseable_returns_input():
    # No <nl> and stripping leaves nothing -> returns original string.
    assert _otsl_to_markdown("<nl><nl>") == "<nl><nl>"


# ─────────────────────────────────────────────────────────────────────────
# parse_formula_output
# ─────────────────────────────────────────────────────────────────────────


def test_parse_formula_output_normal_latex_is_formula():
    latex = r"E = mc^2"
    r = parse_formula_output(latex, _bbox(), 1, 0.9)
    assert r.element_type == "formula"
    assert r.content == "E = mc^2"


def test_parse_formula_output_strips_display_math_delimiters():
    r = parse_formula_output(r"$$ a^2 + b^2 = c^2 $$", _bbox(), 1, 0.9)
    assert r.element_type == "formula"
    assert r.content == "a^2 + b^2 = c^2"


def test_parse_formula_output_strips_bracket_delimiters():
    r = parse_formula_output(r"\[ x = y \]", _bbox(), 1, 0.9)
    assert r.element_type == "formula"
    assert r.content == "x = y"


def test_parse_formula_output_real_equation_env_not_flagged():
    # A genuine equation env disqualifies pathology detection outright, even
    # without a salvage callback — stays 'formula'.
    latex = r"\begin{equation} \mathrm{r~a t t e n t} \end{equation}"
    r = parse_formula_output(latex, _bbox(), 1, 0.9)
    assert r.element_type == "formula"


def test_parse_formula_output_pathology_salvages_to_text():
    # Pathological per-letter \mathrm{} cell with a tilde and >=2 single-letter
    # tokens trips Rule A. With a salvage callback returning prose we expect a
    # 'text' region carrying the recovered prose.
    pathological = r"\mathrm{r~a t t e n t} \mathrm{i o n}"

    calls = []

    def salvage(bbox, page):
        calls.append((bbox, page))
        return "recovered attention prose"

    r = parse_formula_output(pathological, _bbox(), 9, 0.9,
                             salvage_callback=salvage)
    assert calls, "salvage_callback should have been invoked on pathology"
    assert r.element_type == "text"
    assert r.content == "recovered attention prose"
    assert r.metadata == {"salvaged_from": "formula_pathology"}


def test_parse_formula_output_pathology_no_callback_keeps_garbled_formula():
    # Detection still runs but, with no callback, the garbled output is emitted
    # unchanged as a 'formula' (warning logged).
    pathological = r"\mathrm{r~a t t e n t} \mathrm{i o n}"
    r = parse_formula_output(pathological, _bbox(), 1, 0.9)
    assert r.element_type == "formula"
    assert "mathrm" in r.content


def test_parse_formula_output_salvage_empty_drops_to_empty_text():
    pathological = r"\mathrm{r~a t t e n t} \mathrm{i o n}"

    def salvage(bbox, page):
        return ""  # callback produced nothing usable

    r = parse_formula_output(pathological, _bbox(), 1, 0.9,
                             salvage_callback=salvage)
    assert r.element_type == "text"
    assert r.content == ""
    assert r.metadata.get("salvage_failed") is True


def test_parse_formula_output_salvage_callback_exception_keeps_garbled():
    pathological = r"\mathrm{r~a t t e n t} \mathrm{i o n}"

    def salvage(bbox, page):
        raise RuntimeError("vlm exploded")

    r = parse_formula_output(pathological, _bbox(), 1, 0.9,
                             salvage_callback=salvage)
    # exception is swallowed; falls through to the empty-output branch
    assert r.element_type == "text"
    assert r.content == ""
    assert r.metadata.get("salvage_failed") is True


# ─────────────────────────────────────────────────────────────────────────
# associate_captions
# ─────────────────────────────────────────────────────────────────────────


def test_associate_captions_no_captions_returns_unchanged():
    elements = [
        Region("text", "body", _bbox(), 1),
        create_visual_element(_bbox(0, 0, 500, 400), 1, 0.9),
    ]
    out = associate_captions(elements)
    assert out == elements


def test_associate_captions_folds_caption_into_nearby_figure():
    figure = create_visual_element(BBox(100, 100, 900, 400), 1, 0.9)
    caption = Region("caption", "Figure 1: the schematic",
                     BBox(100, 410, 900, 450), 1,
                     metadata={"caption_for": "figure"})
    out = associate_captions([figure, caption])
    assert isinstance(out, list)
    # caption consumed -> no standalone caption region remains
    assert all(r.element_type != "caption" for r in out)
    # figure picked up the caption text in metadata + content
    pic = next(r for r in out if r.element_type == "picture")
    assert pic.metadata["caption"] == "Figure 1: the schematic"
    assert pic.content == "Figure 1: the schematic"


def test_associate_captions_folds_table_caption_into_nearby_table():
    table = Region("table", "| a | b |", BBox(100, 100, 900, 400), 1)
    caption = Region("caption", "Table 1: results",
                     BBox(100, 60, 900, 95), 1,
                     metadata={"caption_for": "table"})
    out = associate_captions([table, caption])
    tbl = next(r for r in out if r.element_type == "table")
    assert tbl.metadata["caption"] == "Table 1: results"
    # table content must NOT be overwritten (only picture content gets filled)
    assert tbl.content == "| a | b |"


def test_associate_captions_distant_caption_demoted_to_text():
    # Caption far from the figure (gap >= 100 on the 0-1000 scale) is not
    # associated and is demoted to a 'text' region rather than dropped.
    figure = create_visual_element(BBox(100, 100, 900, 200), 1, 0.9)
    caption = Region("caption", "Unrelated caption",
                     BBox(100, 800, 900, 850), 1,
                     metadata={"caption_for": "figure"})
    out = associate_captions([figure, caption])
    assert all(r.element_type != "caption" for r in out)
    demoted = next(r for r in out if r.content == "Unrelated caption")
    assert demoted.element_type == "text"
    pic = next(r for r in out if r.element_type == "picture")
    assert pic.metadata is None or "caption" not in pic.metadata


def test_associate_captions_no_targets_returns_unchanged():
    # caption present but nothing to attach to -> returned unchanged.
    caption = Region("caption", "orphan", _bbox(), 1,
                     metadata={"caption_for": "figure"})
    body = Region("text", "prose", _bbox(), 1)
    out = associate_captions([caption, body])
    assert out == [caption, body]
    # still a caption (not demoted) because the early-return path skips demotion
    assert out[0].element_type == "caption"
