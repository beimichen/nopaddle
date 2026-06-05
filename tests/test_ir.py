"""Unit tests for nopaddle.ir (the parsed-document intermediate representation).

Self-contained: builds every fixture inline, no conftest.py, no network, no VLM.
Covers BBox coordinate repair + clamping, Region serialization key naming,
ParsedDocument JSON round-trip, legacy-key tolerance on from_dict, and the
Markdown rendering of a heading + paragraph via ParsedDocument.to_markdown().
"""

import json

import pytest

# Import the IR module directly. nopaddle/__init__ only lazily imports the VLM
# backends, but importing the submodule keeps this test independent of that.
from nopaddle.ir import BBox, Page, ParsedDocument, Region

# --------------------------------------------------------------------------- #
# BBox coordinate repair                                                       #
# --------------------------------------------------------------------------- #

def test_bbox_inverted_x_is_swapped():
    """x_min > x_max must be swapped so the box is well-formed."""
    box = BBox(x_min=800, y_min=100, x_max=200, y_max=400)
    assert box.x_min == 200
    assert box.x_max == 800
    # y was already ordered and must be untouched.
    assert box.y_min == 100
    assert box.y_max == 400


def test_bbox_inverted_y_is_swapped():
    """y_min > y_max must be swapped independently of x."""
    box = BBox(x_min=100, y_min=900, x_max=400, y_max=300)
    assert box.y_min == 300
    assert box.y_max == 900
    assert box.x_min == 100
    assert box.x_max == 400


def test_bbox_both_axes_inverted_swapped():
    """Both axes inverted at once: both pairs swapped, all values ordered."""
    box = BBox(x_min=700, y_min=600, x_max=100, y_max=50)
    assert (box.x_min, box.x_max) == (100, 700)
    assert (box.y_min, box.y_max) == (50, 600)
    assert box.x_min <= box.x_max
    assert box.y_min <= box.y_max


def test_bbox_negative_coords_clamped_to_zero():
    """Negative coordinates clamp up to 0."""
    box = BBox(x_min=-50, y_min=-1, x_max=300, y_max=400)
    assert box.x_min == 0
    assert box.y_min == 0
    assert box.x_max == 300
    assert box.y_max == 400


def test_bbox_overflow_coords_clamped_to_1000():
    """Coordinates above 1000 clamp down to 1000."""
    box = BBox(x_min=100, y_min=200, x_max=5000, y_max=1200)
    assert box.x_max == 1000
    assert box.y_max == 1000
    assert box.x_min == 100
    assert box.y_min == 200


def test_bbox_repair_then_clamp_combined():
    """Inverted AND out-of-range: swap happens first, then both ends clamp.

    Raw (x_min=2000, x_max=-100): swap -> (-100, 2000) -> clamp -> (0, 1000).
    """
    box = BBox(x_min=2000, y_min=-100, x_max=-100, y_max=3000)
    assert box.x_min == 0
    assert box.x_max == 1000
    # y raw (-100, 3000) already ordered -> clamp -> (0, 1000).
    assert box.y_min == 0
    assert box.y_max == 1000


def test_bbox_well_formed_unchanged():
    """A valid in-range box passes through untouched."""
    box = BBox(x_min=10, y_min=20, x_max=30, y_max=40)
    assert (box.x_min, box.y_min, box.x_max, box.y_max) == (10, 20, 30, 40)


def test_bbox_dict_round_trip():
    """to_dict/from_dict round-trips a repaired box."""
    box = BBox(x_min=900, y_min=10, x_max=100, y_max=20)  # x inverted
    d = box.to_dict()
    assert d == {"x_min": 100, "y_min": 10, "x_max": 900, "y_max": 20}
    again = BBox.from_dict(d)
    assert again == box


# --------------------------------------------------------------------------- #
# Region serialization                                                         #
# --------------------------------------------------------------------------- #

def test_region_to_dict_emits_type_key_not_element_type():
    """Region.to_dict must serialize element_type under the 'type' key."""
    region = Region(
        element_type="section_header",
        content="Methods",
        bbox=BBox(0, 0, 500, 100),
        page=0,
    )
    d = region.to_dict()
    assert d["type"] == "section_header"
    assert "element_type" not in d
    assert d["content"] == "Methods"
    assert d["page"] == 0
    assert d["confidence"] == 1.0
    assert d["bbox"] == {"x_min": 0, "y_min": 0, "x_max": 500, "y_max": 100}


def test_region_to_dict_omits_falsy_metadata():
    """Default (None) metadata is dropped from the serialized dict."""
    region = Region("text", "body", BBox(0, 0, 10, 10), page=1)
    assert "metadata" not in region.to_dict()


def test_region_to_dict_includes_metadata_when_present():
    """Non-empty metadata is carried through serialization."""
    region = Region("code", "print(1)", BBox(0, 0, 10, 10), page=2,
                    metadata={"language": "python"})
    d = region.to_dict()
    assert d["metadata"] == {"language": "python"}


def test_region_from_dict_accepts_type_key():
    """from_dict reads the current 'type' key."""
    region = Region.from_dict({
        "type": "formula",
        "content": "E=mc^2",
        "bbox": {"x_min": 1, "y_min": 2, "x_max": 3, "y_max": 4},
        "page": 5,
        "confidence": 0.9,
    })
    assert region.element_type == "formula"
    assert region.content == "E=mc^2"
    assert region.page == 5
    assert region.confidence == 0.9
    assert isinstance(region.bbox, BBox)
    assert (region.bbox.x_min, region.bbox.y_max) == (1, 4)


def test_region_from_dict_accepts_legacy_element_type_key():
    """from_dict must also read the legacy 'element_type' key."""
    region = Region.from_dict({
        "element_type": "table",
        "content": "| a | b |",
        "bbox": {"x_min": 0, "y_min": 0, "x_max": 1000, "y_max": 1000},
        "page": 0,
    })
    assert region.element_type == "table"
    assert region.content == "| a | b |"


def test_region_from_dict_type_wins_over_element_type():
    """When both keys are present, the current 'type' key takes precedence."""
    region = Region.from_dict({
        "type": "title",
        "element_type": "text",
        "content": "Heading",
        "page": 0,
    })
    assert region.element_type == "title"


def test_region_from_dict_defaults_missing_fields():
    """Missing optional fields fall back to sane defaults; bbox -> full page."""
    region = Region.from_dict({"type": "text"})
    assert region.content == ""
    assert region.page == 0
    assert region.confidence == 1.0
    assert region.metadata is None
    assert (region.bbox.x_min, region.bbox.y_min, region.bbox.x_max, region.bbox.y_max) == (
        0, 0, 1000, 1000,
    )


def test_region_dict_round_trip_preserves_fields():
    """Region survives a to_dict -> from_dict cycle byte-for-byte (logically)."""
    original = Region(
        element_type="caption",
        content="Figure 1",
        bbox=BBox(100, 200, 300, 400),
        page=3,
        confidence=0.42,
        metadata={"source": "ocr"},
    )
    restored = Region.from_dict(original.to_dict())
    assert restored == original


# --------------------------------------------------------------------------- #
# Page serialization + legacy key tolerance                                    #
# --------------------------------------------------------------------------- #

def test_page_from_dict_accepts_regions_key():
    """The current 'regions' key is honored."""
    page = Page.from_dict({
        "page_number": 2,
        "width": 800,
        "height": 600,
        "regions": [
            {"type": "text", "content": "hello", "page": 2,
             "bbox": {"x_min": 0, "y_min": 0, "x_max": 10, "y_max": 10}},
        ],
    })
    assert page.page_number == 2
    assert page.width == 800
    assert page.height == 600
    assert len(page.regions) == 1
    assert page.regions[0].content == "hello"
    assert page.regions[0].element_type == "text"


def test_page_from_dict_accepts_legacy_elements_key():
    """A legacy payload that uses 'elements' instead of 'regions' still loads."""
    page = Page.from_dict({
        "page_number": 0,
        "elements": [
            {"element_type": "title", "content": "Legacy Doc", "page": 0,
             "bbox": {"x_min": 0, "y_min": 0, "x_max": 1000, "y_max": 50}},
            {"element_type": "text", "content": "old body", "page": 0,
             "bbox": {"x_min": 0, "y_min": 60, "x_max": 1000, "y_max": 200}},
        ],
    })
    assert len(page.regions) == 2
    assert page.regions[0].element_type == "title"
    assert page.regions[0].content == "Legacy Doc"
    assert page.regions[1].content == "old body"


def test_page_from_dict_prefers_regions_over_elements():
    """When both keys exist, 'regions' is used and 'elements' is ignored."""
    page = Page.from_dict({
        "page_number": 1,
        "regions": [
            {"type": "text", "content": "current", "page": 1,
             "bbox": {"x_min": 0, "y_min": 0, "x_max": 10, "y_max": 10}},
        ],
        "elements": [
            {"type": "text", "content": "stale", "page": 1,
             "bbox": {"x_min": 0, "y_min": 0, "x_max": 10, "y_max": 10}},
        ],
    })
    assert len(page.regions) == 1
    assert page.regions[0].content == "current"


def test_page_from_dict_defaults_dimensions_when_falsy():
    """Missing/zero width and height default to 1000."""
    page = Page.from_dict({"page_number": 0})
    assert page.width == 1000
    assert page.height == 1000
    assert page.regions == []


# --------------------------------------------------------------------------- #
# ParsedDocument JSON round-trip                                               #
# --------------------------------------------------------------------------- #

def _sample_document() -> ParsedDocument:
    """A two-region, two-page document used by the round-trip tests."""
    page0 = Page(
        page_number=0,
        width=1024,
        height=1448,
        regions=[
            Region("title", "On Widgets", BBox(50, 30, 950, 90), page=0, confidence=0.99),
            Region(
                "text",
                "Widgets are small and useful.",
                BBox(50, 120, 950, 260),
                page=0,
                metadata={"reading_order": 1},
            ),
        ],
    )
    page1 = Page(
        page_number=1,
        regions=[
            Region("section_header", "Conclusion", BBox(50, 30, 600, 80), page=1),
        ],
    )
    return ParsedDocument(pages=[page0, page1], metadata={"source": "widgets.pdf", "n_pages": 2})


def test_parsed_document_json_round_trip_preserves_structure():
    """to_json -> from_json must preserve pages, regions, content, and metadata."""
    doc = _sample_document()
    restored = ParsedDocument.from_json(doc.to_json())

    # Document-level metadata preserved.
    assert restored.metadata == {"source": "widgets.pdf", "n_pages": 2}

    # Page structure preserved.
    assert len(restored.pages) == 2
    assert [p.page_number for p in restored.pages] == [0, 1]
    assert restored.pages[0].width == 1024
    assert restored.pages[0].height == 1448
    # page1 used dataclass defaults.
    assert restored.pages[1].width == 1000
    assert restored.pages[1].height == 1000

    # Region content + types + bboxes preserved on page 0.
    r0, r1 = restored.pages[0].regions
    assert r0.element_type == "title"
    assert r0.content == "On Widgets"
    assert r0.confidence == 0.99
    assert (r0.bbox.x_min, r0.bbox.y_min, r0.bbox.x_max, r0.bbox.y_max) == (50, 30, 950, 90)
    assert r1.element_type == "text"
    assert r1.content == "Widgets are small and useful."
    assert r1.metadata == {"reading_order": 1}

    # Region on page 1 preserved.
    assert restored.pages[1].regions[0].element_type == "section_header"
    assert restored.pages[1].regions[0].content == "Conclusion"


def test_parsed_document_round_trip_equals_original():
    """A full from_json(to_json(doc)) reproduces an equal dataclass tree."""
    doc = _sample_document()
    restored = ParsedDocument.from_json(doc.to_json())
    assert restored == doc


def test_parsed_document_to_json_is_valid_json_with_type_key():
    """The serialized JSON uses the 'type' key (not 'element_type') for regions."""
    doc = _sample_document()
    payload = json.loads(doc.to_json())
    assert payload["pages"][0]["regions"][0]["type"] == "title"
    assert "element_type" not in payload["pages"][0]["regions"][0]
    assert payload["metadata"]["source"] == "widgets.pdf"


def test_parsed_document_to_dict_from_dict_round_trip():
    """to_dict/from_dict mirrors the JSON round-trip."""
    doc = _sample_document()
    restored = ParsedDocument.from_dict(doc.to_dict())
    assert restored == doc


# --------------------------------------------------------------------------- #
# ParsedDocument.to_markdown                                                   #
# --------------------------------------------------------------------------- #

def test_to_markdown_renders_title_as_h1_and_paragraph():
    """A title -> '# ...' and a text region -> a plain paragraph block."""
    doc = ParsedDocument(pages=[
        Page(
            page_number=0,
            regions=[
                Region("title", "My Document", BBox(0, 0, 1000, 50), page=0),
                Region("text", "This is the body paragraph.", BBox(0, 60, 1000, 300), page=0),
            ],
        ),
    ])
    md = doc.to_markdown()
    lines = md.splitlines()

    # Heading rendered exactly as an h1.
    assert "# My Document" in lines
    # Paragraph rendered verbatim (no leading '#').
    assert "This is the body paragraph." in lines
    # The heading precedes the paragraph in reading order.
    assert md.index("# My Document") < md.index("This is the body paragraph.")
    # The paragraph line itself is not a heading.
    para_line = next(line for line in lines if "body paragraph" in line)
    assert not para_line.lstrip().startswith("#")


def test_to_markdown_section_header_is_h2():
    """A section_header renders as a level-2 heading."""
    doc = ParsedDocument(pages=[
        Page(page_number=0, regions=[
            Region("section_header", "Background", BBox(0, 0, 600, 50), page=0),
        ]),
    ])
    assert "## Background" in doc.to_markdown().splitlines()


def test_to_markdown_skips_empty_text_regions():
    """An empty-content text region must not leave a dangling block."""
    doc = ParsedDocument(pages=[
        Page(page_number=0, regions=[
            Region("title", "Title", BBox(0, 0, 1000, 50), page=0),
            Region("text", "   ", BBox(0, 60, 1000, 100), page=0),  # whitespace only
            Region("text", "Real content.", BBox(0, 110, 1000, 300), page=0),
        ]),
    ])
    md = doc.to_markdown()
    # Blocks are separated by a blank line; the empty region collapses out so we
    # get exactly two blocks (heading + the one real paragraph).
    blocks = [b for b in md.split("\n\n") if b.strip()]
    assert blocks == ["# Title", "Real content."]


def test_to_markdown_empty_document_is_empty_string():
    """A document with no renderable regions renders to ''."""
    assert ParsedDocument(pages=[]).to_markdown() == ""
    assert ParsedDocument(pages=[Page(page_number=0, regions=[])]).to_markdown() == ""


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
