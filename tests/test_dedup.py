"""
Unit tests for the pure-Python post-processing helpers in
``nopaddle.parsers.pdf_parser``.

These cover the cross-platform "quality layer" that runs identically on every
VLM backend: adjacent / non-adjacent verbatim span collapse, suffix-loop
detection, overlapping-body dedup, heading-prefix stripping, and the small math
helpers they lean on. Everything here is pure Python — no model, no network, no
fixtures on disk — so the whole file runs offline.

Self-contained on purpose: no conftest.py, all fixtures built inline.
"""

import pytest

from nopaddle.ir import BBox, Region
from nopaddle.parsers.pdf_parser import (
    _BODY_DEDUPE_IOU_THRESHOLD,
    _BODY_DEDUPE_LCP_RATIO,
    _NONADJ_REPEAT_MIN_WORDS,
    _REPEAT_COLLAPSE_MIN_WORDS,
    _bbox_iou_elem,
    _collapse_nonadjacent_prose_repeats,
    _collapse_repeated_spans,
    _dedupe_overlapping_bodies,
    _detect_repetition_loop,
    _find_prefix_cut,
    _is_prose_span,
    _longest_common_prefix_length,
    _strip_heading_prefixes,
)


# ───────────────────────────── _bbox_iou_elem ──────────────────────────────
class TestBBoxIoUElem:
    def test_identical_boxes_iou_is_one(self):
        a = BBox(0, 0, 100, 100)
        assert _bbox_iou_elem(a, a) == 1.0

    def test_disjoint_boxes_iou_is_zero(self):
        a = BBox(0, 0, 100, 100)
        b = BBox(200, 200, 300, 300)
        assert _bbox_iou_elem(a, b) == 0.0

    def test_touching_edges_count_as_disjoint(self):
        # ix2 <= ix1 short-circuits to 0.0 (shared edge, no area overlap).
        a = BBox(0, 0, 100, 100)
        b = BBox(100, 0, 200, 100)
        assert _bbox_iou_elem(a, b) == 0.0

    def test_half_overlap_math(self):
        # a = 100x100 = 10000; b = 100x200 = 20000; intersection = 100x100 = 10000
        # union = 10000 + 20000 - 10000 = 20000; IoU = 10000/20000 = 0.5
        a = BBox(0, 0, 100, 100)
        b = BBox(0, 0, 100, 200)
        assert _bbox_iou_elem(a, b) == pytest.approx(0.5)

    def test_partial_quarter_overlap(self):
        # Two 100x100 boxes offset by 50,50 -> 50x50=2500 intersection.
        # union = 10000 + 10000 - 2500 = 17500; IoU = 2500/17500.
        a = BBox(0, 0, 100, 100)
        b = BBox(50, 50, 150, 150)
        assert _bbox_iou_elem(a, b) == pytest.approx(2500.0 / 17500.0)

    def test_symmetric(self):
        a = BBox(10, 10, 90, 90)
        b = BBox(50, 50, 200, 200)
        assert _bbox_iou_elem(a, b) == pytest.approx(_bbox_iou_elem(b, a))


# ─────────────────────── _longest_common_prefix_length ─────────────────────
class TestLongestCommonPrefixLength:
    def test_partial_prefix(self):
        assert _longest_common_prefix_length("abcdef", "abcxyz") == 3

    def test_one_is_full_prefix_of_other(self):
        assert _longest_common_prefix_length("abc", "abcdef") == 3

    def test_no_common_prefix(self):
        assert _longest_common_prefix_length("xyz", "abc") == 0

    def test_identical_strings(self):
        assert _longest_common_prefix_length("hello", "hello") == 5

    def test_empty_string(self):
        assert _longest_common_prefix_length("", "anything") == 0
        assert _longest_common_prefix_length("anything", "") == 0


# ───────────────────────────── _is_prose_span ──────────────────────────────
class TestIsProseSpan:
    def test_natural_language_is_prose(self):
        assert _is_prose_span("the quick brown fox jumps over".split()) is True

    def test_table_row_with_pipe_is_not_prose(self):
        # Any token containing '|' marks the span as a table row.
        assert _is_prose_span(["a|b", "value", "data", "here", "more"]) is False

    def test_equation_bearing_span_is_not_prose(self):
        # >25% of tokens carry math markers (\ { } =) -> rejected.
        assert _is_prose_span(["x", "=", "y", "+", "z"]) is False

    def test_latex_heavy_span_is_not_prose(self):
        assert _is_prose_span(["\\frac{a}{b}", "and", "\\sum", "of"]) is False

    def test_too_few_word_tokens_is_not_prose(self):
        # words must be >= max(3, len//2). 8 tokens -> need 4 word-tokens; only 2.
        assert _is_prose_span(["12", "34", "ab", "cd", "56", "78", "90", "11"]) is False

    def test_short_all_word_span_meets_floor(self):
        # 3 tokens, all words -> words(3) >= max(3, 1) = 3.
        assert _is_prose_span(["alpha", "beta", "gamma"]) is True


# ─────────────────────────── _detect_repetition_loop ───────────────────────
class TestDetectRepetitionLoop:
    def test_no_loop_returns_none(self):
        assert _detect_repetition_loop("hello world", "OCR:") is None

    def test_empty_returns_none(self):
        assert _detect_repetition_loop("", "OCR:") is None

    def test_detects_two_char_unit_suffix(self):
        # 'ab' repeated and a salvageable prefix before it.
        cut, unit = _detect_repetition_loop("start abababab", "OCR:")
        assert unit == "ab"
        # text[:cut] is the salvageable prefix; suffix from cut onward is all 'ab'.
        text = "start abababab"
        assert text[cut:] == "ab" * ((len(text) - cut) // 2)
        assert (len(text) - cut) % 2 == 0

    def test_pure_repeating_suffix_cut_is_at_prefix_boundary(self):
        # 'ab' * 4 with leading 'X ' (space included in tail; not stripped).
        text = "X abababab"
        cut, unit = _detect_repetition_loop(text, "OCR:")
        assert unit == "ab"
        assert text[:cut] == "X "  # whitespace-bearing prefix preserved
        assert text[cut:] == "abababab"

    def test_word_with_trailing_space_unit(self):
        # smallest unit including the separating space: 'na '.
        text = "foo na na na na "
        cut, unit = _detect_repetition_loop(text, "OCR:")
        assert unit == "na "
        assert text[:cut] == "foo "
        assert text[cut:] == "na na na na "

    def test_min_copies_threshold_ocr_needs_three(self):
        # Only 2 copies of 'ab' -> below OCR min_copies=3 for unit_len 2,
        # and no other unit/copies combo qualifies -> None.
        assert _detect_repetition_loop("hello abab", "OCR:") is None

    def test_table_threshold_stricter_than_ocr(self):
        # Table Recognition requires min_unit_len=3, min_copies=4. A 1-char unit
        # repeated 3x that would trip OCR must NOT trip Table.
        # 'xxx' (unit_len 1, 3 copies) trips OCR but not Table.
        assert _detect_repetition_loop("start xxx", "OCR:") is not None
        assert _detect_repetition_loop("start xxx", "Table Recognition:") is None

    def test_table_detects_long_enough_unit(self):
        # Table needs unit_len>=3 and >=4 copies. 'ab,' repeated 4x.
        unit = "ab,"
        text = "header " + unit * 4
        result = _detect_repetition_loop(text, "Table Recognition:")
        assert result is not None
        cut, found_unit = result
        assert found_unit == unit
        assert text[:cut] == "header "

    def test_unknown_prompt_falls_back_to_ocr_thresholds(self):
        # Unknown prompt key -> OCR thresholds (min_unit_len=1, min_copies=3).
        assert _detect_repetition_loop("start xxx", "Mystery Prompt:") is not None


# ─────────────────────────── _collapse_repeated_spans ──────────────────────
class TestCollapseRepeatedSpans:
    def test_adjacent_verbatim_collapse_for_ocr(self):
        # The canonical case: "A B C D A B C D" -> "A B C D" for OCR.
        assert _collapse_repeated_spans("A B C D A B C D", "OCR:") == "A B C D"

    def test_adjacent_verbatim_NOT_collapsed_for_table(self):
        # Table Recognition is exempt (min_words None) -> identity.
        text = "A B C D A B C D"
        assert _collapse_repeated_spans(text, "Table Recognition:") == text

    def test_below_min_words_not_collapsed(self):
        # min_words for OCR is 4. A 2-word adjacent repeat must survive.
        assert _REPEAT_COLLAPSE_MIN_WORDS["OCR:"] == 4
        assert _collapse_repeated_spans("A B A B", "OCR:") == "A B A B"

    def test_five_word_adjacent_repeat_collapsed(self):
        text = "one two three four five one two three four five"
        assert _collapse_repeated_spans(text, "OCR:") == "one two three four five"

    def test_collapse_preserves_surviving_copy_spacing(self):
        # Surviving copy keeps its original leading spacing; the duplicate tail
        # (from copy-A end to copy-B end) is excised.
        text = "alpha beta gamma delta alpha beta gamma delta tail"
        out = _collapse_repeated_spans(text, "OCR:")
        assert out == "alpha beta gamma delta tail"

    def test_no_repeat_is_identity(self):
        text = "the cat sat on the warm mat near"
        assert _collapse_repeated_spans(text, "OCR:") == text

    def test_empty_text_is_identity(self):
        assert _collapse_repeated_spans("", "OCR:") == ""

    def test_formula_prompt_also_collapses(self):
        # Formula Recognition has min_words=4 too.
        assert _REPEAT_COLLAPSE_MIN_WORDS["Formula Recognition:"] == 4
        text = "a b c d a b c d"
        assert _collapse_repeated_spans(text, "Formula Recognition:") == "a b c d"

    def test_unknown_prompt_uses_ocr_threshold(self):
        text = "w x y z w x y z"
        assert _collapse_repeated_spans(text, "Unknown:") == "w x y z"


# ──────────────────── _collapse_nonadjacent_prose_repeats ───────────────────
class TestCollapseNonadjacentProseRepeats:
    def test_removes_loopback_duplicate_of_long_prose_span(self):
        # 10-word prose span recurs after a 1-token gap -> second copy dropped.
        phrase = "the cardiac action potential has five distinct phases including zero"
        assert len(phrase.split()) >= _NONADJ_REPEAT_MIN_WORDS
        text = f"{phrase} however {phrase}"
        out = _collapse_nonadjacent_prose_repeats(text)
        assert out.count(phrase) == 1
        # The gap token survives and copy-A is kept up front.
        assert out.startswith(phrase)
        assert "however" in out

    def test_short_prose_repeat_below_floor_is_kept(self):
        # 7-word phrase < _NONADJ_REPEAT_MIN_WORDS (8) -> left intact.
        phrase = "alpha bravo charlie delta echo foxtrot golf"
        assert len(phrase.split()) < _NONADJ_REPEAT_MIN_WORDS
        text = f"{phrase} then {phrase}"
        assert _collapse_nonadjacent_prose_repeats(text) == text

    def test_equation_span_repeat_is_preserved(self):
        # A mathy span recurring is legit data (hyperparams / aligned eqns).
        eq = "x = a + b + c = d + e"
        text = f"{eq} then {eq}"
        assert _collapse_nonadjacent_prose_repeats(text) == text

    def test_table_row_span_repeat_is_preserved(self):
        # Pipe-bearing tokens mark a table row; recurrence is legitimate.
        row = "col1|col2|col3 data row values here again more stuff"
        text = f"{row} sep {row}"
        assert _collapse_nonadjacent_prose_repeats(text) == text

    def test_no_repeat_is_identity(self):
        text = "a completely unique sentence with no duplicated longer prose span here"
        assert _collapse_nonadjacent_prose_repeats(text) == text

    def test_collapse_repeated_spans_chains_into_nonadjacent(self):
        # _collapse_repeated_spans calls _collapse_nonadjacent_prose_repeats at
        # the end, so a non-adjacent prose loop-back is removed via the OCR path.
        phrase = "neurons transmit electrical signals across the synaptic cleft rapidly indeed"
        assert len(phrase.split()) >= _NONADJ_REPEAT_MIN_WORDS
        text = f"{phrase} moreover {phrase}"
        out = _collapse_repeated_spans(text, "OCR:")
        assert out.count(phrase) == 1


# ────────────────────────────── _find_prefix_cut ───────────────────────────
class TestFindPrefixCut:
    def test_clean_single_word_heading_cut(self):
        body = "Introduction This section covers the basics."
        cut = _find_prefix_cut(body, "Introduction")
        assert cut == len("Introduction")
        assert body[cut:].strip().startswith("This section")

    def test_multi_word_heading_cut(self):
        body = "Related Work Prior studies examined this topic."
        cut = _find_prefix_cut(body, "Related Work")
        assert body[:cut].strip() == "Related Work"
        assert body[cut:].strip().startswith("Prior studies")

    def test_case_and_whitespace_tolerant(self):
        body = "  methods   AND   results We then evaluated."
        cut = _find_prefix_cut(body, "Methods and Results")
        assert cut is not None
        assert body[cut:].strip().startswith("We then")

    def test_returns_none_when_heading_not_a_prefix(self):
        assert _find_prefix_cut("Body text here", "Heading") is None

    def test_returns_none_for_empty_heading(self):
        assert _find_prefix_cut("anything", "") is None

    def test_partial_token_match_does_not_falsely_cut(self):
        # 'Intro' is a prefix-substring of 'Introduction', but token-wise the
        # body's first token 'Introduction' != heading token 'intro', and
        # head_norm 'intro' is not startswith-extendable -> None.
        assert _find_prefix_cut("Introduction text", "Intro") is None


# ─────────────────────────── _strip_heading_prefixes ───────────────────────
class TestStripHeadingPrefixes:
    @staticmethod
    def _make_overlap_case():
        """A heading detection (idx 0) overlapping a body detection (idx 1)."""
        detections = [
            {"class": "paragraph_title", "heading_overlap_indices": []},
            {"class": "text", "heading_overlap_indices": [0]},
        ]
        elements = [
            Region("section_header", "Methods", BBox(0, 0, 500, 50), 1),
            Region(
                "text",
                "Methods We describe the experimental setup here.",
                BBox(0, 40, 500, 200),
                1,
            ),
        ]
        det_to_elem_idxs = {0: [0], 1: [1]}
        return detections, elements, det_to_elem_idxs

    def test_strips_duplicated_heading_prefix_from_body(self):
        detections, elements, det_to_elem_idxs = self._make_overlap_case()
        _strip_heading_prefixes(detections, elements, det_to_elem_idxs, 1)
        assert elements[1].content == "We describe the experimental setup here."
        # Heading element itself is untouched.
        assert elements[0].content == "Methods"

    def test_no_overlap_leaves_body_untouched(self):
        detections, elements, det_to_elem_idxs = self._make_overlap_case()
        # Clear the overlap annotation -> nothing to strip.
        detections[1]["heading_overlap_indices"] = []
        original = elements[1].content
        _strip_heading_prefixes(detections, elements, det_to_elem_idxs, 1)
        assert elements[1].content == original

    def test_body_without_heading_prefix_is_unchanged(self):
        detections, elements, det_to_elem_idxs = self._make_overlap_case()
        # Body does not actually begin with the heading text.
        elements[1].content = "An unrelated opening sentence with no heading."
        _strip_heading_prefixes(detections, elements, det_to_elem_idxs, 1)
        assert elements[1].content == "An unrelated opening sentence with no heading."

    def test_strips_leading_punctuation_left_after_prefix(self):
        # After a clean prefix cut, new-content lstrips ": . , ; - —". A colon
        # that is its own whitespace-separated token sits past the cut and is
        # stripped from the surviving body.
        detections, elements, det_to_elem_idxs = self._make_overlap_case()
        elements[0].content = "Results"
        elements[1].content = "Results : the model achieved high accuracy."
        _strip_heading_prefixes(detections, elements, det_to_elem_idxs, 1)
        assert elements[1].content == "the model achieved high accuracy."

    def test_colon_glued_to_heading_token_is_not_stripped(self):
        # If the heading's duplicate is glued to punctuation ("Results:") the
        # token no longer matches the heading token, _find_prefix_cut returns
        # None, and the body is conservatively left intact (no over-strip).
        detections, elements, det_to_elem_idxs = self._make_overlap_case()
        elements[0].content = "Results"
        elements[1].content = "Results: the model achieved high accuracy."
        _strip_heading_prefixes(detections, elements, det_to_elem_idxs, 1)
        assert elements[1].content == "Results: the model achieved high accuracy."

    def test_empty_inputs_are_safe_noop(self):
        # Guards: empty detections / elements should not raise.
        _strip_heading_prefixes([], [], {}, 1)

    def test_does_not_strip_when_only_prefix_present(self):
        # If stripping would empty the body, the body is left as-is (new_content
        # falsy -> not assigned).
        detections, elements, det_to_elem_idxs = self._make_overlap_case()
        elements[0].content = "Conclusion"
        elements[1].content = "Conclusion"
        _strip_heading_prefixes(detections, elements, det_to_elem_idxs, 1)
        assert elements[1].content == "Conclusion"


# ───────────────────────── _dedupe_overlapping_bodies ──────────────────────
class TestDedupeOverlappingBodies:
    def test_drops_truncated_prefix_duplicate(self):
        full = ("The mitochondrion is the powerhouse of the cell and produces "
                "ATP via oxidative phosphorylation.")
        trunc = "The mitochondrion is the powerhouse of the cell"
        els = [
            Region("text", full, BBox(0, 0, 500, 300), 1),
            Region("text", trunc, BBox(0, 0, 500, 290), 1),  # high IoU
        ]
        out = _dedupe_overlapping_bodies(els, 1)
        assert len(out) == 1
        # The longer (complete) region is the survivor.
        assert out[0].content == full

    def test_keeps_both_when_iou_below_threshold(self):
        full = ("The mitochondrion is the powerhouse of the cell and produces "
                "ATP via oxidative phosphorylation.")
        trunc = "The mitochondrion is the powerhouse of the cell"
        els = [
            Region("text", full, BBox(0, 0, 100, 100), 1),
            Region("text", trunc, BBox(900, 900, 1000, 1000), 1),  # disjoint
        ]
        out = _dedupe_overlapping_bodies(els, 1)
        assert len(out) == 2

    def test_keeps_both_when_lcp_below_ratio(self):
        # Overlapping bbox but contents diverge early -> LCP ratio < 0.95.
        a = "The cardiovascular system circulates blood throughout the body."
        b = "Photosynthesis converts light energy into chemical energy."
        els = [
            Region("text", a, BBox(0, 0, 500, 300), 1),
            Region("text", b, BBox(0, 0, 500, 295), 1),
        ]
        out = _dedupe_overlapping_bodies(els, 1)
        assert len(out) == 2

    def test_non_body_types_are_ignored(self):
        # tables/formulas are not in _BODY_ELEMENT_TYPES; never deduped.
        full = "x = a + b and also c = d which is a long enough formula caption"
        trunc = "x = a + b and also"
        els = [
            Region("table", full, BBox(0, 0, 500, 300), 1),
            Region("formula", trunc, BBox(0, 0, 500, 290), 1),
        ]
        out = _dedupe_overlapping_bodies(els, 1)
        assert len(out) == 2

    def test_fewer_than_two_bodies_returns_copy(self):
        els = [Region("text", "only one body region here", BBox(0, 0, 100, 100), 1)]
        out = _dedupe_overlapping_bodies(els, 1)
        assert len(out) == 1
        # Returns a NEW list (not the same object).
        assert out is not els

    def test_section_header_is_a_body_type(self):
        # _BODY_ELEMENT_TYPES includes 'section_header'.
        full = "Background and Motivation for the Proposed Adaptive Study Method"
        trunc = "Background and Motivation for the Proposed"
        els = [
            Region("section_header", full, BBox(0, 0, 500, 60), 1),
            Region("section_header", trunc, BBox(0, 2, 500, 58), 1),
        ]
        out = _dedupe_overlapping_bodies(els, 1)
        assert len(out) == 1
        assert out[0].content == full

    def test_thresholds_are_the_documented_values(self):
        # Lock the contract the dedup logic relies on.
        assert _BODY_DEDUPE_IOU_THRESHOLD == 0.5
        assert _BODY_DEDUPE_LCP_RATIO == 0.95
