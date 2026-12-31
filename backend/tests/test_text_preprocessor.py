"""Unit tests for text cleaning, hyphenation repair, and page-preserving preprocessing."""

from app.schemas.document import PageContent
from app.services.text_preprocessor import (
    clean_whitespace,
    fix_hyphenated_line_breaks,
    merge_broken_line_wraps,
    normalize_unicode,
    preprocess_pages,
    strip_inline_markup,
)


def test_normalize_unicode_and_whitespace() -> None:
    raw = "“Evidence\u00ad-backed”   extraction\u200b\twith\n\n\n\nspaces."
    normalized = clean_whitespace(normalize_unicode(raw))

    assert '"Evidence-backed" extraction with\n\nspaces.' == normalized


def test_fix_hyphenated_line_breaks_repairs_splits_and_keeps_compounds() -> None:
    raw = "Automated summa-\nrization achieves state-\nof-the-art accuracy."
    fixed = fix_hyphenated_line_breaks(raw)

    assert "summarization" in fixed
    assert "state-of-the-art" in fixed


def test_merge_broken_line_wraps_preserves_headings_lists_and_paragraphs() -> None:
    raw = (
        "1. Introduction\n"
        "Academic papers contain\n"
        "important claims across pages.\n\n"
        "- First finding\n"
        "- Second finding"
    )
    merged = merge_broken_line_wraps(raw)

    assert "1. Introduction\nAcademic papers contain important claims across pages." in merged
    assert "- First finding\n- Second finding" in merged


def test_strip_inline_markup_cleans_tex_and_markdown() -> None:
    tex = r"Our \textbf{novel} method \cite{smith2024} improves accuracy by 50\%."
    cleaned_tex = strip_inline_markup(tex, file_format="tex")
    assert cleaned_tex == "Our novel method [citation] improves accuracy by 50%."

    md = "See [our repository](https://example.com) for **full** details."
    cleaned_md = strip_inline_markup(md, file_format="md")
    assert cleaned_md == "See our repository for full details."


def test_preprocess_pages_preserves_non_contiguous_page_numbers() -> None:
    pages = [
        PageContent(page=1, text="Abstract: This\npaper studies NLP."),
        PageContent(page=3, text="2. Metho-\ndology\nWe evaluate TextRank."),
    ]
    cleaned = preprocess_pages(pages, file_format="pdf")

    assert [p.page for p in cleaned] == [1, 3]
    assert "This paper studies NLP." in cleaned[0].text
    assert "2. Methodology" in cleaned[1].text
