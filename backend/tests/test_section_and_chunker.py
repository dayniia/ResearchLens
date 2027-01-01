"""Tests for academic section detection, sentence splitting, and reference-preserving chunking."""

from pathlib import Path
import pytest

from app.schemas.document import PageContent
from app.services.document_processor import extract_document
from app.services.section_detector import detect_sections
from app.services.text_chunker import chunk_sections, preprocess_document, split_sentences
from app.services.text_preprocessor import preprocess_pages


def test_detect_sections_handles_multipage_academic_formats() -> None:
    raw_pages = [
        PageContent(
            page=1,
            text=(
                "ResearchLens: Evidence-Backed Analysis\n"
                "Abstract: We present an evidence-backed summarization benchmark.\n"
                "1. Introduction\n"
                "Understanding long scientific papers is challenging."
            ),
        ),
        PageContent(
            page=2,
            text=(
                "2. Related Work\n"
                "Prior work compares extractive and abstractive systems.\n"
                "3. Methodology\n"
                "3.1 Dataset\n"
                "We collect 50 peer-reviewed articles."
            ),
        ),
        PageContent(
            page=3,
            text=(
                "3.2 Evaluation Protocol\n"
                "We compute ROUGE-1 and BERTScore.\n"
                "4. Results\n"
                "TextRank achieves strong factual consistency.\n"
                "5. Conclusion\n"
                "We demonstrated evidence-backed extraction across formats.\n"
                "5.1 Limitations\n"
                "Our evaluation covers English papers only.\n"
                "5.2 Future Work\n"
                "We plan to support arXiv LaTeX sources.\n"
                "REFERENCES\n"
                "[1] Lin, 2004. ROUGE."
            ),
        ),
    ]

    cleaned = preprocess_pages(raw_pages, file_format="pdf")
    sections = detect_sections(cleaned, file_format="pdf")
    names = [s.canonical_name for s in sections]

    assert names == [
        "preamble",
        "abstract",
        "introduction",
        "related_work",
        "methodology",
        "results",
        "conclusion",
        "limitations",
        "future_work",
        "references",
    ]

    methodology = next(s for s in sections if s.canonical_name == "methodology")
    assert methodology.start_page == 2
    assert methodology.end_page == 3
    assert methodology.pages == [2, 3]
    assert "3.1 Dataset" in methodology.text
    assert "3.2 Evaluation Protocol" in methodology.text


def test_detect_sections_avoids_false_positive_prose_headings() -> None:
    pages = [
        PageContent(
            page=1,
            text=(
                "1. Introduction\n"
                "Methods are essential when evaluating neural summarization models on long documents."
            ),
        )
    ]
    sections = detect_sections(pages, file_format="txt")

    assert [s.canonical_name for s in sections] == ["introduction"]
    assert "Methods are essential" in sections[0].text


def test_detect_sections_supports_markdown_and_latex() -> None:
    md_pages = [
        PageContent(
            page=1,
            text=(
                "# Paper Title\n"
                "## Abstract\n"
                "Summary of findings.\n"
                "## Experimental Setup\n"
                "We evaluate three extractive baselines.\n"
                "## Discussion\n"
                "Extractive methods avoid hallucinations."
            ),
        )
    ]
    md_sections = detect_sections(md_pages, file_format="md")
    assert [s.canonical_name for s in md_sections] == [
        "preamble",
        "abstract",
        "methodology",
        "discussion",
    ]

    tex_pages = [
        PageContent(
            page=1,
            text=(
                "\\title{ResearchLens}\n"
                "\\begin{abstract}\n"
                "We study \\textbf{factual} consistency.\n"
                "\\end{abstract}\n"
                "\\section{Introduction}\n"
                "Academic papers follow standard sections.\n"
                "\\section*{Limitations}\n"
                "Limited to computer science articles."
            ),
        )
    ]
    tex_sections = detect_sections(tex_pages, file_format="tex")
    assert [s.canonical_name for s in tex_sections] == [
        "preamble",
        "abstract",
        "introduction",
        "limitations",
    ]
    assert "factual consistency" in tex_sections[1].text


def test_split_sentences_respects_academic_abbreviations() -> None:
    text = (
        "Smith et al. proposed a method in Fig. 2 with score 0.41 (e.g., TextRank). "
        "However, abstractive models sometimes hallucinate."
    )
    sentences = split_sentences(text)

    assert len(sentences) == 2
    assert "Smith et al." in sentences[0]
    assert sentences[1].startswith("However,")


def test_split_sentences_falls_back_when_nltk_archive_corrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import zipfile
    import nltk

    def _corrupted_find(resource: str):
        raise zipfile.BadZipFile(f"Corrupted {resource}")

    monkeypatch.setattr(nltk.data, "find", _corrupted_find)
    sentences = split_sentences("First sentence here. Second sentence follows.")
    assert sentences == ["First sentence here.", "Second sentence follows."]


def test_chunk_sections_preserves_boundaries_overlap_and_page_references() -> None:
    pages = [
        PageContent(
            page=1,
            text=(
                "1. Introduction\n"
                "Sentence one introduces the problem clearly. "
                "Sentence two explains why academic papers are dense. "
                "Sentence three discusses citation verification."
            ),
        ),
        PageContent(
            page=2,
            text=(
                "Sentence four continues the introduction on page two. "
                "Sentence five summarizes our goals.\n"
                "2. Conclusion\n"
                "Sentence six concludes the study."
            ),
        ),
    ]
    sections = detect_sections(pages, file_format="pdf")
    chunks = chunk_sections(sections, max_words=16, overlap_words=8)

    assert len(chunks) >= 3
    intro_chunks = [c for c in chunks if c.section_name == "introduction"]
    conclusion_chunks = [c for c in chunks if c.section_name == "conclusion"]

    assert len(intro_chunks) >= 2
    assert len(conclusion_chunks) == 1
    assert conclusion_chunks[0].page_numbers == [2]
    assert all(c.word_count <= 16 for c in chunks)
    # Verify page 2 is tracked on the chunk(s) covering page 2 sentences.
    assert any(2 in c.page_numbers for c in intro_chunks)


def test_chunk_sections_validates_window_parameters() -> None:
    with pytest.raises(ValueError, match="max_words"):
        chunk_sections([], max_words=0)

    with pytest.raises(ValueError, match="overlap_words"):
        chunk_sections([], max_words=50, overlap_words=50)


@pytest.mark.parametrize(
    "fixture_name",
    ["sample_pdf_with_blank_page", "sample_docx", "sample_txt", "sample_md", "sample_tex"],
)
def test_end_to_end_extract_and_preprocess_pipeline(
    request: pytest.FixtureRequest, fixture_name: str
) -> None:
    file_path: Path = request.getfixturevalue(fixture_name)
    extraction = extract_document(file_path)
    preprocessed = preprocess_document(extraction)

    assert preprocessed.file_format == extraction.file_format
    assert preprocessed.total_words > 0
    assert len(preprocessed.sections) >= 1
    assert len(preprocessed.chunks) >= 1
    assert all(chunk.primary_page >= 1 for chunk in preprocessed.chunks)
