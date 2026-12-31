"""Unit and comparison tests for Frequency, TF-IDF, and TextRank extractive summarization."""

from pathlib import Path
import pytest

from app.schemas.document import DocumentExtractionResult, PageContent
from app.services.document_processor import extract_document
from app.services.extractive_summarizer import (
    compare_extractive_methods,
    summarize_extractive,
)
from app.services.text_chunker import preprocess_document


@pytest.fixture
def sample_research_preprocessed():
    """Create a realistic multi-page academic paper with distinct sections and references."""
    extraction = DocumentExtractionResult(
        file_format="pdf",
        location_type="page",
        total_pages=3,
        extracted_pages_count=3,
        empty_pages=[],
        total_characters=1200,
        has_low_text=False,
        ocr_status="not_needed",
        pages=[
            PageContent(
                page=1,
                text=(
                    "ResearchLens: Evidence-Backed Summarization\n"
                    "Abstract: Automatic summarization of academic papers often suffers from unsupported claims. "
                    "We introduce an evidence-backed pipeline linking every claim to its source page.\n"
                    "1. Introduction\n"
                    "Researchers read dozens of scientific papers every week to track advances. "
                    "Traditional extractive summarization selects original sentences without inventing facts. "
                    "In contrast, abstractive models paraphrase content but may hallucinate numbers."
                ),
            ),
            PageContent(
                page=2,
                text=(
                    "2. Methodology\n"
                    "We evaluate frequency scoring, TF-IDF weighting, and TextRank graph centrality. "
                    "Each algorithm scores candidate sentences while preserving section and page provenance. "
                    "We also exclude bibliography entries so citations do not pollute generated summaries.\n"
                    "3. Results\n"
                    "Experimental evaluation demonstrates that TextRank achieves higher semantic coverage than frequency baselines. "
                    "TF-IDF emphasizes domain-specific terminology such as BERTScore and ROUGE metrics."
                ),
            ),
            PageContent(
                page=3,
                text=(
                    "4. Limitations\n"
                    "Our current study evaluates English computer science papers only.\n"
                    "5. Conclusion\n"
                    "Extractive baselines provide transparent, hallucination-free summaries with exact page references.\n"
                    "References\n"
                    "[1] Mihalcea and Tarau, 2004. TextRank: Bringing Order into Texts.\n"
                    "[2] Lin, 2004. ROUGE: A Package for Automatic Evaluation of Summaries."
                ),
            ),
        ],
    )
    return preprocess_document(extraction)


@pytest.mark.parametrize("method", ["frequency", "tfidf", "textrank"])
def test_extractive_methods_preserve_order_and_provenance(
    sample_research_preprocessed, method: str
) -> None:
    result = summarize_extractive(
        sample_research_preprocessed,
        method=method,  # type: ignore[arg-type]
        detail_level="standard",
    )

    assert result.method == method
    assert result.selected_count >= 1
    assert result.summary_text != ""
    assert result.processing_time_ms >= 0.0

    # Sentences must remain in ascending document order and exclude references.
    indices = [s.sentence_index for s in result.sentences]
    assert indices == sorted(indices)
    assert all(s.section_name != "references" for s in result.sentences)
    assert all(s.page in (1, 2, 3) for s in result.sentences)
    # Extractive guarantee: every summary sentence appears verbatim in the preprocessed text.
    combined_source = " ".join(s.text for s in sample_research_preprocessed.sections)
    assert all(s.text in combined_source for s in result.sentences)


def test_detail_levels_control_summary_length(sample_research_preprocessed) -> None:
    brief = summarize_extractive(sample_research_preprocessed, method="textrank", detail_level="brief")
    detailed = summarize_extractive(sample_research_preprocessed, method="textrank", detail_level="detailed")

    assert brief.selected_count <= detailed.selected_count
    assert len(brief.summary_text) <= len(detailed.summary_text)


def test_compare_extractive_methods_returns_all_three(sample_research_preprocessed) -> None:
    comparison = compare_extractive_methods(sample_research_preprocessed, num_sentences=3)

    assert set(comparison.results.keys()) == {"frequency", "tfidf", "textrank"}
    for method_result in comparison.results.values():
        assert method_result.selected_count == 3
        assert len(method_result.sentences) == 3


def test_extractive_summarizer_handles_empty_and_stopword_only_inputs() -> None:
    empty_extraction = DocumentExtractionResult(
        file_format="txt",
        location_type="segment",
        total_pages=0,
        extracted_pages_count=0,
        empty_pages=[],
        total_characters=0,
        has_low_text=True,
        ocr_status="not_applicable",
        pages=[],
    )
    empty_preprocessed = preprocess_document(empty_extraction)
    empty_result = summarize_extractive(empty_preprocessed, method="tfidf")

    assert empty_result.selected_count == 0
    assert empty_result.summary_text == ""

    stopword_extraction = DocumentExtractionResult(
        file_format="txt",
        location_type="segment",
        total_pages=1,
        extracted_pages_count=1,
        empty_pages=[],
        total_characters=80,
        has_low_text=False,
        ocr_status="not_applicable",
        pages=[
            PageContent(
                page=1,
                text="This is only about what they are and where those were with them.",
            )
        ],
    )
    stopword_preprocessed = preprocess_document(stopword_extraction)
    for method in ("frequency", "tfidf", "textrank"):
        res = summarize_extractive(stopword_preprocessed, method=method)  # type: ignore[arg-type]
        assert res.selected_count == 1


def test_extractive_summarizer_validates_inputs(sample_research_preprocessed) -> None:
    with pytest.raises(ValueError, match="Unsupported extractive method"):
        summarize_extractive(sample_research_preprocessed, method="unknown")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="num_sentences"):
        summarize_extractive(sample_research_preprocessed, num_sentences=0)


def test_extractive_pipeline_on_sample_tex_file(sample_tex: Path) -> None:
    preprocessed = preprocess_document(extract_document(sample_tex))
    comparison = compare_extractive_methods(preprocessed, detail_level="brief")

    assert comparison.total_candidate_sentences >= 1
    assert all(res.selected_count >= 1 for res in comparison.results.values())
