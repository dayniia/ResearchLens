"""Tests for chunk-based abstractive summarization and extractive/abstractive comparison."""

import pytest

from app.schemas.document import DocumentExtractionResult, PageContent
from app.services.abstractive_summarizer import (
    compare_extractive_and_abstractive,
    get_model_profile,
    summarize_abstractive,
)
from app.services.text_chunker import preprocess_document


class _FakeSeq2SeqBackend:
    """Deterministic lightweight Seq2Seq backend for testing chunking and length budgets."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def split_to_token_windows(
        self,
        text: str,
        max_tokens: int,
        overlap_tokens: int = 32,
    ) -> list[str]:
        words = text.split()
        if len(words) <= max_tokens:
            return [text]
        step = max(max_tokens - overlap_tokens, 1)
        return [
            " ".join(words[i : i + max_tokens])
            for i in range(0, len(words), step)
        ]

    def generate_summary(self, text: str, min_length: int, max_length: int) -> str:
        self.calls.append((text, min_length, max_length))
        words = text.split()
        target_words = max(min(len(words) // 2, max_length), min(min_length, len(words)))
        return " ".join(words[:target_words])


@pytest.fixture
def multipage_preprocessed_paper():
    """Build a multi-page academic paper preprocessed into sections and chunks."""
    extraction = DocumentExtractionResult(
        file_format="pdf",
        location_type="page",
        total_pages=3,
        extracted_pages_count=3,
        empty_pages=[],
        total_characters=1400,
        has_low_text=False,
        ocr_status="not_needed",
        pages=[
            PageContent(
                page=1,
                text=(
                    "ResearchLens: Evidence-Backed Summarization\n"
                    "Abstract: Automatic academic summarization requires grounding claims in source passages. "
                    "We evaluate extractive baselines against pretrained sequence-to-sequence models.\n"
                    "1. Introduction\n"
                    "Reading full academic manuscripts consumes substantial researcher time. "
                    "Chunk-based summarization enables transformer models to process long documents cleanly."
                ),
            ),
            PageContent(
                page=2,
                text=(
                    "2. Methodology\n"
                    "We segment papers into academic sections and generate overlapping sentence-aligned chunks. "
                    "Each chunk preserves its exact page numbers for downstream evidence verification.\n"
                    "3. Results\n"
                    "Pretrained summarization models produce fluent prose while extractive methods preserve exact wording."
                ),
            ),
            PageContent(
                page=3,
                text=(
                    "4. Conclusion\n"
                    "Combining extractive and abstractive views helps researchers inspect both fluency and evidence.\n"
                    "References\n"
                    "[1] Vaswani et al., 2017. Attention Is All You Need."
                ),
            ),
        ],
    )
    return preprocess_document(extraction, max_words=35, overlap_words=8)


def test_model_profiles_cover_t5_bart_and_pegasus() -> None:
    t5 = get_model_profile("t5-small")
    bart = get_model_profile("sshleifer/distilbart-cnn-12-6")
    pegasus = get_model_profile("google/pegasus-arxiv")
    custom_t5 = get_model_profile("org/custom-t5-academic")

    assert t5.prefix == "summarize: "
    assert t5.max_input_tokens == 512
    assert bart.prefix == ""
    assert bart.max_input_tokens == 1024
    assert pegasus.max_input_tokens == 1024
    assert custom_t5.prefix == "summarize: "


def test_summarize_abstractive_preserves_sections_and_pages(multipage_preprocessed_paper) -> None:
    backend = _FakeSeq2SeqBackend()
    result = summarize_abstractive(
        multipage_preprocessed_paper,
        model_name="Falconsai/text_summarization",
        detail_level="standard",
        backend=backend,
    )

    assert result.model_name == "Falconsai/text_summarization"
    assert result.chunks_processed == len(result.chunk_summaries)
    assert result.chunks_processed >= 3
    assert result.summary_text != ""
    assert all(cs.section_name != "references" for cs in result.chunk_summaries)
    assert all(cs.primary_page in (1, 2, 3) for cs in result.chunk_summaries)


def test_summarize_abstractive_splits_oversized_chunks_and_warns() -> None:
    long_sentence = " ".join(["research"] * 600) + "."
    extraction = DocumentExtractionResult(
        file_format="txt",
        location_type="segment",
        total_pages=1,
        extracted_pages_count=1,
        empty_pages=[],
        total_characters=len(long_sentence),
        has_low_text=False,
        ocr_status="not_applicable",
        pages=[PageContent(page=1, text=f"1. Introduction\n{long_sentence}")],
    )
    # Keep a single large chunk > 512 tokens to trigger sub-window splitting.
    preprocessed = preprocess_document(extraction, max_words=700, overlap_words=0)
    backend = _FakeSeq2SeqBackend()

    result = summarize_abstractive(
        preprocessed,
        model_name="t5-small",
        detail_level="standard",
        backend=backend,
    )

    assert result.chunks_processed == 1
    assert any("split into" in warning for warning in result.warnings)
    assert len(backend.calls) >= 2


def test_brief_detail_runs_hierarchical_condensation(multipage_preprocessed_paper) -> None:
    backend = _FakeSeq2SeqBackend()
    brief = summarize_abstractive(
        multipage_preprocessed_paper,
        model_name="t5-small",
        detail_level="brief",
        backend=backend,
    )
    # In brief mode on multi-chunk input, final condensation triggers one extra call.
    assert len(backend.calls) == brief.chunks_processed + 1


def test_summarize_abstractive_handles_empty_document() -> None:
    empty = preprocess_document(
        DocumentExtractionResult(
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
    )
    result = summarize_abstractive(empty, backend=_FakeSeq2SeqBackend())

    assert result.chunks_processed == 0
    assert result.summary_text == ""
    assert len(result.warnings) == 1


def test_compare_extractive_and_abstractive_side_by_side(multipage_preprocessed_paper) -> None:
    comparison = compare_extractive_and_abstractive(
        multipage_preprocessed_paper,
        detail_level="standard",
        model_name="Falconsai/text_summarization",
        backend=_FakeSeq2SeqBackend(),
    )

    assert set(comparison.extractive.results.keys()) == {"frequency", "tfidf", "textrank"}
    assert comparison.abstractive.model_name == "Falconsai/text_summarization"
    assert comparison.abstractive.summary_text != ""


def test_hf_backend_reports_clear_error_when_torch_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    from app.services.abstractive_summarizer import HuggingFaceSeq2SeqBackend

    real_import = builtins.__import__

    def _blocked_torch_import(name: str, *args, **kwargs):
        if name == "torch":
            raise ImportError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_torch_import)

    with pytest.raises(RuntimeError, match="PyTorch is required"):
        HuggingFaceSeq2SeqBackend("t5-small")
