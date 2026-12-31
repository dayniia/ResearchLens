"""Tests for evaluation metrics, benchmark experiments, and error analysis."""

import json
from pathlib import Path

from app.evaluation.error_analysis import analyze_experiment_errors
from app.evaluation.experiments import DEFAULT_DATASET_PATH, load_benchmark_papers, run_summarization_experiment
from app.evaluation.metrics import (
    compute_factual_consistency,
    compute_information_coverage,
    compute_rouge,
    compute_semantic_similarity,
)
from app.schemas.document import DocumentExtractionResult, PageContent
from app.schemas.evaluation import (
    FactualConsistencyScore,
    InformationCoverageScore,
    RougeScores,
    SummaryEvaluationResult,
)
from app.services.text_chunker import preprocess_document


class _TinyAbstractiveStub:
    """Minimal Seq2Seq backend stub for testing abstractive experiment integration."""

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def split_to_token_windows(self, text: str, max_tokens: int, overlap_tokens: int = 32) -> list[str]:
        return [text]

    def generate_summary(self, text: str, min_length: int, max_length: int) -> str:
        words = text.split()
        return " ".join(words[: min(len(words), max_length)])


def test_compute_rouge_exact_partial_and_disjoint() -> None:
    exact = compute_rouge("TextRank evaluates scientific papers.", "TextRank evaluates scientific papers.")
    assert exact.rouge_1 == 1.0
    assert exact.rouge_2 == 1.0
    assert exact.rouge_l == 1.0

    disjoint = compute_rouge("quantum physics qubits", "clinical hospital records")
    assert disjoint.rouge_1 == 0.0
    assert disjoint.rouge_2 == 0.0
    assert disjoint.rouge_l == 0.0

    reordered = compute_rouge("papers scientific evaluates TextRank", "TextRank evaluates scientific papers")
    assert reordered.rouge_1 == 1.0
    assert reordered.rouge_l < 1.0


def test_compute_semantic_similarity_reports_proxy_honestly() -> None:
    sim, backend, bert_f1 = compute_semantic_similarity(
        "TextRank improves factual consistency on academic papers.",
        "TextRank achieves higher factual support on scientific articles.",
        use_bertscore=False,
    )
    assert 0.0 < sim <= 1.0
    assert backend == "tfidf_jaccard_proxy"
    assert bert_f1 is None


def test_factual_consistency_and_information_coverage() -> None:
    preprocessed = preprocess_document(
        DocumentExtractionResult(
            file_format="pdf",
            location_type="page",
            total_pages=2,
            extracted_pages_count=2,
            empty_pages=[],
            total_characters=600,
            has_low_text=False,
            ocr_status="not_needed",
            pages=[
                PageContent(
                    page=1,
                    text=(
                        "Grounded Summarization\n"
                        "Abstract: Academic summarization suffers from the problem of hallucinations. "
                        "Our objective is to verify every claim.\n"
                        "1. Introduction\n"
                        "We introduce an evidence-backed workflow as our main contribution."
                    ),
                ),
                PageContent(
                    page=2,
                    text=(
                        "2. Methodology\n"
                        "We evaluate TextRank on the arXiv dataset.\n"
                        "3. Limitations\n"
                        "The pipeline is restricted to English papers."
                    ),
                ),
            ],
        )
    )

    grounded = "We evaluate TextRank on the arXiv dataset. The pipeline is restricted to English papers."
    fc_grounded = compute_factual_consistency(grounded, preprocessed)
    assert fc_grounded.support_ratio == 1.0
    assert fc_grounded.unverified_claims == 0

    hallucinated = f"{grounded} Quantum rockets launched from Mars in 2099."
    fc_hallucinated = compute_factual_consistency(hallucinated, preprocessed)
    assert fc_hallucinated.unverified_claims == 1
    assert fc_hallucinated.support_ratio < 1.0

    cov = compute_information_coverage(grounded, preprocessed)
    assert "datasets" in cov.covered_fields
    assert "limitations" in cov.covered_fields
    assert 0.0 < cov.coverage_ratio <= 1.0


def test_analyze_experiment_errors_flags_issues_and_length_buckets() -> None:
    sample_results = [
        SummaryEvaluationResult(
            paper_id="p1",
            paper_title="Short Paper",
            document_word_count=150,
            model_name="abstractive",
            approach="abstractive",
            generated_summary="Short summary.",
            rouge=RougeScores(rouge_1=0.18, rouge_2=0.05, rouge_l=0.15),
            semantic_similarity=0.22,
            semantic_backend="tfidf_jaccard_proxy",
            factual_consistency=FactualConsistencyScore(
                support_ratio=0.5,
                total_claims=2,
                verified_claims=1,
                partially_verified_claims=0,
                unverified_claims=1,
                unverified_sentences=["Unsupported sentence."],
            ),
            information_coverage=InformationCoverageScore(
                coverage_ratio=0.25,
                total_identified_fields=4,
                covered_fields=["methodology"],
                missed_fields=["limitations", "datasets", "future_work"],
            ),
            compression_ratio=0.05,
            processing_time_ms=12.0,
        ),
        SummaryEvaluationResult(
            paper_id="p2",
            paper_title="Long Paper",
            document_word_count=500,
            model_name="abstractive",
            approach="abstractive",
            generated_summary="Detailed grounded summary.",
            rouge=RougeScores(rouge_1=0.45, rouge_2=0.2, rouge_l=0.4),
            semantic_similarity=0.6,
            semantic_backend="tfidf_jaccard_proxy",
            factual_consistency=FactualConsistencyScore(
                support_ratio=1.0,
                total_claims=2,
                verified_claims=2,
                partially_verified_claims=0,
                unverified_claims=0,
            ),
            information_coverage=InformationCoverageScore(
                coverage_ratio=0.75,
                total_identified_fields=4,
                covered_fields=["methodology", "datasets", "limitations"],
                missed_fields=["future_work"],
            ),
            compression_ratio=0.2,
            processing_time_ms=15.0,
        ),
    ]

    report = analyze_experiment_errors(sample_results)
    assert report.category_counts["unsupported_claims"] == 1
    assert report.category_counts["low_information_coverage"] == 1
    assert report.category_counts["low_lexical_overlap"] == 1
    assert report.category_counts["over_compression"] == 1
    assert report.length_bucket_rouge1["short_or_medium"]["abstractive"] == 0.18
    assert report.length_bucket_rouge1["long"]["abstractive"] == 0.45


def test_run_summarization_experiment_on_benchmark_dataset(tmp_path: Path) -> None:
    dataset_name, papers = load_benchmark_papers(DEFAULT_DATASET_PATH)
    assert "Benchmark" in dataset_name
    assert len(papers) == 6

    out_file = tmp_path / "experiment_results.json"
    result = run_summarization_experiment(
        dataset_path=DEFAULT_DATASET_PATH,
        detail_level="standard",
        extractive_methods=("frequency", "tfidf", "textrank"),
        abstractive_model_name="stub-seq2seq",
        abstractive_backend=_TinyAbstractiveStub(),
        output_path=out_file,
    )

    assert result.papers_count == 6
    assert len(result.model_aggregates) == 4
    assert len(result.per_paper_results) == 24
    assert out_file.exists()

    persisted = json.loads(out_file.read_text(encoding="utf-8"))
    assert persisted["papers_count"] == 6
    # All extractive models should achieve 1.0 factual consistency on source sentences.
    for agg in result.model_aggregates:
        if agg.approach == "extractive":
            assert agg.avg_factual_consistency == 1.0
