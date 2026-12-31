"""Reproducible experiment runner comparing extractive and abstractive summarizers."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import uuid

from app.evaluation.error_analysis import analyze_experiment_errors
from app.evaluation.metrics import evaluate_summary
from app.schemas.document import DocumentExtractionResult, LocationType, PageContent, SupportedFormat
from app.schemas.evaluation import (
    ExperimentRunResult,
    ModelAggregateMetrics,
    SummaryEvaluationResult,
)
from app.schemas.summary import DetailLevel, ExtractiveMethod
from app.services.abstractive_summarizer import (
    DEFAULT_ABSTRACTIVE_MODEL,
    Seq2SeqBackend,
    summarize_abstractive,
)
from app.services.extractive_summarizer import summarize_extractive
from app.services.information_extractor import extract_research_information
from app.services.text_chunker import preprocess_document


DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[3] / "dataset" / "benchmark_papers.json"


@dataclass(frozen=True)
class BenchmarkPaper:
    """A benchmark paper with human-written reference summary for evaluation."""

    paper_id: str
    title: str
    file_format: SupportedFormat
    pages: list[PageContent]
    reference_summary: str


def load_benchmark_papers(dataset_path: Path = DEFAULT_DATASET_PATH) -> tuple[str, list[BenchmarkPaper]]:
    """Load benchmark papers and reference summaries from a JSON dataset file."""
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset_name = payload.get("dataset_name", dataset_path.stem)

    papers: list[BenchmarkPaper] = []
    for item in payload["papers"]:
        pages = [PageContent(page=p["page"], text=p["text"]) for p in item["pages"]]
        papers.append(
            BenchmarkPaper(
                paper_id=item["paper_id"],
                title=item["title"],
                file_format=item.get("file_format", "pdf"),
                pages=pages,
                reference_summary=item["reference_summary"],
            )
        )
    return dataset_name, papers


def _aggregate_by_model(
    per_paper_results: list[SummaryEvaluationResult],
) -> list[ModelAggregateMetrics]:
    """Compute mean metrics across all evaluated papers for each summarization model."""
    grouped: dict[str, list[SummaryEvaluationResult]] = defaultdict(list)
    for item in per_paper_results:
        grouped[item.model_name].append(item)

    aggregates: list[ModelAggregateMetrics] = []
    for model_name, items in grouped.items():
        n = len(items)
        bert_values = [i.bertscore_f1 for i in items if i.bertscore_f1 is not None]
        avg_bert = round(sum(bert_values) / len(bert_values), 4) if bert_values else None

        aggregates.append(
            ModelAggregateMetrics(
                model_name=model_name,
                approach=items[0].approach,
                papers_evaluated=n,
                avg_rouge_1=round(sum(i.rouge.rouge_1 for i in items) / n, 4),
                avg_rouge_2=round(sum(i.rouge.rouge_2 for i in items) / n, 4),
                avg_rouge_l=round(sum(i.rouge.rouge_l for i in items) / n, 4),
                avg_semantic_similarity=round(sum(i.semantic_similarity for i in items) / n, 4),
                avg_bertscore_f1=avg_bert,
                avg_factual_consistency=round(
                    sum(i.factual_consistency.support_ratio for i in items) / n, 4
                ),
                avg_information_coverage=round(
                    sum(i.information_coverage.coverage_ratio for i in items) / n, 4
                ),
                avg_processing_time_ms=round(sum(i.processing_time_ms for i in items) / n, 3),
            )
        )
    return aggregates


def run_summarization_experiment(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    detail_level: DetailLevel = "standard",
    extractive_methods: tuple[ExtractiveMethod, ...] = ("frequency", "tfidf", "textrank"),
    include_abstractive: bool = False,
    abstractive_model_name: str = DEFAULT_ABSTRACTIVE_MODEL,
    abstractive_backend: Seq2SeqBackend | None = None,
    use_bertscore: bool = False,
    output_path: Path | None = None,
) -> ExperimentRunResult:
    """Run an evaluation experiment over benchmark papers and return real measured metrics."""
    dataset_name, papers = load_benchmark_papers(dataset_path)
    per_paper_results: list[SummaryEvaluationResult] = []

    for paper in papers:
        location_type: LocationType = "page" if paper.file_format == "pdf" else "segment"
        extraction = DocumentExtractionResult(
            file_format=paper.file_format,
            location_type=location_type,
            total_pages=len(paper.pages),
            extracted_pages_count=len(paper.pages),
            empty_pages=[],
            total_characters=sum(len(p.text) for p in paper.pages),
            has_low_text=False,
            ocr_status="not_needed" if paper.file_format == "pdf" else "not_applicable",
            pages=paper.pages,
        )
        preprocessed = preprocess_document(extraction)
        extracted_info = extract_research_information(preprocessed)

        for method in extractive_methods:
            ext_summary = summarize_extractive(
                preprocessed,
                method=method,
                detail_level=detail_level,
            )
            per_paper_results.append(
                evaluate_summary(
                    paper_id=paper.paper_id,
                    paper_title=paper.title,
                    preprocessed=preprocessed,
                    generated_summary=ext_summary.summary_text,
                    reference_summary=paper.reference_summary,
                    model_name=method,
                    approach="extractive",
                    processing_time_ms=ext_summary.processing_time_ms,
                    extracted_info=extracted_info,
                    use_bertscore=use_bertscore,
                )
            )

        if include_abstractive or abstractive_backend is not None:
            abs_summary = summarize_abstractive(
                preprocessed,
                model_name=abstractive_model_name,
                detail_level=detail_level,
                backend=abstractive_backend,
            )
            per_paper_results.append(
                evaluate_summary(
                    paper_id=paper.paper_id,
                    paper_title=paper.title,
                    preprocessed=preprocessed,
                    generated_summary=abs_summary.summary_text,
                    reference_summary=paper.reference_summary,
                    model_name=abstractive_model_name,
                    approach="abstractive",
                    processing_time_ms=abs_summary.processing_time_ms,
                    extracted_info=extracted_info,
                    use_bertscore=use_bertscore,
                )
            )

    result = ExperimentRunResult(
        experiment_id=str(uuid.uuid4()),
        dataset_name=dataset_name,
        papers_count=len(papers),
        detail_level=detail_level,
        model_aggregates=_aggregate_by_model(per_paper_results),
        per_paper_results=per_paper_results,
        error_analysis=analyze_experiment_errors(per_paper_results),
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    return result
