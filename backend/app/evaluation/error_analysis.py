"""Automated error analysis for comparing summarization methods and length effects."""

from collections import Counter, defaultdict
import statistics

from app.schemas.evaluation import (
    ErrorAnalysisCase,
    ErrorAnalysisReport,
    SummaryEvaluationResult,
)


def _compute_length_buckets(
    results: list[SummaryEvaluationResult],
) -> dict[str, dict[str, float]]:
    """Split papers at median document word count and compute per-model ROUGE-1 averages."""
    if not results:
        return {}

    unique_word_counts = sorted({r.document_word_count for r in results})
    median_words = statistics.median(unique_word_counts)

    grouped: dict[str, dict[str, list[float]]] = {
        "short_or_medium": defaultdict(list),
        "long": defaultdict(list),
    }

    for item in results:
        bucket = "long" if item.document_word_count > median_words else "short_or_medium"
        grouped[bucket][item.model_name].append(item.rouge.rouge_1)

    return {
        bucket: {
            model: round(sum(scores) / len(scores), 4)
            for model, scores in model_scores.items()
            if scores
        }
        for bucket, model_scores in grouped.items()
        if model_scores
    }


def analyze_experiment_errors(
    per_paper_results: list[SummaryEvaluationResult],
) -> ErrorAnalysisReport:
    """Identify recurring failure modes (unsupported claims, missed fields, compression issues)."""
    cases: list[ErrorAnalysisCase] = []

    for res in per_paper_results:
        if res.factual_consistency.unverified_claims > 0:
            excerpt = (
                res.factual_consistency.unverified_sentences[0]
                if res.factual_consistency.unverified_sentences
                else None
            )
            cases.append(
                ErrorAnalysisCase(
                    paper_id=res.paper_id,
                    model_name=res.model_name,
                    category="unsupported_claims",
                    severity="high",
                    description=(
                        f"{res.factual_consistency.unverified_claims} of "
                        f"{res.factual_consistency.total_claims} summary claims lacked source support."
                    ),
                    example_excerpt=excerpt,
                )
            )

        if res.information_coverage.coverage_ratio < 0.45:
            missed = ", ".join(res.information_coverage.missed_fields[:4])
            cases.append(
                ErrorAnalysisCase(
                    paper_id=res.paper_id,
                    model_name=res.model_name,
                    category="low_information_coverage",
                    severity="medium",
                    description=(
                        f"Coverage ratio was {res.information_coverage.coverage_ratio:.2f}; "
                        f"missed key fields: {missed or 'none'}."
                    ),
                )
            )

        if res.rouge.rouge_1 < 0.25:
            cases.append(
                ErrorAnalysisCase(
                    paper_id=res.paper_id,
                    model_name=res.model_name,
                    category="low_lexical_overlap",
                    severity="low",
                    description=(
                        f"ROUGE-1 ({res.rouge.rouge_1:.3f}) fell below 0.25 against the reference summary."
                    ),
                )
            )

        if res.compression_ratio < 0.08 or res.compression_ratio > 0.65:
            label = "over_compression" if res.compression_ratio < 0.08 else "under_compression"
            cases.append(
                ErrorAnalysisCase(
                    paper_id=res.paper_id,
                    model_name=res.model_name,
                    category=label,
                    severity="low",
                    description=f"Compression ratio was {res.compression_ratio:.2f}.",
                )
            )

    category_counts = dict(Counter(case.category for case in cases))
    length_buckets = _compute_length_buckets(per_paper_results)

    return ErrorAnalysisReport(
        total_cases_flagged=len(cases),
        category_counts=category_counts,
        length_bucket_rouge1=length_buckets,
        cases=cases,
    )
