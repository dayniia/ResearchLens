"""Pydantic schemas for summarization evaluation metrics, experiments, and error analysis."""

from pydantic import BaseModel, Field


class RougeScores(BaseModel):
    """ROUGE-1, ROUGE-2, and ROUGE-L F1 scores (0.0 to 1.0)."""

    rouge_1: float = Field(..., ge=0.0, le=1.0)
    rouge_2: float = Field(..., ge=0.0, le=1.0)
    rouge_l: float = Field(..., ge=0.0, le=1.0)


class FactualConsistencyScore(BaseModel):
    """Evidence-backed factual support metrics for a generated summary."""

    support_ratio: float = Field(..., ge=0.0, le=1.0)
    total_claims: int = Field(..., ge=0)
    verified_claims: int = Field(..., ge=0)
    partially_verified_claims: int = Field(..., ge=0)
    unverified_claims: int = Field(..., ge=0)
    unverified_sentences: list[str] = Field(default_factory=list)


class InformationCoverageScore(BaseModel):
    """Measures how many extracted research elements are retained in a summary."""

    coverage_ratio: float = Field(..., ge=0.0, le=1.0)
    total_identified_fields: int = Field(..., ge=0)
    covered_fields: list[str] = Field(default_factory=list)
    missed_fields: list[str] = Field(default_factory=list)


class SummaryEvaluationResult(BaseModel):
    """Complete evaluation profile for a single model output on one paper."""

    paper_id: str
    paper_title: str
    document_word_count: int = Field(..., ge=0)
    model_name: str
    approach: str  # "extractive" or "abstractive"
    generated_summary: str
    rouge: RougeScores
    semantic_similarity: float = Field(..., ge=0.0, le=1.0)
    semantic_backend: str
    bertscore_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    factual_consistency: FactualConsistencyScore
    information_coverage: InformationCoverageScore
    compression_ratio: float = Field(..., ge=0.0)
    processing_time_ms: float = Field(..., ge=0.0)


class ModelAggregateMetrics(BaseModel):
    """Mean evaluation metrics aggregated across all benchmark papers for one model."""

    model_name: str
    approach: str
    papers_evaluated: int = Field(..., ge=0)
    avg_rouge_1: float = Field(..., ge=0.0, le=1.0)
    avg_rouge_2: float = Field(..., ge=0.0, le=1.0)
    avg_rouge_l: float = Field(..., ge=0.0, le=1.0)
    avg_semantic_similarity: float = Field(..., ge=0.0, le=1.0)
    avg_bertscore_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    avg_factual_consistency: float = Field(..., ge=0.0, le=1.0)
    avg_information_coverage: float = Field(..., ge=0.0, le=1.0)
    avg_processing_time_ms: float = Field(..., ge=0.0)


class ErrorAnalysisCase(BaseModel):
    """A concrete diagnostic finding from comparing generated summaries against ground truth."""

    paper_id: str
    model_name: str
    category: str
    severity: str
    description: str
    example_excerpt: str | None = None


class ErrorAnalysisReport(BaseModel):
    """Structured breakdown of failure modes, strengths, and length sensitivity."""

    total_cases_flagged: int = Field(..., ge=0)
    category_counts: dict[str, int] = Field(default_factory=dict)
    length_bucket_rouge1: dict[str, dict[str, float]] = Field(default_factory=dict)
    cases: list[ErrorAnalysisCase] = Field(default_factory=list)


class ExperimentRunResult(BaseModel):
    """Full reproducible output of a benchmark evaluation experiment."""

    experiment_id: str
    dataset_name: str
    papers_count: int = Field(..., ge=0)
    detail_level: str
    model_aggregates: list[ModelAggregateMetrics] = Field(default_factory=list)
    per_paper_results: list[SummaryEvaluationResult] = Field(default_factory=list)
    error_analysis: ErrorAnalysisReport
