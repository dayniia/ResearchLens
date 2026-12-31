"""Pydantic schemas for extractive summarization and side-by-side comparison."""

from typing import Literal
from pydantic import BaseModel, Field


ExtractiveMethod = Literal["frequency", "tfidf", "textrank"]
DetailLevel = Literal["brief", "standard", "detailed"]


class ExtractedSummarySentence(BaseModel):
    """A selected sentence with its score and exact provenance in the source paper."""

    sentence_index: int = Field(..., ge=0, description="0-based position among candidate sentences.")
    page: int = Field(..., ge=1, description="1-based page or segment number in the paper.")
    section_name: str
    section_heading: str
    score: float = Field(..., ge=0.0)
    text: str


class ExtractiveSummaryResult(BaseModel):
    """Output produced by a single extractive summarization algorithm."""

    method: ExtractiveMethod
    detail_level: DetailLevel
    total_candidate_sentences: int = Field(..., ge=0)
    selected_count: int = Field(..., ge=0)
    summary_text: str
    sentences: list[ExtractedSummarySentence] = Field(default_factory=list)
    processing_time_ms: float = Field(..., ge=0.0)


class ExtractiveComparisonResult(BaseModel):
    """Side-by-side comparison of Frequency, TF-IDF, and TextRank extractive summaries."""

    detail_level: DetailLevel
    total_candidate_sentences: int = Field(..., ge=0)
    results: dict[ExtractiveMethod, ExtractiveSummaryResult]


class AbstractiveChunkSummary(BaseModel):
    """Abstractive summary generated for a single section-aware chunk with page provenance."""

    chunk_id: int = Field(..., ge=1)
    section_name: str
    section_heading: str
    page_numbers: list[int] = Field(default_factory=list)
    primary_page: int = Field(..., ge=1)
    input_token_count: int = Field(..., ge=0)
    summary_text: str


class AbstractiveSummaryResult(BaseModel):
    """Output produced by a pretrained Hugging Face abstractive summarization model."""

    model_name: str
    detail_level: DetailLevel
    chunks_processed: int = Field(..., ge=0)
    summary_text: str
    chunk_summaries: list[AbstractiveChunkSummary] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    processing_time_ms: float = Field(..., ge=0.0)


class SideBySideSummaryComparison(BaseModel):
    """Unified comparison pairing extractive baselines with an abstractive summary."""

    detail_level: DetailLevel
    extractive: ExtractiveComparisonResult
    abstractive: AbstractiveSummaryResult

