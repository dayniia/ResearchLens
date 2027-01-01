"""Request and response schemas for persisted papers, processing, and evaluation APIs."""

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field

from app.schemas.document import LocationType, OCRStatus, PageContent, SourceType, SupportedFormat
from app.schemas.extraction import EvidenceReference, EvidenceReport
from app.schemas.preprocessing import DetectedSection
from app.schemas.summary import (
    AbstractiveSummaryResult,
    DetailLevel,
    ExtractiveComparisonResult,
)
from app.services.abstractive_summarizer import DEFAULT_ABSTRACTIVE_MODEL


PaperStatus = Literal["uploaded", "processing", "completed", "failed"]


class PaperListItem(BaseModel):
    """Lightweight summary item for dashboard and paper history lists."""

    paper_id: str
    filename: str
    title: str | None = None
    file_format: SupportedFormat
    file_size_bytes: int
    source_type: SourceType
    source_url: str | None = None
    total_pages: int
    total_characters: int
    ocr_status: OCRStatus
    status: PaperStatus
    created_at: datetime
    updated_at: datetime


class PaperDetailResponse(BaseModel):
    """Full paper record including extracted pages and detected sections."""

    paper_id: str
    filename: str
    title: str | None = None
    file_format: SupportedFormat
    file_size_bytes: int
    source_type: SourceType
    source_url: str | None = None
    location_type: LocationType
    total_pages: int
    extracted_pages_count: int
    empty_pages: list[int] = Field(default_factory=list)
    total_characters: int
    has_low_text: bool
    ocr_status: OCRStatus
    warning: str | None = None
    status: PaperStatus
    error_message: str | None = None
    pages: list[PageContent] = Field(default_factory=list)
    sections: list[DetectedSection] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class ProcessPaperRequest(BaseModel):
    """Options controlling paper analysis and summarization."""

    detail_level: DetailLevel = "standard"
    include_abstractive: bool = False
    abstractive_model: str = DEFAULT_ABSTRACTIVE_MODEL
    run_in_background: bool = False


class ProcessPaperResponse(BaseModel):
    """Status response returned by the paper processing endpoint."""

    paper_id: str
    status: PaperStatus
    detail_level: DetailLevel
    sections_count: int = 0
    chunks_count: int = 0
    abstractive_included: bool = False
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None


class PaperSummaryResponse(BaseModel):
    """Combined extractive and optional abstractive summaries for a processed paper."""

    paper_id: str
    detail_level: DetailLevel
    extractive: ExtractiveComparisonResult
    abstractive: AbstractiveSummaryResult | None = None
    warnings: list[str] = Field(default_factory=list)


class PaperEvidenceResponse(BaseModel):
    """Evidence references for extracted fields and summary claim verification."""

    paper_id: str
    extraction_evidence: list[EvidenceReference] = Field(default_factory=list)
    summary_verification: dict[str, EvidenceReport] = Field(default_factory=dict)


class RunExperimentRequest(BaseModel):
    """Parameters for triggering an evaluation experiment run."""

    detail_level: DetailLevel = "standard"
    include_abstractive: bool = False
    abstractive_model: str = DEFAULT_ABSTRACTIVE_MODEL


class ImportUrlRequest(BaseModel):
    """Request payload for importing an academic paper from an arXiv or document URL."""

    url: str = Field(..., min_length=5, description="arXiv URL, arxiv:<id>, or direct paper URL.")
    prefer_source: bool = Field(
        default=True,
        description="For arXiv papers, prefer retrieving LaTeX (.tex) source before falling back to PDF.",
    )
