"""Pydantic schemas for document extraction and paper upload responses."""

from typing import Literal
from pydantic import BaseModel, Field


SupportedFormat = Literal["pdf", "docx", "txt", "md", "tex"]
LocationType = Literal["page", "segment"]
SourceType = Literal["upload", "arxiv_url", "url"]
OCRStatus = Literal["not_needed", "recommended", "completed", "not_applicable"]


class PageContent(BaseModel):
    """Extracted text for a single PDF page or logical document segment."""

    page: int = Field(..., ge=1, description="1-based page number (PDF) or logical segment index.")
    text: str = Field(..., description="Extracted plain text content for this page or segment.")


class DocumentExtractionResult(BaseModel):
    """Unified extraction result produced across all supported document formats."""

    file_format: SupportedFormat
    location_type: LocationType
    total_pages: int = Field(..., ge=0)
    extracted_pages_count: int = Field(..., ge=0)
    empty_pages: list[int] = Field(default_factory=list)
    total_characters: int = Field(..., ge=0)
    has_low_text: bool = False
    ocr_status: OCRStatus = "not_needed"
    warning: str | None = None
    pages: list[PageContent] = Field(default_factory=list)


class PaperUploadResponse(BaseModel):
    """API response returned after uploading and extracting an academic document."""

    paper_id: str
    filename: str
    file_format: SupportedFormat
    file_size_bytes: int = Field(..., gt=0)
    source_type: SourceType = "upload"
    source_url: str | None = None
    location_type: LocationType
    total_pages: int = Field(..., ge=0)
    extracted_pages_count: int = Field(..., ge=0)
    empty_pages: list[int] = Field(default_factory=list)
    total_characters: int = Field(..., ge=0)
    has_low_text: bool
    ocr_status: OCRStatus
    warning: str | None = None
    pages: list[PageContent]
