"""Pydantic schemas for text preprocessing, section detection, and chunking."""

from pydantic import BaseModel, Field

from app.schemas.document import LocationType, PageContent, SupportedFormat


class DetectedSection(BaseModel):
    """An identified academic paper section with page-level provenance."""

    section_id: int = Field(..., ge=1)
    canonical_name: str = Field(..., description="Normalized section label (e.g., 'methodology').")
    heading: str = Field(..., description="Original or cleaned heading text.")
    start_page: int = Field(..., ge=1)
    end_page: int = Field(..., ge=1)
    pages: list[int] = Field(default_factory=list)
    page_segments: list[PageContent] = Field(default_factory=list)
    text: str
    word_count: int = Field(..., ge=0)


class TextChunk(BaseModel):
    """A size-bounded, sentence-aligned chunk retaining section and page references."""

    chunk_id: int = Field(..., ge=1)
    section_name: str
    section_heading: str
    page_numbers: list[int] = Field(default_factory=list)
    primary_page: int = Field(..., ge=1)
    word_count: int = Field(..., ge=0)
    char_count: int = Field(..., ge=0)
    text: str


class PreprocessedDocument(BaseModel):
    """Complete Phase 2 output combining cleaned pages, detected sections, and chunks."""

    file_format: SupportedFormat
    location_type: LocationType
    cleaned_pages: list[PageContent] = Field(default_factory=list)
    sections: list[DetectedSection] = Field(default_factory=list)
    chunks: list[TextChunk] = Field(default_factory=list)
    total_words: int = Field(..., ge=0)
