"""Pydantic schemas for structured research extraction and evidence-backed verification."""

from typing import Literal
from pydantic import BaseModel, Field


EvidenceType = Literal["direct_quote", "interpretation", "none"]
VerificationStatus = Literal[
    "verified",
    "partially_verified",
    "unverified",
    "not_identified",
]


class EvidenceReference(BaseModel):
    """Links an extracted claim or summary statement back to its source passage."""

    claim_text: str
    evidence_type: EvidenceType
    verification_status: VerificationStatus
    flagged: bool = False
    similarity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    page: int | None = Field(default=None, ge=1)
    section_name: str | None = None
    section_heading: str | None = None
    supporting_passage: str | None = None


class ExtractedField(BaseModel):
    """A single structured research field with provenance and verification status."""

    field_name: str
    identified: bool
    value: str
    items: list[str] = Field(default_factory=list)
    page: int | None = Field(default=None, ge=1)
    section_name: str | None = None
    supporting_passage: str | None = None
    evidence_type: EvidenceType = "none"
    verification_status: VerificationStatus = "not_identified"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    flagged: bool = False


class StructuredPaperExtraction(BaseModel):
    """All 12 structured academic information fields backed by source evidence."""

    title: ExtractedField
    research_problem: ExtractedField
    objectives: ExtractedField
    research_questions: ExtractedField
    methodology: ExtractedField
    datasets: ExtractedField
    models: ExtractedField
    main_findings: ExtractedField
    contributions: ExtractedField
    limitations: ExtractedField
    future_work: ExtractedField
    keywords: ExtractedField
    evidence_items: list[EvidenceReference] = Field(default_factory=list)


class EvidenceReport(BaseModel):
    """Verification report checking whether claims in a summary are supported by the paper."""

    total_claims: int = Field(..., ge=0)
    verified_count: int = Field(..., ge=0)
    partially_verified_count: int = Field(..., ge=0)
    unverified_count: int = Field(..., ge=0)
    support_ratio: float = Field(..., ge=0.0, le=1.0)
    references: list[EvidenceReference] = Field(default_factory=list)
