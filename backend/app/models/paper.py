"""SQLAlchemy ORM models for persisted academic papers and evaluation experiments."""

from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.session import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PaperRecord(Base):
    """Persisted uploaded academic paper, extracted text, summaries, and evidence."""

    __tablename__ = "papers"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str | None] = mapped_column(String(500), nullable=True)
    file_format: Mapped[str] = mapped_column(String(16), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), default="upload", nullable=False)
    source_url: Mapped[str | None] = mapped_column(String(512), nullable=True)

    location_type: Mapped[str] = mapped_column(String(16), nullable=False)
    total_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    extracted_pages_count: Mapped[int] = mapped_column(Integer, nullable=False)
    empty_pages_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    total_characters: Mapped[int] = mapped_column(Integer, nullable=False)
    has_low_text: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    ocr_status: Mapped[str] = mapped_column(String(32), nullable=False)
    warning: Mapped[str | None] = mapped_column(Text, nullable=True)

    status: Mapped[str] = mapped_column(String(32), default="uploaded", nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    pages_json: Mapped[str] = mapped_column(Text, nullable=False)
    preprocessed_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    summaries_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    extraction_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        nullable=False,
    )


class ExperimentRecord(Base):
    """Persisted summarization experiment run."""

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    papers_count: Mapped[int] = mapped_column(Integer, nullable=False)
    detail_level: Mapped[str] = mapped_column(String(32), nullable=False)
    result_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
