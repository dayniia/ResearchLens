"""Orchestrates full NLP processing for a persisted paper record."""

import json
from sqlalchemy.orm import Session

from app.database import session as db_session
from app.schemas.api import PaperSummaryResponse, ProcessPaperResponse
from app.schemas.document import DocumentExtractionResult, PageContent
from app.schemas.extraction import EvidenceReport
from app.schemas.summary import AbstractiveSummaryResult, DetailLevel
from app.models.paper import PaperRecord
from app.services.abstractive_summarizer import DEFAULT_ABSTRACTIVE_MODEL, summarize_abstractive
from app.services.evidence_tracker import verify_summary_claims
from app.services.extractive_summarizer import compare_extractive_methods
from app.services.information_extractor import extract_research_information
from app.services.text_chunker import preprocess_document


def _build_extraction_from_record(record: PaperRecord) -> DocumentExtractionResult:
    """Reconstruct DocumentExtractionResult from a stored PaperRecord."""
    pages = [PageContent(**item) for item in json.loads(record.pages_json)]
    empty_pages = json.loads(record.empty_pages_json)
    return DocumentExtractionResult(
        file_format=record.file_format,  # type: ignore[arg-type]
        location_type=record.location_type,  # type: ignore[arg-type]
        total_pages=record.total_pages,
        extracted_pages_count=record.extracted_pages_count,
        empty_pages=empty_pages,
        total_characters=record.total_characters,
        has_low_text=record.has_low_text,
        ocr_status=record.ocr_status,  # type: ignore[arg-type]
        warning=record.warning,
        pages=pages,
    )


def process_paper_record(
    record: PaperRecord,
    db: Session,
    detail_level: DetailLevel = "standard",
    include_abstractive: bool = False,
    abstractive_model: str = DEFAULT_ABSTRACTIVE_MODEL,
) -> ProcessPaperResponse:
    """Run Phases 2-5 on a persisted paper and store results in SQLite."""
    record.status = "processing"
    record.error_message = None
    db.commit()

    warnings: list[str] = []

    try:
        extraction_result = _build_extraction_from_record(record)
        preprocessed = preprocess_document(extraction_result)
        extractive_comp = compare_extractive_methods(preprocessed, detail_level=detail_level)

        abstractive_result: AbstractiveSummaryResult | None = None
        if include_abstractive:
            try:
                abstractive_result = summarize_abstractive(
                    preprocessed,
                    model_name=abstractive_model,
                    detail_level=detail_level,
                )
                warnings.extend(abstractive_result.warnings)
            except Exception as exc:
                warnings.append(f"Abstractive summarization skipped: {exc}")

        structured_extraction = extract_research_information(preprocessed)

        summary_verification: dict[str, EvidenceReport] = {
            method: verify_summary_claims(res.summary_text, preprocessed)
            for method, res in extractive_comp.results.items()
            if res.summary_text
        }
        if abstractive_result is not None and abstractive_result.summary_text:
            summary_verification[abstractive_result.model_name] = verify_summary_claims(
                abstractive_result.summary_text,
                preprocessed,
            )

        summary_payload = PaperSummaryResponse(
            paper_id=record.id,
            detail_level=detail_level,
            extractive=extractive_comp,
            abstractive=abstractive_result,
            warnings=warnings,
        )

        evidence_payload = {
            "extraction_evidence": [item.model_dump() for item in structured_extraction.evidence_items],
            "summary_verification": {
                key: report.model_dump() for key, report in summary_verification.items()
            },
        }

        if structured_extraction.title.identified:
            record.title = structured_extraction.title.value

        record.preprocessed_json = preprocessed.model_dump_json()
        record.summaries_json = summary_payload.model_dump_json()
        record.extraction_json = structured_extraction.model_dump_json()
        record.evidence_json = json.dumps(evidence_payload)
        record.status = "completed"
        db.commit()

        return ProcessPaperResponse(
            paper_id=record.id,
            status="completed",
            detail_level=detail_level,
            sections_count=len(preprocessed.sections),
            chunks_count=len(preprocessed.chunks),
            abstractive_included=abstractive_result is not None,
            warnings=warnings,
        )
    except Exception as exc:
        record.status = "failed"
        record.error_message = str(exc)
        db.commit()
        raise


def run_paper_processing_background(
    paper_id: str,
    detail_level: DetailLevel = "standard",
    include_abstractive: bool = False,
    abstractive_model: str = DEFAULT_ABSTRACTIVE_MODEL,
) -> None:
    """Background task entry point opening an independent SQLAlchemy session."""
    db = db_session.SessionLocal()
    try:
        record = db.get(PaperRecord, paper_id)
        if record is None:
            return
        process_paper_record(
            record,
            db,
            detail_level=detail_level,
            include_abstractive=include_abstractive,
            abstractive_model=abstractive_model,
        )
    except Exception:
        # Failure status is persisted inside process_paper_record.
        pass
    finally:
        db.close()
