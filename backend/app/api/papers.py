"""REST endpoints for listing, inspecting, processing, and deleting academic papers."""

import json
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException, Response, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models.paper import PaperRecord
from app.schemas.api import (
    PaperDetailResponse,
    PaperEvidenceResponse,
    PaperListItem,
    ProcessPaperRequest,
    ProcessPaperResponse,
)
from app.schemas.document import PageContent
from app.schemas.extraction import EvidenceReference, EvidenceReport, StructuredPaperExtraction
from app.schemas.preprocessing import PreprocessedDocument
from app.services.paper_pipeline import (
    process_paper_record,
    run_paper_processing_background,
)


router = APIRouter(prefix="/api/papers", tags=["papers"])

_MEDIA_TYPES: dict[str, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "tex": "text/plain; charset=utf-8",
}


def get_paper_or_404(paper_id: str, db: Session) -> PaperRecord:
    """Fetch a PaperRecord by ID or raise HTTP 404."""
    record = db.get(PaperRecord, paper_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper '{paper_id}' was not found.",
        )
    return record


@router.get("", response_model=list[PaperListItem], summary="List uploaded academic papers")
def list_papers(db: Session = Depends(get_db)) -> list[PaperListItem]:
    """Return all uploaded papers ordered from newest to oldest."""
    records = db.scalars(select(PaperRecord).order_by(PaperRecord.created_at.desc())).all()
    return [
        PaperListItem(
            paper_id=r.id,
            filename=r.filename,
            title=r.title,
            file_format=r.file_format,  # type: ignore[arg-type]
            file_size_bytes=r.file_size_bytes,
            source_type=r.source_type,  # type: ignore[arg-type]
            source_url=r.source_url,
            total_pages=r.total_pages,
            total_characters=r.total_characters,
            ocr_status=r.ocr_status,  # type: ignore[arg-type]
            status=r.status,  # type: ignore[arg-type]
            created_at=r.created_at,
            updated_at=r.updated_at,
        )
        for r in records
    ]


@router.get("/{paper_id}", response_model=PaperDetailResponse, summary="Get paper details")
def get_paper_detail(paper_id: str, db: Session = Depends(get_db)) -> PaperDetailResponse:
    """Return metadata, extracted pages, and detected sections for a paper."""
    record = get_paper_or_404(paper_id, db)
    pages = [PageContent(**item) for item in json.loads(record.pages_json)]
    empty_pages = json.loads(record.empty_pages_json)

    sections = []
    if record.preprocessed_json:
        preprocessed = PreprocessedDocument.model_validate_json(record.preprocessed_json)
        sections = preprocessed.sections

    return PaperDetailResponse(
        paper_id=record.id,
        filename=record.filename,
        title=record.title,
        file_format=record.file_format,  # type: ignore[arg-type]
        file_size_bytes=record.file_size_bytes,
        source_type=record.source_type,  # type: ignore[arg-type]
        source_url=record.source_url,
        location_type=record.location_type,  # type: ignore[arg-type]
        total_pages=record.total_pages,
        extracted_pages_count=record.extracted_pages_count,
        empty_pages=empty_pages,
        total_characters=record.total_characters,
        has_low_text=record.has_low_text,
        ocr_status=record.ocr_status,  # type: ignore[arg-type]
        warning=record.warning,
        status=record.status,  # type: ignore[arg-type]
        error_message=record.error_message,
        pages=pages,
        sections=sections,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@router.get("/{paper_id}/file", summary="Serve original uploaded paper file")
def download_paper_file(paper_id: str, db: Session = Depends(get_db)) -> FileResponse:
    """Serve the stored paper file (e.g., for inline PDF preview)."""
    record = get_paper_or_404(paper_id, db)
    file_path = Path(record.storage_path)
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored document file could not be found on disk.",
        )

    media_type = _MEDIA_TYPES.get(record.file_format, "application/octet-stream")
    return FileResponse(
        path=file_path,
        media_type=media_type,
        headers={"Content-Disposition": f'inline; filename="{record.filename}"'},
    )


@router.delete(
    "/{paper_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a paper and its stored file",
)
def delete_paper(paper_id: str, db: Session = Depends(get_db)) -> Response:
    """Delete a paper record from SQLite and remove its uploaded file."""
    record = get_paper_or_404(paper_id, db)
    Path(record.storage_path).unlink(missing_ok=True)
    db.delete(record)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{paper_id}/process",
    response_model=ProcessPaperResponse,
    summary="Run preprocessing, summarization, extraction, and evidence tracking",
)
def process_paper(
    paper_id: str,
    background_tasks: BackgroundTasks,
    response: Response,
    options: ProcessPaperRequest = Body(default_factory=ProcessPaperRequest),
    db: Session = Depends(get_db),
) -> ProcessPaperResponse:
    """Process a paper synchronously or schedule background processing."""
    record = get_paper_or_404(paper_id, db)

    if options.run_in_background:
        record.status = "processing"
        record.error_message = None
        db.commit()
        background_tasks.add_task(
            run_paper_processing_background,
            paper_id,
            options.detail_level,
            options.include_abstractive,
            options.abstractive_model,
        )
        response.status_code = status.HTTP_202_ACCEPTED
        return ProcessPaperResponse(
            paper_id=record.id,
            status="processing",
            detail_level=options.detail_level,
        )

    return process_paper_record(
        record,
        db,
        detail_level=options.detail_level,
        include_abstractive=options.include_abstractive,
        abstractive_model=options.abstractive_model,
    )


@router.get(
    "/{paper_id}/extraction",
    response_model=StructuredPaperExtraction,
    summary="Retrieve structured research information extraction",
)
def get_paper_extraction(
    paper_id: str,
    db: Session = Depends(get_db),
) -> StructuredPaperExtraction:
    """Return the 12 structured research fields for a processed paper."""
    record = get_paper_or_404(paper_id, db)
    if not record.extraction_json:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Paper has not been processed yet. Call POST /api/papers/{id}/process first.",
        )
    return StructuredPaperExtraction.model_validate_json(record.extraction_json)


@router.get(
    "/{paper_id}/evidence",
    response_model=PaperEvidenceResponse,
    summary="Retrieve evidence references and claim verification reports",
)
def get_paper_evidence(
    paper_id: str,
    db: Session = Depends(get_db),
) -> PaperEvidenceResponse:
    """Return supporting source passages and claim verification details."""
    record = get_paper_or_404(paper_id, db)
    if not record.evidence_json:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Paper has not been processed yet. Call POST /api/papers/{id}/process first.",
        )
    payload = json.loads(record.evidence_json)
    return PaperEvidenceResponse(
        paper_id=record.id,
        extraction_evidence=[
            EvidenceReference(**item) for item in payload.get("extraction_evidence", [])
        ],
        summary_verification={
            key: EvidenceReport(**report)
            for key, report in payload.get("summary_verification", {}).items()
        },
    )
