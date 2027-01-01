"""Upload and URL-import endpoints for ingesting academic papers (PDF, DOCX, TXT, MD, TEX)."""

import json
from pathlib import Path
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database.session import get_db
from app.models.paper import PaperRecord
from app.schemas.api import ImportUrlRequest
from app.schemas.document import DocumentExtractionResult, PaperUploadResponse, SourceType
from app.services.document_processor import extract_document, get_supported_format
from app.services.exceptions import DocumentExtractionError, DocumentValidationError
from app.services.url_fetcher import fetch_document_from_url


router = APIRouter(prefix="/api/papers", tags=["papers"])

_CHUNK_SIZE = 1024 * 1024  # 1 MB


async def _save_upload_with_limit(upload: UploadFile, destination: Path, max_bytes: int) -> int:
    """Stream an uploaded file to disk while enforcing empty-file and max-size checks."""
    total_bytes = 0
    with destination.open("wb") as out_file:
        while chunk := await upload.read(_CHUNK_SIZE):
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise DocumentValidationError(
                    f"File size exceeds the {max_bytes / (1024 * 1024):.1f} MB limit."
                )
            out_file.write(chunk)

    if total_bytes == 0:
        raise DocumentValidationError("Uploaded file is empty.")

    return total_bytes


def _persist_extracted_paper(
    db: Session,
    paper_id: str,
    original_name: str,
    file_size: int,
    saved_path: Path,
    extraction: DocumentExtractionResult,
    source_type: SourceType = "upload",
    source_url: str | None = None,
) -> PaperUploadResponse:
    """Persist extracted paper metadata/pages in SQLite and build PaperUploadResponse."""
    record = PaperRecord(
        id=paper_id,
        filename=original_name,
        title=Path(original_name).stem,
        file_format=extraction.file_format,
        file_size_bytes=file_size,
        storage_path=str(saved_path),
        source_type=source_type,
        source_url=source_url,
        location_type=extraction.location_type,
        total_pages=extraction.total_pages,
        extracted_pages_count=extraction.extracted_pages_count,
        empty_pages_json=json.dumps(extraction.empty_pages),
        total_characters=extraction.total_characters,
        has_low_text=extraction.has_low_text,
        ocr_status=extraction.ocr_status,
        warning=extraction.warning,
        status="uploaded",
        pages_json=json.dumps([p.model_dump() for p in extraction.pages]),
    )
    db.add(record)
    db.commit()

    return PaperUploadResponse(
        paper_id=paper_id,
        filename=original_name,
        file_format=extraction.file_format,
        file_size_bytes=file_size,
        source_type=source_type,
        source_url=source_url,
        location_type=extraction.location_type,
        total_pages=extraction.total_pages,
        extracted_pages_count=extraction.extracted_pages_count,
        empty_pages=extraction.empty_pages,
        total_characters=extraction.total_characters,
        has_low_text=extraction.has_low_text,
        ocr_status=extraction.ocr_status,
        warning=extraction.warning,
        pages=extraction.pages,
    )


@router.post(
    "/upload",
    response_model=PaperUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and extract text from an academic paper",
)
async def upload_paper(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> PaperUploadResponse:
    """Validate an uploaded document, store it, persist metadata, and extract text."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a filename.",
        )

    original_name = Path(file.filename).name
    try:
        file_format = get_supported_format(original_name)
    except DocumentValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    paper_id = str(uuid.uuid4())
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = settings.upload_dir / f"{paper_id}.{file_format}"

    try:
        file_size = await _save_upload_with_limit(
            file, saved_path, max_bytes=settings.max_file_size_bytes
        )
        extraction = extract_document(saved_path)
    except DocumentValidationError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DocumentExtractionError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    finally:
        await file.close()

    return _persist_extracted_paper(
        db=db,
        paper_id=paper_id,
        original_name=original_name,
        file_size=file_size,
        saved_path=saved_path,
        extraction=extraction,
    )


@router.post(
    "/import-url",
    response_model=PaperUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Retrieve and extract an academic paper from an arXiv or document URL",
)
def import_paper_from_url(
    payload: ImportUrlRequest,
    db: Session = Depends(get_db),
) -> PaperUploadResponse:
    """Fetch a paper's source document (e.g., arXiv LaTeX or PDF) and extract its text."""
    paper_id = str(uuid.uuid4())
    saved_path: Path | None = None

    try:
        fetched = fetch_document_from_url(
            url=payload.url,
            paper_id=paper_id,
            prefer_source=payload.prefer_source,
        )
        saved_path = fetched.saved_path
        extraction = extract_document(saved_path)
    except DocumentValidationError as exc:
        if saved_path is not None:
            saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DocumentExtractionError as exc:
        if saved_path is not None:
            saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    return _persist_extracted_paper(
        db=db,
        paper_id=paper_id,
        original_name=fetched.original_filename,
        file_size=fetched.file_size_bytes,
        saved_path=fetched.saved_path,
        extraction=extraction,
        source_type=fetched.source_type,
        source_url=fetched.source_url,
    )
