"""Upload endpoint for ingesting academic papers (PDF, DOCX, TXT, MD, TEX)."""

import json
from pathlib import Path
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database.session import get_db
from app.models.paper import PaperRecord
from app.schemas.document import PaperUploadResponse
from app.services.document_processor import extract_document, get_supported_format
from app.services.exceptions import DocumentExtractionError, DocumentValidationError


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

    record = PaperRecord(
        id=paper_id,
        filename=original_name,
        title=Path(original_name).stem,
        file_format=extraction.file_format,
        file_size_bytes=file_size,
        storage_path=str(saved_path),
        source_type="upload",
        source_url=None,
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
        source_type="upload",
        source_url=None,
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
