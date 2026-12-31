"""PDF text extraction using PyMuPDF (fitz) with future-ready OCR hooks."""

from pathlib import Path
from typing import Protocol

import fitz  # PyMuPDF

from app.config import settings
from app.schemas.document import DocumentExtractionResult, PageContent
from app.services.exceptions import DocumentExtractionError, DocumentValidationError


class OCRProvider(Protocol):
    """Interface for optional OCR engines (e.g., Tesseract or PaddleOCR) in future phases."""

    def extract_page_text(self, page: fitz.Page) -> str:
        """Run OCR on a single PyMuPDF page and return extracted text."""
        ...


def validate_pdf_header(file_path: Path) -> None:
    """Verify that the file starts with a valid PDF signature (%PDF-)."""
    with file_path.open("rb") as handle:
        header = handle.read(1024)

    if b"%PDF-" not in header:
        raise DocumentValidationError("File does not have a valid PDF header.")


def _normalize_page_text(raw_text: str) -> str:
    """Normalize line endings and strip trailing whitespace per line."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def extract_pdf_pages(
    file_path: Path,
    min_extractable_chars: int | None = None,
    ocr_provider: OCRProvider | None = None,
) -> DocumentExtractionResult:
    """Extract text page-by-page from a PDF while preserving 1-based page numbers.

    Empty pages are recorded in ``empty_pages`` rather than silently lost, and
    documents with little or no extractable text are flagged so future OCR
    pipelines can process them.
    """
    validate_pdf_header(file_path)
    threshold = (
        settings.min_extractable_chars
        if min_extractable_chars is None
        else min_extractable_chars
    )

    pages: list[PageContent] = []
    empty_pages: list[int] = []
    ocr_used = False

    try:
        # Open from memory stream so corrupted PDFs never leave an OS file lock on Windows.
        pdf_bytes = file_path.read_bytes()
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            if doc.is_encrypted:
                raise DocumentExtractionError(
                    "PDF is encrypted or password-protected and cannot be read."
                )

            total_pages = len(doc)
            if total_pages == 0:
                raise DocumentExtractionError("PDF contains zero pages.")

            for page_num, page in enumerate(doc, start=1):
                text = _normalize_page_text(page.get_text("text") or "")

                # Future OCR extension point: only invoke OCR when a page has no embedded text.
                if not text and ocr_provider is not None:
                    text = _normalize_page_text(ocr_provider.extract_page_text(page) or "")
                    if text:
                        ocr_used = True

                if text:
                    pages.append(PageContent(page=page_num, text=text))
                else:
                    empty_pages.append(page_num)

    except DocumentExtractionError:
        raise
    except (fitz.FileDataError, RuntimeError, ValueError) as exc:
        raise DocumentExtractionError(f"Failed to parse PDF document: {exc}") from exc

    total_characters = sum(len(item.text) for item in pages)
    has_low_text = total_characters < threshold

    if ocr_used:
        ocr_status = "completed"
        warning = None
    elif has_low_text:
        ocr_status = "recommended"
        warning = (
            "PDF contains little or no extractable text. "
            "It may be a scanned document requiring OCR."
        )
    else:
        ocr_status = "not_needed"
        warning = None

    return DocumentExtractionResult(
        file_format="pdf",
        location_type="page",
        total_pages=total_pages,
        extracted_pages_count=len(pages),
        empty_pages=empty_pages,
        total_characters=total_characters,
        has_low_text=has_low_text,
        ocr_status=ocr_status,
        warning=warning,
        pages=pages,
    )
