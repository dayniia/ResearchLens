"""Unified multi-format document extraction for PDF, DOCX, TXT, MD, and TEX."""

from pathlib import Path
import re
import zipfile

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.config import settings
from app.schemas.document import DocumentExtractionResult, PageContent, SupportedFormat
from app.services.exceptions import DocumentExtractionError, DocumentValidationError
from app.services.pdf_processor import extract_pdf_pages


_TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
_TEX_COMMENT_PATTERN = re.compile(r"(?<!\\)((?:\\\\)*)%.*$")


def get_supported_format(filename: str) -> SupportedFormat:
    """Validate and return the normalized format identifier for a filename."""
    suffix = Path(filename).suffix.lower()
    if suffix not in settings.allowed_extensions:
        allowed = ", ".join(ext.lstrip(".").upper() for ext in settings.allowed_extensions)
        raise DocumentValidationError(
            f"Unsupported file type '{suffix or 'unknown'}'. Supported formats: {allowed}."
        )
    return suffix.lstrip(".")  # type: ignore[return-value]


def validate_file_basics(file_path: Path, max_size_bytes: int | None = None) -> SupportedFormat:
    """Validate file existence, non-emptiness, size limit, and extension."""
    if not file_path.exists() or not file_path.is_file():
        raise DocumentValidationError("Document file does not exist.")

    file_size = file_path.stat().st_size
    if file_size == 0:
        raise DocumentValidationError("Uploaded file is empty.")

    limit = settings.max_file_size_bytes if max_size_bytes is None else max_size_bytes
    if file_size > limit:
        max_mb = limit / (1024 * 1024)
        raise DocumentValidationError(
            f"File size ({file_size} bytes) exceeds the {max_mb:.1f} MB limit."
        )

    return get_supported_format(file_path.name)


def _finalize_text_segments(
    raw_segments: list[str],
    file_format: SupportedFormat,
    min_extractable_chars: int | None = None,
) -> DocumentExtractionResult:
    """Build a uniform DocumentExtractionResult for segment-based text formats."""
    threshold = (
        settings.min_extractable_chars
        if min_extractable_chars is None
        else min_extractable_chars
    )

    pages: list[PageContent] = []
    empty_pages: list[int] = []

    for index, segment in enumerate(raw_segments, start=1):
        cleaned = segment.strip()
        if cleaned:
            pages.append(PageContent(page=index, text=cleaned))
        else:
            empty_pages.append(index)

    total_characters = sum(len(item.text) for item in pages)
    has_low_text = total_characters < threshold
    warning = (
        f"{file_format.upper()} document contains little or no extractable text."
        if has_low_text
        else None
    )

    return DocumentExtractionResult(
        file_format=file_format,
        location_type="segment",
        total_pages=len(raw_segments),
        extracted_pages_count=len(pages),
        empty_pages=empty_pages,
        total_characters=total_characters,
        has_low_text=has_low_text,
        ocr_status="not_applicable",
        warning=warning,
        pages=pages,
    )


def _read_plain_text(file_path: Path) -> str:
    """Read and decode a text-based file (.txt, .md, .tex), rejecting binary files."""
    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes:
        raise DocumentValidationError("File appears to be binary rather than plain text.")

    for encoding in _TEXT_ENCODINGS:
        try:
            text = raw_bytes.decode(encoding)
            return text.replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue

    raise DocumentValidationError("Unable to decode text file using supported encodings.")


def _strip_tex_comments(tex_content: str) -> str:
    """Remove unescaped LaTeX comments (%) while keeping commands and structure intact."""
    cleaned_lines = [
        _TEX_COMMENT_PATTERN.sub(r"\1", line).rstrip()
        for line in tex_content.split("\n")
    ]
    return "\n".join(cleaned_lines)


def _extract_text_format(
    file_path: Path,
    file_format: SupportedFormat,
    min_extractable_chars: int | None = None,
) -> DocumentExtractionResult:
    """Extract text from TXT, MD, or TEX files, splitting on form-feeds if present."""
    text = _read_plain_text(file_path)
    if file_format == "tex":
        text = _strip_tex_comments(text)

    segments = text.split("\f") if "\f" in text else [text]
    return _finalize_text_segments(segments, file_format, min_extractable_chars)


def _paragraph_has_page_break(paragraph: Paragraph) -> bool:
    """Check whether a DOCX paragraph XML element contains an explicit page break."""
    for br in paragraph._element.xpath(".//w:br"):
        if br.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type") == "page":
            return True
    return False


def _extract_table_lines(table: Table) -> list[str]:
    """Extract readable tab-separated rows from a DOCX table."""
    rows: list[str] = []
    for row in table.rows:
        cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return rows


def _extract_docx(
    file_path: Path,
    min_extractable_chars: int | None = None,
) -> DocumentExtractionResult:
    """Extract paragraphs and tables in document order from a DOCX file."""
    if not zipfile.is_zipfile(file_path):
        raise DocumentValidationError("File does not have a valid DOCX archive structure.")

    try:
        doc = DocxDocument(file_path)
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to parse DOCX document: {exc}") from exc

    segments: list[list[str]] = [[]]

    for child in doc.element.body.iterchildren():
        tag = child.tag
        if tag.endswith("}p"):
            paragraph = Paragraph(child, doc)
            text = paragraph.text.strip()
            if text:
                segments[-1].append(text)
            if _paragraph_has_page_break(paragraph):
                segments.append([])
        elif tag.endswith("}tbl"):
            table = Table(child, doc)
            table_lines = _extract_table_lines(table)
            if table_lines:
                segments[-1].extend(table_lines)

    # Avoid an extra trailing empty segment when a document ends with a page break.
    if len(segments) > 1 and not segments[-1]:
        segments.pop()

    raw_segments = ["\n".join(block) for block in segments]
    return _finalize_text_segments(raw_segments, "docx", min_extractable_chars)


def extract_document(
    file_path: Path,
    max_size_bytes: int | None = None,
    min_extractable_chars: int | None = None,
) -> DocumentExtractionResult:
    """Validate and extract text from a PDF, DOCX, TXT, MD, or TEX document."""
    file_format = validate_file_basics(file_path, max_size_bytes=max_size_bytes)

    if file_format == "pdf":
        return extract_pdf_pages(file_path, min_extractable_chars=min_extractable_chars)
    if file_format == "docx":
        return _extract_docx(file_path, min_extractable_chars=min_extractable_chars)
    return _extract_text_format(
        file_path,
        file_format=file_format,
        min_extractable_chars=min_extractable_chars,
    )
