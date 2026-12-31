"""Unit tests for PDF and multi-format document extraction services."""

from pathlib import Path
import fitz
import pytest

from app.services.document_processor import extract_document
from app.services.exceptions import DocumentExtractionError, DocumentValidationError
from app.services.pdf_processor import extract_pdf_pages


class _StubOCRProvider:
    """Minimal OCR stub verifying the future OCR integration hook."""

    def extract_page_text(self, page: fitz.Page) -> str:
        return f"OCR extracted text from page {page.number + 1} with sufficient length."


def test_extract_pdf_preserves_page_numbers_and_tracks_empty_pages(
    sample_pdf_with_blank_page: Path,
) -> None:
    result = extract_document(sample_pdf_with_blank_page)

    assert result.file_format == "pdf"
    assert result.location_type == "page"
    assert result.total_pages == 3
    assert result.extracted_pages_count == 2
    assert result.empty_pages == [2]
    assert result.has_low_text is False
    assert result.ocr_status == "not_needed"
    assert [p.page for p in result.pages] == [1, 3]
    assert "Abstract:" in result.pages[0].text
    assert "1. Introduction" in result.pages[1].text


def test_extract_pdf_detects_low_text_and_recommends_ocr(sample_scanned_pdf: Path) -> None:
    result = extract_document(sample_scanned_pdf)

    assert result.total_pages == 1
    assert result.extracted_pages_count == 0
    assert result.empty_pages == [1]
    assert result.has_low_text is True
    assert result.ocr_status == "recommended"
    assert result.warning is not None
    assert "OCR" in result.warning


def test_extract_pdf_invokes_optional_ocr_provider(sample_scanned_pdf: Path) -> None:
    result = extract_pdf_pages(sample_scanned_pdf, ocr_provider=_StubOCRProvider())

    assert result.ocr_status == "completed"
    assert result.has_low_text is False
    assert result.extracted_pages_count == 1
    assert result.pages[0].page == 1
    assert "OCR extracted text" in result.pages[0].text


def test_extract_pdf_rejects_invalid_header(tmp_path: Path) -> None:
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_text("Not actually a PDF file", encoding="utf-8")

    with pytest.raises(DocumentValidationError, match="PDF header"):
        extract_document(fake_pdf)


def test_extract_pdf_rejects_corrupted_pdf(tmp_path: Path) -> None:
    corrupted = tmp_path / "corrupted.pdf"
    corrupted.write_bytes(b"%PDF-1.7\n%%corrupted binary payload")

    with pytest.raises(DocumentExtractionError, match="Failed to parse PDF"):
        extract_document(corrupted)


def test_extract_pdf_rejects_encrypted_pdf(tmp_path: Path) -> None:
    encrypted_pdf = tmp_path / "encrypted.pdf"
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Secret research text")
        doc.save(
            encrypted_pdf,
            encryption=fitz.PDF_ENCRYPT_AES_256,
            owner_pw="owner123",
            user_pw="user123",
        )

    with pytest.raises(DocumentExtractionError, match="encrypted"):
        extract_document(encrypted_pdf)


def test_extract_docx_paragraphs_tables_and_page_breaks(sample_docx: Path) -> None:
    result = extract_document(sample_docx)

    assert result.file_format == "docx"
    assert result.location_type == "segment"
    assert result.total_pages == 2
    assert result.extracted_pages_count == 2
    assert result.ocr_status == "not_applicable"
    assert "Title: Neural Extractive Summarization" in result.pages[0].text
    assert "TextRank | 0.41" in result.pages[0].text
    assert "2. Methodology" in result.pages[1].text


def test_extract_docx_rejects_non_zip_file(tmp_path: Path) -> None:
    fake_docx = tmp_path / "fake.docx"
    fake_docx.write_text("plain text disguised as docx", encoding="utf-8")

    with pytest.raises(DocumentValidationError, match="DOCX archive"):
        extract_document(fake_docx)


def test_extract_txt_and_md_documents(sample_txt: Path, sample_md: Path) -> None:
    txt_result = extract_document(sample_txt)
    md_result = extract_document(sample_md)

    assert txt_result.file_format == "txt"
    assert txt_result.location_type == "segment"
    assert txt_result.pages[0].page == 1
    assert "factual consistency" in txt_result.pages[0].text

    assert md_result.file_format == "md"
    assert "# Evidence-Backed Summarization" in md_result.pages[0].text


def test_extract_tex_strips_comments_but_keeps_escaped_percent_and_sections(
    sample_tex: Path,
) -> None:
    result = extract_document(sample_tex)

    extracted = result.pages[0].text
    assert result.file_format == "tex"
    assert "Draft comment" not in extracted
    assert "inline note" not in extracted
    assert "50\\%" in extracted
    assert "\\section{Introduction}" in extracted


def test_validation_rejects_empty_binary_oversized_and_unsupported(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_bytes(b"")
    with pytest.raises(DocumentValidationError, match="empty"):
        extract_document(empty_file)

    binary_txt = tmp_path / "binary.txt"
    binary_txt.write_bytes(b"abc\x00def")
    with pytest.raises(DocumentValidationError, match="binary"):
        extract_document(binary_txt)

    unsupported = tmp_path / "paper.html"
    unsupported.write_text("<html></html>", encoding="utf-8")
    with pytest.raises(DocumentValidationError, match="Unsupported file type"):
        extract_document(unsupported)

    large_txt = tmp_path / "large.txt"
    large_txt.write_text("A" * 200, encoding="utf-8")
    with pytest.raises(DocumentValidationError, match="exceeds"):
        extract_document(large_txt, max_size_bytes=100)
