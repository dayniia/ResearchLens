"""Shared pytest fixtures for generating sample PDF, DOCX, TXT, MD, and TEX files."""

from pathlib import Path
from docx import Document as DocxDocument
from docx.enum.text import WD_BREAK
import fitz
import pytest

from app.config import settings
from app.database.session import configure_database


@pytest.fixture
def isolated_upload_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect upload_dir and SQLite database to a temporary directory for API tests."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "test_researchlens.db"
    monkeypatch.setattr(settings, "upload_dir", upload_dir)
    monkeypatch.setattr(settings, "database_url", f"sqlite:///{db_path.as_posix()}")
    configure_database(settings.database_url)
    return upload_dir


@pytest.fixture
def sample_pdf_with_blank_page(tmp_path: Path) -> Path:
    """Create a 3-page PDF where page 2 is intentionally blank."""
    pdf_path = tmp_path / "sample_paper.pdf"
    with fitz.open() as doc:
        page1 = doc.new_page()
        page1.insert_text(
            (72, 72),
            "Abstract: This research investigates evidence-backed academic paper summarization.",
        )

        doc.new_page()  # Page 2: intentionally blank

        page3 = doc.new_page()
        page3.insert_text(
            (72, 72),
            "1. Introduction\nAcademic papers contain structured sections and citations.",
        )
        doc.save(pdf_path)
    return pdf_path


@pytest.fixture
def sample_scanned_pdf(tmp_path: Path) -> Path:
    """Create a PDF with no embedded text to simulate a scanned document."""
    pdf_path = tmp_path / "scanned.pdf"
    with fitz.open() as doc:
        doc.new_page()
        doc.save(pdf_path)
    return pdf_path


@pytest.fixture
def sample_docx(tmp_path: Path) -> Path:
    """Create a DOCX paper with paragraphs, a table, and an explicit page break."""
    docx_path = tmp_path / "sample_paper.docx"
    doc = DocxDocument()
    doc.add_paragraph("Title: Neural Extractive Summarization")
    doc.add_paragraph(
        "Abstract: We evaluate extractive and abstractive approaches across scientific papers."
    )

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Model"
    table.cell(0, 1).text = "ROUGE-1"
    table.cell(1, 0).text = "TextRank"
    table.cell(1, 1).text = "0.41"

    break_paragraph = doc.add_paragraph()
    break_paragraph.add_run().add_break(WD_BREAK.PAGE)

    doc.add_paragraph("2. Methodology\nWe compare TF-IDF and TextRank baselines.")
    doc.save(docx_path)
    return docx_path


@pytest.fixture
def sample_txt(tmp_path: Path) -> Path:
    """Create a plain text academic paper file."""
    txt_path = tmp_path / "sample_paper.txt"
    txt_path.write_text(
        "Abstract\nThis paper examines factual consistency in automated summarization.\n"
        "Methodology\nWe evaluate ROUGE and BERTScore on 50 computer science articles.",
        encoding="utf-8",
    )
    return txt_path


@pytest.fixture
def sample_md(tmp_path: Path) -> Path:
    """Create a Markdown research document."""
    md_path = tmp_path / "sample_paper.md"
    md_path.write_text(
        "# Evidence-Backed Summarization\n\n"
        "## Abstract\n"
        "ResearchLens links every extracted claim to its original source passage.\n",
        encoding="utf-8",
    )
    return md_path


@pytest.fixture
def sample_tex(tmp_path: Path) -> Path:
    """Create a LaTeX academic source file with comments and escaped percentages."""
    tex_path = tmp_path / "sample_paper.tex"
    tex_path.write_text(
        "% Draft comment that should be stripped\n"
        "\\title{ResearchLens: Evidence-Backed Paper Analysis}\n"
        "\\begin{abstract}\n"
        "Our method improves accuracy by 50\\% over the baseline. % inline note\n"
        "\\end{abstract}\n"
        "\\section{Introduction}\n"
        "Academic papers follow predictable rhetorical structures.\n",
        encoding="utf-8",
    )
    return tex_path
