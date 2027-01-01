"""Tests for academic URL & arXiv source retrieval (LaTeX archives, PDFs, SSRF guards)."""

import gzip
import io
from pathlib import Path
import tarfile

from fastapi.testclient import TestClient
import fitz
import httpx
import pytest

from app.main import app
from app.services.exceptions import DocumentValidationError
from app.services.url_fetcher import extract_arxiv_id, fetch_document_from_url


def _make_sample_pdf_bytes() -> bytes:
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Abstract: Remote arXiv PDF paper for ResearchLens.")
        return doc.tobytes()


def _make_arxiv_tar_gz(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            raw = text.encode("utf-8")
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def test_extract_arxiv_id_parses_modern_and_legacy_urls() -> None:
    assert extract_arxiv_id("https://arxiv.org/abs/1706.03762") == "1706.03762"
    assert extract_arxiv_id("https://arxiv.org/pdf/2301.07041v2.pdf") == "2301.07041v2"
    assert extract_arxiv_id("https://export.arxiv.org/e-print/hep-th/9901001") == "hep-th/9901001"
    assert extract_arxiv_id("https://aclanthology.org/P19-1001.pdf") is None


def test_fetch_rejects_private_and_non_http_urls(isolated_upload_dir: Path) -> None:
    with pytest.raises(DocumentValidationError, match="http"):
        fetch_document_from_url("file:///etc/passwd", paper_id="p1")

    with pytest.raises(DocumentValidationError, match="Local or private"):
        fetch_document_from_url("http://localhost:8000/secret.pdf", paper_id="p2")

    with pytest.raises(DocumentValidationError, match="Private or loopback"):
        fetch_document_from_url("http://127.0.0.1/paper.pdf", paper_id="p3")


def test_fetch_arxiv_tar_gz_assembles_nested_tex_inputs(isolated_upload_dir: Path) -> None:
    archive = _make_arxiv_tar_gz(
        {
            "main.tex": (
                "\\documentclass{article}\n"
                "\\title{Modular LaTeX Paper}\n"
                "\\begin{document}\n"
                "\\input{sections/intro}\n"
                "\\end{document}\n"
            ),
            "sections/intro.tex": (
                "\\section{Introduction}\n"
                "This section was resolved from a multi-file arXiv source archive.\n"
            ),
        }
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if "/e-print/1706.03762" in str(request.url):
            return httpx.Response(200, content=archive, headers={"content-type": "application/x-eprint-tar"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        fetched = fetch_document_from_url(
            "arxiv:1706.03762",
            paper_id="arxiv-tex-1",
            prefer_source=True,
            client=client,
        )

    assert fetched.file_format == "tex"
    assert fetched.source_type == "arxiv_url"
    assert fetched.original_filename == "arxiv_1706.03762.tex"
    content = fetched.saved_path.read_text(encoding="utf-8")
    assert "\\section{Introduction}" in content
    assert "multi-file arXiv source archive" in content


def test_fetch_arxiv_falls_back_to_pdf_when_source_unavailable(isolated_upload_dir: Path) -> None:
    pdf_bytes = _make_sample_pdf_bytes()

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/e-print/" in url:
            return httpx.Response(404)
        if "/pdf/2301.07041.pdf" in url:
            return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        fetched = fetch_document_from_url(
            "https://arxiv.org/abs/2301.07041",
            paper_id="arxiv-pdf-1",
            prefer_source=True,
            client=client,
        )

    assert fetched.file_format == "pdf"
    assert fetched.source_type == "arxiv_url"
    assert fetched.saved_path.read_bytes().startswith(b"%PDF-")


def test_fetch_gzip_single_tex_and_direct_markdown_url(isolated_upload_dir: Path) -> None:
    single_tex = gzip.compress(
        b"\\documentclass{article}\n\\begin{document}\nSingle gzipped TeX paper.\n\\end{document}\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/e-print/2401.00001" in url:
            return httpx.Response(200, content=single_tex)
        if url.endswith("/paper.md"):
            return httpx.Response(
                200,
                content=b"# Remote Markdown Paper\n\n## Abstract\nDirect markdown retrieval.\n",
                headers={"content-type": "text/markdown"},
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        tex_fetched = fetch_document_from_url(
            "https://arxiv.org/abs/2401.00001",
            paper_id="gz-tex",
            client=client,
        )
        md_fetched = fetch_document_from_url(
            "https://example.org/papers/paper.md",
            paper_id="direct-md",
            client=client,
        )

    assert tex_fetched.file_format == "tex"
    assert "Single gzipped TeX paper." in tex_fetched.saved_path.read_text(encoding="utf-8")
    assert md_fetched.file_format == "md"
    assert md_fetched.source_type == "url"


def test_import_url_endpoint_persists_paper(
    isolated_upload_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api import uploads as uploads_api

    pdf_bytes = _make_sample_pdf_bytes()

    def _fake_fetch(url: str, paper_id: str, prefer_source: bool = True):
        def _handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=pdf_bytes, headers={"content-type": "application/pdf"})

        with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
            return fetch_document_from_url(
                url=url,
                paper_id=paper_id,
                prefer_source=prefer_source,
                client=client,
            )

    monkeypatch.setattr(uploads_api, "fetch_document_from_url", _fake_fetch)

    client = TestClient(app)
    res = client.post(
        "/api/papers/import-url",
        json={"url": "https://arxiv.org/abs/1706.03762", "prefer_source": False},
    )

    assert res.status_code == 201
    data = res.json()
    assert data["source_type"] == "arxiv_url"
    assert data["source_url"] == "https://arxiv.org/abs/1706.03762"
    assert data["file_format"] == "pdf"
    assert "Remote arXiv PDF paper" in data["pages"][0]["text"]
