"""Integration tests for the FastAPI paper upload and health endpoints."""

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from app.config import settings
from app.main import app


client = TestClient(app)


def test_health_endpoint_reports_supported_formats() -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["supported_formats"] == ["pdf", "docx", "txt", "md", "tex"]


@pytest.mark.parametrize(
    ("fixture_name", "expected_format", "expected_location_type", "expected_snippet"),
    [
        ("sample_pdf_with_blank_page", "pdf", "page", "Abstract: This research"),
        ("sample_docx", "docx", "segment", "Neural Extractive Summarization"),
        ("sample_txt", "txt", "segment", "factual consistency"),
        ("sample_md", "md", "segment", "Evidence-Backed Summarization"),
        ("sample_tex", "tex", "segment", "\\section{Introduction}"),
    ],
)
def test_upload_endpoint_supports_all_five_formats(
    request: pytest.FixtureRequest,
    isolated_upload_dir: Path,
    fixture_name: str,
    expected_format: str,
    expected_location_type: str,
    expected_snippet: str,
) -> None:
    file_path: Path = request.getfixturevalue(fixture_name)

    with file_path.open("rb") as handle:
        response = client.post(
            "/api/papers/upload",
            files={"file": (file_path.name, handle, "application/octet-stream")},
        )

    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == file_path.name
    assert data["file_format"] == expected_format
    assert data["location_type"] == expected_location_type
    assert data["source_type"] == "upload"
    assert data["total_pages"] >= 1
    assert any(expected_snippet in page["text"] for page in data["pages"])
    assert (isolated_upload_dir / f"{data['paper_id']}.{expected_format}").exists()


def test_upload_endpoint_rejects_unsupported_extension(isolated_upload_dir: Path) -> None:
    response = client.post(
        "/api/papers/upload",
        files={"file": ("paper.csv", b"col1,col2\n1,2\n", "text/csv")},
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]
    assert list(isolated_upload_dir.iterdir()) == []


def test_upload_endpoint_rejects_empty_file(isolated_upload_dir: Path) -> None:
    response = client.post(
        "/api/papers/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
    assert list(isolated_upload_dir.iterdir()) == []


def test_upload_endpoint_rejects_oversized_file(
    isolated_upload_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "max_file_size_bytes", 50)
    response = client.post(
        "/api/papers/upload",
        files={"file": ("big.txt", b"A" * 100, "text/plain")},
    )

    assert response.status_code == 400
    assert "exceeds" in response.json()["detail"].lower()
    assert list(isolated_upload_dir.iterdir()) == []


def test_upload_endpoint_returns_422_for_corrupted_pdf(isolated_upload_dir: Path) -> None:
    response = client.post(
        "/api/papers/upload",
        files={"file": ("broken.pdf", b"%PDF-1.7\nbroken", "application/pdf")},
    )

    assert response.status_code == 422
    assert "Failed to parse PDF" in response.json()["detail"]
    assert list(isolated_upload_dir.iterdir()) == []
