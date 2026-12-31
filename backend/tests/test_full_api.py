"""End-to-end integration tests for persistence, processing, extraction, and evaluation APIs."""

from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_full_paper_lifecycle_upload_process_inspect_and_delete(
    isolated_upload_dir: Path,
    tmp_path: Path,
) -> None:
    sample_md = tmp_path / "lifecycle_paper.md"
    sample_md.write_text(
        "# Grounded Academic Analysis\n\n"
        "## Abstract\n"
        "Summarizing long manuscripts suffers from the problem of unsupported hallucinations. "
        "Our objective is to verify every extracted claim against source pages.\n\n"
        "## 1. Introduction\n"
        "How do extractive models compare in factual consistency? "
        "We introduce an evidence-backed workflow as our main contribution.\n\n"
        "## 2. Methodology\n"
        "We evaluate TextRank and TF-IDF on the arXiv dataset.\n\n"
        "## 3. Results\n"
        "Results show that TextRank preserves factual support.\n\n"
        "## 4. Limitations\n"
        "Current experiments cover English papers only.\n\n"
        "## 5. Future Work\n"
        "In future research, we plan to support arXiv URL ingestion.\n",
        encoding="utf-8",
    )

    with sample_md.open("rb") as handle:
        upload_res = client.post(
            "/api/papers/upload",
            files={"file": (sample_md.name, handle, "text/markdown")},
        )
    assert upload_res.status_code == 201
    paper_id = upload_res.json()["paper_id"]

    # Listing shows the uploaded paper with status='uploaded'.
    list_res = client.get("/api/papers")
    assert list_res.status_code == 200
    assert any(p["paper_id"] == paper_id and p["status"] == "uploaded" for p in list_res.json())

    # Before processing, summary/extraction/evidence return 409 Conflict.
    assert client.get(f"/api/papers/{paper_id}/summary").status_code == 409
    assert client.get(f"/api/papers/{paper_id}/extraction").status_code == 409
    assert client.get(f"/api/papers/{paper_id}/evidence").status_code == 409

    # Process paper synchronously.
    proc_res = client.post(
        f"/api/papers/{paper_id}/process",
        json={"detail_level": "standard", "include_abstractive": False},
    )
    assert proc_res.status_code == 200
    proc_data = proc_res.json()
    assert proc_data["status"] == "completed"
    assert proc_data["sections_count"] >= 5

    # Inspect details & raw file download.
    detail_res = client.get(f"/api/papers/{paper_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["status"] == "completed"
    assert "Grounded Academic Analysis" in (detail["title"] or "")
    assert len(detail["sections"]) >= 5

    file_res = client.get(f"/api/papers/{paper_id}/file")
    assert file_res.status_code == 200
    assert "Grounded Academic Analysis" in file_res.text

    # Retrieve summaries, extraction, and evidence.
    summary_res = client.get(f"/api/papers/{paper_id}/summary")
    assert summary_res.status_code == 200
    assert set(summary_res.json()["extractive"]["results"].keys()) == {
        "frequency",
        "tfidf",
        "textrank",
    }

    extraction_res = client.get(f"/api/papers/{paper_id}/extraction")
    assert extraction_res.status_code == 200
    ext = extraction_res.json()
    assert ext["datasets"]["identified"] is True
    assert "arXiv dataset" in ext["datasets"]["items"]
    assert ext["limitations"]["identified"] is True

    evidence_res = client.get(f"/api/papers/{paper_id}/evidence")
    assert evidence_res.status_code == 200
    ev = evidence_res.json()
    assert len(ev["extraction_evidence"]) >= 5
    assert "textrank" in ev["summary_verification"]

    # Delete paper removes both DB record and disk file.
    del_res = client.delete(f"/api/papers/{paper_id}")
    assert del_res.status_code == 204
    assert client.get(f"/api/papers/{paper_id}").status_code == 404
    assert not (isolated_upload_dir / f"{paper_id}.md").exists()


def test_background_processing_returns_202_and_completes(
    isolated_upload_dir: Path,
    sample_txt: Path,
) -> None:
    with sample_txt.open("rb") as handle:
        upload_res = client.post(
            "/api/papers/upload",
            files={"file": (sample_txt.name, handle, "text/plain")},
        )
    paper_id = upload_res.json()["paper_id"]

    proc_res = client.post(
        f"/api/papers/{paper_id}/process",
        json={"detail_level": "brief", "run_in_background": True},
    )
    assert proc_res.status_code == 202

    # TestClient executes FastAPI BackgroundTasks synchronously before returning.
    detail_res = client.get(f"/api/papers/{paper_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["status"] == "completed"


def test_evaluation_endpoints_run_and_persist_experiments(isolated_upload_dir: Path) -> None:
    run_res = client.post(
        "/api/evaluation/run",
        json={"detail_level": "standard", "include_abstractive": False},
    )
    assert run_res.status_code == 201
    run_data = run_res.json()
    assert run_data["papers_count"] == 6
    assert len(run_data["model_aggregates"]) == 3

    list_res = client.get("/api/evaluation/results")
    assert list_res.status_code == 200
    results = list_res.json()
    assert len(results) == 1
    assert results[0]["experiment_id"] == run_data["experiment_id"]


def test_missing_paper_returns_404(isolated_upload_dir: Path) -> None:
    assert client.get("/api/papers/nonexistent-id").status_code == 404
    assert client.delete("/api/papers/nonexistent-id").status_code == 404
    assert client.post("/api/papers/nonexistent-id/process").status_code == 404
