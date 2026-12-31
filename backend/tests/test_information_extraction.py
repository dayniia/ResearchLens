"""Tests for structured research information extraction and evidence-backed verification."""

from app.schemas.document import DocumentExtractionResult, PageContent
from app.services.evidence_tracker import verify_claim, verify_summary_claims
from app.services.information_extractor import extract_research_information
from app.services.text_chunker import preprocess_document


def _make_full_paper():
    extraction = DocumentExtractionResult(
        file_format="pdf",
        location_type="page",
        total_pages=3,
        extracted_pages_count=3,
        empty_pages=[],
        total_characters=1800,
        has_low_text=False,
        ocr_status="not_needed",
        pages=[
            PageContent(
                page=1,
                text=(
                    "ResearchLens: Grounded Summarization of Academic Papers\n"
                    "Abstract: Summarizing long scientific papers suffers from the problem of unsupported hallucinations. "
                    "Our objective is to design an evidence-backed pipeline that links claims to source pages. "
                    "Keywords: academic summarization; evidence tracking; TextRank; ROUGE\n"
                    "1. Introduction\n"
                    "How do extractive and abstractive approaches compare in factual consistency? "
                    "We introduce a transparent evaluation workflow as our main contribution."
                ),
            ),
            PageContent(
                page=2,
                text=(
                    "2. Methodology\n"
                    "We propose a modular pipeline evaluated on the arXiv dataset and CNN/DailyMail benchmark. "
                    "We compare TextRank, TF-IDF, and DistilBART models across three detail levels.\n"
                    "3. Results\n"
                    "Experimental results demonstrate that TextRank achieves higher factual support than DistilBART."
                ),
            ),
            PageContent(
                page=3,
                text=(
                    "4. Limitations\n"
                    "Our study is restricted to English computer science manuscripts.\n"
                    "5. Future Work\n"
                    "In future research, we plan to support automatic arXiv LaTeX retrieval.\n"
                    "References\n"
                    "[1] Lin, 2004. ROUGE."
                ),
            ),
        ],
    )
    return preprocess_document(extraction)


def test_extract_research_information_identifies_all_12_fields_with_pages() -> None:
    preprocessed = _make_full_paper()
    result = extract_research_information(preprocessed)

    assert result.title.identified is True
    assert "ResearchLens" in result.title.value
    assert result.title.page == 1

    assert result.research_problem.identified is True
    assert "hallucinations" in result.research_problem.value

    assert result.objectives.identified is True
    assert "evidence-backed pipeline" in result.objectives.value

    assert result.research_questions.identified is True
    assert "factual consistency?" in result.research_questions.value

    assert result.methodology.identified is True
    assert result.methodology.page == 2

    assert result.datasets.identified is True
    assert "arXiv dataset" in result.datasets.items
    assert "CNN/DailyMail benchmark" in result.datasets.items

    assert result.models.identified is True
    assert any("TextRank" in item for item in result.models.items)
    assert any("DistilBART" in item for item in result.models.items)

    assert result.main_findings.identified is True
    assert result.main_findings.page == 2

    assert result.contributions.identified is True
    assert "transparent evaluation workflow" in result.contributions.value

    assert result.limitations.identified is True
    assert result.limitations.page == 3

    assert result.future_work.identified is True
    assert result.future_work.page == 3

    assert result.keywords.identified is True
    assert "evidence tracking" in result.keywords.items
    assert len(result.evidence_items) >= 10


def test_extract_research_information_does_not_fabricate_missing_fields() -> None:
    minimal = preprocess_document(
        DocumentExtractionResult(
            file_format="txt",
            location_type="segment",
            total_pages=1,
            extracted_pages_count=1,
            empty_pages=[],
            total_characters=120,
            has_low_text=False,
            ocr_status="not_applicable",
            pages=[
                PageContent(
                    page=1,
                    text=(
                        "1. Introduction\n"
                        "This short note introduces basic terminology for software testing."
                    ),
                )
            ],
        )
    )

    result = extract_research_information(minimal)

    assert result.limitations.identified is False
    assert result.limitations.verification_status == "not_identified"
    assert result.limitations.page is None
    assert result.datasets.identified is False
    assert result.research_questions.identified is False


def test_verify_claim_distinguishes_direct_quote_interpretation_and_unverified() -> None:
    preprocessed = _make_full_paper()

    direct = verify_claim(
        "Our study is restricted to English computer science manuscripts.",
        preprocessed,
    )
    assert direct.evidence_type == "direct_quote"
    assert direct.verification_status == "verified"
    assert direct.flagged is False
    assert direct.page == 3

    paraphrased = verify_claim(
        "TextRank achieved stronger factual support compared to DistilBART in the experiments.",
        preprocessed,
    )
    assert paraphrased.evidence_type == "interpretation"
    assert paraphrased.verification_status in ("partially_verified", "verified")
    assert paraphrased.flagged is False
    assert paraphrased.page == 2

    hallucinated = verify_claim(
        "Quantum superconducting qubits reduced carbon emissions by 99 percent in agriculture.",
        preprocessed,
    )
    assert hallucinated.verification_status == "unverified"
    assert hallucinated.flagged is True


def test_verify_summary_claims_computes_support_ratio() -> None:
    preprocessed = _make_full_paper()
    summary = (
        "Our study is restricted to English computer science manuscripts. "
        "Martian telescopes discovered underwater volcanoes yesterday."
    )
    report = verify_summary_claims(summary, preprocessed)

    assert report.total_claims == 2
    assert report.verified_count == 1
    assert report.unverified_count == 1
    assert report.support_ratio == 0.5
