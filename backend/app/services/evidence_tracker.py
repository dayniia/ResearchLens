"""Evidence-backed claim verification linking extracted statements to source passages."""

from dataclasses import dataclass
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas.extraction import EvidenceReference, EvidenceReport
from app.schemas.preprocessing import PreprocessedDocument
from app.services.text_chunker import split_sentences


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


@dataclass(frozen=True)
class SourcePassage:
    """A single indexed sentence from the preprocessed document."""

    page: int
    section_name: str
    section_heading: str
    text: str


def _content_tokens(text: str) -> set[str]:
    """Return lowercase non-stopword tokens for lexical overlap checks."""
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if len(tok) > 1 and tok.lower() not in ENGLISH_STOP_WORDS
    }


def _normalize_for_exact_match(text: str) -> str:
    """Collapse whitespace and lowercase text for verbatim containment checks."""
    return re.sub(r"\s+", " ", text.strip().lower())


def build_source_index(preprocessed: PreprocessedDocument) -> list[SourcePassage]:
    """Index all sentences across preprocessed sections while retaining page and section info."""
    passages: list[SourcePassage] = []
    for section in preprocessed.sections:
        for seg in section.page_segments:
            for sentence in split_sentences(seg.text):
                passages.append(
                    SourcePassage(
                        page=seg.page,
                        section_name=section.canonical_name,
                        section_heading=section.heading,
                        text=sentence,
                    )
                )
    return passages


def verify_claim(
    claim_text: str,
    preprocessed: PreprocessedDocument,
    source_index: list[SourcePassage] | None = None,
    preferred_page: int | None = None,
) -> EvidenceReference:
    """Find the strongest supporting source passage for a claim and assign verification status."""
    cleaned_claim = claim_text.strip()
    if not cleaned_claim:
        return EvidenceReference(
            claim_text="",
            evidence_type="none",
            verification_status="not_identified",
            flagged=True,
            similarity_score=0.0,
        )

    passages = source_index if source_index is not None else build_source_index(preprocessed)
    if not passages:
        return EvidenceReference(
            claim_text=cleaned_claim,
            evidence_type="none",
            verification_status="unverified",
            flagged=True,
            similarity_score=0.0,
        )

    norm_claim = _normalize_for_exact_match(cleaned_claim)
    claim_tokens = _content_tokens(cleaned_claim)

    # 1. Check direct verbatim or near-verbatim containment first.
    for passage in passages:
        if preferred_page is not None and passage.page != preferred_page:
            continue
        norm_src = _normalize_for_exact_match(passage.text)
        if norm_claim in norm_src or (len(norm_src) >= 20 and norm_src in norm_claim):
            return EvidenceReference(
                claim_text=cleaned_claim,
                evidence_type="direct_quote",
                verification_status="verified",
                flagged=False,
                similarity_score=1.0,
                page=passage.page,
                section_name=passage.section_name,
                section_heading=passage.section_heading,
                supporting_passage=passage.text,
            )

    # 2. Score all passages with TF-IDF cosine similarity + token containment.
    corpus = [p.text for p in passages] + [cleaned_claim]
    tfidf_scores: list[float]
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(corpus)
        sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
        tfidf_scores = [float(s) for s in sims]
    except ValueError:
        tfidf_scores = [0.0] * len(passages)

    best_idx = 0
    best_combined = -1.0

    for idx, passage in enumerate(passages):
        src_tokens = _content_tokens(passage.text)
        containment = (
            len(claim_tokens & src_tokens) / len(claim_tokens)
            if claim_tokens
            else 0.0
        )
        combined = 0.6 * tfidf_scores[idx] + 0.4 * containment
        # Small tie-breaker when the caller knows the expected page.
        if preferred_page is not None and passage.page == preferred_page:
            combined += 0.02
        if combined > best_combined:
            best_combined = combined
            best_idx = idx

    best_passage = passages[best_idx]
    clamped_score = round(min(max(best_combined, 0.0), 1.0), 4)

    if clamped_score >= 0.85:
        return EvidenceReference(
            claim_text=cleaned_claim,
            evidence_type="direct_quote",
            verification_status="verified",
            flagged=False,
            similarity_score=clamped_score,
            page=best_passage.page,
            section_name=best_passage.section_name,
            section_heading=best_passage.section_heading,
            supporting_passage=best_passage.text,
        )

    if clamped_score >= 0.35:
        return EvidenceReference(
            claim_text=cleaned_claim,
            evidence_type="interpretation",
            verification_status="partially_verified",
            flagged=False,
            similarity_score=clamped_score,
            page=best_passage.page,
            section_name=best_passage.section_name,
            section_heading=best_passage.section_heading,
            supporting_passage=best_passage.text,
        )

    return EvidenceReference(
        claim_text=cleaned_claim,
        evidence_type="none",
        verification_status="unverified",
        flagged=True,
        similarity_score=clamped_score,
        page=best_passage.page,
        section_name=best_passage.section_name,
        section_heading=best_passage.section_heading,
        supporting_passage=best_passage.text,
    )


def verify_summary_claims(
    summary_text: str,
    preprocessed: PreprocessedDocument,
) -> EvidenceReport:
    """Verify each sentence of a generated summary against the original paper."""
    claims = split_sentences(summary_text)
    if not claims:
        return EvidenceReport(
            total_claims=0,
            verified_count=0,
            partially_verified_count=0,
            unverified_count=0,
            support_ratio=1.0,
            references=[],
        )

    index = build_source_index(preprocessed)
    references = [verify_claim(claim, preprocessed, source_index=index) for claim in claims]

    verified = sum(1 for r in references if r.verification_status == "verified")
    partial = sum(1 for r in references if r.verification_status == "partially_verified")
    unverified = sum(1 for r in references if r.verification_status == "unverified")
    support_ratio = round((verified + partial) / len(references), 4)

    return EvidenceReport(
        total_claims=len(references),
        verified_count=verified,
        partially_verified_count=partial,
        unverified_count=unverified,
        support_ratio=support_ratio,
        references=references,
    )
