"""Extractive academic paper summarization: Frequency, TF-IDF, and TextRank."""

from collections import Counter
from dataclasses import dataclass
import math
import re
import time
import zipfile

import nltk
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas.preprocessing import DetectedSection, PreprocessedDocument
from app.schemas.summary import (
    DetailLevel,
    ExtractedSummarySentence,
    ExtractiveComparisonResult,
    ExtractiveMethod,
    ExtractiveSummaryResult,
)
from app.services.text_chunker import split_sentences


_EXCLUDED_SECTIONS = frozenset({"references", "acknowledgments", "preamble"})
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")

_DETAIL_TARGETS: dict[DetailLevel, tuple[float, int, int]] = {
    # (target_ratio, min_sentences, max_sentences)
    "brief": (0.12, 2, 4),
    "standard": (0.22, 4, 7),
    "detailed": (0.35, 6, 12),
}


@dataclass(frozen=True)
class _CandidateSentence:
    """Internal representation of a sentence with its section and page provenance."""

    index: int
    page: int
    section_name: str
    section_heading: str
    text: str


def _get_stopwords() -> frozenset[str]:
    """Load NLTK English stopwords if cached locally, else fall back to scikit-learn's list."""
    try:
        nltk.data.find("corpora/stopwords")
        return frozenset(nltk.corpus.stopwords.words("english")) | frozenset(ENGLISH_STOP_WORDS)
    except (LookupError, OSError, zipfile.BadZipFile):
        return frozenset(ENGLISH_STOP_WORDS)


def _tokenize_content_words(text: str, stopwords: frozenset[str]) -> list[str]:
    """Extract lowercase content tokens excluding stopwords and 1-character noise."""
    return [
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if len(tok) > 1 and tok.lower() not in stopwords
    ]


def _collect_candidates(
    sections: list[DetectedSection],
    exclude_sections: frozenset[str] = _EXCLUDED_SECTIONS,
) -> list[_CandidateSentence]:
    """Extract ordered candidate sentences from sections with page and section metadata."""
    candidates: list[_CandidateSentence] = []
    filtered = [s for s in sections if s.canonical_name not in exclude_sections]
    # If all content lives in preamble (e.g., an unstructured plain text note), keep it.
    target_sections = filtered if filtered else sections

    for section in target_sections:
        for seg in section.page_segments:
            for sentence in split_sentences(seg.text):
                # Skip ultra-short fragments (e.g., standalone labels or table headers).
                if len(sentence.split()) < 4:
                    continue
                candidates.append(
                    _CandidateSentence(
                        index=len(candidates),
                        page=seg.page,
                        section_name=section.canonical_name,
                        section_heading=section.heading,
                        text=sentence,
                    )
                )
    return candidates


def _resolve_sentence_count(
    total_sentences: int,
    detail_level: DetailLevel,
    num_sentences: int | None,
) -> int:
    """Compute how many sentences to extract based on detail level or explicit override."""
    if total_sentences == 0:
        return 0
    if num_sentences is not None:
        if num_sentences <= 0:
            raise ValueError("num_sentences must be positive.")
        return min(num_sentences, total_sentences)

    ratio, min_k, max_k = _DETAIL_TARGETS[detail_level]
    estimated = math.ceil(total_sentences * ratio)
    clamped = max(min_k, min(estimated, max_k))
    return min(clamped, total_sentences)


def _score_frequency(sentences: list[str]) -> list[float]:
    """Score sentences by length-damped normalized word frequency."""
    stopwords = _get_stopwords()
    tokenized = [_tokenize_content_words(s, stopwords) for s in sentences]
    counts = Counter(token for tokens in tokenized for token in tokens)
    if not counts:
        return [1.0] * len(sentences)

    max_freq = max(counts.values())
    norm_freq = {word: count / max_freq for word, count in counts.items()}

    scores: list[float] = []
    for tokens in tokenized:
        if not tokens:
            scores.append(0.0)
            continue
        raw_sum = sum(norm_freq[tok] for tok in tokens)
        # Square-root damping avoids favoring overly long run-on sentences or tiny fragments.
        scores.append(raw_sum / math.sqrt(len(tokens)))
    return scores


def _score_tfidf(sentences: list[str]) -> list[float]:
    """Score sentences by length-normalized TF-IDF term importance across the paper."""
    stopwords = _get_stopwords()
    vectorizer = TfidfVectorizer(
        stop_words=list(stopwords),
        sublinear_tf=True,
        norm=None,
    )
    try:
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return [1.0] * len(sentences)

    scores: list[float] = []
    for row_idx in range(matrix.shape[0]):
        row = matrix.getrow(row_idx)
        non_zero = row.nnz
        if non_zero == 0:
            scores.append(0.0)
        else:
            scores.append(float(row.sum()) / math.sqrt(non_zero))
    return scores


def _score_textrank(
    sentences: list[str],
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> list[float]:
    """Rank sentences with TextRank (PageRank over TF-IDF cosine similarity graph)."""
    n = len(sentences)
    if n <= 1:
        return [1.0] * n

    stopwords = _get_stopwords()
    vectorizer = TfidfVectorizer(stop_words=list(stopwords))
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return [1.0 / n] * n

    sim_matrix = cosine_similarity(tfidf_matrix)
    np.fill_diagonal(sim_matrix, 0.0)

    # Row-normalize into a transition matrix; isolated nodes distribute uniformly.
    row_sums = sim_matrix.sum(axis=1, keepdims=True)
    transition = np.divide(
        sim_matrix,
        row_sums,
        out=np.full_like(sim_matrix, 1.0 / n, dtype=float),
        where=row_sums > 0,
    )

    scores = np.full(n, 1.0 / n, dtype=float)
    base = (1.0 - damping) / n
    for _ in range(max_iter):
        next_scores = base + damping * (transition.T @ scores)
        if np.abs(next_scores - scores).sum() < tol:
            scores = next_scores
            break
        scores = next_scores

    return [float(val) for val in scores]


_SCORERS = {
    "frequency": _score_frequency,
    "tfidf": _score_tfidf,
    "textrank": _score_textrank,
}


def summarize_extractive(
    preprocessed: PreprocessedDocument,
    method: ExtractiveMethod = "textrank",
    detail_level: DetailLevel = "standard",
    num_sentences: int | None = None,
) -> ExtractiveSummaryResult:
    """Generate an extractive summary preserving original order, sections, and pages."""
    if method not in _SCORERS:
        raise ValueError(f"Unsupported extractive method '{method}'.")

    start = time.perf_counter()
    candidates = _collect_candidates(preprocessed.sections)
    target_k = _resolve_sentence_count(len(candidates), detail_level, num_sentences)

    if target_k == 0:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ExtractiveSummaryResult(
            method=method,
            detail_level=detail_level,
            total_candidate_sentences=0,
            selected_count=0,
            summary_text="",
            sentences=[],
            processing_time_ms=round(elapsed_ms, 3),
        )

    texts = [c.text for c in candidates]
    scores = _SCORERS[method](texts)

    # Pick top-k by score, then restore original reading order.
    ranked_indices = sorted(range(len(candidates)), key=lambda idx: scores[idx], reverse=True)
    selected_indices = sorted(ranked_indices[:target_k])

    selected_sentences = [
        ExtractedSummarySentence(
            sentence_index=candidates[idx].index,
            page=candidates[idx].page,
            section_name=candidates[idx].section_name,
            section_heading=candidates[idx].section_heading,
            score=round(max(scores[idx], 0.0), 6),
            text=candidates[idx].text,
        )
        for idx in selected_indices
    ]

    summary_text = " ".join(item.text for item in selected_sentences)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return ExtractiveSummaryResult(
        method=method,
        detail_level=detail_level,
        total_candidate_sentences=len(candidates),
        selected_count=len(selected_sentences),
        summary_text=summary_text,
        sentences=selected_sentences,
        processing_time_ms=round(elapsed_ms, 3),
    )


def compare_extractive_methods(
    preprocessed: PreprocessedDocument,
    detail_level: DetailLevel = "standard",
    num_sentences: int | None = None,
) -> ExtractiveComparisonResult:
    """Run Frequency, TF-IDF, and TextRank side by side on the same preprocessed paper."""
    methods: tuple[ExtractiveMethod, ...] = ("frequency", "tfidf", "textrank")
    results: dict[ExtractiveMethod, ExtractiveSummaryResult] = {
        method: summarize_extractive(
            preprocessed,
            method=method,
            detail_level=detail_level,
            num_sentences=num_sentences,
        )
        for method in methods
    }

    total_candidates = results["frequency"].total_candidate_sentences
    return ExtractiveComparisonResult(
        detail_level=detail_level,
        total_candidate_sentences=total_candidates,
        results=results,
    )
