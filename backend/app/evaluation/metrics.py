"""NLP summarization evaluation metrics: ROUGE, semantic similarity, factual consistency, and coverage."""

from collections import Counter
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas.evaluation import (
    FactualConsistencyScore,
    InformationCoverageScore,
    RougeScores,
    SummaryEvaluationResult,
)
from app.schemas.extraction import ExtractedField, StructuredPaperExtraction
from app.schemas.preprocessing import PreprocessedDocument
from app.services.evidence_tracker import verify_summary_claims
from app.services.information_extractor import extract_research_information


_WORD_RE = re.compile(r"[a-zA-Z0-9]+")

_TRACKED_COVERAGE_FIELDS: tuple[str, ...] = (
    "research_problem",
    "objectives",
    "methodology",
    "datasets",
    "models",
    "main_findings",
    "contributions",
    "limitations",
    "future_work",
)


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric word tokenization for ROUGE evaluation."""
    return [tok.lower() for tok in _WORD_RE.findall(text)]


def _content_tokens(text: str) -> set[str]:
    """Return non-stopword tokens for content coverage comparisons."""
    return {
        tok for tok in _tokenize(text) if len(tok) > 1 and tok not in ENGLISH_STOP_WORDS
    }


def _f1_from_overlap(overlap: int, pred_len: int, ref_len: int) -> float:
    """Compute precision/recall harmonic mean (F1) safely."""
    if overlap == 0 or pred_len == 0 or ref_len == 0:
        return 0.0
    precision = overlap / pred_len
    recall = overlap / ref_len
    return (2.0 * precision * recall) / (precision + recall)


def _ngram_f1(pred_tokens: list[str], ref_tokens: list[str], n: int) -> float:
    """Compute ROUGE-N F1 overlap between predicted and reference token lists."""
    if len(pred_tokens) < n or len(ref_tokens) < n:
        return 0.0
    pred_ngrams = Counter(tuple(pred_tokens[i : i + n]) for i in range(len(pred_tokens) - n + 1))
    ref_ngrams = Counter(tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1))
    overlap = sum((pred_ngrams & ref_ngrams).values())
    return _f1_from_overlap(overlap, sum(pred_ngrams.values()), sum(ref_ngrams.values()))


def _lcs_length(seq_a: list[str], seq_b: list[str]) -> int:
    """Compute Longest Common Subsequence length in O(min(m, n)) space."""
    if not seq_a or not seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a

    prev = [0] * (len(seq_b) + 1)
    for token_a in seq_a:
        curr = [0] * (len(seq_b) + 1)
        for j, token_b in enumerate(seq_b, start=1):
            if token_a == token_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def compute_rouge(generated_summary: str, reference_summary: str) -> RougeScores:
    """Calculate ROUGE-1, ROUGE-2, and ROUGE-L F1 scores."""
    pred_tokens = _tokenize(generated_summary)
    ref_tokens = _tokenize(reference_summary)
    if not pred_tokens or not ref_tokens:
        return RougeScores(rouge_1=0.0, rouge_2=0.0, rouge_l=0.0)

    r1 = _ngram_f1(pred_tokens, ref_tokens, n=1)
    r2 = _ngram_f1(pred_tokens, ref_tokens, n=2)
    lcs = _lcs_length(pred_tokens, ref_tokens)
    rl = _f1_from_overlap(lcs, len(pred_tokens), len(ref_tokens))

    return RougeScores(
        rouge_1=round(r1, 4),
        rouge_2=round(r2, 4),
        rouge_l=round(rl, 4),
    )


def compute_semantic_similarity(
    generated_summary: str,
    reference_summary: str,
    use_bertscore: bool = False,
) -> tuple[float, str, float | None]:
    """Evaluate semantic similarity and optionally compute BERTScore F1.

    Returns ``(semantic_similarity, backend_name, bertscore_f1_or_none)``.
    """
    gen = generated_summary.strip()
    ref = reference_summary.strip()
    if not gen or not ref:
        return 0.0, "tfidf_cosine", None

    # Compute local TF-IDF cosine similarity + token Jaccard blend as a fast CPU baseline.
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform([gen, ref])
        tfidf_sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0, 0])
    except ValueError:
        tfidf_sim = 0.0

    gen_set = _content_tokens(gen)
    ref_set = _content_tokens(ref)
    jaccard = len(gen_set & ref_set) / len(gen_set | ref_set) if (gen_set or ref_set) else 0.0
    local_similarity = round(min(max(0.7 * tfidf_sim + 0.3 * jaccard, 0.0), 1.0), 4)

    if use_bertscore:
        try:
            from bert_score import score as bert_score_fn

            _, _, f1_tensor = bert_score_fn([gen], [ref], lang="en", verbose=False)
            bert_f1 = round(min(max(float(f1_tensor[0].item()), 0.0), 1.0), 4)
            return bert_f1, "bertscore", bert_f1
        except ImportError:
            pass

    return local_similarity, "tfidf_jaccard_proxy", None


def compute_factual_consistency(
    generated_summary: str,
    preprocessed: PreprocessedDocument,
) -> FactualConsistencyScore:
    """Verify each summary claim against the source document via EvidenceTracker."""
    report = verify_summary_claims(generated_summary, preprocessed)
    unverified_sentences = [
        ref.claim_text
        for ref in report.references
        if ref.verification_status == "unverified"
    ]
    return FactualConsistencyScore(
        support_ratio=report.support_ratio,
        total_claims=report.total_claims,
        verified_claims=report.verified_count,
        partially_verified_claims=report.partially_verified_count,
        unverified_claims=report.unverified_count,
        unverified_sentences=unverified_sentences,
    )


def compute_information_coverage(
    generated_summary: str,
    preprocessed: PreprocessedDocument,
    extracted_info: StructuredPaperExtraction | None = None,
) -> InformationCoverageScore:
    """Measure what share of identified key research fields are reflected in the summary."""
    extraction = (
        extracted_info
        if extracted_info is not None
        else extract_research_information(preprocessed)
    )
    summary_tokens = _content_tokens(generated_summary)

    covered: list[str] = []
    missed: list[str] = []

    for field_name in _TRACKED_COVERAGE_FIELDS:
        field: ExtractedField = getattr(extraction, field_name)
        if not field.identified:
            continue

        field_tokens = _content_tokens(field.value)
        if not field_tokens:
            continue

        overlap_ratio = len(field_tokens & summary_tokens) / len(field_tokens)
        if overlap_ratio >= 0.25:
            covered.append(field_name)
        else:
            missed.append(field_name)

    total_identified = len(covered) + len(missed)
    coverage_ratio = round(len(covered) / total_identified, 4) if total_identified > 0 else 1.0

    return InformationCoverageScore(
        coverage_ratio=coverage_ratio,
        total_identified_fields=total_identified,
        covered_fields=covered,
        missed_fields=missed,
    )


def evaluate_summary(
    paper_id: str,
    paper_title: str,
    preprocessed: PreprocessedDocument,
    generated_summary: str,
    reference_summary: str,
    model_name: str,
    approach: str,
    processing_time_ms: float,
    extracted_info: StructuredPaperExtraction | None = None,
    use_bertscore: bool = False,
) -> SummaryEvaluationResult:
    """Compute all evaluation metrics for a single generated summary."""
    rouge = compute_rouge(generated_summary, reference_summary)
    sem_sim, sem_backend, bert_f1 = compute_semantic_similarity(
        generated_summary,
        reference_summary,
        use_bertscore=use_bertscore,
    )
    factual = compute_factual_consistency(generated_summary, preprocessed)
    coverage = compute_information_coverage(
        generated_summary,
        preprocessed,
        extracted_info=extracted_info,
    )

    doc_words = max(preprocessed.total_words, 1)
    summary_words = len(generated_summary.split())
    compression_ratio = round(summary_words / doc_words, 4)

    return SummaryEvaluationResult(
        paper_id=paper_id,
        paper_title=paper_title,
        document_word_count=preprocessed.total_words,
        model_name=model_name,
        approach=approach,
        generated_summary=generated_summary,
        rouge=rouge,
        semantic_similarity=sem_sim,
        semantic_backend=sem_backend,
        bertscore_f1=bert_f1,
        factual_consistency=factual,
        information_coverage=coverage,
        compression_ratio=compression_ratio,
        processing_time_ms=round(processing_time_ms, 3),
    )
