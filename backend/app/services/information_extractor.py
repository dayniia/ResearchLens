"""Structured research information extraction backed by spaCy and source evidence."""

from dataclasses import dataclass
from functools import lru_cache
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
import spacy

from app.schemas.extraction import (
    EvidenceReference,
    ExtractedField,
    StructuredPaperExtraction,
)
from app.schemas.preprocessing import PreprocessedDocument
from app.services.evidence_tracker import SourcePassage, build_source_index, verify_claim


_NOT_IDENTIFIED_MSG = "Not explicitly identified in the paper."
_EXCLUDED_BODY_SECTIONS = frozenset({"references", "acknowledgments"})

_TITLE_PREFIX_RE = re.compile(r"^(?:title)\s*[:\-]\s*", re.IGNORECASE)
_KEYWORDS_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:keywords|index terms)\s*[:\-—]\s*(.+)",
    re.IGNORECASE,
)
_EMAIL_OR_AFFIL_RE = re.compile(r"@|\buniversity\b|\bdepartment\b|\binstitute\b", re.IGNORECASE)

_KNOWN_MODELS_RE = re.compile(
    r"\b(?:TextRank|TF-IDF|BM25|DistilBART|Flan-T5|T5-small|T5-base|T5|BART|PEGASUS|"
    r"SciBERT|RoBERTa|BERTScore|BERT|GPT-\d+|LLaMA|Transformer|LSTM|BiLSTM|GRU|"
    r"Random Forest|Logistic Regression|Naive Bayes|SVM|K-Means)\b"
)
_DATASET_PHRASE_RE = re.compile(
    r"\b(?:(?:arXiv|PubMed|CNN/DailyMail|XSum|SQuAD|SciSummNet|BillSum|CORD-19)"
    r"(?:\s+(?:dataset|corpus|benchmark))?|"
    r"[A-Z][A-Za-z0-9/-]{1,30}\s+(?:dataset|corpus|benchmark))\b"
)


@dataclass(frozen=True)
class _FieldSpec:
    """Declarative extraction specification for a structured research field."""

    field_name: str
    preferred_sections: frozenset[str]
    dedicated_sections: frozenset[str]
    cue_patterns: tuple[re.Pattern[str], ...]
    max_items: int = 2
    entity_pattern: re.Pattern[str] | None = None


_FIELD_SPECS: tuple[_FieldSpec, ...] = (
    _FieldSpec(
        field_name="research_problem",
        preferred_sections=frozenset({"abstract", "introduction", "related_work"}),
        dedicated_sections=frozenset(),
        cue_patterns=(
            re.compile(r"\b(?:problem|challenge|bottleneck|shortcoming|gap|difficult to|hard to|suffers? from|lack of)\b", re.I),
        ),
    ),
    _FieldSpec(
        field_name="objectives",
        preferred_sections=frozenset({"abstract", "introduction"}),
        dedicated_sections=frozenset(),
        cue_patterns=(
            re.compile(r"\b(?:objective|objectives|aims? to|goal is|goals? of|purpose of|we seek to|intended to|designed to)\b", re.I),
        ),
    ),
    _FieldSpec(
        field_name="research_questions",
        preferred_sections=frozenset({"introduction", "methodology", "abstract"}),
        dedicated_sections=frozenset(),
        cue_patterns=(
            re.compile(r"\?$"),
            re.compile(r"\b(?:research question|rq\d+|we investigate whether|we examine how|central question)\b", re.I),
        ),
        max_items=3,
    ),
    _FieldSpec(
        field_name="methodology",
        preferred_sections=frozenset({"methodology", "abstract"}),
        dedicated_sections=frozenset({"methodology"}),
        cue_patterns=(
            re.compile(r"\b(?:methodology|method|approach|pipeline|framework|architecture|we propose|we evaluate|experimental setup|trained on|implemented using)\b", re.I),
        ),
        max_items=3,
    ),
    _FieldSpec(
        field_name="datasets",
        preferred_sections=frozenset({"methodology", "results", "abstract"}),
        dedicated_sections=frozenset(),
        cue_patterns=(
            re.compile(r"\b(?:dataset|datasets|corpus|corpora|benchmark|benchmarks|collected \d+|articles|papers|samples|documents)\b", re.I),
            _DATASET_PHRASE_RE,
        ),
        max_items=3,
        entity_pattern=_DATASET_PHRASE_RE,
    ),
    _FieldSpec(
        field_name="models",
        preferred_sections=frozenset({"methodology", "results", "abstract"}),
        dedicated_sections=frozenset(),
        cue_patterns=(
            _KNOWN_MODELS_RE,
            re.compile(r"\b(?:model|models|algorithm|algorithms|baseline|baselines|classifier|summarizer|pretrained)\b", re.I),
        ),
        max_items=3,
        entity_pattern=_KNOWN_MODELS_RE,
    ),
    _FieldSpec(
        field_name="main_findings",
        preferred_sections=frozenset({"results", "abstract", "discussion", "conclusion"}),
        dedicated_sections=frozenset({"results"}),
        cue_patterns=(
            re.compile(r"\b(?:results? show|findings?|demonstrate|outperform|achieve|achieves|we find|we observe|higher|lower|accuracy|rouge|bertscore|improves?)\b", re.I),
        ),
        max_items=3,
    ),
    _FieldSpec(
        field_name="contributions",
        preferred_sections=frozenset({"abstract", "introduction", "conclusion"}),
        dedicated_sections=frozenset(),
        cue_patterns=(
            re.compile(r"\b(?:contribution|contributions|we introduce|we present|we propose|novel|first to|main takeaway)\b", re.I),
        ),
        max_items=3,
    ),
    _FieldSpec(
        field_name="limitations",
        preferred_sections=frozenset({"limitations", "discussion", "conclusion"}),
        dedicated_sections=frozenset({"limitations"}),
        cue_patterns=(
            re.compile(r"\b(?:limitation|limitations|restricted to|only evaluates?|threat to validity|threats to validity|drawback|cannot handle|shortcoming)\b", re.I),
        ),
        max_items=3,
    ),
    _FieldSpec(
        field_name="future_work",
        preferred_sections=frozenset({"future_work", "conclusion", "limitations"}),
        dedicated_sections=frozenset({"future_work"}),
        cue_patterns=(
            re.compile(r"\b(?:future work|future research|future directions?|plan to|will explore|in future|next step|extend this)\b", re.I),
        ),
        max_items=3,
    ),
)


@lru_cache(maxsize=1)
def _load_spacy_nlp():
    """Load the local spaCy English pipeline once and reuse across extractions."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        return spacy.blank("en")


def _not_identified_field(field_name: str) -> ExtractedField:
    """Return an explicit non-fabricated placeholder when information is absent."""
    return ExtractedField(
        field_name=field_name,
        identified=False,
        value=_NOT_IDENTIFIED_MSG,
        items=[],
        page=None,
        section_name=None,
        supporting_passage=None,
        evidence_type="none",
        verification_status="not_identified",
        confidence=0.0,
        flagged=False,
    )


def _extract_title(
    preprocessed: PreprocessedDocument,
    source_index: list[SourcePassage],
) -> tuple[ExtractedField, EvidenceReference | None]:
    """Identify the paper title from the preamble or opening line."""
    candidate_title: str | None = None
    candidate_page: int | None = None

    for section in preprocessed.sections:
        if section.canonical_name == "preamble":
            for seg in section.page_segments:
                for line in seg.text.split("\n"):
                    cleaned = _TITLE_PREFIX_RE.sub("", line).strip()
                    if not cleaned or _EMAIL_OR_AFFIL_RE.search(cleaned):
                        continue
                    if _KEYWORDS_LINE_RE.match(cleaned):
                        continue
                    if 2 <= len(cleaned.split()) <= 25:
                        candidate_title = cleaned
                        candidate_page = seg.page
                        break
                if candidate_title:
                    break
        if candidate_title:
            break

    if not candidate_title:
        return _not_identified_field("title"), None

    evidence = verify_claim(
        candidate_title,
        preprocessed,
        source_index=source_index,
        preferred_page=candidate_page,
    )
    field = ExtractedField(
        field_name="title",
        identified=True,
        value=candidate_title,
        items=[candidate_title],
        page=evidence.page or candidate_page,
        section_name=evidence.section_name or "preamble",
        supporting_passage=evidence.supporting_passage or candidate_title,
        evidence_type=evidence.evidence_type if evidence.evidence_type != "none" else "direct_quote",
        verification_status=evidence.verification_status if evidence.verification_status != "unverified" else "verified",
        confidence=round(max(evidence.similarity_score, 0.85), 4),
        flagged=False,
    )
    return field, evidence


def _extract_named_entities(text: str, pattern: re.Pattern[str]) -> list[str]:
    """Extract unique matched model or dataset names preserving order."""
    seen: set[str] = set()
    results: list[str] = []
    for match in pattern.finditer(text):
        item = match.group(0).strip()
        key = item.lower()
        if key not in seen:
            seen.add(key)
            results.append(item)
    return results


def _extract_field_from_spec(
    spec: _FieldSpec,
    preprocessed: PreprocessedDocument,
    source_index: list[SourcePassage],
) -> tuple[ExtractedField, EvidenceReference | None]:
    """Score candidate passages against section priors and linguistic cues for one field."""
    scored: list[tuple[float, int, SourcePassage]] = []

    for idx, passage in enumerate(source_index):
        if passage.section_name in _EXCLUDED_BODY_SECTIONS:
            continue
        if _KEYWORDS_LINE_RE.search(passage.text):
            continue

        cue_hits = sum(len(pattern.findall(passage.text)) for pattern in spec.cue_patterns)
        in_dedicated = passage.section_name in spec.dedicated_sections
        in_preferred = passage.section_name in spec.preferred_sections

        # Require either an explicit linguistic cue or membership in a dedicated section.
        if cue_hits == 0 and not in_dedicated:
            continue

        score = float(cue_hits)
        if in_dedicated:
            score += 1.5
        elif in_preferred:
            score += 0.6

        scored.append((score, idx, passage))

    if not scored:
        return _not_identified_field(spec.field_name), None

    scored.sort(key=lambda item: (-item[0], item[1]))
    top_entries = scored[: spec.max_items]
    top_passages = [entry[2] for entry in top_entries]

    # Collect named items (models/datasets) when an entity pattern is configured, else sentences.
    extracted_items: list[str] = []
    if spec.entity_pattern is not None:
        for passage in top_passages:
            for item in _extract_named_entities(passage.text, spec.entity_pattern):
                if item.lower() not in {x.lower() for x in extracted_items}:
                    extracted_items.append(item)

    if not extracted_items:
        extracted_items = [p.text for p in top_passages]

    summary_value = (
        ", ".join(extracted_items)
        if spec.entity_pattern is not None and extracted_items != [p.text for p in top_passages]
        else " ".join(p.text for p in top_passages)
    )

    primary = top_passages[0]
    evidence = verify_claim(
        primary.text,
        preprocessed,
        source_index=source_index,
        preferred_page=primary.page,
    )
    confidence = round(min(0.45 + 0.18 * top_entries[0][0], 0.99), 4)

    field = ExtractedField(
        field_name=spec.field_name,
        identified=True,
        value=summary_value,
        items=extracted_items,
        page=evidence.page,
        section_name=evidence.section_name,
        supporting_passage=evidence.supporting_passage,
        evidence_type=evidence.evidence_type,
        verification_status=evidence.verification_status,
        confidence=confidence,
        flagged=evidence.flagged,
    )
    return field, evidence


def _extract_keywords(
    preprocessed: PreprocessedDocument,
    source_index: list[SourcePassage],
    top_k: int = 8,
) -> tuple[ExtractedField, EvidenceReference | None]:
    """Extract keywords from explicit 'Keywords:' lines or spaCy + TF-IDF noun phrases."""
    for passage in source_index:
        match = _KEYWORDS_LINE_RE.search(passage.text)
        if match:
            raw_terms = re.split(r"[;,|]", match.group(1).strip())
            terms = [t.strip(" .") for t in raw_terms if t.strip(" .")][:top_k]
            if terms:
                evidence = verify_claim(
                    passage.text,
                    preprocessed,
                    source_index=source_index,
                    preferred_page=passage.page,
                )
                return (
                    ExtractedField(
                        field_name="keywords",
                        identified=True,
                        value=", ".join(terms),
                        items=terms,
                        page=evidence.page,
                        section_name=evidence.section_name,
                        supporting_passage=evidence.supporting_passage,
                        evidence_type="direct_quote",
                        verification_status="verified",
                        confidence=0.95,
                        flagged=False,
                    ),
                    evidence,
                )

    body_passages = [
        p for p in source_index if p.section_name not in _EXCLUDED_BODY_SECTIONS | {"preamble"}
    ]
    if not body_passages:
        body_passages = source_index
    if not body_passages:
        return _not_identified_field("keywords"), None

    nlp = _load_spacy_nlp()
    combined_body = " ".join(p.text for p in body_passages)
    doc = nlp(combined_body)

    candidate_phrases: list[str] = []
    if doc.has_annotation("DEP"):
        for chunk in doc.noun_chunks:
            words = [
                tok.lemma_.lower() if tok.pos_ != "PROPN" else tok.text.lower()
                for tok in chunk
                if not tok.is_stop and not tok.is_punct and len(tok.text) > 2
            ]
            if 1 <= len(words) <= 3:
                candidate_phrases.append(" ".join(words))

    try:
        vectorizer = TfidfVectorizer(
            stop_words=list(ENGLISH_STOP_WORDS),
            ngram_range=(1, 2),
            max_features=40,
        )
        matrix = vectorizer.fit_transform([p.text for p in body_passages])
        scores = matrix.sum(axis=0).A1
        vocab = vectorizer.get_feature_names_out()
        ranked_tfidf = [
            vocab[idx]
            for idx in scores.argsort()[::-1]
            if not vocab[idx].isdigit() and len(vocab[idx]) > 2
        ]
    except ValueError:
        ranked_tfidf = []

    merged_keywords: list[str] = []
    seen: set[str] = set()
    for term in ranked_tfidf + candidate_phrases:
        norm = term.strip().lower()
        if norm in seen or len(norm) < 3:
            continue
        seen.add(norm)
        merged_keywords.append(term.strip())
        if len(merged_keywords) >= top_k:
            break

    if not merged_keywords:
        return _not_identified_field("keywords"), None

    top_term = merged_keywords[0]
    anchor_passage = next(
        (p for p in body_passages if top_term.lower() in p.text.lower()),
        body_passages[0],
    )
    evidence = verify_claim(
        anchor_passage.text,
        preprocessed,
        source_index=source_index,
        preferred_page=anchor_passage.page,
    )

    return (
        ExtractedField(
            field_name="keywords",
            identified=True,
            value=", ".join(merged_keywords),
            items=merged_keywords,
            page=evidence.page,
            section_name=evidence.section_name,
            supporting_passage=evidence.supporting_passage,
            evidence_type="interpretation",
            verification_status=evidence.verification_status,
            confidence=0.75,
            flagged=evidence.flagged,
        ),
        evidence,
    )


def extract_research_information(
    preprocessed: PreprocessedDocument,
) -> StructuredPaperExtraction:
    """Extract all 12 structured research fields with evidence and page references."""
    source_index = build_source_index(preprocessed)
    evidence_items: list[EvidenceReference] = []

    title_field, title_ev = _extract_title(preprocessed, source_index)
    if title_ev is not None:
        evidence_items.append(title_ev)

    extracted_fields: dict[str, ExtractedField] = {}
    for spec in _FIELD_SPECS:
        field, evidence = _extract_field_from_spec(spec, preprocessed, source_index)
        extracted_fields[spec.field_name] = field
        if evidence is not None:
            evidence_items.append(evidence)

    keywords_field, kw_ev = _extract_keywords(preprocessed, source_index)
    if kw_ev is not None:
        evidence_items.append(kw_ev)

    return StructuredPaperExtraction(
        title=title_field,
        research_problem=extracted_fields["research_problem"],
        objectives=extracted_fields["objectives"],
        research_questions=extracted_fields["research_questions"],
        methodology=extracted_fields["methodology"],
        datasets=extracted_fields["datasets"],
        models=extracted_fields["models"],
        main_findings=extracted_fields["main_findings"],
        contributions=extracted_fields["contributions"],
        limitations=extracted_fields["limitations"],
        future_work=extracted_fields["future_work"],
        keywords=keywords_field,
        evidence_items=evidence_items,
    )
