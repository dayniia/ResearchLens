"""Sentence-aware text chunking with section and page reference preservation."""

import re
import zipfile

import nltk

from app.schemas.document import DocumentExtractionResult
from app.schemas.preprocessing import DetectedSection, PreprocessedDocument, TextChunk
from app.services.section_detector import detect_sections
from app.services.text_preprocessor import preprocess_pages


_ABBREVIATIONS = frozenset(
    {
        "al",
        "approx",
        "cf",
        "dr",
        "e.g",
        "eg",
        "eq",
        "etc",
        "fig",
        "figs",
        "i.e",
        "ie",
        "inc",
        "mr",
        "mrs",
        "ms",
        "no",
        "prof",
        "ref",
        "sec",
        "tab",
        "vol",
        "vs",
    }
)

_CANDIDATE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _nltk_punkt_available() -> bool:
    """Return True if an NLTK Punkt sentence tokenizer model is available and readable."""
    for resource in ("tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(resource)
            return True
        except (LookupError, OSError, zipfile.BadZipFile):
            continue
    return False


def split_sentences(text: str) -> list[str]:
    """Split text into sentences using NLTK Punkt when available, with an offline fallback."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if _nltk_punkt_available():
        try:
            return [s.strip() for s in nltk.sent_tokenize(cleaned) if s.strip()]
        except (LookupError, OSError, zipfile.BadZipFile):
            pass

    sentences: list[str] = []
    for paragraph in re.split(r"\n{2,}", cleaned):
        para_text = " ".join(line.strip() for line in paragraph.split("\n") if line.strip())
        if not para_text:
            continue

        parts = _CANDIDATE_SPLIT_RE.split(para_text)
        buffer = ""
        for part in parts:
            if not buffer:
                buffer = part
                continue

            last_token = buffer.rstrip(".!?").rsplit(None, 1)[-1].lower()
            if last_token in _ABBREVIATIONS or re.fullmatch(r"\d+", last_token):
                buffer = f"{buffer} {part}"
            else:
                sentences.append(buffer.strip())
                buffer = part

        if buffer.strip():
            sentences.append(buffer.strip())

    return sentences


def _split_oversized_sentence(page: int, sentence: str, max_words: int) -> list[tuple[int, str]]:
    """Break a single extra-long sentence into word-bounded pieces."""
    words = sentence.split()
    return [
        (page, " ".join(words[i : i + max_words]))
        for i in range(0, len(words), max_words)
    ]


def _build_chunk(
    chunk_id: int,
    section: DetectedSection,
    units: list[tuple[int, str]],
) -> TextChunk:
    """Create a TextChunk from a list of ``(page_number, sentence_text)`` units."""
    text = " ".join(sentence for _, sentence in units).strip()
    pages = sorted({page for page, _ in units})
    return TextChunk(
        chunk_id=chunk_id,
        section_name=section.canonical_name,
        section_heading=section.heading,
        page_numbers=pages,
        primary_page=pages[0],
        word_count=len(text.split()),
        char_count=len(text),
        text=text,
    )


def chunk_sections(
    sections: list[DetectedSection],
    max_words: int = 220,
    overlap_words: int = 40,
) -> list[TextChunk]:
    """Chunk detected sections without crossing section boundaries or losing page references."""
    if max_words <= 0:
        raise ValueError("max_words must be positive.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and strictly less than max_words.")

    chunks: list[TextChunk] = []

    for section in sections:
        sentence_units: list[tuple[int, str]] = []
        for seg in section.page_segments:
            for sentence in split_sentences(seg.text):
                if len(sentence.split()) > max_words:
                    sentence_units.extend(_split_oversized_sentence(seg.page, sentence, max_words))
                else:
                    sentence_units.append((seg.page, sentence))

        if not sentence_units:
            continue

        current_units: list[tuple[int, str]] = []
        current_words = 0

        for page, sentence in sentence_units:
            sent_words = len(sentence.split())
            if current_units and current_words + sent_words > max_words:
                chunks.append(_build_chunk(len(chunks) + 1, section, current_units))

                # Carry trailing sentences up to overlap_words into the next chunk.
                overlap_units: list[tuple[int, str]] = []
                overlap_count = 0
                for prev_page, prev_sent in reversed(current_units):
                    prev_len = len(prev_sent.split())
                    if overlap_count + prev_len > overlap_words:
                        break
                    overlap_units.insert(0, (prev_page, prev_sent))
                    overlap_count += prev_len

                current_units = overlap_units
                current_words = overlap_count

            current_units.append((page, sentence))
            current_words += sent_words

        if current_units:
            chunks.append(_build_chunk(len(chunks) + 1, section, current_units))

    return chunks


def preprocess_document(
    extraction: DocumentExtractionResult,
    max_words: int = 220,
    overlap_words: int = 40,
) -> PreprocessedDocument:
    """Run the full Phase 2 pipeline: clean pages, detect sections, and build chunks."""
    cleaned_pages = preprocess_pages(extraction.pages, file_format=extraction.file_format)
    sections = detect_sections(cleaned_pages, file_format=extraction.file_format)
    chunks = chunk_sections(sections, max_words=max_words, overlap_words=overlap_words)
    total_words = sum(section.word_count for section in sections)

    return PreprocessedDocument(
        file_format=extraction.file_format,
        location_type=extraction.location_type,
        cleaned_pages=cleaned_pages,
        sections=sections,
        chunks=chunks,
        total_words=total_words,
    )
