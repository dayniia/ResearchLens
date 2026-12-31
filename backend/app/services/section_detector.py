"""Academic paper section identification preserving page-level provenance."""

import re

from app.schemas.document import PageContent, SupportedFormat
from app.schemas.preprocessing import DetectedSection
from app.services.text_preprocessor import strip_inline_markup


_SECTION_ALIASES: dict[str, str] = {
    "abstract": "abstract",
    "summary": "abstract",
    "introduction": "introduction",
    "background": "introduction",
    "overview": "introduction",
    "related work": "related_work",
    "related works": "related_work",
    "prior work": "related_work",
    "background and related work": "related_work",
    "literature review": "literature_review",
    "theoretical background": "literature_review",
    "state of the art": "literature_review",
    "methodology": "methodology",
    "methods": "methodology",
    "method": "methodology",
    "materials and methods": "methodology",
    "proposed method": "methodology",
    "proposed methodology": "methodology",
    "approach": "methodology",
    "experimental setup": "methodology",
    "system architecture": "methodology",
    "implementation": "methodology",
    "results": "results",
    "findings": "results",
    "main findings": "results",
    "experiments": "results",
    "experimental results": "results",
    "evaluation": "results",
    "results and evaluation": "results",
    "discussion": "discussion",
    "analysis": "discussion",
    "results and discussion": "discussion",
    "implications": "discussion",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
    "concluding remarks": "conclusion",
    "summary and conclusion": "conclusion",
    "conclusion and future work": "conclusion",
    "conclusions and future work": "conclusion",
    "limitations": "limitations",
    "threats to validity": "limitations",
    "limitations and future work": "limitations",
    "limitations and ethical considerations": "limitations",
    "future work": "future_work",
    "future directions": "future_work",
    "future research": "future_work",
    "future research directions": "future_work",
    "references": "references",
    "bibliography": "references",
    "works cited": "references",
    "acknowledgments": "acknowledgments",
    "acknowledgements": "acknowledgments",
    "appendix": "appendix",
}

_LATEX_SECTION_RE = re.compile(r"^\\(sub)*section\*?\{([^{}]+)\}\s*$")
_LATEX_BEGIN_ABSTRACT_RE = re.compile(r"^\\begin\{abstract\}\s*$")
_LATEX_END_ABSTRACT_RE = re.compile(r"^\\end\{abstract\}\s*$")
_LATEX_TITLE_RE = re.compile(r"^\\title\{([^{}]+)\}\s*$")
_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_INLINE_ABSTRACT_RE = re.compile(r"^(abstract|summary)\s*[:\-—]\s*(.+)$", re.IGNORECASE)
_NUMBER_PREFIX_RE = re.compile(
    r"^(?:(\d+(?:\.\d+)*)\.?\s+|([IVXLCDM]+)\.\s+|([A-Z])\.\s+)(.+)$"
)


def _normalize_heading_key(title: str) -> str:
    """Normalize a heading title for canonical lookup."""
    stripped = title.strip().rstrip(":").strip()
    stripped = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", stripped)
    stripped = re.sub(r"^[IVXLCDM]+\.\s+", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s+", " ", stripped)
    return stripped.lower()


def _lookup_canonical_name(title: str) -> str | None:
    """Return the canonical section name if the heading matches known academic sections."""
    key = _normalize_heading_key(title)
    if key in _SECTION_ALIASES:
        return _SECTION_ALIASES[key]

    # Handle combined headings such as "Method and Evaluation" or "Discussion & Limitations".
    for separator in (" and ", " & "):
        if separator in key:
            first_part = key.split(separator, 1)[0].strip()
            if first_part in _SECTION_ALIASES:
                return _SECTION_ALIASES[first_part]
    return None


def _looks_like_plain_heading(line: str) -> tuple[bool, bool]:
    """Heuristic check for unformatted PDF/DOCX/TXT headings.

    Returns ``(is_heading, is_subsection)``.
    """
    stripped = line.strip()
    if not stripped or len(stripped) > 85 or len(stripped.split()) > 10:
        return False, False
    if stripped.endswith((".", "?", ";", ",")):
        return False, False

    num_match = _NUMBER_PREFIX_RE.match(stripped)
    if num_match:
        arabic_num = num_match.group(1)
        body = num_match.group(4).strip()
        if not body or not body[0].isalpha():
            return False, False
        is_sub = bool(arabic_num and "." in arabic_num)
        return True, is_sub

    if _lookup_canonical_name(stripped) is not None:
        # Avoid matching ordinary capitalized phrases unless short and title/upper case.
        words = stripped.rstrip(":").split()
        if len(words) <= 5 and all(w[0].isupper() or w.lower() in {"and", "of", "the", "to", "in"} for w in words):
            return True, False

    if stripped.isupper() and len(stripped) >= 4 and any(ch.isalpha() for ch in stripped):
        return True, False

    return False, False


def _parse_heading_line(
    line: str,
    file_format: SupportedFormat,
    current_canonical: str,
) -> tuple[str, str, str | None] | None:
    """Inspect a line for a section boundary.

    Returns ``(canonical_name, display_heading, inline_body)`` or ``None``.
    """
    stripped = line.strip()
    if not stripped:
        return None

    inline_abs = _INLINE_ABSTRACT_RE.match(stripped)
    if inline_abs:
        return "abstract", inline_abs.group(1).title(), inline_abs.group(2).strip()

    if file_format == "tex":
        if _LATEX_BEGIN_ABSTRACT_RE.match(stripped):
            return "abstract", "Abstract", None
        latex_sec = _LATEX_SECTION_RE.match(stripped)
        if latex_sec:
            is_sub = latex_sec.group(1) is not None
            raw_title = latex_sec.group(2).strip()
            canonical = _lookup_canonical_name(raw_title)
            if is_sub and (canonical is None or canonical == current_canonical):
                return None
            return canonical or "other", raw_title, None

    md_match = _MARKDOWN_HEADING_RE.match(stripped)
    if md_match:
        hashes, raw_title = md_match.group(1), md_match.group(2).strip()
        is_sub = len(hashes) >= 3
        canonical = _lookup_canonical_name(raw_title)
        if is_sub and (canonical is None or canonical == current_canonical):
            return None
        if len(hashes) == 1 and canonical is None and current_canonical == "preamble":
            # Top-level Markdown `# Paper Title` stays as preamble title text rather than a section.
            return None
        return canonical or "other", raw_title, None

    is_heading, is_sub = _looks_like_plain_heading(stripped)
    if is_heading:
        canonical = _lookup_canonical_name(stripped)
        if is_sub and (canonical is None or canonical == current_canonical):
            return None
        if canonical is None and current_canonical == "preamble" and not _NUMBER_PREFIX_RE.match(stripped):
            return None
        return canonical or "other", stripped.rstrip(":"), None

    return None


def _build_section(
    section_id: int,
    canonical_name: str,
    heading: str,
    page_lines: dict[int, list[str]],
    file_format: SupportedFormat,
) -> DetectedSection | None:
    """Assemble a DetectedSection from page-keyed lines while cleaning inline markup."""
    segments: list[PageContent] = []
    for page_num in sorted(page_lines):
        joined = "\n".join(page_lines[page_num]).strip()
        cleaned = strip_inline_markup(joined, file_format=file_format)
        if cleaned:
            segments.append(PageContent(page=page_num, text=cleaned))

    if not segments:
        return None

    full_text = "\n\n".join(seg.text for seg in segments)
    pages = [seg.page for seg in segments]
    return DetectedSection(
        section_id=section_id,
        canonical_name=canonical_name,
        heading=strip_inline_markup(heading, file_format=file_format) or heading,
        start_page=pages[0],
        end_page=pages[-1],
        pages=pages,
        page_segments=segments,
        text=full_text,
        word_count=len(full_text.split()),
    )


def detect_sections(
    cleaned_pages: list[PageContent],
    file_format: SupportedFormat = "pdf",
) -> list[DetectedSection]:
    """Segment preprocessed pages into academic sections while keeping page references."""
    if not cleaned_pages:
        return []

    raw_sections: list[tuple[str, str, dict[int, list[str]]]] = [
        ("preamble", "Document Header", {})
    ]

    for page_item in cleaned_pages:
        page_num = page_item.page
        for line in page_item.text.split("\n"):
            stripped = line.strip()
            if not stripped:
                current_map = raw_sections[-1][2]
                if page_num in current_map and current_map[page_num]:
                    current_map[page_num].append("")
                continue

            if file_format == "tex" and _LATEX_END_ABSTRACT_RE.match(stripped):
                continue

            if file_format == "tex":
                title_match = _LATEX_TITLE_RE.match(stripped)
                if title_match:
                    raw_sections[-1][2].setdefault(page_num, []).append(title_match.group(1).strip())
                    continue

            current_canonical = raw_sections[-1][0]
            parsed = _parse_heading_line(stripped, file_format=file_format, current_canonical=current_canonical)
            if parsed is not None:
                canonical_name, heading, inline_body = parsed
                page_map: dict[int, list[str]] = {}
                if inline_body:
                    page_map[page_num] = [inline_body]
                raw_sections.append((canonical_name, heading, page_map))
            else:
                raw_sections[-1][2].setdefault(page_num, []).append(stripped)

    detected: list[DetectedSection] = []
    for canonical_name, heading, page_map in raw_sections:
        built = _build_section(
            section_id=len(detected) + 1,
            canonical_name=canonical_name,
            heading=heading,
            page_lines=page_map,
            file_format=file_format,
        )
        if built is not None:
            detected.append(built)

    return detected
