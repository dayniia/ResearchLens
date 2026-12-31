"""Text cleaning and normalization utilities for extracted academic documents."""

import re
import unicodedata

from app.schemas.document import PageContent, SupportedFormat


_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " - ",
        "\u00a0": " ",
        "\u00ad": "",
        "\u200b": "",
        "\ufeff": "",
    }
)

_COMPOUND_HYPHEN_PREFIXES = frozenset(
    {
        "cross",
        "end",
        "high",
        "long",
        "low",
        "multi",
        "non",
        "open",
        "post",
        "pre",
        "real",
        "self",
        "short",
        "state",
        "well",
    }
)

_HYPHEN_BREAK_PATTERN = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
_BULLET_OR_LIST_PATTERN = re.compile(r"^\s*(?:[-*•●]|\d+[.)]|\([a-zA-Z0-9]+\))\s+")
_HEADING_LIKE_PATTERN = re.compile(
    r"^(?:#{1,6}\s+|\\(?:sub)*section\*?\{|\\begin\{abstract\}|"
    r"(?:\d+(?:\.\d+)*\.?\s+|[IVXLCDM]+\.\s+)[A-Z][A-Za-z0-9\s,&:-]{2,70}$|"
    r"[A-Z][A-Z\s,&:-]{3,50}$)"
)
_INLINE_ABSTRACT_LINE_RE = re.compile(r"^(?:abstract|summary)\s*[:\-—]", re.IGNORECASE)
_SENTENCE_END_PATTERN = re.compile(r'[.!?]["\')\]]*$')

_LATEX_INLINE_UNWRAP = re.compile(
    r"\\(?:textbf|textit|emph|underline|texttt|text|mathrm|mathsf)\{([^{}]*)\}"
)
_LATEX_CITE_PATTERN = re.compile(r"\\cite[pt]?\{([^}]*)\}")
_LATEX_REF_PATTERN = re.compile(r"\\(?:ref|eqref|autoref)\{([^}]*)\}")
_MARKDOWN_INLINE_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MARKDOWN_EMPHASIS = re.compile(r"(\*\*|__|\*|_|`)(.+?)\1")


def normalize_unicode(text: str) -> str:
    """Apply NFKC normalization and convert smart typography to clean ASCII."""
    normalized = unicodedata.normalize("NFKC", text)
    return normalized.translate(_UNICODE_REPLACEMENTS)


def fix_hyphenated_line_breaks(text: str) -> str:
    """Rejoin words split by line-ending hyphenation while keeping compound prefixes."""

    def _replace(match: re.Match[str]) -> str:
        prefix, suffix = match.group(1), match.group(2)
        if prefix.lower() in _COMPOUND_HYPHEN_PREFIXES:
            return f"{prefix}-{suffix}"
        return f"{prefix}{suffix}"

    return _HYPHEN_BREAK_PATTERN.sub(_replace, text)


def _is_standalone_line(line: str) -> bool:
    """Return True if a line is a heading, list item, or table row that must stay on its own line."""
    stripped = line.strip()
    if not stripped:
        return True
    if stripped.startswith("|") or _BULLET_OR_LIST_PATTERN.match(stripped):
        return True
    if _HEADING_LIKE_PATTERN.match(stripped):
        return True
    return False


def merge_broken_line_wraps(text: str) -> str:
    """Join hard-wrapped PDF/text lines inside paragraphs while preserving structure."""
    lines = text.split("\n")
    merged: list[str] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if merged and merged[-1] != "":
                merged.append("")
            continue

        if (
            not merged
            or merged[-1] == ""
            or _is_standalone_line(line)
            or _is_standalone_line(merged[-1])
            or _INLINE_ABSTRACT_LINE_RE.match(line)
        ):
            merged.append(line)
            continue

        # Keep explicit sentence boundaries intact if the next line looks like a heading,
        # otherwise join soft-wrapped lines inside the same paragraph.
        if _SENTENCE_END_PATTERN.search(merged[-1]) and len(line) < 45 and line[:1].isupper() and not line.endswith("."):
            merged.append(line)
        else:
            merged[-1] = f"{merged[-1]} {line}"

    return "\n".join(merged)


def clean_whitespace(text: str) -> str:
    """Collapse redundant spaces and normalize paragraph breaks to at most two newlines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    collapsed = "\n".join(lines)
    collapsed = re.sub(r"\n{3,}", "\n\n", collapsed)
    return collapsed.strip()


def strip_inline_markup(text: str, file_format: SupportedFormat) -> str:
    """Remove lightweight inline Markdown/LaTeX markup to produce readable NLP text."""
    cleaned = text
    if file_format == "tex":
        # Unwrap nested inline formatting up to two passes.
        for _ in range(2):
            cleaned = _LATEX_INLINE_UNWRAP.sub(r"\1", cleaned)
        cleaned = _LATEX_CITE_PATTERN.sub("[citation]", cleaned)
        cleaned = _LATEX_REF_PATTERN.sub("[ref]", cleaned)
        cleaned = cleaned.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
        cleaned = re.sub(r"\\(?:maketitle|tableofcontents|newpage|clearpage)\b", "", cleaned)
        cleaned = re.sub(r"\\(?:begin|end)\{(?:itemize|enumerate|center|figure|table)\}", "", cleaned)
        cleaned = re.sub(r"\\item\b\s*", "- ", cleaned)
    elif file_format == "md":
        cleaned = _MARKDOWN_INLINE_LINK.sub(r"\1", cleaned)
        cleaned = _MARKDOWN_EMPHASIS.sub(r"\2", cleaned)
    return clean_whitespace(cleaned)


def preprocess_text(text: str, file_format: SupportedFormat = "pdf") -> str:
    """Clean raw extracted text while preserving section headings for section detection."""
    _ = file_format
    cleaned = normalize_unicode(text)
    cleaned = clean_whitespace(cleaned)
    cleaned = fix_hyphenated_line_breaks(cleaned)
    cleaned = merge_broken_line_wraps(cleaned)
    return clean_whitespace(cleaned)


def preprocess_pages(
    pages: list[PageContent],
    file_format: SupportedFormat = "pdf",
) -> list[PageContent]:
    """Clean each extracted page/segment while preserving its original 1-based page number."""
    cleaned_pages: list[PageContent] = []
    for item in pages:
        cleaned_text = preprocess_text(item.text, file_format=file_format)
        if cleaned_text:
            cleaned_pages.append(PageContent(page=item.page, text=cleaned_text))
    return cleaned_pages
