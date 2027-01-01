"""Safe academic paper URL & arXiv source retrieval (LaTeX .tex archives and PDFs)."""

from dataclasses import dataclass
import gzip
import io
import ipaddress
from pathlib import Path, PurePosixPath
import re
import socket
import tarfile
from urllib.parse import unquote, urlparse

import httpx

from app.config import settings
from app.schemas.document import SourceType, SupportedFormat
from app.services.exceptions import DocumentExtractionError, DocumentValidationError


_ARXIV_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Modern IDs: 2301.07041 or 2301.07041v2
    re.compile(
        r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf|e-print|src)/"
        r"(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?/?$",
        re.IGNORECASE,
    ),
    # Legacy IDs: hep-th/9901001 or cs/0601001v1
    re.compile(
        r"^https?://(?:export\.)?arxiv\.org/(?:abs|pdf|e-print|src)/"
        r"([a-z-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)(?:\.pdf)?/?$",
        re.IGNORECASE,
    ),
)

_TEX_INPUT_RE = re.compile(r"\\(?:input|include)\{([^{}]+)\}")
_REQUEST_HEADERS = {"User-Agent": "ResearchLens/0.2 (Academic Paper Analyzer)"}


@dataclass(frozen=True)
class FetchedDocument:
    """Result of retrieving an academic document from a URL or arXiv identifier."""

    saved_path: Path
    original_filename: str
    file_format: SupportedFormat
    file_size_bytes: int
    source_type: SourceType
    source_url: str


def extract_arxiv_id(url: str) -> str | None:
    """Extract an arXiv paper identifier from an arXiv URL, or return None."""
    cleaned = url.strip()
    for pattern in _ARXIV_PATTERNS:
        match = pattern.match(cleaned)
        if match:
            return match.group(1)
    return None


def _validate_public_http_url(url: str) -> str:
    """Validate HTTP/HTTPS scheme and block loopback/private/link-local hosts (SSRF guard)."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise DocumentValidationError("URL must be a valid http:// or https:// address.")

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise DocumentValidationError("URL must include a valid hostname.")
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise DocumentValidationError("Local or private network URLs are not permitted.")

    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None

    if ip is not None:
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise DocumentValidationError("Private or loopback IP addresses are not permitted.")
    else:
        # Hostname is a domain name; resolve DNS if available and block private targets.
        try:
            infos = socket.getaddrinfo(hostname, None)
            for info in infos:
                resolved_ip = ipaddress.ip_address(info[4][0])
                if (
                    resolved_ip.is_private
                    or resolved_ip.is_loopback
                    or resolved_ip.is_link_local
                    or resolved_ip.is_reserved
                ):
                    raise DocumentValidationError("URL resolves to a restricted network address.")
        except socket.gaierror:
            # Allow httpx to raise a clean connection error if DNS fails during fetch.
            pass

    return cleaned


def _resolve_tex_inputs(
    content: str,
    tex_files: dict[str, str],
    base_dir: PurePosixPath,
    visited: set[str],
    depth: int = 0,
) -> str:
    """Inline local ``\\input{...}`` / ``\\include{...}`` references inside an arXiv archive."""
    if depth > 4:
        return content

    def _replace(match: re.Match[str]) -> str:
        raw_target = match.group(1).strip()
        candidate_rel = (base_dir / raw_target).as_posix().lstrip("./")
        candidates = [candidate_rel, f"{candidate_rel}.tex", raw_target, f"{raw_target}.tex"]
        for cand in candidates:
            if cand in tex_files and cand not in visited:
                visited.add(cand)
                nested_dir = PurePosixPath(cand).parent
                return _resolve_tex_inputs(tex_files[cand], tex_files, nested_dir, visited, depth + 1)
        return match.group(0)

    return _TEX_INPUT_RE.sub(_replace, content)


def _extract_tex_from_tar_bytes(archive_bytes: bytes, max_bytes: int) -> str:
    """Safely read and assemble the main LaTeX document from an arXiv tar/tar.gz archive."""
    tex_files: dict[str, str] = {}
    total_uncompressed = 0

    try:
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                norm_name = PurePosixPath(member.name).as_posix().lstrip("./")
                if ".." in PurePosixPath(norm_name).parts:
                    continue
                if not norm_name.lower().endswith(".tex"):
                    continue

                total_uncompressed += member.size
                if total_uncompressed > max_bytes:
                    raise DocumentValidationError("Extracted LaTeX source archive exceeds size limit.")

                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                raw = extracted.read()
                if b"\x00" in raw:
                    continue
                tex_files[norm_name] = raw.decode("utf-8", errors="replace")
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise DocumentExtractionError(f"Failed to read LaTeX source archive: {exc}") from exc

    if not tex_files:
        raise DocumentExtractionError("Archive did not contain any readable .tex source files.")

    # Pick the root document (contains \begin{document} or \documentclass), else the largest .tex file.
    root_name = next(
        (name for name, body in tex_files.items() if "\\begin{document}" in body),
        None,
    )
    if root_name is None:
        root_name = next(
            (name for name, body in tex_files.items() if "\\documentclass" in body),
            None,
        )
    if root_name is None:
        root_name = max(tex_files, key=lambda name: len(tex_files[name]))

    visited = {root_name}
    assembled = _resolve_tex_inputs(
        tex_files[root_name],
        tex_files,
        PurePosixPath(root_name).parent,
        visited,
    )
    return assembled


def _detect_format_from_response(
    url: str,
    content_type: str,
    content_disposition: str,
    payload: bytes,
) -> tuple[SupportedFormat, bytes]:
    """Infer document format from magic bytes, headers, or URL extension."""
    # 1. Magic-byte detection for PDF, ZIP/DOCX, and GZIP/TAR archives.
    if b"%PDF-" in payload[:1024]:
        return "pdf", payload

    if payload.startswith(b"PK\x03\x04"):
        return "docx", payload

    # Check gzip-compressed single .tex or tar archive (arXiv e-print format).
    if payload.startswith(b"\x1f\x8b") or tarfile.is_tarfile(io.BytesIO(payload)):
        try:
            assembled_tex = _extract_tex_from_tar_bytes(payload, settings.max_file_size_bytes)
            return "tex", assembled_tex.encode("utf-8")
        except DocumentExtractionError:
            if payload.startswith(b"\x1f\x8b"):
                try:
                    decompressed = gzip.decompress(payload)
                    if b"\\documentclass" in decompressed or b"\\begin{document}" in decompressed:
                        return "tex", decompressed
                except OSError:
                    pass
            raise

    # 2. Check Content-Disposition filename or URL path extension for text formats.
    disp_match = re.search(r'filename="?([^";]+)"?', content_disposition, re.IGNORECASE)
    candidate_name = unquote(disp_match.group(1)) if disp_match else urlparse(url).path
    suffix = Path(candidate_name).suffix.lower()

    if suffix == ".tex" or b"\\documentclass" in payload[:4096] or b"\\begin{document}" in payload[:4096]:
        return "tex", payload
    if suffix == ".md" or "text/markdown" in content_type:
        return "md", payload
    if suffix == ".txt" or "text/plain" in content_type:
        return "txt", payload
    if suffix == ".docx":
        return "docx", payload
    if suffix == ".pdf" or "application/pdf" in content_type:
        return "pdf", payload

    raise DocumentValidationError(
        "Remote URL did not return a supported document format (PDF, DOCX, TXT, MD, or TEX)."
    )


def _download_bytes_with_limit(
    client: httpx.Client,
    url: str,
    max_bytes: int,
) -> tuple[bytes, str, str]:
    """Stream a remote URL response into memory while enforcing max size."""
    try:
        with client.stream("GET", url, follow_redirects=True) as response:
            response.raise_for_status()
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise DocumentValidationError(
                        f"Downloaded file exceeds the {max_bytes / (1024 * 1024):.1f} MB limit."
                    )
                chunks.append(chunk)

            if total == 0:
                raise DocumentValidationError("Remote URL returned an empty response.")

            content_type = response.headers.get("content-type", "").lower()
            content_disp = response.headers.get("content-disposition", "")
            return b"".join(chunks), content_type, content_disp
    except httpx.HTTPStatusError as exc:
        raise DocumentExtractionError(
            f"Remote server returned HTTP {exc.response.status_code} for '{url}'."
        ) from exc
    except httpx.HTTPError as exc:
        raise DocumentExtractionError(f"Failed to download document from '{url}': {exc}") from exc


def _save_fetched_bytes(
    paper_id: str,
    original_filename: str,
    file_format: SupportedFormat,
    processed_bytes: bytes,
    source_type: SourceType,
    source_url: str,
) -> FetchedDocument:
    """Persist retrieved bytes to uploads/ and return FetchedDocument metadata."""
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.upload_dir / f"{paper_id}.{file_format}"
    dest.write_bytes(processed_bytes)
    return FetchedDocument(
        saved_path=dest,
        original_filename=original_filename,
        file_format=file_format,
        file_size_bytes=len(processed_bytes),
        source_type=source_type,
        source_url=source_url,
    )


def fetch_document_from_url(
    url: str,
    paper_id: str,
    prefer_source: bool = True,
    client: httpx.Client | None = None,
) -> FetchedDocument:
    """Retrieve a paper from an arXiv URL or direct document URL and save it to uploads."""
    cleaned = url.strip()
    if cleaned.lower().startswith("arxiv:"):
        cleaned = f"https://arxiv.org/abs/{cleaned.split(':', 1)[1].strip()}"

    validated_url = _validate_public_http_url(cleaned)
    arxiv_id = extract_arxiv_id(validated_url)
    max_bytes = settings.max_file_size_bytes

    owns_client = client is None
    active_client = (
        client
        if client is not None
        else httpx.Client(timeout=30.0, headers=_REQUEST_HEADERS)
    )

    try:
        if arxiv_id is not None:
            safe_stem = arxiv_id.replace("/", "_")
            explicit_pdf = "/pdf/" in urlparse(validated_url).path.lower()
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

            if prefer_source and not explicit_pdf:
                eprint_url = f"https://arxiv.org/e-print/{arxiv_id}"
                try:
                    payload, content_type, content_disp = _download_bytes_with_limit(
                        active_client, eprint_url, max_bytes
                    )
                    file_format, processed_bytes = _detect_format_from_response(
                        validated_url, content_type, content_disp, payload
                    )
                    return _save_fetched_bytes(
                        paper_id=paper_id,
                        original_filename=f"arxiv_{safe_stem}.{file_format}",
                        file_format=file_format,
                        processed_bytes=processed_bytes,
                        source_type="arxiv_url",
                        source_url=validated_url,
                    )
                except (DocumentExtractionError, DocumentValidationError):
                    pass

            payload, content_type, content_disp = _download_bytes_with_limit(
                active_client, pdf_url, max_bytes
            )
            file_format, processed_bytes = _detect_format_from_response(
                pdf_url, content_type, content_disp, payload
            )
            return _save_fetched_bytes(
                paper_id=paper_id,
                original_filename=f"arxiv_{safe_stem}.{file_format}",
                file_format=file_format,
                processed_bytes=processed_bytes,
                source_type="arxiv_url",
                source_url=validated_url,
            )

        # Generic academic paper URL (direct PDF, TEX, MD, TXT, or DOCX).
        payload, content_type, content_disp = _download_bytes_with_limit(
            active_client, validated_url, max_bytes
        )
        file_format, processed_bytes = _detect_format_from_response(
            validated_url, content_type, content_disp, payload
        )

        url_name = Path(unquote(urlparse(validated_url).path)).name
        stem = Path(url_name).stem if url_name else "imported_paper"
        return _save_fetched_bytes(
            paper_id=paper_id,
            original_filename=f"{stem}.{file_format}",
            file_format=file_format,
            processed_bytes=processed_bytes,
            source_type="url",
            source_url=validated_url,
        )
    finally:
        if owns_client:
            active_client.close()
