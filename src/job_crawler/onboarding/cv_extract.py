"""Plain-text CV extraction for .pdf, .md, and .txt files."""

from __future__ import annotations

import contextlib
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from job_crawler.llm.openai_client import _suppress_sdk_logs

SUPPORTED_CV_EXTENSIONS = frozenset({".pdf", ".md", ".txt"})
DEFAULT_MAX_CV_BYTES = 20 * 1024 * 1024
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


class CVExtractionError(ValueError):
    """Raised when a CV file cannot be located, validated, read, or extracted."""


@dataclass(frozen=True)
class ExtractedCV:
    path: Path
    filename: str
    extension: str
    text: str
    char_count: int
    page_count: int | None = None


def _clean_extracted_text(raw: str) -> str:
    norm = raw.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    return _EXCESS_BLANK_LINES_RE.sub("\n\n", "\n".join(ln.rstrip() for ln in norm.split("\n")).strip())


@contextlib.contextmanager
def _suppress_pypdf_logs() -> Iterator[None]:
    """Suppress pypdf and all existing/dynamic pypdf.* logs, including logging.lastResort."""
    saved: list[tuple[logging.Logger, int]] = []
    seen: set[int] = set()
    for name in ("pypdf", *(n for n in list(logging.root.manager.loggerDict) if n == "pypdf" or n.startswith("pypdf."))):
        obj = logging.root.manager.loggerDict.get(name) if name != "pypdf" else logging.getLogger("pypdf")
        if isinstance(obj, logging.Logger) and id(obj) not in seen:
            seen.add(id(obj))
            saved.append((obj, obj.level))
            obj.setLevel(logging.CRITICAL + 1)

    class _DropPypdf(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return record.name != "pypdf" and not record.name.startswith("pypdf.")

    last_resort = logging.lastResort
    drop_filter = _DropPypdf()
    if last_resort is not None:
        last_resort.addFilter(drop_filter)
    try:
        with _suppress_sdk_logs(("pypdf",), logging.CRITICAL):
            yield
    finally:
        if last_resort is not None:
            last_resort.removeFilter(drop_filter)
        for logger, level in saved:
            logger.setLevel(level)


def _extract_pdf_text(path: Path) -> tuple[str, int]:
    try:
        with _suppress_pypdf_logs(), path.open("rb") as fh:
            if not fh.read(1024).startswith(b"%PDF-"):
                raise CVExtractionError(f"Failed to parse PDF CV '{path.name}': file is malformed or unreadable.")
            fh.seek(0)
            reader = PdfReader(fh)
            if reader.is_encrypted:
                try:
                    decrypted = reader.decrypt("")
                except Exception:
                    raise CVExtractionError(f"CV PDF '{path.name}' is encrypted and cannot be read.") from None
                if not decrypted:
                    raise CVExtractionError(f"CV PDF '{path.name}' is password-protected and cannot be read.")
            pages = [t for p in reader.pages if (t := p.extract_text() or "").strip()]
            return "\n\n".join(pages), len(reader.pages)
    except CVExtractionError:
        raise
    except OSError:
        raise CVExtractionError(f"Could not read PDF CV '{path.name}'.") from None
    except (PyPdfError, ValueError, KeyError, IndexError, TypeError, NotImplementedError):
        raise CVExtractionError(f"Failed to parse PDF CV '{path.name}': file is malformed or unreadable.") from None


def extract_cv(path: Path | str, *, max_bytes: int = DEFAULT_MAX_CV_BYTES) -> ExtractedCV:
    """Validate and extract clean plain text from a .pdf, .md, or .txt CV."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    cv_path = Path(path).expanduser()
    try:
        exists = cv_path.exists()
    except OSError as exc:
        raise CVExtractionError(f"Could not access CV path '{cv_path}': {exc}") from exc
    if not exists:
        raise CVExtractionError(f"CV file not found: {cv_path}")
    if not cv_path.is_file():
        raise CVExtractionError(f"CV path is not a regular file: {cv_path}")
    if (ext := cv_path.suffix.lower()) not in SUPPORTED_CV_EXTENSIONS:
        raise CVExtractionError(f"Unsupported CV file extension '{ext or '(none)'}' for '{cv_path.name}'. Supported formats: {', '.join(sorted(SUPPORTED_CV_EXTENSIONS))}.")
    try:
        size = cv_path.stat().st_size
    except OSError as exc:
        raise CVExtractionError(f"Could not inspect CV file '{cv_path.name}': {exc}") from exc
    if size == 0:
        raise CVExtractionError(f"CV file '{cv_path.name}' is empty.")
    if size > max_bytes:
        raise CVExtractionError(f"CV file '{cv_path.name}' is too large ({size:,} bytes; limit {max_bytes:,} bytes).")

    page_count: int | None = None
    if ext == ".pdf":
        raw_text, page_count = _extract_pdf_text(cv_path)
    else:
        try:
            raw_text = cv_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise CVExtractionError(f"CV file '{cv_path.name}' is not valid UTF-8 text.") from exc
        except OSError as exc:
            raise CVExtractionError(f"Could not read CV file '{cv_path.name}': {exc}") from exc

    if not (cleaned := _clean_extracted_text(raw_text)):
        hint = " If this PDF is a scanned image without selectable text, export it as .txt or .md first." if ext == ".pdf" else ""
        raise CVExtractionError(f"No readable text could be extracted from '{cv_path.name}'.{hint}")
    return ExtractedCV(path=cv_path, filename=cv_path.name, extension=ext, text=cleaned, char_count=len(cleaned), page_count=page_count)


def extract_cv_text(path: Path | str, *, max_bytes: int = DEFAULT_MAX_CV_BYTES) -> str:
    return extract_cv(path, max_bytes=max_bytes).text
