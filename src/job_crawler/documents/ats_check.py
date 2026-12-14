"""ATS parseability checks and weighted keyword coverage scoring for rendered PDFs."""

from __future__ import annotations

import io
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from job_crawler.documents.models import ATSParseCheck, KeywordCoverageReport
from job_crawler.onboarding.cv_extract import _suppress_pypdf_logs

_WHITESPACE_RE = re.compile(r"\s+")

# Bidirectional synonym groups for common technical skills and abbreviations.
_DEFAULT_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("pytorch", "torch"),
    ("postgresql", "postgres"),
    ("kubernetes", "k8s"),
    ("hugging face", "huggingface", "hf"),
    ("scikit-learn", "sklearn", "scikit learn"),
    ("ci/cd", "cicd", "ci-cd"),
    ("a/b testing", "ab testing", "a/b test", "a/b tests"),
    ("c++", "cpp"),
    ("c#", "csharp"),
    (".net", "dotnet"),
    ("javascript", "js"),
    ("typescript", "ts"),
    ("large language models", "large language model", "llms", "llm"),
    ("amazon web services", "aws"),
    ("google cloud platform", "gcp"),
    ("microsoft azure", "azure"),
    ("natural language processing", "nlp"),
    ("machine learning", "ml"),
    ("deep learning", "dl"),
)


def _build_default_alias_map() -> dict[str, tuple[str, ...]]:
    mapping: dict[str, tuple[str, ...]] = {}
    for group in _DEFAULT_SYNONYM_GROUPS:
        canonical = group[0]
        mapping[canonical] = group[1:]
    return mapping


DEFAULT_TECH_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType(_build_default_alias_map())


def _normalize_text(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")


def _collapse_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", _normalize_text(text)).strip()


def extract_pdf_bytes_text(pdf_bytes: bytes) -> tuple[str, int]:
    """Extract raw text (preserving special chars for ATS checks) and page count from PDF bytes."""
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Input bytes do not represent a valid PDF document.")
    try:
        with _suppress_pypdf_logs():
            reader = PdfReader(io.BytesIO(pdf_bytes))
            pages = [
                _normalize_text(page.extract_text() or "")
                for page in reader.pages
            ]
            non_empty = [p for p in pages if p.strip()]
            return "\n\n".join(non_empty), len(reader.pages)
    except (PyPdfError, ValueError, KeyError, IndexError, TypeError, NotImplementedError) as exc:
        raise ValueError(f"Failed to parse PDF bytes: {exc}") from exc


def extract_pdf_text(pdf_path: Path) -> tuple[str, int]:
    """Extract plain text and page count from a PDF file with clean pypdf log suppression."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise ValueError(f"PDF path is not a regular file: {path}")
    try:
        pdf_bytes = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read PDF file '{path.name}': {exc}") from exc
    return extract_pdf_bytes_text(pdf_bytes)


_TECH_SYMBOL_CHARS = frozenset("_+#")
_HYPHEN_CHARS = frozenset("-\u2010\u2011\u2012\u2013")
_HYPHEN_TRANSLATION = str.maketrans({ch: "-" for ch in "\u2010\u2011\u2012\u2013"})
_STRICT_COMPOUND_JOINERS = frozenset("&.")
_DESCRIPTIVE_HYPHEN_SUFFIXES = frozenset({"based", "powered", "driven", "native", "backed", "first", "only"})
_NAME_JOINERS = frozenset("-'\u2019\u2010\u2011")


def _canonical_keyword(text: str) -> str:
    """Canonical NFC + collapsed-whitespace + ASCII-hyphen + casefold key for keyword/alias matching."""
    return _collapse_ws(text).translate(_HYPHEN_TRANSLATION).casefold()


def _is_word_char(ch: str) -> bool:
    """Letters, digits, and combining marks (Unicode categories L*, N*, M*) are word characters."""
    return unicodedata.category(ch)[0] in "LNM"


def _is_tech_word_char(ch: str) -> bool:
    return _is_word_char(ch) or ch in _TECH_SYMBOL_CHARS


_HYPHEN_WRAP_RE = re.compile(r"(?<=[^\s])([-\u2010\u2011\u2012\u2013])[ \t]*\n[ \t]*(?=[^\s])")


def _rejoin_hyphen_wraps(text: str) -> str:
    """Rejoin PDF line breaks immediately after a visible hyphen inside a word (e.g. 'low-\\nlatency', 'C++-\\nbased')."""
    def _replace(match: re.Match[str]) -> str:
        start = match.start()
        end = match.end()
        before = text[start - 1] if start > 0 else ""
        after = text[end] if end < len(text) else ""
        if before and after and _is_tech_word_char(before) and _is_word_char(after):
            return match.group(1)
        return match.group(0)

    return _HYPHEN_WRAP_RE.sub(_replace, text)


def _fold_text(text: str) -> str:
    """Consistent NFC + hyphen-wrap unwrap + casefold normalization."""
    return _rejoin_hyphen_wraps(_normalize_text(text)).casefold()


def _flex_ws_pattern(term: str, *, casefolded: bool = False) -> re.Pattern[str]:
    # Escape regex metacharacters while allowing flexible whitespace across PDF line breaks.
    flags = 0 if casefolded else re.IGNORECASE
    return re.compile(re.escape(term).replace(r"\ ", r"\s+"), flags)


def _search_bounded(
    text: str, pattern: re.Pattern[str], is_boundary_ok: Callable[[str, int, int], bool]
) -> bool:
    """Return True if any (possibly overlapping) match of ``pattern`` passes the boundary predicate."""
    pos = 0
    while (m := pattern.search(text, pos)) is not None:
        if is_boundary_ok(text, m.start(), m.end()):
            return True
        pos = m.start() + 1
    return False


def _extract_word_at(text: str, start: int) -> tuple[str, int]:
    idx = start
    while idx < len(text) and _is_word_char(text[idx]):
        idx += 1
    return text[start:idx], idx


def _is_valid_version_continuation(src: str, end: int) -> bool:
    """Return True iff src[end:] starts with dotted numeric segments (e.g. '.12', '.0') ending at a clean boundary."""
    idx = end
    if idx >= len(src) or src[idx] != ".":
        return False
    parsed_any = False
    while idx < len(src) and src[idx] == ".":
        next_idx = idx + 1
        seg_start = next_idx
        while next_idx < len(src) and src[next_idx].isdigit():
            next_idx += 1
        if next_idx == seg_start:
            # A trailing dot with no digits is valid only as sentence-ending punctuation,
            # not as a chained dot or filename extension (e.g. "report3.1..csv", "report3.1.csv").
            if not parsed_any:
                return False
            after_dot = src[next_idx] if next_idx < len(src) else ""
            return after_dot == "" or after_dot.isspace() or after_dot in ")]}\"'"
        parsed_any = True
        idx = next_idx
    if not parsed_any:
        return False
    if idx >= len(src):
        return True
    ch = src[idx]
    # Reject any continuation joining the version to filename/identifier text (e.g. "OAuth 2.0draft", "report3.1-backup.csv").
    if _is_tech_word_char(ch) or ch in _HYPHEN_CHARS or ch in _STRICT_COMPOUND_JOINERS:
        return False
    return True


def _ensure_str_sequence(value: Sequence[str], param_name: str) -> Sequence[str]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{param_name} must be a sequence of strings, not a bare {type(value).__name__}.")
    return value


def _contains_term(text: str, term: str) -> bool:
    """Casefolded Unicode-aware boundary match supporting tech symbols (C++, C#, .NET) and rejecting compound/email fragments."""
    cleaned = _canonical_keyword(term)
    if not cleaned:
        return False
    folded_text = _fold_text(text).translate(_HYPHEN_TRANSLATION)
    left_dot = cleaned.startswith(".")
    right_dot = cleaned.endswith(".")

    def _blocks_direct(ch: str, allow_dot: bool) -> bool:
        return bool(ch) and (_is_tech_word_char(ch) or (allow_dot and ch == "."))

    def _ok(src: str, start: int, end: int) -> bool:
        before = src[start - 1] if start > 0 else ""
        before2 = src[start - 2] if start > 1 else ""
        after = src[end] if end < len(src) else ""
        after2 = src[end + 1] if end + 1 < len(src) else ""
        if _blocks_direct(before, left_dot) or _blocks_direct(after, right_dot):
            return False
        # Reject trailing fragments of hyphenated/punctuated compounds or filenames
        # (e.g. Objective-C, Objective‑C, C++-based -> based, R&D, config.js).
        if (before in _STRICT_COMPOUND_JOINERS or before in _HYPHEN_CHARS) and before2 and _is_tech_word_char(before2):
            return False
        # Reject leading fragments of &/. compounds/filenames (R&D, js.config, report3.1.csv, OAuth 2.0draft),
        # while allowing dotted numeric version continuations (e.g. "Python 3.12" for "Python 3", "OAuth 2.0" for "OAuth 2").
        is_version_continuation = (
            after == "." and bool(cleaned) and cleaned[-1].isdigit() and _is_valid_version_continuation(src, end)
        )
        if after in _STRICT_COMPOUND_JOINERS and after2 and _is_word_char(after2) and not is_version_continuation:
            return False
        # For hyphenated suffixes, allow explicit descriptive suffixes (e.g. R-based, Python-based,
        # C++-powered, SQL-based...) and reject other hyphenated compounds or filenames
        # (e.g. go-to-market, sql-based.csv, sql-based_export.csv, sql-based..csv).
        if after in _HYPHEN_CHARS and after2 and _is_word_char(after2):
            suffix, suffix_end = _extract_word_at(src, end + 1)
            if suffix not in _DESCRIPTIVE_HYPHEN_SUFFIXES:
                return False
            if suffix_end < len(src):
                tail = src[suffix_end]
                if _is_tech_word_char(tail) or tail in _HYPHEN_CHARS:
                    return False
                if tail == ".":
                    dot_end = suffix_end
                    while dot_end < len(src) and src[dot_end] == ".":
                        dot_end += 1
                    if dot_end < len(src) and (
                        _is_tech_word_char(src[dot_end])
                        or src[dot_end] in _HYPHEN_CHARS
                        or src[dot_end] in _STRICT_COMPOUND_JOINERS
                    ):
                        return False
                elif tail in _STRICT_COMPOUND_JOINERS:
                    tail2 = src[suffix_end + 1] if suffix_end + 1 < len(src) else ""
                    if tail2 and (
                        _is_tech_word_char(tail2) or tail2 in _STRICT_COMPOUND_JOINERS or tail2 in _HYPHEN_CHARS
                    ):
                        return False
        return True

    pattern = _flex_ws_pattern(cleaned, casefolded=True)
    # Exclude email tokens so contact addresses like "python@example.org" or "python@[192.0.2.1]" cannot credit skills.
    return any(_search_bounded(segment, pattern, _ok) for segment in _EMAIL_TOKEN_RE.split(folded_text))


# Local part may contain '|' (e.g. ada|jobs@example.org); domain may be a hostname or bracketed IP literal
# (e.g. [192.0.2.1] at a token boundary) but never '|', so "ada@example.org|Python" stays searchable.
_EMAIL_TOKEN_RE = re.compile(
    r"[^\s<>()\[\]{},;:\"\u201c\u201d]+@(?:\[[A-Za-z0-9:.]+\]['\u2019]?(?=$|[\s<>()\[\]{},;:\"\u201c\u201d|.])|[^\s<>()\[\]{},;:\"\u201c\u201d|]+)"
)
_EMAIL_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (("'", "'"), ("\u2018", "\u2019"))


def _is_name_word_char(ch: str) -> bool:
    return ch == "_" or _is_word_char(ch)


def _contains_name(text: str, name: str) -> bool:
    """Match a full name within contiguous non-email spans so email fragments or bridged addresses never match."""
    folded_name = _collapse_ws(name).casefold()
    if not folded_name:
        return False
    pattern = _flex_ws_pattern(folded_name, casefolded=True)

    def _ok(src: str, start: int, end: int) -> bool:
        before = src[start - 1] if start > 0 else ""
        before2 = src[start - 2] if start > 1 else ""
        after = src[end] if end < len(src) else ""
        after2 = src[end + 1] if end + 1 < len(src) else ""
        if (before and _is_name_word_char(before)) or (after and _is_name_word_char(after)):
            return False
        # Hyphens/apostrophes joined to an adjacent word char extend the name (compound or prefixed surnames).
        if before in _NAME_JOINERS and before2 and _is_name_word_char(before2):
            return False
        if after in _NAME_JOINERS and after2 and _is_name_word_char(after2):
            return False
        return True

    return any(_search_bounded(segment, pattern, _ok) for segment in _EMAIL_TOKEN_RE.split(_fold_text(text)))


def _contains_email(text: str, email: str) -> bool:
    """Compare the expected email against complete extracted email tokens (case-insensitive)."""
    target = email.casefold()
    for tok in _EMAIL_TOKEN_RE.findall(text):
        trimmed = tok.rstrip(".")
        if trimmed.casefold() == target:
            return True
        for left_q, right_q in _EMAIL_QUOTE_PAIRS:
            if len(trimmed) >= 2 and trimmed.startswith(left_q) and trimmed.endswith(right_q):
                if trimmed[1:-1].rstrip(".").casefold() == target:
                    return True
    return False


def _has_section_heading(raw_text: str, section: str) -> bool:
    """Match a section heading on its own line so prose words do not cause false positives."""
    cleaned = _collapse_ws(section)
    if not cleaned:
        return False
    escaped = re.escape(cleaned).replace(r"\ ", r"\s+")
    return re.search(rf"(?im)^[ \t]*{escaped}[ \t]*:?[ \t]*$", raw_text) is not None


def check_pdf_ats_parseability(
    pdf_path: Path,
    *,
    expected_name: str,
    expected_email: str,
    expected_sections: Sequence[str] = (),
    max_pages: int = 1,
) -> ATSParseCheck:
    """Validate that a rendered PDF round-trips cleanly through pypdf for ATS compatibility."""
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
        raise ValueError("max_pages must be a positive integer")
    _ensure_str_sequence(expected_sections, "expected_sections")

    raw_text, page_count = extract_pdf_text(pdf_path)
    unwrapped_text = _rejoin_hyphen_wraps(raw_text)
    collapsed_text = _collapse_ws(unwrapped_text)

    issues: list[str] = []

    if page_count <= 0:
        issues.append("PDF has zero pages.")
    elif page_count > max_pages:
        issues.append(f"PDF has {page_count} pages, exceeding max_pages={max_pages}.")

    if not collapsed_text:
        issues.append("No readable text could be extracted from the PDF.")

    norm_name = _collapse_ws(expected_name)
    if norm_name:
        found_name = _contains_name(collapsed_text, norm_name)
        if not found_name:
            issues.append(f"Expected candidate name not found in extracted text: {expected_name!r}")
    else:
        found_name = True

    norm_email = _collapse_ws(expected_email)
    if norm_email:
        found_email = _contains_email(collapsed_text, norm_email)
        if not found_email:
            issues.append(f"Expected email not found in extracted text: {expected_email!r}")
    else:
        found_email = True

    found_sections: list[str] = []
    missing_sections: list[str] = []
    seen_sections: set[str] = set()
    for section in expected_sections:
        sec_clean = _collapse_ws(section)
        if not sec_clean:
            continue
        sec_key = sec_clean.casefold()
        if sec_key in seen_sections:
            continue
        seen_sections.add(sec_key)
        if _has_section_heading(raw_text, sec_clean):
            found_sections.append(sec_clean)
        else:
            missing_sections.append(sec_clean)

    if missing_sections:
        issues.append(f"Missing expected sections: {', '.join(missing_sections)}")

    has_soft_hyphens = "\u00ad" in raw_text
    if has_soft_hyphens:
        issues.append("Extracted text contains soft-hyphen (U+00AD) characters.")

    has_replacement_chars = "\ufffd" in raw_text
    if has_replacement_chars:
        issues.append("Extracted text contains Unicode replacement (U+FFFD) characters.")

    return ATSParseCheck(
        passed=len(issues) == 0,
        page_count=page_count,
        found_name=found_name,
        found_email=found_email,
        found_sections=tuple(found_sections),
        missing_sections=tuple(missing_sections),
        has_soft_hyphens=has_soft_hyphens,
        has_replacement_chars=has_replacement_chars,
        issues=tuple(issues),
    )


def _build_synonym_lookup(alias_map: Mapping[str, Sequence[str]] | None) -> dict[str, frozenset[str]]:
    """Build a bidirectional case-folded equivalence lookup merging default and custom aliases."""
    adjacency: dict[str, set[str]] = {}

    def _link(a: str, b: str) -> None:
        ca = _canonical_keyword(a)
        cb = _canonical_keyword(b)
        if not ca or not cb:
            return
        adjacency.setdefault(ca, set()).add(ca)
        adjacency.setdefault(cb, set()).add(cb)
        if ca != cb:
            adjacency[ca].add(cb)
            adjacency[cb].add(ca)

    for group in _DEFAULT_SYNONYM_GROUPS:
        anchor = group[0]
        for alias in group[1:]:
            _link(anchor, alias)

    if alias_map:
        for canonical, aliases in alias_map.items():
            for alias in _ensure_str_sequence(aliases, f"alias_map[{canonical!r}]"):
                _link(canonical, alias)

    # Compute connected components so transitive aliases resolve cleanly.
    lookup: dict[str, frozenset[str]] = {}
    for node in adjacency:
        if node in lookup:
            continue
        component: set[str] = set()
        stack = [node]
        while stack:
            curr = stack.pop()
            if curr in component:
                continue
            component.add(curr)
            stack.extend(adjacency.get(curr, ()) - component)
        frozen_comp = frozenset(component)
        for member in frozen_comp:
            lookup[member] = frozen_comp
    return lookup


def _expand_variants(keyword: str, synonym_lookup: Mapping[str, frozenset[str]]) -> tuple[str, ...]:
    cleaned = _collapse_ws(keyword)
    key = _canonical_keyword(cleaned)
    variants = synonym_lookup.get(key)
    if not variants:
        return (cleaned,)
    return tuple(sorted(variants, key=len, reverse=True))


def _equivalence_key(keyword: str, synonym_lookup: Mapping[str, frozenset[str]]) -> str:
    key = _canonical_keyword(keyword)
    group = synonym_lookup.get(key)
    return min(group) if group else key


def _dedupe_keywords(
    items: Sequence[str],
    synonym_lookup: Mapping[str, frozenset[str]],
    *,
    seen: set[str],
) -> tuple[str, ...]:
    """Drop blanks and alias-equivalent duplicates (keeping the first spelling); mutates ``seen``."""
    result: list[str] = []
    for raw in items:
        cleaned = _collapse_ws(raw)
        if not cleaned:
            continue
        key = _equivalence_key(cleaned, synonym_lookup)
        if key in seen:
            continue
        seen.add(key)
        result.append(cleaned)
    return tuple(result)


def compute_keyword_coverage(
    cv_text: str,
    *,
    must_have: Sequence[str],
    nice_to_have: Sequence[str] = (),
    dossier_skills: Sequence[str] = (),
    alias_map: Mapping[str, Sequence[str]] | None = None,
) -> KeywordCoverageReport:
    """Score weighted keyword coverage of CV text and classify missed terms as reframeable vs true gaps.

    Both ``weighted_score`` and ``must_have_coverage`` are percentages on ``[0.0, 100.0]``.
    """
    _ensure_str_sequence(must_have, "must_have")
    _ensure_str_sequence(nice_to_have, "nice_to_have")
    _ensure_str_sequence(dossier_skills, "dossier_skills")

    norm_cv = _normalize_text(cv_text)
    synonym_lookup = _build_synonym_lookup(alias_map)

    # Alias-equivalent keywords count once; must-have entries take precedence over nice-to-have.
    seen_keys: set[str] = set()
    clean_must = _dedupe_keywords(must_have, synonym_lookup, seen=seen_keys)
    clean_nice = _dedupe_keywords(nice_to_have, synonym_lookup, seen=seen_keys)

    # Expand dossier skills into a normalized set of exact + alias-equivalent skill keys.
    dossier_variants: set[str] = set()
    dossier_skill_entries: list[str] = []
    for skill in dossier_skills:
        cleaned_skill = _collapse_ws(skill)
        if not cleaned_skill:
            continue
        dossier_skill_entries.append(cleaned_skill)
        skill_key = _canonical_keyword(cleaned_skill)
        dossier_variants.add(skill_key)
        dossier_variants.update(synonym_lookup.get(skill_key, ()))

    def _is_in_text(text: str, keyword: str) -> bool:
        return any(_contains_term(text, variant) for variant in _expand_variants(keyword, synonym_lookup))

    def _is_in_dossier(keyword: str) -> bool:
        variants = _expand_variants(keyword, synonym_lookup)
        if any(_canonical_keyword(v) in dossier_variants for v in variants):
            return True
        return any(
            _contains_term(entry, variant)
            for entry in dossier_skill_entries
            for variant in variants
        )

    covered_must: list[str] = []
    missing_must: list[str] = []
    for kw in clean_must:
        if _is_in_text(norm_cv, kw):
            covered_must.append(kw)
        else:
            missing_must.append(kw)

    covered_nice: list[str] = []
    missing_nice: list[str] = []
    for kw in clean_nice:
        if _is_in_text(norm_cv, kw):
            covered_nice.append(kw)
        else:
            missing_nice.append(kw)

    reframeable: list[str] = []
    true_gaps: list[str] = []
    for kw in (*missing_must, *missing_nice):
        if _is_in_dossier(kw):
            reframeable.append(kw)
        else:
            true_gaps.append(kw)

    must_total = len(clean_must)
    nice_total = len(clean_nice)

    must_ratio = (len(covered_must) / must_total) if must_total > 0 else 1.0
    nice_ratio = (len(covered_nice) / nice_total) if nice_total > 0 else 1.0

    if must_total > 0 and nice_total > 0:
        weighted_score = round((0.65 * must_ratio + 0.35 * nice_ratio) * 100.0, 2)
    elif must_total > 0:
        weighted_score = round(must_ratio * 100.0, 2)
    elif nice_total > 0:
        weighted_score = round(nice_ratio * 100.0, 2)
    else:
        weighted_score = 100.0

    must_have_coverage = round(must_ratio * 100.0, 2)

    return KeywordCoverageReport(
        must_have_total=must_total,
        nice_to_have_total=nice_total,
        covered_must_have=tuple(covered_must),
        covered_nice_to_have=tuple(covered_nice),
        missing_must_have=tuple(missing_must),
        missing_nice_to_have=tuple(missing_nice),
        reframeable_in_dossier=tuple(reframeable),
        true_gaps=tuple(true_gaps),
        weighted_score=weighted_score,
        must_have_coverage=must_have_coverage,
    )
