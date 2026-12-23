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

from job_crawler._common import suppress_pypdf_logs
from job_crawler.documents.models import ATSParseCheck, KeywordCoverageReport

_WS_RE = re.compile(r"\s+")
_HYPHEN_WRAP_RE = re.compile(r"(?<=[^\s])([-\u2010\u2011\u2012\u2013])[ \t]*\n[ \t]*(?=[^\s])")
_EMAIL_TOKEN_RE = re.compile(
    r"[^\s<>()\[\]{},;:\"\u201c\u201d]+@(?:\[[A-Za-z0-9:.]+\]['\u2019]?(?=$|[\s<>()\[\]{},;:\"\u201c\u201d|.])|[^\s<>()\[\]{},;:\"\u201c\u201d|]+)"
)
_EMAIL_QUOTE_PAIRS = (("'", "'"), ("\u2018", "\u2019"))
_TECH_CHARS = frozenset("_+#")
_HYPHEN_CHARS = frozenset("-\u2010\u2011\u2012\u2013")
_HYPHEN_TRANS = str.maketrans({ch: "-" for ch in "\u2010\u2011\u2012\u2013"})
_STRICT_JOINERS = frozenset("&.")
_DESCRIPTIVE_SUFFIXES = frozenset(
    {"based", "powered", "driven", "native", "backed", "first", "only"}
)
_NAME_JOINERS = frozenset("-'\u2019\u2010\u2011")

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
DEFAULT_TECH_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {group[0]: group[1:] for group in _DEFAULT_SYNONYM_GROUPS}
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")


def _collapse(text: str) -> str:
    return _WS_RE.sub(" ", _norm(text)).strip()


def _canonical_keyword(text: str) -> str:
    return _collapse(text).translate(_HYPHEN_TRANS).casefold()


def _is_word(ch: str) -> bool:
    return bool(ch) and unicodedata.category(ch)[0] in "LNM"


def _is_tech(ch: str) -> bool:
    return _is_word(ch) or ch in _TECH_CHARS


def _is_cont(ch: str) -> bool:
    return _is_tech(ch) or ch in _HYPHEN_CHARS or ch in _STRICT_JOINERS


def _ensure_seq(value: Sequence[str], name: str) -> Sequence[str]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of strings, not a bare {type(value).__name__}.")
    return value


def extract_pdf_bytes_text(pdf_bytes: bytes) -> tuple[str, int]:
    """Extract raw text (preserving special chars for ATS checks) and page count from PDF bytes."""
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Input bytes do not represent a valid PDF document.")
    try:
        with suppress_pypdf_logs():
            reader = PdfReader(io.BytesIO(pdf_bytes))
            pages = [_norm(page.extract_text() or "") for page in reader.pages]
            return "\n\n".join(p for p in pages if p.strip()), len(reader.pages)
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
        return extract_pdf_bytes_text(path.read_bytes())
    except OSError as exc:
        raise ValueError(f"Could not read PDF file '{path.name}': {exc}") from exc


def _rejoin_hyphen_wraps(text: str) -> str:
    return _HYPHEN_WRAP_RE.sub(
        lambda m: (
            m.group(1)
            if _is_tech(text[m.start() - 1] if m.start() else "")
            and _is_word(text[m.end()] if m.end() < len(text) else "")
            else m.group(0)
        ),
        text,
    )


def _search_bounded(
    text: str, pattern: re.Pattern[str], ok_fn: Callable[[str, int, int], bool]
) -> bool:
    pos = 0
    while (m := pattern.search(text, pos)) is not None:
        if ok_fn(text, m.start(), m.end()):
            return True
        pos = m.start() + 1
    return False


def _is_valid_version_continuation(src: str, end: int) -> bool:
    idx, parsed = end, False
    while idx < len(src) and src[idx] == ".":
        seg = idx + 1
        while seg < len(src) and src[seg].isdigit():
            seg += 1
        if seg == idx + 1:
            return parsed and (seg >= len(src) or src[seg].isspace() or src[seg] in ")]}\"'")
        parsed, idx = True, seg
    return parsed and (idx >= len(src) or not _is_cont(src[idx]))


def _contains_term(text: str, term: str) -> bool:
    """Unicode-aware boundary match supporting tech symbols (C++, C#, .NET) and rejecting email/compound fragments."""
    cleaned = _canonical_keyword(term)
    if not cleaned:
        return False
    folded = _rejoin_hyphen_wraps(_norm(text)).casefold().translate(_HYPHEN_TRANS)
    left_dot, right_dot = cleaned.startswith("."), cleaned.endswith(".")

    def _ok(src: str, start: int, end: int) -> bool:
        b1, b2 = (src[start - 1] if start > 0 else ""), (src[start - 2] if start > 1 else "")
        a1, a2 = (src[end] if end < len(src) else ""), (src[end + 1] if end + 1 < len(src) else "")
        if _is_tech(b1) or (left_dot and b1 == ".") or _is_tech(a1) or (right_dot and a1 == "."):
            return False
        if (b1 in _STRICT_JOINERS or b1 in _HYPHEN_CHARS) and _is_tech(b2):
            return False
        if (
            a1 in _STRICT_JOINERS
            and _is_word(a2)
            and not (
                a1 == "." and cleaned[-1].isdigit() and _is_valid_version_continuation(src, end)
            )
        ):
            return False
        if a1 in _HYPHEN_CHARS and _is_word(a2):
            s_end = end + 1
            while s_end < len(src) and _is_word(src[s_end]):
                s_end += 1
            if src[end + 1 : s_end] not in _DESCRIPTIVE_SUFFIXES:
                return False
            if s_end < len(src):
                tail = src[s_end]
                if _is_tech(tail) or tail in _HYPHEN_CHARS:
                    return False
                if tail == ".":
                    d_end = s_end
                    while d_end < len(src) and src[d_end] == ".":
                        d_end += 1
                    if d_end < len(src) and _is_cont(src[d_end]):
                        return False
                elif tail in _STRICT_JOINERS and s_end + 1 < len(src) and _is_cont(src[s_end + 1]):
                    return False
        return True

    pat = re.compile(re.escape(cleaned).replace(r"\ ", r"\s+"))
    return any(_search_bounded(seg, pat, _ok) for seg in _EMAIL_TOKEN_RE.split(folded))


def _contains_name(text: str, name: str) -> bool:
    folded_name = _collapse(name).casefold()
    if not folded_name:
        return False
    pat = re.compile(re.escape(folded_name).replace(r"\ ", r"\s+"))

    def _ok(src: str, start: int, end: int) -> bool:
        b1, b2 = (src[start - 1] if start > 0 else ""), (src[start - 2] if start > 1 else "")
        a1, a2 = (src[end] if end < len(src) else ""), (src[end + 1] if end + 1 < len(src) else "")
        nch = lambda c: c == "_" or _is_word(c)  # noqa: E731
        return not (
            nch(b1)
            or nch(a1)
            or (b1 in _NAME_JOINERS and nch(b2))
            or (a1 in _NAME_JOINERS and nch(a2))
        )

    folded = _rejoin_hyphen_wraps(_norm(text)).casefold()
    return any(_search_bounded(seg, pat, _ok) for seg in _EMAIL_TOKEN_RE.split(folded))


def _contains_email(text: str, email: str) -> bool:
    target = email.casefold()
    for tok in _EMAIL_TOKEN_RE.findall(text):
        trimmed = tok.rstrip(".")
        if trimmed.casefold() == target or any(
            len(trimmed) >= 2
            and trimmed[0] == lq
            and trimmed[-1] == rq
            and trimmed[1:-1].rstrip(".").casefold() == target
            for lq, rq in _EMAIL_QUOTE_PAIRS
        ):
            return True
    return False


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
    _ensure_seq(expected_sections, "expected_sections")

    raw_text, page_count = extract_pdf_text(pdf_path)
    collapsed = _collapse(_rejoin_hyphen_wraps(raw_text))
    issues: list[str] = []
    if page_count <= 0:
        issues.append("PDF has zero pages.")
    elif page_count > max_pages:
        issues.append(f"PDF has {page_count} pages, exceeding max_pages={max_pages}.")
    if not collapsed:
        issues.append("No readable text could be extracted from the PDF.")

    norm_name, norm_email = _collapse(expected_name), _collapse(expected_email)
    found_name = not norm_name or _contains_name(collapsed, norm_name)
    found_email = not norm_email or _contains_email(collapsed, norm_email)
    if not found_name:
        issues.append(f"Expected candidate name not found in extracted text: {expected_name!r}")
    if not found_email:
        issues.append(f"Expected email not found in extracted text: {expected_email!r}")

    found_secs, missing_secs, seen_secs = [], [], set()
    for sec in expected_sections:
        if (sc := _collapse(sec)) and (sk := sc.casefold()) not in seen_secs:
            seen_secs.add(sk)
            esc = re.escape(sc).replace(r"\ ", r"\s+")
            (
                found_secs
                if re.search(rf"(?im)^[ \t]*{esc}[ \t]*:?[ \t]*$", raw_text)
                else missing_secs
            ).append(sc)
    if missing_secs:
        issues.append(f"Missing expected sections: {', '.join(missing_secs)}")

    has_soft, has_repl = "\u00ad" in raw_text, "\ufffd" in raw_text
    if has_soft:
        issues.append("Extracted text contains soft-hyphen (U+00AD) characters.")
    if has_repl:
        issues.append("Extracted text contains Unicode replacement (U+FFFD) characters.")
    return ATSParseCheck(
        passed=not issues,
        page_count=page_count,
        found_name=found_name,
        found_email=found_email,
        found_sections=tuple(found_secs),
        missing_sections=tuple(missing_secs),
        has_soft_hyphens=has_soft,
        has_replacement_chars=has_repl,
        issues=tuple(issues),
    )


def _build_synonym_lookup(
    alias_map: Mapping[str, Sequence[str]] | None,
) -> dict[str, frozenset[str]]:
    """Build a transitive bidirectional case-folded equivalence lookup from default + custom aliases."""
    adj: dict[str, set[str]] = {}
    pairs = [(g[0], a) for g in _DEFAULT_SYNONYM_GROUPS for a in g[1:]]
    if alias_map:
        pairs.extend(
            (c, a) for c, als in alias_map.items() for a in _ensure_seq(als, f"alias_map[{c!r}]")
        )
    for a, b in pairs:
        ca, cb = _canonical_keyword(a), _canonical_keyword(b)
        if ca and cb:
            adj.setdefault(ca, {ca}).add(cb)
            adj.setdefault(cb, {cb}).add(ca)

    lookup: dict[str, frozenset[str]] = {}
    for node in adj:
        if node in lookup:
            continue
        comp, stack = set(), [node]
        while stack:
            if (curr := stack.pop()) not in comp:
                comp.add(curr)
                stack.extend(adj.get(curr, ()) - comp)
        frozen = frozenset(comp)
        for member in frozen:
            lookup[member] = frozen
    return lookup


def _expand_variants(keyword: str, synonym_lookup: Mapping[str, frozenset[str]]) -> tuple[str, ...]:
    cleaned = _collapse(keyword)
    variants = synonym_lookup.get(_canonical_keyword(cleaned))
    return tuple(sorted(variants, key=len, reverse=True)) if variants else (cleaned,)


def _equivalence_key(keyword: str, synonym_lookup: Mapping[str, frozenset[str]]) -> str:
    key = _canonical_keyword(keyword)
    return min(group) if (group := synonym_lookup.get(key)) else key


def compute_keyword_coverage(
    cv_text: str,
    *,
    must_have: Sequence[str],
    nice_to_have: Sequence[str] = (),
    dossier_skills: Sequence[str] = (),
    alias_map: Mapping[str, Sequence[str]] | None = None,
) -> KeywordCoverageReport:
    """Score weighted keyword coverage of CV text and classify missed terms as reframeable vs true gaps."""
    for name, val in (
        ("must_have", must_have),
        ("nice_to_have", nice_to_have),
        ("dossier_skills", dossier_skills),
    ):
        _ensure_seq(val, name)
    norm_cv, syn, seen = _norm(cv_text), _build_synonym_lookup(alias_map), set()

    def _dedupe(items: Sequence[str]) -> tuple[str, ...]:
        return tuple(
            c
            for raw in items
            if (c := _collapse(raw))
            and (k := _equivalence_key(c, syn)) not in seen
            and not seen.add(k)
        )

    clean_must, clean_nice = _dedupe(must_have), _dedupe(nice_to_have)
    dossier_entries = [c for s in dossier_skills if (c := _collapse(s))]
    dossier_variants = {
        v for e in dossier_entries for k in (_canonical_keyword(e),) for v in (k, *syn.get(k, ()))
    }

    def _part(kws: tuple[str, ...]) -> tuple[list[str], list[str]]:
        hit, miss = [], []
        for kw in kws:
            (
                hit if any(_contains_term(norm_cv, v) for v in _expand_variants(kw, syn)) else miss
            ).append(kw)
        return hit, miss

    cov_must, miss_must = _part(clean_must)
    cov_nice, miss_nice = _part(clean_nice)
    reframeable, true_gaps = [], []
    for kw in (*miss_must, *miss_nice):
        vs = _expand_variants(kw, syn)
        in_dos = any(_canonical_keyword(v) in dossier_variants for v in vs) or any(
            _contains_term(e, v) for e in dossier_entries for v in vs
        )
        (reframeable if in_dos else true_gaps).append(kw)

    mt, nt = len(clean_must), len(clean_nice)
    mr, nr = (len(cov_must) / mt) if mt else 1.0, (len(cov_nice) / nt) if nt else 1.0
    weighted = round(
        ((0.65 * mr + 0.35 * nr) if (mt and nt) else (mr if mt else (nr if nt else 1.0))) * 100.0, 2
    )
    return KeywordCoverageReport(
        must_have_total=mt,
        nice_to_have_total=nt,
        covered_must_have=tuple(cov_must),
        covered_nice_to_have=tuple(cov_nice),
        missing_must_have=tuple(miss_must),
        missing_nice_to_have=tuple(miss_nice),
        reframeable_in_dossier=tuple(reframeable),
        true_gaps=tuple(true_gaps),
        weighted_score=weighted,
        must_have_coverage=round(mr * 100.0, 2),
    )
