"""Validation checks for CandidateDossier completeness and quality."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

from job_crawler.models.dossier import CandidateDossier
from job_crawler.models.profile import _FrozenModel

_EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*"
    r"\.[A-Za-z]{2,}$"
)
_HOST_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_LEADING_BULLET_RE = re.compile(r"^(?:[•●▪◦‣–—-]\s+|\*\s+)")
_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME|lorem\s+ipsum)\b|\[insert\b", re.IGNORECASE)
_EXPLICIT_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):(.*)$")
_HOST_PORT_REST_RE = re.compile(r"^\d+(?:$|[/\?#])")
_WHITESPACE_OR_CTL_RE = re.compile(r"[\s\x00-\x1f\x7f]")

MIN_BULLET_CHARS = 15
MIN_BULLET_WORDS = 3
MAX_BULLET_CHARS = 300


class DossierValidationResult(_FrozenModel):
    valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def _is_valid_email(value: str) -> bool:
    if not value or ".." in value:
        return False
    local, sep, _domain = value.partition("@")
    if not sep or local.startswith(".") or local.endswith("."):
        return False
    return _EMAIL_RE.fullmatch(value) is not None


def _is_valid_url(value: str) -> bool:
    if not value or _WHITESPACE_OR_CTL_RE.search(value) or "\\" in value:
        return False
    if value.startswith(("//", ":")):
        return False

    match = _EXPLICIT_SCHEME_RE.match(value)
    if match is not None:
        scheme_or_host, rest = match.group(1), match.group(2)
        if rest.startswith("//"):
            if scheme_or_host.lower() not in ("http", "https"):
                return False
            candidate = value
        elif "." in scheme_or_host and _HOST_PORT_REST_RE.match(rest):
            candidate = f"https://{value}"
        else:
            return False
    else:
        candidate = f"https://{value}"

    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        return False
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        return False
    if parsed.netloc.endswith(":"):
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is not None and not (1 <= port <= 65535):
        return False

    host = parsed.hostname
    if ".." in host or host.startswith(".") or host.endswith("."):
        return False
    labels = host.split(".")
    if len(labels) < 2:
        return False
    if any(_HOST_LABEL_RE.fullmatch(label) is None for label in labels):
        return False
    tld = labels[-1]
    if len(tld) < 2 or not tld.isalpha():
        return False
    return True


def validate_dossier(dossier: CandidateDossier) -> DossierValidationResult:
    """Validate a CandidateDossier for required identity fields, URLs, sections, and bullet quality."""
    errors: list[str] = []
    warnings: list[str] = []

    if not dossier.identity.name:
        errors.append("identity.name is required")

    if not dossier.identity.email:
        errors.append("identity.email is required")
    elif not _is_valid_email(dossier.identity.email):
        errors.append(f"identity.email is not a valid email address: {dossier.identity.email!r}")

    for field_name, raw_url in (
        ("identity.linkedin", dossier.identity.linkedin),
        ("identity.github", dossier.identity.github),
        ("identity.website", dossier.identity.website),
    ):
        if raw_url and not _is_valid_url(raw_url):
            errors.append(f"{field_name} is not a valid URL: {raw_url!r}")

    for pub in dossier.publications:
        if pub.url and not _is_valid_url(pub.url):
            errors.append(f"publication '{pub.id}' has an invalid URL: {pub.url!r}")
        if pub.highlight_author and pub.highlight_author not in pub.authors:
            warnings.append(
                f"publication '{pub.id}' highlight_author {pub.highlight_author!r} does not appear in authors"
            )

    for proj in dossier.projects:
        if proj.url and not _is_valid_url(proj.url):
            errors.append(f"project '{proj.id}' has an invalid URL: {proj.url!r}")

    if not dossier.experiences and not dossier.education:
        errors.append("dossier must contain at least one experience or education entry")
    else:
        if not dossier.experiences:
            warnings.append("no experience entries provided")
        if not dossier.education:
            warnings.append("no education entries provided")

    if not dossier.profile_summary:
        warnings.append("profile_summary is empty")
    if not dossier.skills:
        warnings.append("no skill groups provided")
    else:
        for group in dossier.skills:
            if not group.items:
                warnings.append(f"skill group '{group.category}' has no items")

    banned_lower = tuple((phrase, phrase.casefold()) for phrase in dossier.style.banned_phrases)
    if dossier.profile_summary and banned_lower:
        summary_lower = dossier.profile_summary.casefold()
        for phrase, lowered in banned_lower:
            if lowered in summary_lower:
                warnings.append(f"profile_summary contains banned phrase {phrase!r}")

    for section, entries in (("experience", dossier.experiences), ("project", dossier.projects)):
        for entry in entries:
            if not entry.bullets:
                warnings.append(f"{section} '{entry.id}' has no bullets")
            for bullet in entry.bullets:
                text = bullet.text
                if len(text) < MIN_BULLET_CHARS or len(text.split()) < MIN_BULLET_WORDS:
                    warnings.append(
                        f"bullet '{bullet.id}' is very short ({len(text)} chars, {len(text.split())} words)"
                    )
                if len(text) > MAX_BULLET_CHARS:
                    warnings.append(
                        f"bullet '{bullet.id}' is very long ({len(text)} chars); consider tightening"
                    )
                if _LEADING_BULLET_RE.match(text):
                    warnings.append(f"bullet '{bullet.id}' starts with a redundant bullet marker")
                if "\u00ad" in text or "\ufffd" in text:
                    warnings.append(f"bullet '{bullet.id}' contains soft-hyphen or replacement characters")
                if _PLACEHOLDER_RE.search(text):
                    warnings.append(f"bullet '{bullet.id}' appears to contain placeholder text")
                if banned_lower:
                    text_lower = text.casefold()
                    for phrase, lowered in banned_lower:
                        if lowered in text_lower:
                            warnings.append(f"bullet '{bullet.id}' contains banned phrase {phrase!r}")

    return DossierValidationResult(
        valid=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
