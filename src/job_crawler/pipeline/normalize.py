"""Text, datetime, URL, employer, seniority, track, and content-hash normalization."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

from job_crawler._common import ensure_utc, format_hostport
from job_crawler.models import (
    VALID_COUNTRY_CODES,
    CandidateProfile,
    EmployerTarget,
    VerifiedCandidate,
)
from job_crawler.sources._utils import (
    TRACKING_QUERY_PARAMS,
    parse_iso_datetime,
    try_normalize_country,
)

TRACKING_PARAMS = TRACKING_QUERY_PARAMS
COUNTRY_FLAGS = {"NO": "🇳🇴", "NL": "🇳🇱", "CH": "🇨🇭", "IE": "🇮🇪", "UK": "🇬🇧", "GB": "🇬🇧", "EU": "🇪🇺"}
FINN_TZ = ZoneInfo("Europe/Oslo")
_CORPORATE_SUFFIX_RE = re.compile(r"\s+(inc|ltd|limited|llc|plc|ag|asa|as|bv|b v|sa|s a)$")
_SENIOR_TITLE_RE = re.compile(r"\b(senior|staff|principal|lead|director|head)\b")
_INTERN_RE = re.compile(r"\bintern(?:ships?|s)?\b")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HASH_FIELDS = ("title", "company", "location", "description", "requirements")
_TZ_OFFSETS = [h * 60 for h in range(-12, 15) if h != 0] + [
    -210,
    210,
    270,
    330,
    345,
    390,
    570,
    630,
    765,
]


def clean_text(value: object, limit: int | None = None) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip().replace("```", "").replace("*", "")
    return (text[: limit - 1].rstrip() + "…") if limit and len(text) > limit else text


def country_flag(code: str | None) -> str:
    if not code:
        return "🌍"
    norm = clean_text(code).upper()
    if norm in COUNTRY_FLAGS:
        return COUNTRY_FLAGS[norm]
    if len(norm) == 2 and norm.isascii() and norm.isalpha() and norm in VALID_COUNTRY_CODES:
        return "".join(chr(0x1F1E6 + ord(ch) - ord("A")) for ch in norm)
    return "🌍"


def normalize_job_country(value: object, default: str = "EU") -> str:
    code = clean_text(value or default).upper() or default
    return "UK" if code == "GB" else code


def safe_country(value: object) -> str:
    return try_normalize_country(clean_text(value)) or "EU"


def parse_datetime(value: object) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return ensure_utc(value)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    return parse_iso_datetime(value)


def is_date_only(value: object) -> bool:
    return (isinstance(value, date) and not isinstance(value, datetime)) or (
        isinstance(value, str) and bool(_DATE_ONLY_RE.fullmatch(value.strip()))
    )


def is_finn_job(job: Mapping[str, Any]) -> bool:
    if any(clean_text(job.get(k)).lower() == "finn" for k in ("source", "source_id")):
        return True
    raw_url = clean_text(job.get("url"))
    return bool(raw_url) and canonicalize_url(raw_url).startswith("https://finn.no/job/ad/")


def validate_http_url(raw_url: object) -> str | None:
    if not isinstance(raw_url, str) or not (cleaned := raw_url.strip()):
        return None
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None
    try:
        parts = urlsplit(cleaned)
        _ = parts.port
    except ValueError:
        return None
    return cleaned if parts.scheme.lower() in {"http", "https"} and parts.hostname else None


def canonicalize_url(raw_url: str) -> str:
    """Canonicalize an http/https job URL for deduplication, ledger, and cache lookups."""
    if (
        not isinstance(raw_url, str)
        or not (stripped := raw_url.strip())
        or any(ch.isspace() or ord(ch) < 32 for ch in stripped)
    ):
        return ""
    try:
        parts = urlsplit(stripped)
        port = parts.port
    except ValueError:
        return ""
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not (host := (parts.hostname or "").lower()):
        return ""
    host = host[4:] if host.startswith("www.") else host
    netloc = format_hostport(
        host, None if (scheme, port) in {("http", 80), ("https", 443)} else port
    )
    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/") or "/"
    if host == "finn.no":
        m = re.search(r"/(?:job/ad|fulltime/ad\.html)/(\d+)", path)
        if job_id := (m.group(1) if m else dict(parse_qsl(parts.query)).get("finnkode")):
            return f"https://finn.no/job/ad/{job_id}"
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        if m := re.fullmatch(r"/jobs/view/(?:[^/]+-)?(\d+)", path):
            return f"https://linkedin.com/jobs/view/{m.group(1)}"
    q_pairs = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
    )
    return urlunsplit(("https", netloc, path, urlencode(q_pairs), ""))


def normalized_employer(value: object) -> str:
    return _CORPORATE_SUFFIX_RE.sub(
        "", re.sub(r"[^a-z0-9]+", " ", clean_text(value).lower()).strip()
    ).strip()


@lru_cache(maxsize=32)
def _cached_employer_alias_map(employers: tuple[EmployerTarget, ...]) -> dict[str, str]:
    return {
        norm: canon
        for emp in employers
        if (canon := normalized_employer(emp.name))
        for raw in (emp.name, *emp.aliases)
        if (norm := normalized_employer(raw))
    }


def build_employer_alias_map(employers: Iterable[EmployerTarget]) -> dict[str, str]:
    return dict(
        _cached_employer_alias_map(employers if isinstance(employers, tuple) else tuple(employers))
    )


def employer_key(job: Mapping[str, Any], profile: CandidateProfile) -> str:
    name = normalized_employer(job.get("company"))
    return _cached_employer_alias_map(profile.priority_employers).get(name, name) if name else ""


def priority_employer(job: Mapping[str, Any], profile: CandidateProfile) -> bool:
    name = normalized_employer(job.get("company"))
    if name and name in _cached_employer_alias_map(profile.priority_employers):
        return True
    return (
        job.get("employer_tier") == "elite"
        and bool(clean_text(job.get("employer_evidence")))
        and clean_text(job.get("employer_evidence_url")).startswith("https://")
    )


def combined_text(job: Mapping[str, Any]) -> str:
    skills = job.get("skills")
    skills_txt = " ".join(str(s) for s in skills) if isinstance(skills, (list, tuple)) else ""
    return clean_text(
        " ".join(
            str(v or "")
            for v in (job.get("title"), job.get("description"), job.get("requirements"), skills_txt)
        )
    ).lower()


def term_matches(term: str, text: str) -> bool:
    needle = term.lower()
    return bool(needle) and (
        (needle in f" {text} ")
        if (needle[0].isspace() or needle[-1].isspace())
        else (needle in text)
    )


def infer_lane(job: Mapping[str, Any], profile: CandidateProfile) -> str:
    if (explicit := clean_text(job.get("lane")).lower()) in profile.track_map():
        return explicit
    title, text = clean_text(job.get("title")).lower(), combined_text(job)
    best_id, best_score = None, (0, 0)
    for t in profile.tracks:
        sc = (
            sum(1 for kw in t.title_keywords if term_matches(kw, title)),
            sum(1 for kw in t.body_keywords if term_matches(kw, text)),
        )
        if sc > best_score:
            best_id, best_score = t.id, sc
    return best_id or next(
        (t.id for t in profile.tracks if not t.require_priority_employer), profile.tracks[0].id
    )


def infer_seniority(job: Mapping[str, Any]) -> str:
    if explicit := clean_text(job.get("seniority")).lower():
        return explicit
    text = combined_text(job)
    if _INTERN_RE.search(text) or "summer placement" in text or "working student" in text:
        return "internship"
    if any(t in text for t in ("graduate", "new grad", "new-grad", "trainee", "entry level")):
        return "graduate"
    return "senior" if _SENIOR_TITLE_RE.search(clean_text(job.get("title")).lower()) else "junior"


def canonicalize_date_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return ensure_utc(value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if not (text := clean_text(value)):
        return ""
    return (
        text
        if _DATE_ONLY_RE.match(text)
        else (p.isoformat() if (p := parse_datetime(text)) is not None else text)
    )


def _hash_fields(stable: dict[str, str]) -> str:
    return hashlib.sha256(
        json.dumps(stable, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:20]


def content_hash(job: Mapping[str, Any]) -> str:
    dl = job.get("deadline")
    dl_norm = (
        ""
        if dl is None
        else (p.isoformat() if (p := parse_datetime(dl)) is not None else clean_text(dl))
    )
    return _hash_fields({**{k: clean_text(job.get(k)) for k in _HASH_FIELDS}, "deadline": dl_norm})


def legacy_content_hashes(job: Mapping[str, Any]) -> set[str]:
    lclean = lambda v: re.sub(r"\s+", " ", str(v or "")).strip().replace("*", "")
    base = {k: lclean(job.get(k)) for k in _HASH_FIELDS}
    dl, raw = job.get("deadline"), lclean(job.get("deadline"))
    spellings = {raw}
    if dl is not None and raw != "":
        if isinstance(dl, date) and not isinstance(dl, datetime):
            spellings.add(dl.isoformat())
        if (parsed := parse_datetime(dl)) is not None:
            iso_u, str_u, naive = parsed.isoformat(), str(parsed), parsed.replace(tzinfo=None)
            spellings.update(
                (
                    iso_u,
                    iso_u.replace("+00:00", "Z"),
                    str_u,
                    str_u.replace("+00:00", "Z"),
                    naive.isoformat(),
                    str(naive),
                )
            )
            no_sec = parsed.second == 0 and parsed.microsecond == 0
            if no_sec:
                spellings.update(
                    parsed.strftime(f)
                    for f in (
                        "%Y-%m-%dT%H:%M+00:00",
                        "%Y-%m-%dT%H:%MZ",
                        "%Y-%m-%d %H:%M+00:00",
                        "%Y-%m-%d %H:%MZ",
                        "%Y-%m-%dT%H:%M",
                        "%Y-%m-%d %H:%M",
                    )
                )
                if parsed.hour == 0 and parsed.minute == 0:
                    spellings.add(parsed.date().isoformat())
            for mins in _TZ_OFFSETS:
                local = parsed.astimezone(timezone(timedelta(minutes=mins)))
                spellings.update((local.isoformat(), str(local)))
                if no_sec:
                    off = f"{'+' if mins >= 0 else '-'}{abs(mins) // 60:02d}:{abs(mins) % 60:02d}"
                    spellings.update(
                        (
                            local.strftime("%Y-%m-%dT%H:%M") + off,
                            local.strftime("%Y-%m-%d %H:%M") + off,
                        )
                    )
    return {_hash_fields({**base, "deadline": sp}) for sp in spellings}


def record_urls(job: Mapping[str, Any]) -> set[str]:
    aliases = job.get("alternate_urls", ())
    vals = [job.get("url"), *(aliases if isinstance(aliases, (list, tuple)) else ())]
    return {c for v in vals if isinstance(v, str) and (c := canonicalize_url(v))}


def candidate_to_dict(candidate: VerifiedCandidate | Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(candidate, VerifiedCandidate):
        return dict(candidate)
    data = candidate.model_dump()
    data["alternate_urls"], data["signals"] = (
        list(candidate.alternate_urls),
        list(candidate.signals),
    )
    if candidate.skills is not None:
        data["skills"] = list(candidate.skills)
    return data
