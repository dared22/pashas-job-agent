"""Text, datetime, URL, employer, seniority, and track normalization helpers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from job_crawler._common import ensure_utc
from job_crawler.models.job import VerifiedCandidate
from job_crawler.models.profile import VALID_COUNTRY_CODES, CandidateProfile, EmployerTarget
from job_crawler.sources._utils import TRACKING_QUERY_PARAMS

TRACKING_PARAMS = TRACKING_QUERY_PARAMS
COUNTRY_FLAGS = {"NO": "🇳🇴", "NL": "🇳🇱", "CH": "🇨🇭", "IE": "🇮🇪", "UK": "🇬🇧", "GB": "🇬🇧", "EU": "🇪🇺"}
_CORPORATE_SUFFIX_RE = re.compile(r"\s+(inc|ltd|limited|llc|plc|ag|asa|as|bv|b v|sa|s a)$")
_SENIOR_TITLE_RE = re.compile(r"\b(senior|staff|principal|lead|director|head)\b")
_INTERN_RE = re.compile(r"\bintern(?:ships?|s)?\b")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_LEGACY_VALID_LANES = frozenset({"ai_research", "ai_engineering", "quant_ml", "data_science"})
_LEGACY_DATA_SCIENCE_TITLES = ("data scientist", "data science", "decision scientist", "product scientist")
_LEGACY_RESEARCH_TERMS = (
    "research engineer", "research scientist", "research software", "applied scientist",
    "scientific machine learning", "time series", "time-series", "forecasting", "state space",
    "state-space", "sequential model", "neural sde", "stochastic", "probabilistic forecasting",
    "spatiotemporal", "signal processing",
)
_LEGACY_QUANT_TERMS = ("quantitative", "quant developer", "systematic trading", "trading research", "market making", "asset management", "hedge fund", "pricing model")
_LEGACY_ML_TERMS = ("machine learning", "deep learning", "pytorch", "transformer", "llm", "foundation model", "artificial intelligence", " ai ")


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


def parse_datetime(value: object) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        text = str(value).strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            try:
                parsed = datetime.strptime(text, "%Y-%m-%d")
            except ValueError:
                return None
    return ensure_utc(parsed)


def _legacy_clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().replace("*", "")


def clean_text(value: object, limit: int | None = None) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip().replace("```", "").replace("*", "")
    return (text[: limit - 1].rstrip() + "…") if limit and len(text) > limit else text


def canonicalize_url(raw_url: str) -> str:
    raw = str(raw_url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return ""
    if parts.scheme.lower() not in {"http", "https"} or not (host := (parts.hostname or "").lower()):
        return ""
    host = host[4:] if host.startswith("www.") else host
    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/") or "/"
    if host == "finn.no":
        m = re.search(r"/(?:job/ad|fulltime/ad\.html)/(\d+)", path)
        if job_id := (m.group(1) if m else dict(parse_qsl(parts.query)).get("finnkode")):
            return f"https://finn.no/job/ad/{job_id}"
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        if m := re.fullmatch(r"/jobs/view/(?:[^/]+-)?(\d+)", path):
            return f"https://linkedin.com/jobs/view/{m.group(1)}"
    q_pairs = sorted(
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
    )
    return urlunsplit(("https", host, path, urlencode(q_pairs), ""))


def normalized_employer(value: object) -> str:
    return _CORPORATE_SUFFIX_RE.sub("", re.sub(r"[^a-z0-9]+", " ", clean_text(value).lower()).strip()).strip()


@lru_cache(maxsize=32)
def _cached_employer_alias_map(employers: tuple[EmployerTarget, ...]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for emp in employers:
        if canonical := normalized_employer(emp.name):
            alias_map[canonical] = canonical
            for alias in emp.aliases:
                if norm := normalized_employer(alias):
                    alias_map[norm] = canonical
    return alias_map


def build_employer_alias_map(employers: Iterable[EmployerTarget]) -> dict[str, str]:
    return dict(_cached_employer_alias_map(employers if isinstance(employers, tuple) else tuple(employers)))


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


def combined_text(job: Mapping[str, Any], *, legacy: bool = False) -> str:
    skills = job.get("skills")
    skills_txt = " ".join(str(s) for s in skills) if isinstance(skills, (list, tuple)) else ""
    joined = " ".join(str(v or "") for v in (job.get("title"), job.get("description"), job.get("requirements"), skills_txt))
    return (_legacy_clean_text(joined) if legacy else clean_text(joined)).lower()


def _legacy_combined_text(job: Mapping[str, Any]) -> str:
    return combined_text(job, legacy=True)


def term_matches(term: str, text: str) -> bool:
    needle = term.lower()
    if not needle:
        return False
    return (needle in f" {text} ") if (needle[0].isspace() or needle[-1].isspace()) else (needle in text)


def legacy_infer_lane(job: Mapping[str, Any]) -> str:
    if (explicit := str(job.get("lane", "")).strip().lower()) in _LEGACY_VALID_LANES:
        return explicit
    text, title = _legacy_combined_text(job), _legacy_clean_text(job.get("title")).lower()
    if any(t in title for t in _LEGACY_DATA_SCIENCE_TITLES):
        return "data_science"
    if any(t in text for t in _LEGACY_RESEARCH_TERMS):
        return "ai_research"
    if any(t in text for t in _LEGACY_QUANT_TERMS) and any(t in text for t in _LEGACY_ML_TERMS):
        return "quant_ml"
    return "ai_engineering"


def infer_lane(job: Mapping[str, Any], profile: CandidateProfile, *, legacy_mode: bool = False) -> str:
    if legacy_mode:
        return legacy_infer_lane(job)
    track_map = profile.track_map()
    if (explicit := clean_text(job.get("lane")).lower()) in track_map:
        return explicit
    title, text = clean_text(job.get("title")).lower(), combined_text(job)
    best_id, best_score = None, (0, 0)
    for t in profile.tracks:
        sc = (sum(1 for kw in t.title_keywords if term_matches(kw, title)), sum(1 for kw in t.body_keywords if term_matches(kw, text)))
        if sc > best_score:
            best_id, best_score = t.id, sc
    if best_id is not None:
        return best_id
    return next((t.id for t in profile.tracks if not t.require_priority_employer), profile.tracks[0].id)


def infer_seniority(job: Mapping[str, Any], *, legacy_mode: bool = False) -> str:
    cleaner = _legacy_clean_text if legacy_mode else clean_text
    if explicit := cleaner(job.get("seniority")).lower():
        return explicit
    text = combined_text(job, legacy=legacy_mode)
    if ("intern" in text if legacy_mode else bool(_INTERN_RE.search(text))) or "summer placement" in text or "working student" in text:
        return "internship"
    if any(t in text for t in ("graduate", "new grad", "new-grad", "trainee", "entry level")):
        return "graduate"
    return "senior" if _SENIOR_TITLE_RE.search(cleaner(job.get("title")).lower()) else "junior"


def canonicalize_date_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return ensure_utc(value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if not (text := clean_text(value)):
        return ""
    if _DATE_ONLY_RE.match(text):
        return text
    return parsed.isoformat() if (parsed := parse_datetime(text)) is not None else text


def _hash_fields(stable: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(stable, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def _legacy_deadline_spellings(value: object) -> set[str]:
    raw = _legacy_clean_text(value)
    spellings = {raw}
    if value is None or raw == "":
        return spellings
    if isinstance(value, date) and not isinstance(value, datetime):
        spellings.add(value.isoformat())
    if (parsed := parse_datetime(value)) is None:
        return spellings
    iso_utc, str_utc, naive = parsed.isoformat(), str(parsed), parsed.replace(tzinfo=None)
    spellings.update((iso_utc, iso_utc.replace("+00:00", "Z"), str_utc, str_utc.replace("+00:00", "Z"), naive.isoformat(), str(naive)))
    no_sec = parsed.second == 0 and parsed.microsecond == 0
    if no_sec:
        spellings.update(parsed.strftime(f) for f in ("%Y-%m-%dT%H:%M+00:00", "%Y-%m-%dT%H:%MZ", "%Y-%m-%d %H:%M+00:00", "%Y-%m-%d %H:%MZ", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M"))
        if parsed.hour == 0 and parsed.minute == 0:
            spellings.add(parsed.date().isoformat())
    offsets = [h * 60 for h in range(-12, 15) if h != 0] + [-210, 210, 270, 330, 345, 390, 570, 630, 765]
    for mins in offsets:
        local = parsed.astimezone(timezone(timedelta(minutes=mins)))
        spellings.update((local.isoformat(), str(local)))
        if no_sec:
            off = f"{'+' if mins >= 0 else '-'}{abs(mins) // 60:02d}:{abs(mins) % 60:02d}"
            spellings.update((local.strftime("%Y-%m-%dT%H:%M") + off, local.strftime("%Y-%m-%d %H:%M") + off))
    return spellings


def legacy_content_hash(job: Mapping[str, Any]) -> str:
    return _hash_fields({k: _legacy_clean_text(job.get(k)) for k in ("title", "company", "location", "description", "deadline", "requirements")})


def legacy_content_hashes(job: Mapping[str, Any]) -> set[str]:
    base = {k: _legacy_clean_text(job.get(k)) for k in ("title", "company", "location", "description", "requirements")}
    return {_hash_fields({**base, "deadline": sp}) for sp in _legacy_deadline_spellings(job.get("deadline"))}


def content_hash(job: Mapping[str, Any]) -> str:
    dl = job.get("deadline")
    dl_norm = "" if dl is None else (p.isoformat() if (p := parse_datetime(dl)) is not None else clean_text(dl))
    return _hash_fields({
        **{k: clean_text(job.get(k)) for k in ("title", "company", "location", "description", "requirements")},
        "deadline": dl_norm,
    })


def record_urls(job: Mapping[str, Any]) -> set[str]:
    aliases = job.get("alternate_urls", ())
    vals = [job.get("url"), *(aliases if isinstance(aliases, (list, tuple)) else ())]
    return {c for v in vals if isinstance(v, str) and (c := canonicalize_url(v))}


def candidate_to_dict(candidate: VerifiedCandidate | Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(candidate, VerifiedCandidate):
        return dict(candidate)
    data = candidate.model_dump()
    data["alternate_urls"] = list(candidate.alternate_urls)
    data["signals"] = list(candidate.signals)
    if candidate.skills is not None:
        data["skills"] = list(candidate.skills)
    return data
