"""Configurable hard-eligibility gates and source coverage validation."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo

from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import SourceAttempt
from job_crawler.pipeline.normalize import (
    _legacy_combined_text,
    canonicalize_url,
    clean_text,
    combined_text,
    infer_lane,
    infer_seniority,
    normalize_job_country,
    parse_datetime,
    priority_employer,
)

CLOSED_PHRASES: tuple[str, ...] = (
    "no longer accepting applications",
    "position closed",
    "vacancy closed",
)

SENIOR_LEVELS: frozenset[str] = frozenset(
    {"senior", "staff", "principal", "lead", "director", "head"}
)

_PHD_REQUIRED_RE = re.compile(r"\b(ph\.?d|doctorate)\s+(is\s+)?required\b")
_YEARS_TEXT_RE = re.compile(r"\b(\d+)\+?\s+years?\b")
_DATE_ONLY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_FINN_TZ_NAME = "Europe/Oslo"


def _is_finn_job(job: Mapping[str, Any]) -> bool:
    for key in ("source", "source_id"):
        if clean_text(job.get(key)).lower() == "finn":
            return True
    raw_url = clean_text(job.get("url"))
    return bool(raw_url) and canonicalize_url(raw_url).startswith("https://finn.no/job/ad/")


def _extract_source_fields(source: SourceAttempt | Mapping[str, Any]) -> tuple[str, str, str]:
    if isinstance(source, SourceAttempt):
        return source.id, normalize_job_country(source.country, default=""), source.status
    country = normalize_job_country(source.get("country"), default="")
    source_id = clean_text(source.get("id"))
    status = clean_text(source.get("status")).lower()
    return source_id, country, status


def hard_gate(
    job: Mapping[str, Any],
    now: datetime,
    profile: CandidateProfile,
    *,
    legacy_mode: bool = False,
) -> str | None:
    """Return a rejection reason string if the candidate fails any configured gate, else None."""
    now_utc = (
        now.replace(tzinfo=timezone.utc)
        if now.tzinfo is None
        else now.astimezone(timezone.utc)
    )

    if job.get("evidence_verified") is False:
        return "unverified_evidence"

    text = _legacy_combined_text(job) if legacy_mode else combined_text(job)
    if job.get("open") is False or any(term in text for term in CLOSED_PHRASES):
        return "closed"

    raw_deadline = job.get("deadline")
    deadline = parse_datetime(raw_deadline)
    if deadline:
        ref_date = now_utc.date()
        if (
            not legacy_mode
            and isinstance(raw_deadline, str)
            and _DATE_ONLY_RE.fullmatch(raw_deadline.strip())
            and _is_finn_job(job)
        ):
            ref_date = now_utc.astimezone(ZoneInfo(_FINN_TZ_NAME)).date()
        if deadline.date() < ref_date:
            return "deadline_passed"

    gates = profile.hard_gates
    posted_at = parse_datetime(job.get("posted_at"))
    if (
        not deadline
        and not job.get("rolling")
        and posted_at
        and (now_utc - posted_at).days > gates.max_stale_days
    ):
        return "stale_undated"

    if not gates.allow_phd_required:
        if job.get("phd_required") is True or _PHD_REQUIRED_RE.search(text):
            return "phd_required"

    if not gates.allow_security_clearance:
        if job.get("security_clearance") is True or "security clearance required" in text:
            return "security_clearance"

    max_years = gates.max_years_required
    years_required = job.get("years_required")
    parsed_years_required = False
    if years_required is not None and not isinstance(years_required, bool):
        try:
            years_val: float | None = float(years_required)
        except (OverflowError, TypeError, ValueError):
            years_val = None
        if years_val is not None:
            if legacy_mode:
                if (max_years == 0 and years_val > 0) or (max_years > 0 and years_val >= max_years):
                    return f"experience_{max_years}_plus"
            elif math.isfinite(years_val) and years_val >= 0:
                if (max_years == 0 and years_val > 0) or (max_years > 0 and years_val >= max_years):
                    return f"experience_{max_years}_plus"
                parsed_years_required = True

    jev_exceeds_raw = None if legacy_mode else job.get("jev_exceeds_max_years")
    jev_exceeds = jev_exceeds_raw if isinstance(jev_exceeds_raw, bool) else None
    if jev_exceeds is True and not parsed_years_required:
        return f"experience_{max_years}_plus"

    skip_years_regex = (not legacy_mode) and (jev_exceeds is False)
    if not skip_years_regex and "preferred" not in text:
        text_threshold = 1 if max_years == 0 else max_years
        for match in _YEARS_TEXT_RE.finditer(text):
            years_mentioned = int(match.group(1))
            if text_threshold <= years_mentioned <= 19:
                return f"experience_{max_years}_plus"

    lane = infer_lane(job, profile, legacy_mode=legacy_mode)
    track = profile.track_map().get(lane)
    if track and track.require_priority_employer and not priority_employer(job, profile):
        return f"{track.id}_employer_not_priority"

    if gates.exclude_senior_titles:
        seniority = infer_seniority(job, legacy_mode=legacy_mode)
        if seniority in SENIOR_LEVELS:
            return "senior_role"

    if gates.exclude_pure_frontend and job.get("pure_frontend") is True:
        return "pure_frontend"

    if gates.exclude_nontechnical_pm and job.get("nontechnical_pm") is True:
        return "nontechnical_pm"

    if not canonicalize_url(clean_text(job.get("url"))):
        return "missing_url"

    return None


def validate_coverage(
    sources_or_payload: Sequence[SourceAttempt | Mapping[str, Any]] | Mapping[str, Any],
    profile: CandidateProfile,
    *,
    mode: Literal["warn", "error"] | None = None,
) -> list[str]:
    """Validate source coverage per country; warn or raise ValueError based on coverage mode."""
    if isinstance(sources_or_payload, Mapping):
        raw_sources = sources_or_payload.get("sources") or ()
    else:
        raw_sources = sources_or_payload
    if not isinstance(raw_sources, Sequence) or isinstance(raw_sources, (str, bytes)):
        raw_sources = ()

    attempted: Counter[str] = Counter()
    unique_ids: set[tuple[str, str]] = set()
    for source in raw_sources:
        if not isinstance(source, (SourceAttempt, Mapping)):
            continue
        source_id, country, status = _extract_source_fields(source)
        if status == "skipped":
            continue
        if country and source_id and (country, source_id) not in unique_ids:
            attempted[country] += 1
            unique_ids.add((country, source_id))

    if profile.coverage.minimum_per_country:
        requirements = dict(profile.coverage.minimum_per_country)
    else:
        requirements = {country: 1 for country in profile.geography.primary_countries}

    missing = [
        f"{country} {attempted[country]}/{minimum}"
        for country, minimum in requirements.items()
        if attempted[country] < minimum
    ]
    if not missing:
        return []

    effective_mode = mode if mode is not None else profile.coverage.mode
    if effective_mode not in {"warn", "error"}:
        raise ValueError(f"unsupported coverage mode: {effective_mode!r}")
    if effective_mode == "error":
        raise ValueError("insufficient source coverage: " + ", ".join(missing))

    return [f"insufficient source coverage: {item}" for item in missing]
