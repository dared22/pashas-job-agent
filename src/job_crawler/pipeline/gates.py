"""Configurable hard-eligibility gates and source coverage validation."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from job_crawler._common import ensure_utc
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import SourceAttempt
from job_crawler.pipeline.normalize import (
    canonicalize_url,
    clean_text,
    combined_text,
    infer_lane,
    infer_seniority,
    normalize_job_country,
    parse_datetime,
    priority_employer,
)

CLOSED_PHRASES = ("no longer accepting applications", "position closed", "vacancy closed")
SENIOR_LEVELS = frozenset({"senior", "staff", "principal", "lead", "director", "head"})
_PHD_REQUIRED_RE = re.compile(r"\b(ph\.?d|doctorate)\s+(is\s+)?required\b")
_YEARS_TEXT_RE = re.compile(r"\b(\d+)\+?\s+years?\b")
_DATE_ONLY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_FINN_TZ = ZoneInfo("Europe/Oslo")


def _is_finn_job(job: Mapping[str, Any]) -> bool:
    if any(clean_text(job.get(k)).lower() == "finn" for k in ("source", "source_id")):
        return True
    raw_url = clean_text(job.get("url"))
    return bool(raw_url) and canonicalize_url(raw_url).startswith("https://finn.no/job/ad/")


def _extract_source_fields(source: SourceAttempt | Mapping[str, Any]) -> tuple[str, str, str]:
    if isinstance(source, SourceAttempt):
        return source.id, normalize_job_country(source.country, default=""), source.status
    return clean_text(source.get("id")), normalize_job_country(source.get("country"), default=""), clean_text(source.get("status")).lower()


def hard_gate(job: Mapping[str, Any], now: datetime, profile: CandidateProfile, *, legacy_mode: bool = False) -> str | None:
    """Return a rejection reason string if the candidate fails any configured gate, else None."""
    now_utc = ensure_utc(now)
    if job.get("evidence_verified") is False:
        return "unverified_evidence"
    text = combined_text(job, legacy=legacy_mode)
    if job.get("open") is False or any(t in text for t in CLOSED_PHRASES):
        return "closed"

    raw_dl = job.get("deadline")
    if deadline := parse_datetime(raw_dl):
        is_finn_date = not legacy_mode and isinstance(raw_dl, str) and bool(_DATE_ONLY_RE.fullmatch(raw_dl.strip())) and _is_finn_job(job)
        ref_date = now_utc.astimezone(_FINN_TZ).date() if is_finn_date else now_utc.date()
        if deadline.date() < ref_date:
            return "deadline_passed"

    gates = profile.hard_gates
    posted = parse_datetime(job.get("posted_at"))
    if not deadline and not job.get("rolling") and posted and (now_utc - posted).days > gates.max_stale_days:
        return "stale_undated"
    if not gates.allow_phd_required and (job.get("phd_required") is True or _PHD_REQUIRED_RE.search(text)):
        return "phd_required"
    if not gates.allow_security_clearance and (job.get("security_clearance") is True or "security clearance required" in text):
        return "security_clearance"

    max_years = gates.max_years_required
    years_raw = job.get("years_required")
    parsed_years = False
    if years_raw is not None and not isinstance(years_raw, bool):
        try:
            yval: float | None = float(years_raw)
        except (OverflowError, TypeError, ValueError):
            yval = None
        if yval is not None and (legacy_mode or (math.isfinite(yval) and yval >= 0)):
            if (max_years == 0 and yval > 0) or (max_years > 0 and yval >= max_years):
                return f"experience_{max_years}_plus"
            if not legacy_mode:
                parsed_years = True

    jev_exc = job.get("jev_exceeds_max_years") if (not legacy_mode and isinstance(job.get("jev_exceeds_max_years"), bool)) else None
    if jev_exc is True and not parsed_years:
        return f"experience_{max_years}_plus"
    if not ((not legacy_mode) and jev_exc is False) and "preferred" not in text:
        thresh = 1 if max_years == 0 else max_years
        if any(thresh <= int(m.group(1)) <= 19 for m in _YEARS_TEXT_RE.finditer(text)):
            return f"experience_{max_years}_plus"

    track = profile.track_map().get(infer_lane(job, profile, legacy_mode=legacy_mode))
    if track and track.require_priority_employer and not priority_employer(job, profile):
        return f"{track.id}_employer_not_priority"
    if gates.exclude_senior_titles and infer_seniority(job, legacy_mode=legacy_mode) in SENIOR_LEVELS:
        return "senior_role"
    if gates.exclude_pure_frontend and job.get("pure_frontend") is True:
        return "pure_frontend"
    if gates.exclude_nontechnical_pm and job.get("nontechnical_pm") is True:
        return "nontechnical_pm"
    return "missing_url" if not canonicalize_url(clean_text(job.get("url"))) else None


def validate_coverage(
    sources_or_payload: Sequence[SourceAttempt | Mapping[str, Any]] | Mapping[str, Any],
    profile: CandidateProfile,
    *,
    mode: Literal["warn", "error"] | None = None,
) -> list[str]:
    raw = sources_or_payload.get("sources") or () if isinstance(sources_or_payload, Mapping) else sources_or_payload
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raw = ()
    attempted: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    for src in raw:
        if isinstance(src, (SourceAttempt, Mapping)):
            sid, ctry, status = _extract_source_fields(src)
            if status != "skipped" and ctry and sid and (ctry, sid) not in seen:
                attempted[ctry] += 1
                seen.add((ctry, sid))
    reqs = dict(profile.coverage.minimum_per_country) if profile.coverage.minimum_per_country else {c: 1 for c in profile.geography.primary_countries}
    missing = [f"{c} {attempted[c]}/{m}" for c, m in reqs.items() if attempted[c] < m]
    if not missing:
        return []
    eff_mode = mode if mode is not None else profile.coverage.mode
    if eff_mode not in {"warn", "error"}:
        raise ValueError(f"unsupported coverage mode: {eff_mode!r}")
    if eff_mode == "error":
        raise ValueError("insufficient source coverage: " + ", ".join(missing))
    return [f"insufficient source coverage: {item}" for item in missing]
