"""Optional Agent-Reach LinkedIn staging reader adapter."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from job_crawler._common import ensure_utc
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import LinkedInStagingConfig, RawLead, SourceAttempt, SourceStatus
from job_crawler.sources._utils import (
    clean_text,
    fallback_attempt_country,
    infer_country,
    is_safe_http_url,
    parse_iso_datetime,
    strip_tracking_params,
    try_normalize_country,
)

BLOCKED_REACH_CODES = frozenset({"NEED_LOGIN", "PLATFORM_BLOCKED", "RATE_LIMITED"})
VALID_ATTEMPT_STATUSES = frozenset({"ok", "nothing_new", "blocked", "stale", "error", "skipped"})


class LinkedInStagingAdapter:
    """Read fresh Agent-Reach linkedin_candidates.json without blocking runs on failure."""

    source_id: str = "linkedin_staging"

    def __init__(self, config: LinkedInStagingConfig, *, base_dir: Path | None = None, now: datetime | None = None) -> None:
        self.config, self._base_dir, self._now = config, base_dir, now

    def resolved_path(self) -> Path:
        raw = Path(self.config.path).expanduser()
        return (self._base_dir / raw) if (not raw.is_absolute() and self._base_dir is not None) else raw

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        fb_country = fallback_attempt_country(profile)
        staging_path = self.resolved_path()
        def fail(status: SourceStatus, warning: str) -> tuple[list[RawLead], list[SourceAttempt]]:
            return [], [SourceAttempt(id=self.source_id, country=fb_country, status=status, warning=warning)]

        if not staging_path.exists():
            return fail("skipped", f"LinkedIn staging file not found: {staging_path}")
        try:
            data = json.loads(staging_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return fail("error", f"Failed to read LinkedIn staging file {staging_path}: {exc}")
        if not isinstance(data, dict):
            return fail("error", "LinkedIn staging JSON root must be an object.")
        if (ver := data.get("schema_version")) != 1:
            return fail("error", f"Unsupported LinkedIn staging schema_version: {ver!r}")
        if (run_status := data.get("status")) == "running":
            return fail("stale", "LinkedIn staging collector is still running (status='running').")
        if run_status not in {"complete", "partial"}:
            return fail("error", f"LinkedIn staging run has unexpected status: {run_status!r}")
        if (fetched_at := parse_iso_datetime(data.get("fetched_at"))) is None:
            return fail("error", "LinkedIn staging is missing a valid fetched_at timestamp.")

        age_secs = (ensure_utc(self._now) - fetched_at).total_seconds()
        if age_secs < 0:
            return fail("stale", "LinkedIn staging fetched_at timestamp is in the future.")
        if age_secs > self.config.max_age_hours * 3600:
            return fail("stale", f"LinkedIn staging is stale ({age_secs / 3600.0:.1f}h old, max {self.config.max_age_hours}h).")
        if not isinstance(raw_cands := data.get("candidates", []), list):
            return fail("error", "LinkedIn staging 'candidates' field must be a list.")

        leads: list[RawLead] = []
        by_country: dict[str, int] = {}
        for item in raw_cands:
            if isinstance(item, dict):
                lead, disc_country = self._parse_candidate(item, profile)
                if lead is not None:
                    leads.append(lead)
                    if bucket := (disc_country or lead.country):
                        by_country[bucket] = by_country.get(bucket, 0) + 1

        errors = data.get("errors") if isinstance(data.get("errors"), list) else []
        err_codes = [str(e["code"]) for e in errors if isinstance(e, dict) and e.get("code")]
        code_note = f" (errors: {', '.join(err_codes)})" if err_codes else ""
        partial_warn = f"LinkedIn staging run was partial{code_note}." if (run_status == "partial" or err_codes) else None
        return leads, self._build_attempts(data, len(leads), by_country, err_codes, partial_warn, fb_country)

    def _parse_candidate(self, item: dict[str, Any], profile: CandidateProfile) -> tuple[RawLead | None, str | None]:
        raw_url, title = item.get("url"), clean_text(item.get("title"))
        if not title or not isinstance(raw_url, str) or not is_safe_http_url(raw_url):
            return None, None
        url = strip_tracking_params(raw_url)
        apply_url = item.get("apply_url")
        alt = (c,) if isinstance(apply_url, str) and is_safe_http_url(apply_url) and (c := strip_tracking_params(apply_url)) != url else ()
        loc = clean_text(item.get("location"))
        country = try_normalize_country(item.get("country")) or infer_country(loc, preferred_countries=profile.all_target_countries())
        disc_country = try_normalize_country(item.get("query_country")) or country
        desc = clean_text(item.get("description"))
        has_full = bool(desc) and clean_text(item.get("detail_status")).lower() == "fetched" and item.get("description_complete") is True
        posted = parse_iso_datetime(item.get("posted_at"))
        return RawLead(
            title=title, company=clean_text(item.get("company")), location=loc, country=country,
            url=url, alternate_urls=alt,
            source_id=f"linkedin_{disc_country.lower()}" if disc_country else self.source_id,
            description=desc or None, posted_at=posted.isoformat() if posted else None,
            needs_page_fetch=not has_full, evidence_verified=False,
        ), disc_country

    def _build_attempts(
        self, data: dict[str, Any], leads_count: int, by_country: dict[str, int],
        err_codes: list[str], partial_warn: str | None, fb_country: str,
    ) -> list[SourceAttempt]:
        attempts: list[SourceAttempt] = []
        if isinstance(raw_sources := data.get("sources"), list):
            for entry in raw_sources:
                if not isinstance(entry, dict):
                    continue
                country = try_normalize_country(entry.get("country")) or fb_country
                raw_st = clean_text(entry.get("status")).lower()
                count = by_country.get(country, 0)
                status: SourceStatus = raw_st if raw_st in VALID_ATTEMPT_STATUSES else ("ok" if count > 0 else "nothing_new")  # type: ignore[assignment]
                warn = f"LinkedIn staging reported {status} for {country}; loaded {count} partial lead(s)." if (status in {"blocked", "error"} and count > 0) else partial_warn
                attempts.append(SourceAttempt(
                    id=clean_text(entry.get("id")) or f"linkedin_{country.lower()}",
                    country=country, status=status, fetched_count=count, new_count=count, warning=warn,
                ))
        if attempts:
            return attempts
        summary_status: SourceStatus = (
            "ok" if leads_count > 0
            else "blocked" if any(c in BLOCKED_REACH_CODES for c in err_codes)
            else "error" if err_codes else "nothing_new"
        )
        return [SourceAttempt(id=self.source_id, country=fb_country, status=summary_status, fetched_count=leads_count, new_count=leads_count, warning=partial_warn)]
