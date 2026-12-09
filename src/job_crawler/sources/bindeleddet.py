"""Bindeleddet.no public JSON API discovery adapter."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import httpx

from job_crawler._common import ensure_utc
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import BindeleddetSourceConfig, RawLead, SourceAttempt, SourceStatus
from job_crawler.sources._utils import (
    DEFAULT_HTTP_TIMEOUT,
    classify_http_status,
    clean_text,
    http_client_cm,
    infer_country,
    parse_iso_datetime,
    strip_html,
)

BINDELEDDET_API_URL = "https://apiv2.bindeleddet.no/jobs/"
BINDELEDDET_FRONTEND_URL_TMPL = "https://bindeleddet.no/jobs/{id}/"


def canonical_bindeleddet_url(job_id: object) -> str | None:
    cleaned = str(job_id).strip() if job_id is not None else ""
    if not cleaned or any(ch.isspace() or ch in "/?#" for ch in cleaned):
        return None
    return BINDELEDDET_FRONTEND_URL_TMPL.format(id=cleaned)


def _format_description(job: dict[str, Any]) -> tuple[str, bool]:
    meta: list[str] = []
    if jt := clean_text(job.get("job_type")):
        meta.append(f"Job type: {jt}")
    yl = job.get("year_levels")
    if isinstance(yl, list) and (lvls := ", ".join(c for x in yl if (c := clean_text(x)))):
        meta.append(f"Year levels: {lvls}")
    elif isinstance(yl, str) and yl.strip():
        meta.append(f"Year levels: {yl.strip()}")
    body = strip_html(raw) if isinstance(raw := job.get("description"), str) else ""
    parts = [p for p in (body, " | ".join(meta)) if p]
    return "\n".join(parts).strip(), bool(body)


class BindeleddetAdapter:
    """Failure-isolated adapter for the Bindeleddet.no student job API."""

    source_id: str = "bindeleddet"

    def __init__(
        self, config: BindeleddetSourceConfig, *, client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT, now: datetime | None = None,
    ) -> None:
        self.config, self._client, self._timeout, self._now = config, client, timeout, now

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        def fail(status: SourceStatus, warning: str) -> tuple[list[RawLead], list[SourceAttempt]]:
            return [], [SourceAttempt(id=self.source_id, country=self.config.country, status=status, warning=warning)]

        with http_client_cm(self._client, self._timeout) as client:
            try:
                resp = client.get(BINDELEDDET_API_URL)
            except httpx.HTTPError as exc:
                return fail("error", f"Bindeleddet request failed: {exc}")
        if resp.status_code != 200:
            return fail(classify_http_status(resp.status_code), f"Bindeleddet returned HTTP {resp.status_code}")
        try:
            payload = resp.json()
        except ValueError as exc:
            return fail("error", f"Invalid JSON from Bindeleddet API: {exc}")
        if not isinstance(payload, list):
            return fail("error", "Unexpected Bindeleddet response shape (expected JSON list)")

        now = ensure_utc(self._now)
        max_stale = timedelta(days=profile.hard_gates.max_stale_days)
        leads: list[RawLead] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            url, title = canonical_bindeleddet_url(item.get("id")), clean_text(item.get("title"))
            if not url or not title:
                continue
            deadline_dt, created_dt = parse_iso_datetime(item.get("deadline")), parse_iso_datetime(item.get("created_at"))
            if (deadline_dt and deadline_dt < now) or (not deadline_dt and created_dt and (now - created_dt) > max_stale):
                continue
            loc = clean_text(item.get("location"))
            country = infer_country(loc, default_country=self.config.country, preferred_countries=profile.all_target_countries()) or self.config.country
            desc, has_body = _format_description(item)
            leads.append(RawLead(
                title=title, company=clean_text(item.get("company_name")), location=loc, country=country,
                url=url, source_id=self.source_id, description=desc or None,
                posted_at=created_dt.isoformat() if created_dt else None,
                deadline=deadline_dt.isoformat() if deadline_dt else None,
                needs_page_fetch=not has_body, evidence_verified=False,
            ))
        return leads, [SourceAttempt(
            id=self.source_id, country=self.config.country, status="ok" if leads else "nothing_new",
            fetched_count=len(payload), new_count=len(leads),
        )]
