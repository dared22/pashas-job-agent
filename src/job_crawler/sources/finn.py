"""FINN.no public job search SSR discovery adapter."""

from __future__ import annotations

import base64
import binascii
import json
import math
import re
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import FinnSourceConfig, RawLead, SourceAttempt, SourceStatus
from job_crawler.sources._utils import (
    BLOCKED_HTTP_STATUSES,
    DEFAULT_HTTP_TIMEOUT,
    build_http_client,
    clean_text,
    infer_country,
    parse_iso_datetime,
)

FINN_SEARCH_URL = "https://www.finn.no/job/search"
FINN_AD_URL_TMPL = "https://finn.no/job/ad/{id}"
_FINN_TZ_NAME = "Europe/Oslo"

_FINN_ID_RE = re.compile(r"^[0-9]+$")
_DATE_ONLY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_REACT_QUERY_SCRIPT_RE = re.compile(
    r"<script\b[^>]*\bdata-react-query-state\b[^>]*>(.*?)</script>",
    re.IGNORECASE | re.DOTALL,
)


def canonical_finn_url(job_id: object) -> str | None:
    """Build the canonical FINN.no job ad URL (`https://finn.no/job/ad/<id>`)."""
    if isinstance(job_id, bool) or job_id is None:
        return None
    cleaned = str(job_id).strip()
    if not _FINN_ID_RE.fullmatch(cleaned):
        return None
    return FINN_AD_URL_TMPL.format(id=cleaned)


def _parse_finn_timestamp(value: object) -> datetime | None:
    """Parse FINN.no epoch-millisecond timestamps or ISO strings into UTC datetimes."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            num = float(value)
        except (OverflowError, ValueError):
            return None
        if not math.isfinite(num) or num <= 0:
            return None
        # FINN.no search docs represent timestamps as epoch milliseconds.
        seconds = num / 1000.0 if abs(num) >= 1e11 else num
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if _FINN_ID_RE.fullmatch(stripped):
            try:
                parsed_int = int(stripped)
            except ValueError:
                return None
            return _parse_finn_timestamp(parsed_int)
        return parse_iso_datetime(stripped)
    return None


def _parse_finn_deadline(value: object) -> tuple[datetime | None, bool]:
    """Parse a FINN.no deadline and report whether it was a date-only YYYY-MM-DD value."""
    if isinstance(value, str):
        stripped = value.strip()
        if _DATE_ONLY_RE.fullmatch(stripped):
            return parse_iso_datetime(stripped), True
    return _parse_finn_timestamp(value), False


def _resolve_doc_url(doc: dict[str, Any]) -> str | None:
    """Resolve the canonical FINN.no job ad URL from a search doc."""
    return canonical_finn_url(doc.get("ad_id")) or canonical_finn_url(doc.get("id"))


def build_finn_queries(
    profile: CandidateProfile,
    config: FinnSourceConfig,
    *,
    broad_recall: bool | None = None,
) -> list[str]:
    """Build bounded deduplicated search queries for FINN.no."""
    limit = config.max_queries_per_run
    if limit <= 0:
        return []

    use_broad = profile.jev.broad_recall if broad_recall is None else broad_recall

    raw_candidates: list[str] = []
    if config.queries:
        raw_candidates.extend(config.queries)
    else:
        for track in profile.tracks:
            raw_candidates.extend(track.search_queries)
        for track in profile.tracks:
            raw_candidates.extend(track.title_keywords)
        if use_broad:
            for track in profile.tracks:
                raw_candidates.extend(track.body_keywords)
        for track in profile.tracks:
            raw_candidates.append(track.name)

    queries: list[str] = []
    seen: set[str] = set()
    for raw in raw_candidates:
        cleaned = clean_text(raw)
        key = cleaned.lower()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        queries.append(cleaned)
        if len(queries) >= limit:
            break
    return queries


def _decode_react_query_payload(raw_body: str) -> Any:
    """Decode base64-encoded (or raw) JSON from FINN's data-react-query-state script."""
    stripped = raw_body.strip()
    if not stripped:
        return None
    if stripped.startswith(("{", "[")):
        try:
            return json.loads(stripped)
        except ValueError:
            return None
    try:
        decoded_bytes = base64.b64decode(stripped, validate=True)
        return json.loads(decoded_bytes.decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None


def parse_finn_search_html(html: str) -> tuple[list[dict[str, Any]], bool]:
    """Extract structured job ad dicts and whether valid React Query state was present."""
    docs: list[dict[str, Any]] = []
    found_state = False
    for match in _REACT_QUERY_SCRIPT_RE.finditer(html):
        payload = _decode_react_query_payload(match.group(1))
        if not isinstance(payload, dict):
            continue
        queries = payload.get("queries")
        if not isinstance(queries, list):
            continue
        for query_item in queries:
            if not isinstance(query_item, dict):
                continue
            state = query_item.get("state")
            if not isinstance(state, dict):
                continue
            data = state.get("data")
            if not isinstance(data, dict):
                continue
            raw_docs = data.get("docs")
            if not isinstance(raw_docs, list):
                continue
            found_state = True
            for doc in raw_docs:
                if not isinstance(doc, dict):
                    continue
                doc_type = doc.get("type")
                if doc_type is not None and str(doc_type).strip().lower() != "job":
                    continue
                if _resolve_doc_url(doc) is not None:
                    docs.append(doc)
    return docs, found_state


def _build_finn_lead(
    doc: dict[str, Any],
    *,
    profile: CandidateProfile,
    default_country: str,
    now: datetime,
    max_stale: timedelta,
) -> RawLead | None:
    url = _resolve_doc_url(doc)
    if url is None:
        return None

    heading = clean_text(doc.get("heading"))
    job_title = clean_text(doc.get("job_title"))
    title = job_title or heading
    if not title:
        return None

    deadline_dt, deadline_is_date_only = _parse_finn_deadline(doc.get("deadline"))
    posted_dt = _parse_finn_timestamp(doc.get("published")) or _parse_finn_timestamp(
        doc.get("timestamp")
    )
    if deadline_dt is not None:
        if deadline_is_date_only:
            if deadline_dt.date() < now.astimezone(ZoneInfo(_FINN_TZ_NAME)).date():
                return None
        elif deadline_dt < now:
            return None
    if deadline_dt is None and posted_dt is not None and (now - posted_dt) > max_stale:
        return None

    location = clean_text(doc.get("location"))
    if not location:
        raw_locations = doc.get("locations")
        if isinstance(raw_locations, list):
            loc_parts = [clean_text(item) for item in raw_locations if clean_text(item)]
            location = ", ".join(loc_parts)

    country = (
        infer_country(
            location,
            default_country=default_country,
            preferred_countries=profile.all_target_countries(),
        )
        or default_country
    )

    snippet_parts: list[str] = []
    if heading and heading.lower() != title.lower():
        snippet_parts.append(heading)
    raw_labels = doc.get("labels")
    if isinstance(raw_labels, list):
        label_texts = [
            clean_text(lbl.get("text"))
            for lbl in raw_labels
            if isinstance(lbl, dict) and clean_text(lbl.get("text"))
        ]
        if label_texts:
            snippet_parts.append("Labels: " + ", ".join(label_texts))

    deadline_str: str | None = None
    if deadline_dt is not None:
        deadline_str = (
            deadline_dt.date().isoformat()
            if deadline_is_date_only
            else deadline_dt.isoformat()
        )

    return RawLead(
        title=title,
        company=clean_text(doc.get("company_name")),
        location=location,
        country=country,
        url=url,
        source_id="finn",
        description=" | ".join(snippet_parts) or None,
        posted_at=posted_dt.isoformat() if posted_dt is not None else None,
        deadline=deadline_str,
        needs_page_fetch=True,
        evidence_verified=False,
    )


class FinnAdapter:
    """Failure-isolated adapter for FINN.no public job search."""

    source_id: str = "finn"

    def __init__(
        self,
        config: FinnSourceConfig,
        *,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
        now: datetime | None = None,
    ) -> None:
        self.config = config
        self._client = client
        self._timeout = timeout
        self._now = now

    def fetch(
        self,
        profile: CandidateProfile,
    ) -> tuple[list[RawLead], list[SourceAttempt]]:
        """Fetch active job leads from FINN.no SSR search pages with failure isolation."""
        if not self.config.enabled:
            return [], []

        queries = build_finn_queries(profile, self.config)
        if not queries:
            return [], [
                SourceAttempt(
                    id=self.source_id,
                    country=self.config.country,
                    status="skipped",
                    warning="No FINN.no search queries configured or derived from profile.",
                )
            ]

        now = self._now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        max_stale = timedelta(days=profile.hard_gates.max_stale_days)

        client_cm = (
            nullcontext(self._client)
            if self._client is not None
            else build_http_client(timeout=self._timeout)
        )

        leads: list[RawLead] = []
        seen_urls: set[str] = set()
        total_fetched = 0
        succeeded_pages = 0
        blocked_warning: str | None = None
        warnings: list[str] = []

        with client_cm as client:
            for query in queries:
                if blocked_warning is not None:
                    break
                query_seen_doc_urls: set[str] = set()
                for page in range(1, self.config.max_pages_per_query + 1):
                    params: dict[str, str] = {"q": query}
                    if page > 1:
                        params["page"] = str(page)
                    try:
                        response = client.get(FINN_SEARCH_URL, params=params)
                    except httpx.HTTPError as exc:
                        warnings.append(f"query {query!r} page {page}: {exc}")
                        break

                    if response.status_code != 200:
                        if response.status_code in BLOCKED_HTTP_STATUSES:
                            blocked_warning = (
                                f"FINN.no returned HTTP {response.status_code} "
                                f"for query {query!r}"
                            )
                        else:
                            warnings.append(
                                f"query {query!r} page {page}: HTTP {response.status_code}"
                            )
                        break

                    final_host = (response.url.host or "").lower()
                    if (
                        final_host
                        and final_host != "finn.no"
                        and not final_host.endswith(".finn.no")
                    ):
                        warnings.append(
                            f"query {query!r} page {page}: unexpected redirect host {final_host!r}"
                        )
                        break

                    docs, found_state = parse_finn_search_html(response.text)
                    if not found_state:
                        warnings.append(
                            f"query {query!r} page {page}: missing or invalid FINN search state"
                        )
                        break

                    succeeded_pages += 1
                    total_fetched += len(docs)
                    if not docs:
                        break

                    saw_new_doc_for_query = False
                    for doc in docs:
                        doc_url = _resolve_doc_url(doc)
                        if doc_url is not None and doc_url not in query_seen_doc_urls:
                            query_seen_doc_urls.add(doc_url)
                            saw_new_doc_for_query = True
                        lead = _build_finn_lead(
                            doc,
                            profile=profile,
                            default_country=self.config.country,
                            now=now,
                            max_stale=max_stale,
                        )
                        if lead is None or lead.url in seen_urls:
                            continue
                        seen_urls.add(lead.url)
                        leads.append(lead)

                    if not saw_new_doc_for_query:
                        break

        status: SourceStatus
        warning_text: str | None = None
        if blocked_warning is not None:
            status = "blocked"
            warning_text = blocked_warning
        elif succeeded_pages == 0:
            status = "error"
            warning_text = "; ".join(warnings[:3]) or "FINN.no search failed"
        else:
            status = "ok" if leads else "nothing_new"
            if warnings:
                warning_text = "; ".join(warnings[:3])

        return leads, [
            SourceAttempt(
                id=self.source_id,
                country=self.config.country,
                status=status,
                fetched_count=total_fetched,
                new_count=len(leads),
                warning=warning_text,
            )
        ]
