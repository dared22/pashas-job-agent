"""FINN.no public job search SSR discovery adapter."""

from __future__ import annotations

import base64
import binascii
import json
import re
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from job_crawler._common import ensure_utc
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import FinnSourceConfig, RawLead, SourceAttempt, SourceStatus
from job_crawler.sources._utils import (
    BLOCKED_HTTP_STATUSES,
    DEFAULT_HTTP_TIMEOUT,
    clean_text,
    http_client_cm,
    infer_country,
    parse_epoch_timestamp,
    parse_iso_datetime,
)

FINN_SEARCH_URL = "https://www.finn.no/job/search"
FINN_AD_URL_TMPL = "https://finn.no/job/ad/{id}"
_FINN_TZ = ZoneInfo("Europe/Oslo")
_FINN_ID_RE = re.compile(r"^[0-9]+$")
_DATE_ONLY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_REACT_QUERY_SCRIPT_RE = re.compile(r"<script\b[^>]*\bdata-react-query-state\b[^>]*>(.*?)</script>", re.IGNORECASE | re.DOTALL)


def canonical_finn_url(job_id: object) -> str | None:
    if isinstance(job_id, bool) or job_id is None:
        return None
    cleaned = str(job_id).strip()
    return FINN_AD_URL_TMPL.format(id=cleaned) if _FINN_ID_RE.fullmatch(cleaned) else None


def _parse_finn_timestamp(value: object) -> datetime | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return parse_epoch_timestamp(value, ms_threshold=1e11, inclusive=True)
    if isinstance(value, str) and (s := value.strip()):
        if _FINN_ID_RE.fullmatch(s):
            try:
                return parse_epoch_timestamp(int(s), ms_threshold=1e11, inclusive=True)
            except ValueError:
                return None
        return parse_iso_datetime(s)
    return None


def _resolve_doc_url(doc: dict[str, Any]) -> str | None:
    return canonical_finn_url(doc.get("ad_id")) or canonical_finn_url(doc.get("id"))


def build_finn_queries(profile: CandidateProfile, config: FinnSourceConfig, *, broad_recall: bool | None = None) -> list[str]:
    if config.max_queries_per_run <= 0:
        return []
    use_broad = profile.jev.broad_recall if broad_recall is None else broad_recall
    if config.queries:
        raw_cands: list[str] = list(config.queries)
    else:
        all_sq = [q for t in profile.tracks for q in t.search_queries]
        concise_sq = [q for q in all_sq if len(clean_text(q).split()) <= 4]
        verbose_sq = [q for q in all_sq if len(clean_text(q).split()) > 4]
        raw_cands = [
            *concise_sq,
            *(k for t in profile.tracks for k in t.title_keywords),
            *(k for t in profile.tracks for k in (t.body_keywords if use_broad else ())),
            *verbose_sq,
            *(t.name for t in profile.tracks),
        ]
    seen: dict[str, str] = {}
    for raw in raw_cands:
        if c := clean_text(raw):
            seen.setdefault(c.lower(), c)
            if len(seen) >= config.max_queries_per_run:
                break
    return list(seen.values())


def _decode_react_query_payload(raw_body: str) -> Any:
    if not (s := raw_body.strip()):
        return None
    try:
        if s.startswith(("{", "[")):
            return json.loads(s)
        return json.loads(base64.b64decode(s, validate=True).decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None


def parse_finn_search_html(html: str) -> tuple[list[dict[str, Any]], bool]:
    docs: list[dict[str, Any]] = []
    found_state = False
    for match in _REACT_QUERY_SCRIPT_RE.finditer(html):
        payload = _decode_react_query_payload(match.group(1))
        if not isinstance(payload, dict) or not isinstance(queries := payload.get("queries"), list):
            continue
        for q_item in queries:
            if not isinstance(q_item, dict):
                continue
            raw_docs = (q_item.get("state") or {}).get("data", {}).get("docs") if isinstance(q_item.get("state"), dict) and isinstance(q_item["state"].get("data"), dict) else None
            if not isinstance(raw_docs, list):
                continue
            found_state = True
            for doc in raw_docs:
                if isinstance(doc, dict) and (doc.get("type") is None or str(doc["type"]).strip().lower() == "job") and _resolve_doc_url(doc):
                    docs.append(doc)
    return docs, found_state


def _build_finn_lead(doc: dict[str, Any], *, profile: CandidateProfile, default_country: str, now: datetime, max_stale: timedelta) -> RawLead | None:
    url = _resolve_doc_url(doc)
    heading, title = clean_text(doc.get("heading")), clean_text(doc.get("job_title")) or clean_text(doc.get("heading"))
    if not url or not title:
        return None
    raw_dl = doc.get("deadline")
    date_only = isinstance(raw_dl, str) and bool(_DATE_ONLY_RE.fullmatch(raw_dl.strip()))
    deadline_dt = parse_iso_datetime(raw_dl.strip()) if date_only else _parse_finn_timestamp(raw_dl)
    posted_dt = _parse_finn_timestamp(doc.get("published")) or _parse_finn_timestamp(doc.get("timestamp"))
    if deadline_dt and ((deadline_dt.date() < now.astimezone(_FINN_TZ).date()) if date_only else (deadline_dt < now)):
        return None
    if not deadline_dt and posted_dt and (now - posted_dt) > max_stale:
        return None

    loc = clean_text(doc.get("location"))
    if not loc and isinstance(raw_locs := doc.get("locations"), list):
        loc = ", ".join(c for x in raw_locs if (c := clean_text(x)))
    country = infer_country(loc, default_country=default_country, preferred_countries=profile.all_target_countries()) or default_country

    snippets = [heading] if heading and heading.lower() != title.lower() else []
    if isinstance(raw_labels := doc.get("labels"), list):
        if lbls := [c for x in raw_labels if isinstance(x, dict) and (c := clean_text(x.get("text")))]:
            snippets.append("Labels: " + ", ".join(lbls))

    return RawLead(
        title=title, company=clean_text(doc.get("company_name")), location=loc, country=country,
        url=url, source_id="finn", description=" | ".join(snippets) or None,
        posted_at=posted_dt.isoformat() if posted_dt else None,
        deadline=(deadline_dt.date().isoformat() if date_only else deadline_dt.isoformat()) if deadline_dt else None,
        needs_page_fetch=True, evidence_verified=False,
    )


class FinnAdapter:
    """Failure-isolated adapter for FINN.no public job search."""

    source_id: str = "finn"

    def __init__(
        self, config: FinnSourceConfig, *, client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT, now: datetime | None = None,
    ) -> None:
        self.config, self._client, self._timeout, self._now = config, client, timeout, now

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        if not (queries := build_finn_queries(profile, self.config)):
            return [], [SourceAttempt(id=self.source_id, country=self.config.country, status="skipped", warning="No FINN.no search queries configured or derived from profile.")]

        now, max_stale = ensure_utc(self._now), timedelta(days=profile.hard_gates.max_stale_days)
        leads: list[RawLead] = []
        seen_urls: set[str] = set()
        total_fetched = succeeded_pages = 0
        blocked_warning: str | None = None
        warnings: list[str] = []

        with http_client_cm(self._client, self._timeout) as client:
            for query in queries:
                if blocked_warning:
                    break
                query_seen: set[str] = set()
                for page in range(1, self.config.max_pages_per_query + 1):
                    params = {"q": query, **({"page": str(page)} if page > 1 else {})}
                    try:
                        resp = client.get(FINN_SEARCH_URL, params=params)
                    except httpx.HTTPError as exc:
                        warnings.append(f"query {query!r} page {page}: {exc}")
                        break
                    if resp.status_code != 200:
                        if resp.status_code in BLOCKED_HTTP_STATUSES:
                            blocked_warning = f"FINN.no returned HTTP {resp.status_code} for query {query!r}"
                        else:
                            warnings.append(f"query {query!r} page {page}: HTTP {resp.status_code}")
                        break
                    host = (resp.url.host or "").lower()
                    if host and host != "finn.no" and not host.endswith(".finn.no"):
                        warnings.append(f"query {query!r} page {page}: unexpected redirect host {host!r}")
                        break
                    docs, found_state = parse_finn_search_html(resp.text)
                    if not found_state:
                        warnings.append(f"query {query!r} page {page}: missing or invalid FINN search state")
                        break
                    succeeded_pages += 1
                    total_fetched += len(docs)
                    if not docs:
                        break
                    saw_new = False
                    for doc in docs:
                        if (durl := _resolve_doc_url(doc)) and durl not in query_seen:
                            query_seen.add(durl)
                            saw_new = True
                        if (lead := _build_finn_lead(doc, profile=profile, default_country=self.config.country, now=now, max_stale=max_stale)) and lead.url not in seen_urls:
                            seen_urls.add(lead.url)
                            leads.append(lead)
                    if not saw_new:
                        break

        if blocked_warning:
            status: SourceStatus = "blocked"
            warn: str | None = blocked_warning
        elif succeeded_pages == 0:
            status, warn = "error", "; ".join(warnings[:3]) or "FINN.no search failed"
        else:
            status, warn = ("ok" if leads else "nothing_new"), ("; ".join(warnings[:3]) if warnings else None)
        return leads, [SourceAttempt(
            id=self.source_id, country=self.config.country, status=status,
            fetched_count=total_fetched, new_count=len(leads), warning=warn,
        )]
