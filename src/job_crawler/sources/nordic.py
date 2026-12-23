"""Nordic public job-board discovery adapters: Bindeleddet.no JSON API and FINN.no SSR search."""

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
from job_crawler.models.config import (
    BindeleddetSourceConfig,
    CandidateProfile,
    FinnSourceConfig,
    RawLead,
    SourceAttempt,
    SourceStatus,
)
from job_crawler.sources._utils import (
    BLOCKED_HTTP_STATUSES,
    DEFAULT_HTTP_TIMEOUT,
    clean_text,
    fetch_json,
    http_client_cm,
    infer_country,
    parse_epoch_timestamp,
    parse_iso_datetime,
    strip_html,
)

BINDELEDDET_API_URL = "https://apiv2.bindeleddet.no/jobs/"
BINDELEDDET_FRONTEND_URL_TMPL = "https://bindeleddet.no/jobs/{id}/"
FINN_SEARCH_URL = "https://www.finn.no/job/search"
FINN_AD_URL_TMPL = "https://finn.no/job/ad/{id}"
_FINN_TZ = ZoneInfo("Europe/Oslo")
_FINN_ID_RE = re.compile(r"^[0-9]+$")
_DATE_ONLY_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_REACT_QUERY_RE = re.compile(
    r"<script\b[^>]*\bdata-react-query-state\b[^>]*>(.*?)</script>", re.IGNORECASE | re.DOTALL
)


def canonical_bindeleddet_url(job_id: object) -> str | None:
    cleaned = str(job_id).strip() if job_id is not None else ""
    return (
        None
        if (not cleaned or any(ch.isspace() or ch in "/?#" for ch in cleaned))
        else BINDELEDDET_FRONTEND_URL_TMPL.format(id=cleaned)
    )


class BindeleddetAdapter:
    source_id: str = "bindeleddet"

    def __init__(
        self,
        config: BindeleddetSourceConfig,
        *,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
        now: datetime | None = None,
    ) -> None:
        self.config, self._client, self._timeout, self._now = config, client, timeout, now

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        with http_client_cm(self._client, self._timeout) as client:
            payload, err_st, err_msg, _ = fetch_json(
                client, BINDELEDDET_API_URL, label="Bindeleddet"
            )
        if err_st is not None:
            return [], [
                SourceAttempt(
                    id=self.source_id, country=self.config.country, status=err_st, warning=err_msg
                )
            ]
        if not isinstance(payload, list):
            return [], [
                SourceAttempt(
                    id=self.source_id,
                    country=self.config.country,
                    status="error",
                    warning="Unexpected Bindeleddet response shape (expected JSON list)",
                )
            ]

        now, max_stale, leads = (
            ensure_utc(self._now),
            timedelta(days=profile.hard_gates.max_stale_days),
            [],
        )
        for item in payload:
            if not isinstance(item, dict):
                continue
            url, title = canonical_bindeleddet_url(item.get("id")), clean_text(item.get("title"))
            if not url or not title:
                continue
            dl_dt, cr_dt = (
                parse_iso_datetime(item.get("deadline")),
                parse_iso_datetime(item.get("created_at")),
            )
            if (dl_dt and dl_dt < now) or (not dl_dt and cr_dt and (now - cr_dt) > max_stale):
                continue
            meta = [f"Job type: {jt}"] if (jt := clean_text(item.get("job_type"))) else []
            yl = item.get("year_levels")
            if isinstance(yl, list) and (lvls := ", ".join(c for x in yl if (c := clean_text(x)))):
                meta.append(f"Year levels: {lvls}")
            elif isinstance(yl, str) and yl.strip():
                meta.append(f"Year levels: {yl.strip()}")
            body = strip_html(raw) if isinstance(raw := item.get("description"), str) else ""
            loc = clean_text(item.get("location"))
            leads.append(
                RawLead(
                    title=title,
                    company=clean_text(item.get("company_name")),
                    location=loc,
                    country=infer_country(
                        loc,
                        default_country=self.config.country,
                        preferred_countries=profile.all_target_countries(),
                    )
                    or self.config.country,
                    url=url,
                    source_id=self.source_id,
                    description="\n".join(p for p in (body, " | ".join(meta)) if p).strip() or None,
                    posted_at=cr_dt.isoformat() if cr_dt else None,
                    deadline=dl_dt.isoformat() if dl_dt else None,
                    needs_page_fetch=not bool(body),
                    evidence_verified=False,
                )
            )
        return leads, [
            SourceAttempt(
                id=self.source_id,
                country=self.config.country,
                status="ok" if leads else "nothing_new",
                fetched_count=len(payload),
                new_count=len(leads),
            )
        ]


def canonical_finn_url(job_id: object) -> str | None:
    if isinstance(job_id, bool) or job_id is None:
        return None
    return (
        FINN_AD_URL_TMPL.format(id=cleaned)
        if _FINN_ID_RE.fullmatch(cleaned := str(job_id).strip())
        else None
    )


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


def _resolve_finn_url(doc: dict[str, Any]) -> str | None:
    return canonical_finn_url(doc.get("ad_id")) or canonical_finn_url(doc.get("id"))


def build_finn_queries(
    profile: CandidateProfile, config: FinnSourceConfig, *, broad_recall: bool | None = None
) -> list[str]:
    if config.max_queries_per_run <= 0:
        return []
    use_broad = profile.jev.broad_recall if broad_recall is None else broad_recall
    all_sq = [q for t in profile.tracks for q in t.search_queries]
    raw_cands = (
        list(config.queries)
        if config.queries
        else [
            *(q for q in all_sq if len(clean_text(q).split()) <= 4),
            *(k for t in profile.tracks for k in t.title_keywords),
            *(k for t in profile.tracks for k in (t.body_keywords if use_broad else ())),
            *(q for q in all_sq if len(clean_text(q).split()) > 4),
            *(t.name for t in profile.tracks),
        ]
    )
    seen: dict[str, str] = {}
    for raw in raw_cands:
        if (c := clean_text(raw)) and len(seen) < config.max_queries_per_run:
            seen.setdefault(c.lower(), c)
    return list(seen.values())


def parse_finn_search_html(html: str) -> tuple[list[dict[str, Any]], bool]:
    docs, found_state = [], False
    for match in _REACT_QUERY_RE.finditer(html):
        if not (s := match.group(1).strip()):
            continue
        try:
            payload = (
                json.loads(s)
                if s.startswith(("{", "["))
                else json.loads(base64.b64decode(s, validate=True).decode("utf-8"))
            )
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if not isinstance(payload, dict) or not isinstance(queries := payload.get("queries"), list):
            continue
        for q_item in queries:
            state = q_item.get("state") if isinstance(q_item, dict) else None
            raw_docs = (
                state.get("data", {}).get("docs")
                if isinstance(state, dict) and isinstance(state.get("data"), dict)
                else None
            )
            if not isinstance(raw_docs, list):
                continue
            found_state = True
            docs.extend(
                d
                for d in raw_docs
                if isinstance(d, dict)
                and (d.get("type") is None or str(d["type"]).strip().lower() == "job")
                and _resolve_finn_url(d)
            )
    return docs, found_state


def _build_finn_lead(
    doc: dict[str, Any],
    *,
    profile: CandidateProfile,
    default_country: str,
    now: datetime,
    max_stale: timedelta,
) -> RawLead | None:
    url, heading = _resolve_finn_url(doc), clean_text(doc.get("heading"))
    title = clean_text(doc.get("job_title")) or heading
    if not url or not title:
        return None
    raw_dl = doc.get("deadline")
    date_only = isinstance(raw_dl, str) and bool(_DATE_ONLY_RE.fullmatch(raw_dl.strip()))
    dl_dt = parse_iso_datetime(raw_dl.strip()) if date_only else _parse_finn_timestamp(raw_dl)
    posted_dt = _parse_finn_timestamp(doc.get("published")) or _parse_finn_timestamp(
        doc.get("timestamp")
    )
    if dl_dt and ((dl_dt.date() < now.astimezone(_FINN_TZ).date()) if date_only else (dl_dt < now)):
        return None
    if not dl_dt and posted_dt and (now - posted_dt) > max_stale:
        return None
    loc = clean_text(doc.get("location")) or (
        ", ".join(c for x in doc["locations"] if (c := clean_text(x)))
        if isinstance(doc.get("locations"), list)
        else ""
    )
    snippets = [heading] if heading and heading.lower() != title.lower() else []
    if isinstance(raw_labels := doc.get("labels"), list) and (
        lbls := [c for x in raw_labels if isinstance(x, dict) and (c := clean_text(x.get("text")))]
    ):
        snippets.append("Labels: " + ", ".join(lbls))
    return RawLead(
        title=title,
        company=clean_text(doc.get("company_name")),
        location=loc,
        country=infer_country(
            loc, default_country=default_country, preferred_countries=profile.all_target_countries()
        )
        or default_country,
        url=url,
        source_id="finn",
        description=" | ".join(snippets) or None,
        posted_at=posted_dt.isoformat() if posted_dt else None,
        deadline=(dl_dt.date().isoformat() if date_only else dl_dt.isoformat()) if dl_dt else None,
        needs_page_fetch=True,
        evidence_verified=False,
    )


class FinnAdapter:
    source_id: str = "finn"

    def __init__(
        self,
        config: FinnSourceConfig,
        *,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
        now: datetime | None = None,
    ) -> None:
        self.config, self._client, self._timeout, self._now = config, client, timeout, now

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        if not (queries := build_finn_queries(profile, self.config)):
            return [], [
                SourceAttempt(
                    id=self.source_id,
                    country=self.config.country,
                    status="skipped",
                    warning="No FINN.no search queries configured or derived from profile.",
                )
            ]

        now, max_stale = ensure_utc(self._now), timedelta(days=profile.hard_gates.max_stale_days)
        leads, seen_urls, warnings = [], set(), []
        total_fetched = ok_pages = 0
        blocked_warn: str | None = None

        with http_client_cm(self._client, self._timeout) as client:
            for q in queries:
                if blocked_warn:
                    break
                q_seen: set[str] = set()
                for page in range(1, self.config.max_pages_per_query + 1):
                    try:
                        resp = client.get(
                            FINN_SEARCH_URL,
                            params={"q": q, **({"page": str(page)} if page > 1 else {})},
                        )
                    except httpx.HTTPError as exc:
                        warnings.append(f"query {q!r} page {page}: {exc}")
                        break
                    if resp.status_code != 200:
                        if resp.status_code in BLOCKED_HTTP_STATUSES:
                            blocked_warn = (
                                f"FINN.no returned HTTP {resp.status_code} for query {q!r}"
                            )
                        else:
                            warnings.append(f"query {q!r} page {page}: HTTP {resp.status_code}")
                        break
                    host = (resp.url.host or "").lower()
                    if host and host != "finn.no" and not host.endswith(".finn.no"):
                        warnings.append(
                            f"query {q!r} page {page}: unexpected redirect host {host!r}"
                        )
                        break
                    docs, found_state = parse_finn_search_html(resp.text)
                    if not found_state:
                        warnings.append(
                            f"query {q!r} page {page}: missing or invalid FINN search state"
                        )
                        break
                    ok_pages += 1
                    total_fetched += len(docs)
                    if not docs:
                        break
                    saw_new = False
                    for doc in docs:
                        if (durl := _resolve_finn_url(doc)) and durl not in q_seen:
                            q_seen.add(durl)
                            saw_new = True
                        if (
                            lead := _build_finn_lead(
                                doc,
                                profile=profile,
                                default_country=self.config.country,
                                now=now,
                                max_stale=max_stale,
                            )
                        ) and lead.url not in seen_urls:
                            seen_urls.add(lead.url)
                            leads.append(lead)
                    if not saw_new:
                        break

        status: SourceStatus = (
            "blocked"
            if blocked_warn
            else ("error" if ok_pages == 0 else ("ok" if leads else "nothing_new"))
        )
        warn = blocked_warn or (
            "; ".join(warnings[:3])
            if warnings
            else ("FINN.no search failed" if ok_pages == 0 else None)
        )
        return leads, [
            SourceAttempt(
                id=self.source_id,
                country=self.config.country,
                status=status,
                fetched_count=total_fetched,
                new_count=len(leads),
                warning=warn,
            )
        ]
