"""External discovery adapters: optional Brave Web Search and Agent-Reach LinkedIn staging reader."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx

from job_crawler._common import ensure_utc
from job_crawler.config.settings import SecretsConfig
from job_crawler.models._types import FrozenModel
from job_crawler.models.config import (
    BraveSearchConfig,
    CandidateProfile,
    LinkedInStagingConfig,
    RawLead,
    SourceAttempt,
    SourceStatus,
)
from job_crawler.sources._utils import (
    DEFAULT_HTTP_TIMEOUT,
    clean_text,
    country_display_name,
    fallback_attempt_country,
    fetch_json,
    http_client_cm,
    infer_country,
    is_safe_http_url,
    parse_iso_datetime,
    strip_html,
    strip_tracking_params,
    try_normalize_country,
)

BRAVE_SEARCH_API_URL = "https://api.search.brave.com/res/v1/web/search"
BLOCKED_REACH_CODES = frozenset({"NEED_LOGIN", "PLATFORM_BLOCKED", "RATE_LIMITED"})
VALID_ATTEMPT_STATUSES = frozenset({"ok", "nothing_new", "blocked", "stale", "error", "skipped"})


class SearchHit(FrozenModel):
    title: str
    url: str
    snippet: str = ""
    published_at: str | None = None


@runtime_checkable
class SearchProvider(Protocol):
    def search(self, query: str, count: int = 10) -> list[SearchHit]: ...


class BraveSearchError(RuntimeError):
    def __init__(
        self, message: str, *, status_code: int | None = None, blocked: bool = False
    ) -> None:
        super().__init__(message)
        self.status_code, self.blocked = status_code, blocked


@dataclass(frozen=True)
class PlannedQuery:
    track_id: str
    country: str
    query: str


@dataclass
class _CountryStats:
    fetched: int = 0
    new: int = 0
    blocked: bool = False
    errors: list[str] = field(default_factory=list)


def build_brave_queries(
    profile: CandidateProfile, max_queries: int, *, broad_recall: bool | None = None
) -> list[PlannedQuery]:
    if max_queries <= 0:
        return []
    use_broad = profile.jev.broad_recall if broad_recall is None else broad_recall
    countries = (
        profile.geography.primary_countries or profile.geography.secondary_countries or ("EU",)
    )
    per_track: list[tuple[str, list[str]]] = []
    for t in profile.tracks:
        terms = [c for q in t.search_queries if (c := clean_text(q))]
        if use_broad:
            seen_low = {x.lower() for x in terms}
            for extra in (*t.title_keywords, *t.body_keywords):
                if (c := clean_text(extra)) and c.lower() not in seen_low:
                    seen_low.add(c.lower())
                    terms.append(c)
        terms = (
            terms or [c for k in t.title_keywords if (c := clean_text(k))] or [clean_text(t.name)]
        )
        per_track.append((t.id, terms))
    planned, seen_q = [], set()
    for idx in range(max((len(ts) for _, ts in per_track), default=0)):
        for country in countries:
            cname = country_display_name(country)
            for tid, terms in per_track:
                if idx < len(terms):
                    q = f"{terms[idx]} {cname} job"
                    if q.lower() not in seen_q:
                        seen_q.add(q.lower())
                        planned.append(PlannedQuery(track_id=tid, country=country, query=q))
                        if len(planned) >= max_queries:
                            return planned
    return planned


class BraveSearchProvider:
    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
        endpoint: str = BRAVE_SEARCH_API_URL,
    ) -> None:
        if not (cleaned := api_key.strip()):
            raise ValueError("Brave API key must be non-empty")
        self._api_key, self._client, self._timeout, self._endpoint = (
            cleaned,
            client,
            timeout,
            endpoint,
        )

    def search(self, query: str, count: int = 10) -> list[SearchHit]:
        with http_client_cm(self._client, self._timeout) as client:
            payload, err_st, err_msg, code = fetch_json(
                client,
                self._endpoint,
                label="Brave Search",
                params={"q": query, "count": max(1, min(int(count), 20))},
                headers={"Accept": "application/json", "X-Subscription-Token": self._api_key},
                follow_redirects=False,
            )
        if err_st is not None:
            raise BraveSearchError(
                err_msg or "Brave Search error", status_code=code, blocked=(err_st == "blocked")
            )
        if not isinstance(payload, dict) or not isinstance(
            results := (
                payload.get("web").get("results") if isinstance(payload.get("web"), dict) else []
            ),
            list,
        ):
            raise BraveSearchError("Unexpected Brave Search response shape")
        hits = []
        for item in results:
            if not isinstance(item, dict):
                continue
            raw_url, title = (
                item.get("url"),
                strip_html(item.get("title")) if isinstance(item.get("title"), str) else "",
            )
            if not title or not isinstance(raw_url, str) or not is_safe_http_url(raw_url):
                continue
            pub = parse_iso_datetime(item.get("page_age") or item.get("age"))
            hits.append(
                SearchHit(
                    title=title,
                    url=strip_tracking_params(raw_url),
                    snippet=strip_html(item.get("description"))
                    if isinstance(item.get("description"), str)
                    else "",
                    published_at=pub.isoformat() if pub else None,
                )
            )
        return hits


class BraveSearchAdapter:
    source_id: str = "brave_search"

    def __init__(
        self,
        config: BraveSearchConfig,
        *,
        secrets: SecretsConfig | None = None,
        api_key: str | None = None,
        provider: SearchProvider | None = None,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
    ) -> None:
        self.config, self._secrets, self._provider, self._client, self._timeout = (
            config,
            secrets,
            provider,
            client,
            timeout,
        )
        self._explicit_key = (
            api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        )

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        fb = fallback_attempt_country(profile)
        key = self._explicit_key or (self._secrets.get_brave_api_key() if self._secrets else None)
        provider = self._provider or (
            BraveSearchProvider(api_key=key, client=self._client, timeout=self._timeout)
            if key
            else None
        )
        if provider is None:
            return [], [
                SourceAttempt(
                    id=self.source_id,
                    country=fb,
                    status="skipped",
                    warning="BRAVE_API_KEY is not set; skipping Brave Search discovery.",
                )
            ]
        if not (planned := build_brave_queries(profile, self.config.max_queries_per_run)):
            return [], [
                SourceAttempt(
                    id=self.source_id,
                    country=fb,
                    status="skipped",
                    warning="Brave Search max_queries_per_run is 0 or no queries could be generated.",
                )
            ]

        leads, seen_urls, stats, aborted = [], set(), {}, False
        for item in planned:
            if aborted:
                break
            st = stats.setdefault(item.country, _CountryStats())
            try:
                hits = provider.search(item.query, count=self.config.max_results_per_query)
            except BraveSearchError as exc:
                st.errors.append(str(exc))
                if exc.blocked:
                    st.blocked = aborted = True
                continue
            except Exception as exc:
                st.errors.append(f"Search provider error: {exc}")
                continue
            st.fetched += len(hits)
            for hit in hits:
                if (
                    not is_safe_http_url(hit.url)
                    or (url := strip_tracking_params(hit.url)) in seen_urls
                ):
                    continue
                seen_urls.add(url)
                leads.append(
                    RawLead(
                        title=clean_text(hit.title),
                        url=url,
                        source_id=f"brave_search:{item.country.lower()}",
                        country=infer_country(
                            f"{hit.title} {hit.snippet}",
                            preferred_countries=profile.all_target_countries(),
                        ),
                        description=clean_text(hit.snippet) or None,
                        posted_at=hit.published_at,
                        needs_page_fetch=True,
                        evidence_verified=False,
                    )
                )
                st.new += 1
        return leads, [
            SourceAttempt(
                id=f"brave_search:{c.lower()}",
                country=c,
                status="blocked"
                if s.blocked
                else (
                    "error" if s.errors and s.new == 0 else ("ok" if s.new > 0 else "nothing_new")
                ),
                fetched_count=s.fetched,
                new_count=s.new,
                warning="; ".join(s.errors) or None,
            )
            for c, s in stats.items()
        ]


class LinkedInStagingAdapter:
    source_id: str = "linkedin_staging"

    def __init__(
        self,
        config: LinkedInStagingConfig,
        *,
        base_dir: Path | None = None,
        now: datetime | None = None,
    ) -> None:
        self.config, self._base_dir, self._now = config, base_dir, now

    def resolved_path(self) -> Path:
        raw = Path(self.config.path).expanduser()
        return (
            (self._base_dir / raw)
            if (not raw.is_absolute() and self._base_dir is not None)
            else raw
        )

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        fb, path = fallback_attempt_country(profile), self.resolved_path()
        fail = lambda st, w: (
            [],
            [SourceAttempt(id=self.source_id, country=fb, status=st, warning=w)],
        )
        if not path.exists():
            return fail("skipped", f"LinkedIn staging file not found: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return fail("error", f"Failed to read LinkedIn staging file {path}: {exc}")
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            return fail(
                "error",
                f"Invalid LinkedIn staging payload or schema_version: {data.get('schema_version') if isinstance(data, dict) else type(data).__name__!r}",
            )
        if (run_st := data.get("status")) == "running":
            return fail("stale", "LinkedIn staging collector is still running (status='running').")
        if run_st not in {"complete", "partial"}:
            return fail("error", f"LinkedIn staging run has unexpected status: {run_st!r}")
        if (fetched_at := parse_iso_datetime(data.get("fetched_at"))) is None:
            return fail("error", "LinkedIn staging is missing a valid fetched_at timestamp.")
        age = (ensure_utc(self._now) - fetched_at).total_seconds()
        if age < 0 or age > self.config.max_age_hours * 3600:
            return fail(
                "stale",
                "LinkedIn staging fetched_at timestamp is in the future."
                if age < 0
                else f"LinkedIn staging is stale ({age / 3600.0:.1f}h old, max {self.config.max_age_hours}h).",
            )
        if not isinstance(raw_cands := data.get("candidates", []), list):
            return fail("error", "LinkedIn staging 'candidates' field must be a list.")

        leads, by_country = [], {}
        for item in raw_cands:
            if not isinstance(item, dict):
                continue
            raw_url, title = item.get("url"), clean_text(item.get("title"))
            if not title or not isinstance(raw_url, str) or not is_safe_http_url(raw_url):
                continue
            url, apply_url = strip_tracking_params(raw_url), item.get("apply_url")
            alt = (
                (c,)
                if isinstance(apply_url, str)
                and is_safe_http_url(apply_url)
                and (c := strip_tracking_params(apply_url)) != url
                else ()
            )
            loc = clean_text(item.get("location"))
            country = try_normalize_country(item.get("country")) or infer_country(
                loc, preferred_countries=profile.all_target_countries()
            )
            disc, desc = (
                try_normalize_country(item.get("query_country")) or country,
                clean_text(item.get("description")),
            )
            has_full = (
                bool(desc)
                and clean_text(item.get("detail_status")).lower() == "fetched"
                and item.get("description_complete") is True
            )
            posted = parse_iso_datetime(item.get("posted_at"))
            leads.append(
                RawLead(
                    title=title,
                    company=clean_text(item.get("company")),
                    location=loc,
                    country=country,
                    url=url,
                    alternate_urls=alt,
                    source_id=f"linkedin_{disc.lower()}" if disc else self.source_id,
                    description=desc or None,
                    posted_at=posted.isoformat() if posted else None,
                    needs_page_fetch=not has_full,
                    evidence_verified=False,
                )
            )
            if bucket := (disc or country):
                by_country[bucket] = by_country.get(bucket, 0) + 1

        err_codes = [
            str(e["code"])
            for e in (data.get("errors") if isinstance(data.get("errors"), list) else [])
            if isinstance(e, dict) and e.get("code")
        ]
        partial_warn = (
            f"LinkedIn staging run was partial{f' (errors: {", ".join(err_codes)})' if err_codes else ''}."
            if (run_st == "partial" or err_codes)
            else None
        )
        attempts = []
        if isinstance(raw_sources := data.get("sources"), list):
            for e in raw_sources:
                if not isinstance(e, dict):
                    continue
                country, raw_s = (
                    try_normalize_country(e.get("country")) or fb,
                    clean_text(e.get("status")).lower(),
                )
                cnt = by_country.get(country, 0)
                st: SourceStatus = (
                    raw_s
                    if raw_s in VALID_ATTEMPT_STATUSES
                    else ("ok" if cnt > 0 else "nothing_new")
                )  # type: ignore[assignment]
                warn = (
                    f"LinkedIn staging reported {st} for {country}; loaded {cnt} partial lead(s)."
                    if (st in {"blocked", "error"} and cnt > 0)
                    else partial_warn
                )
                attempts.append(
                    SourceAttempt(
                        id=clean_text(e.get("id")) or f"linkedin_{country.lower()}",
                        country=country,
                        status=st,
                        fetched_count=cnt,
                        new_count=cnt,
                        warning=warn,
                    )
                )
        if attempts:
            return leads, attempts
        st_sum: SourceStatus = (
            "ok"
            if leads
            else (
                "blocked"
                if any(c in BLOCKED_REACH_CODES for c in err_codes)
                else ("error" if err_codes else "nothing_new")
            )
        )
        return leads, [
            SourceAttempt(
                id=self.source_id,
                country=fb,
                status=st_sum,
                fetched_count=len(leads),
                new_count=len(leads),
                warning=partial_warn,
            )
        ]
