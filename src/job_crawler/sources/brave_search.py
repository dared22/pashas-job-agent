"""Optional Brave Web Search discovery provider and adapter."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from job_crawler.config.secrets import SecretsConfig
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import BraveSearchConfig, RawLead, SourceAttempt, SourceStatus
from job_crawler.sources._utils import (
    DEFAULT_HTTP_TIMEOUT,
    classify_http_status,
    clean_text,
    country_display_name,
    fallback_attempt_country,
    http_client_cm,
    infer_country,
    is_safe_http_url,
    parse_iso_datetime,
    strip_html,
    strip_tracking_params,
)
from job_crawler.sources.base import SearchHit, SearchProvider

BRAVE_SEARCH_API_URL = "https://api.search.brave.com/res/v1/web/search"


class BraveSearchError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, blocked: bool = False) -> None:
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


def build_brave_queries(profile: CandidateProfile, max_queries: int, *, broad_recall: bool | None = None) -> list[PlannedQuery]:
    """Build bounded, round-robin search queries from active tracks and primary countries."""
    if max_queries <= 0:
        return []
    use_broad = profile.jev.broad_recall if broad_recall is None else broad_recall
    countries = profile.geography.primary_countries or profile.geography.secondary_countries or ("EU",)

    per_track: list[tuple[str, list[str]]] = []
    for t in profile.tracks:
        terms = [c for q in t.search_queries if (c := clean_text(q))]
        if use_broad:
            seen_low = {x.lower() for x in terms}
            for extra in (*t.title_keywords, *t.body_keywords):
                if (c := clean_text(extra)) and c.lower() not in seen_low:
                    seen_low.add(c.lower())
                    terms.append(c)
        if not terms:
            terms = [c for k in t.title_keywords if (c := clean_text(k))]
        if not terms:
            terms = [clean_text(t.name)]
        per_track.append((t.id, terms))
    if not per_track:
        return []

    planned: list[PlannedQuery] = []
    seen_q: set[str] = set()
    for term_idx in range(max(len(ts) for _, ts in per_track)):
        for country in countries:
            cname = country_display_name(country)
            for tid, terms in per_track:
                if term_idx >= len(terms):
                    continue
                q = f"{terms[term_idx]} {cname} job"
                if (key := q.lower()) not in seen_q:
                    seen_q.add(key)
                    planned.append(PlannedQuery(track_id=tid, country=country, query=q))
                    if len(planned) >= max_queries:
                        return planned
    return planned


class BraveSearchProvider:
    """Brave Web Search API client implementing the SearchProvider protocol."""

    def __init__(
        self, api_key: str, *, client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT, endpoint: str = BRAVE_SEARCH_API_URL,
    ) -> None:
        if not (cleaned := api_key.strip()):
            raise ValueError("Brave API key must be non-empty")
        self._api_key, self._client, self._timeout, self._endpoint = cleaned, client, timeout, endpoint

    def search(self, query: str, count: int = 10) -> list[SearchHit]:
        headers = {"Accept": "application/json", "X-Subscription-Token": self._api_key}
        with http_client_cm(self._client, self._timeout) as client:
            try:
                resp = client.get(self._endpoint, params={"q": query, "count": max(1, min(int(count), 20))}, headers=headers, follow_redirects=False)
            except httpx.HTTPError as exc:
                raise BraveSearchError(f"Brave Search network error: {exc}") from exc
        if resp.status_code != 200:
            raise BraveSearchError(
                f"Brave Search returned HTTP {resp.status_code}",
                status_code=resp.status_code, blocked=(classify_http_status(resp.status_code) == "blocked"),
            )
        try:
            payload = resp.json()
        except ValueError as exc:
            raise BraveSearchError(f"Invalid JSON from Brave Search: {exc}") from exc
        if not isinstance(payload, dict):
            raise BraveSearchError("Unexpected Brave Search response shape")
        web = payload.get("web")
        results = web.get("results") if isinstance(web, dict) else []
        if not isinstance(results, list):
            raise BraveSearchError("Unexpected Brave Search web.results shape")

        hits: list[SearchHit] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            raw_url = item.get("url")
            title = strip_html(item.get("title")) if isinstance(item.get("title"), str) else ""
            if not title or not isinstance(raw_url, str) or not is_safe_http_url(raw_url):
                continue
            pub = parse_iso_datetime(item.get("page_age") or item.get("age"))
            hits.append(SearchHit(
                title=title, url=strip_tracking_params(raw_url),
                snippet=strip_html(item.get("description")) if isinstance(item.get("description"), str) else "",
                published_at=pub.isoformat() if pub else None,
            ))
        return hits


class BraveSearchAdapter:
    """Optional bounded web-search discovery adapter backed by a SearchProvider."""

    source_id: str = "brave_search"

    def __init__(
        self, config: BraveSearchConfig, *, secrets: SecretsConfig | None = None, api_key: str | None = None,
        provider: SearchProvider | None = None, client: httpx.Client | None = None, timeout: float = DEFAULT_HTTP_TIMEOUT,
    ) -> None:
        self.config, self._secrets, self._provider, self._client, self._timeout = config, secrets, provider, client, timeout
        self._explicit_api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None

    def _resolve_provider(self) -> SearchProvider | None:
        if self._provider is not None:
            return self._provider
        key = self._explicit_api_key or (self._secrets.get_brave_api_key() if self._secrets else None)
        return BraveSearchProvider(api_key=key, client=self._client, timeout=self._timeout) if key else None

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]:
        if not self.config.enabled:
            return [], []
        fb_country = fallback_attempt_country(profile)
        if (provider := self._resolve_provider()) is None:
            return [], [SourceAttempt(id=self.source_id, country=fb_country, status="skipped", warning="BRAVE_API_KEY is not set; skipping Brave Search discovery.")]
        if not (planned := build_brave_queries(profile, self.config.max_queries_per_run)):
            return [], [SourceAttempt(id=self.source_id, country=fb_country, status="skipped", warning="Brave Search max_queries_per_run is 0 or no queries could be generated.")]

        leads: list[RawLead] = []
        seen_urls: set[str] = set()
        stats_map: dict[str, _CountryStats] = {}
        aborted = False
        for item in planned:
            if aborted:
                break
            st = stats_map.setdefault(item.country, _CountryStats())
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
                if not is_safe_http_url(hit.url) or (url := strip_tracking_params(hit.url)) in seen_urls:
                    continue
                seen_urls.add(url)
                leads.append(RawLead(
                    title=clean_text(hit.title), url=url, source_id=f"brave_search:{item.country.lower()}",
                    country=infer_country(f"{hit.title} {hit.snippet}", preferred_countries=profile.all_target_countries()),
                    description=clean_text(hit.snippet) or None, posted_at=hit.published_at,
                    needs_page_fetch=True, evidence_verified=False,
                ))
                st.new += 1

        attempts: list[SourceAttempt] = []
        for country, st in stats_map.items():
            status: SourceStatus = "blocked" if st.blocked else ("error" if st.errors and st.new == 0 else ("ok" if st.new > 0 else "nothing_new"))
            attempts.append(SourceAttempt(
                id=f"brave_search:{country.lower()}", country=country, status=status,
                fetched_count=st.fetched, new_count=st.new, warning="; ".join(st.errors) or None,
            ))
        return leads, attempts
