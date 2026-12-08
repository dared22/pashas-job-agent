"""Optional Brave Web Search discovery provider and adapter."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import httpx

from job_crawler.config.secrets import SecretsConfig
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import BraveSearchConfig, RawLead, SourceAttempt
from job_crawler.sources._utils import (
    DEFAULT_HTTP_TIMEOUT,
    build_http_client,
    classify_http_status,
    clean_text,
    country_display_name,
    fallback_attempt_country,
    infer_country,
    is_safe_http_url,
    parse_iso_datetime,
    strip_html,
    strip_tracking_params,
)
from job_crawler.sources.base import SearchHit, SearchProvider

BRAVE_SEARCH_API_URL = "https://api.search.brave.com/res/v1/web/search"


class BraveSearchError(RuntimeError):
    """Structured error raised by BraveSearchProvider without leaking secrets."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        blocked: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.blocked = blocked


@dataclass(frozen=True)
class PlannedQuery:
    """Single bounded web search query derived from a profile track and country."""

    track_id: str
    country: str
    query: str


def build_brave_queries(
    profile: CandidateProfile,
    max_queries: int,
    *,
    broad_recall: bool | None = None,
) -> list[PlannedQuery]:
    """Build bounded, round-robin search queries from active tracks and primary countries."""
    if max_queries <= 0:
        return []

    use_broad = profile.jev.broad_recall if broad_recall is None else broad_recall

    countries = profile.geography.primary_countries
    if not countries:
        countries = profile.geography.secondary_countries or ("EU",)

    per_track_terms: list[tuple[str, list[str]]] = []
    for track in profile.tracks:
        terms = [clean_text(q) for q in track.search_queries if clean_text(q)]
        if use_broad:
            for extra in (*track.title_keywords, *track.body_keywords):
                cleaned_extra = clean_text(extra)
                if cleaned_extra and cleaned_extra.lower() not in {t.lower() for t in terms}:
                    terms.append(cleaned_extra)
        if not terms:
            terms = [clean_text(k) for k in track.title_keywords if clean_text(k)]
        if not terms:
            terms = [clean_text(track.name)]
        per_track_terms.append((track.id, terms))

    if not per_track_terms:
        return []

    max_term_depth = max(len(terms) for _, terms in per_track_terms)
    planned: list[PlannedQuery] = []
    seen_queries: set[str] = set()

    # Round-robin over (term_idx -> country -> track) so every track and primary country
    # gets coverage even when max_queries is small.
    for term_idx in range(max_term_depth):
        for country in countries:
            country_name = country_display_name(country)
            for track_id, terms in per_track_terms:
                if term_idx >= len(terms):
                    continue
                base = terms[term_idx]
                query = f"{base} {country_name} job"
                normalized_key = query.lower()
                if normalized_key in seen_queries:
                    continue
                seen_queries.add(normalized_key)
                planned.append(
                    PlannedQuery(track_id=track_id, country=country, query=query)
                )
                if len(planned) >= max_queries:
                    return planned

    return planned


class BraveSearchProvider:
    """Brave Web Search API client implementing the SearchProvider protocol."""

    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.Client | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT,
        endpoint: str = BRAVE_SEARCH_API_URL,
    ) -> None:
        cleaned = api_key.strip()
        if not cleaned:
            raise ValueError("Brave API key must be non-empty")
        self._api_key = cleaned
        self._client = client
        self._timeout = timeout
        self._endpoint = endpoint

    def search(self, query: str, count: int = 10) -> list[SearchHit]:
        """Execute a single Brave web search query and return normalized SearchHits."""
        bounded_count = max(1, min(int(count), 20))
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": self._api_key,
        }
        client_cm = (
            nullcontext(self._client)
            if self._client is not None
            else build_http_client(timeout=self._timeout)
        )

        with client_cm as client:
            try:
                response = client.get(
                    self._endpoint,
                    params={"q": query, "count": bounded_count},
                    headers=headers,
                    follow_redirects=False,
                )
            except httpx.HTTPError as exc:
                raise BraveSearchError(f"Brave Search network error: {exc}") from exc

        if response.status_code != 200:
            status = classify_http_status(response.status_code)
            raise BraveSearchError(
                f"Brave Search returned HTTP {response.status_code}",
                status_code=response.status_code,
                blocked=(status == "blocked"),
            )

        try:
            payload = response.json()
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
            snippet = (
                strip_html(item.get("description"))
                if isinstance(item.get("description"), str)
                else ""
            )
            raw_published = item.get("page_age") or item.get("age")
            parsed_pub = parse_iso_datetime(raw_published)
            hits.append(
                SearchHit(
                    title=title,
                    url=strip_tracking_params(raw_url),
                    snippet=snippet,
                    published_at=parsed_pub.isoformat() if parsed_pub is not None else None,
                )
            )
        return hits


class BraveSearchAdapter:
    """Optional bounded web-search discovery adapter backed by a SearchProvider."""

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
        self.config = config
        self._secrets = secrets
        self._explicit_api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._provider = provider
        self._client = client
        self._timeout = timeout

    def _resolve_provider(self) -> SearchProvider | None:
        if self._provider is not None:
            return self._provider
        key = self._explicit_api_key or (
            self._secrets.get_brave_api_key() if self._secrets is not None else None
        )
        if not key:
            return None
        return BraveSearchProvider(
            api_key=key,
            client=self._client,
            timeout=self._timeout,
        )

    def fetch(
        self,
        profile: CandidateProfile,
    ) -> tuple[list[RawLead], list[SourceAttempt]]:
        """Run bounded Brave web search queries derived from the active profile."""
        if not self.config.enabled:
            return [], []

        fallback_country = fallback_attempt_country(profile)
        provider = self._resolve_provider()
        if provider is None:
            return [], [
                SourceAttempt(
                    id=self.source_id,
                    country=fallback_country,
                    status="skipped",
                    fetched_count=0,
                    new_count=0,
                    warning="BRAVE_API_KEY is not set; skipping Brave Search discovery.",
                )
            ]

        planned = build_brave_queries(profile, self.config.max_queries_per_run)
        if not planned:
            return [], [
                SourceAttempt(
                    id=self.source_id,
                    country=fallback_country,
                    status="skipped",
                    fetched_count=0,
                    new_count=0,
                    warning="Brave Search max_queries_per_run is 0 or no queries could be generated.",
                )
            ]

        leads: list[RawLead] = []
        seen_urls: set[str] = set()
        country_stats: dict[str, dict[str, object]] = {}
        aborted_blocked = False

        for item in planned:
            if aborted_blocked:
                break
            stats = country_stats.setdefault(
                item.country,
                {
                    "fetched": 0,
                    "new": 0,
                    "blocked": False,
                    "errors": [],
                },
            )

            try:
                hits = provider.search(item.query, count=self.config.max_results_per_query)
            except BraveSearchError as exc:
                errors = stats["errors"]
                assert isinstance(errors, list)
                errors.append(str(exc))
                if exc.blocked:
                    stats["blocked"] = True
                    aborted_blocked = True
                continue
            except Exception as exc:
                errors = stats["errors"]
                assert isinstance(errors, list)
                errors.append(f"Search provider error: {exc}")
                continue

            stats["fetched"] = int(stats["fetched"]) + len(hits)
            for hit in hits:
                if not is_safe_http_url(hit.url):
                    continue
                cleaned_url = strip_tracking_params(hit.url)
                if cleaned_url in seen_urls:
                    continue
                seen_urls.add(cleaned_url)

                inferred = infer_country(
                    f"{hit.title} {hit.snippet}",
                    default_country=None,
                    preferred_countries=profile.all_target_countries(),
                )
                leads.append(
                    RawLead(
                        title=clean_text(hit.title),
                        company="",
                        location="",
                        country=inferred,
                        url=cleaned_url,
                        source_id=f"brave_search:{item.country.lower()}",
                        description=clean_text(hit.snippet) or None,
                        posted_at=hit.published_at,
                        needs_page_fetch=True,
                        evidence_verified=False,
                    )
                )
                stats["new"] = int(stats["new"]) + 1

        attempts: list[SourceAttempt] = []
        for country, stats in country_stats.items():
            fetched = int(stats["fetched"])
            new_count = int(stats["new"])
            errors = stats["errors"]
            assert isinstance(errors, list)
            warning = "; ".join(str(err) for err in errors) if errors else None
            if stats["blocked"]:
                status = "blocked"
            elif errors and new_count == 0:
                status = "error"
            elif new_count > 0:
                status = "ok"
            else:
                status = "nothing_new"

            attempts.append(
                SourceAttempt(
                    id=f"brave_search:{country.lower()}",
                    country=country,
                    status=status,
                    fetched_count=fetched,
                    new_count=new_count,
                    warning=warning,
                )
            )

        return leads, attempts
