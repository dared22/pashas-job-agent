"""Discovery source adapters, protocols, and failure-isolated orchestrator."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

import httpx

from job_crawler.config.settings import SecretsConfig
from job_crawler.models.config import CandidateProfile, RawLead, SourceAttempt, SourcesConfig
from job_crawler.sources._utils import (
    DEFAULT_HTTP_TIMEOUT,
    fallback_attempt_country,
    infer_country,
    strip_html,
)
from job_crawler.sources.ats import (
    GREENHOUSE_API_URL_TMPL,
    LEVER_API_URL_TMPL,
    GreenhouseAdapter,
    LeverAdapter,
)
from job_crawler.sources.external import (
    BRAVE_SEARCH_API_URL,
    BraveSearchAdapter,
    BraveSearchError,
    BraveSearchProvider,
    LinkedInStagingAdapter,
    PlannedQuery,
    SearchHit,
    SearchProvider,
    build_brave_queries,
)
from job_crawler.sources.nordic import (
    BINDELEDDET_API_URL,
    BINDELEDDET_FRONTEND_URL_TMPL,
    FINN_AD_URL_TMPL,
    FINN_SEARCH_URL,
    BindeleddetAdapter,
    FinnAdapter,
    build_finn_queries,
    canonical_bindeleddet_url,
    canonical_finn_url,
    parse_finn_search_html,
)


@runtime_checkable
class SourceAdapter(Protocol):
    source_id: str

    def fetch(self, profile: CandidateProfile) -> tuple[list[RawLead], list[SourceAttempt]]: ...


def build_adapters(
    sources_config: SourcesConfig,
    *,
    secrets: SecretsConfig | None = None,
    brave_api_key: str | None = None,
    brave_provider: SearchProvider | None = None,
    client: httpx.Client | None = None,
    base_dir: Path | None = None,
    now: datetime | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> list[SourceAdapter]:
    specs: list[tuple[bool, SourceAdapter]] = [
        (
            sources_config.bindeleddet.enabled,
            BindeleddetAdapter(sources_config.bindeleddet, client=client, timeout=timeout, now=now),
        ),
        (
            sources_config.finn.enabled,
            FinnAdapter(sources_config.finn, client=client, timeout=timeout, now=now),
        ),
        (
            sources_config.greenhouse.enabled,
            GreenhouseAdapter(sources_config.greenhouse, client=client, timeout=timeout),
        ),
        (
            sources_config.lever.enabled,
            LeverAdapter(sources_config.lever, client=client, timeout=timeout),
        ),
        (
            sources_config.brave_search.enabled,
            BraveSearchAdapter(
                sources_config.brave_search,
                secrets=secrets,
                api_key=brave_api_key,
                provider=brave_provider,
                client=client,
                timeout=timeout,
            ),
        ),
        (
            sources_config.linkedin_staging.enabled,
            LinkedInStagingAdapter(sources_config.linkedin_staging, base_dir=base_dir, now=now),
        ),
    ]
    return [adapter for enabled, adapter in specs if enabled]


def discover_leads(
    profile: CandidateProfile,
    sources_config: SourcesConfig | None = None,
    *,
    adapters: Sequence[SourceAdapter] | None = None,
    secrets: SecretsConfig | None = None,
    brave_api_key: str | None = None,
    brave_provider: SearchProvider | None = None,
    client: httpx.Client | None = None,
    base_dir: Path | None = None,
    now: datetime | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> tuple[list[RawLead], list[SourceAttempt]]:
    if adapters is None:
        if sources_config is None:
            raise ValueError("Either sources_config or adapters must be provided")
        adapters = build_adapters(
            sources_config,
            secrets=secrets,
            brave_api_key=brave_api_key,
            brave_provider=brave_provider,
            client=client,
            base_dir=base_dir,
            now=now,
            timeout=timeout,
        )
    all_leads, all_attempts, fb = [], [], fallback_attempt_country(profile)
    for adapter in adapters:
        aid = str(getattr(adapter, "source_id", type(adapter).__name__))
        try:
            leads, attempts = adapter.fetch(profile)
        except Exception as exc:
            all_attempts.append(
                SourceAttempt(
                    id=aid,
                    country=fb,
                    status="error",
                    warning=f"Source adapter {aid} failed unexpectedly: {exc}",
                )
            )
            continue
        all_leads.extend(leads)
        all_attempts.extend(attempts)
    return all_leads, all_attempts


__all__ = [
    "BINDELEDDET_API_URL",
    "BINDELEDDET_FRONTEND_URL_TMPL",
    "BRAVE_SEARCH_API_URL",
    "BindeleddetAdapter",
    "BraveSearchAdapter",
    "BraveSearchError",
    "BraveSearchProvider",
    "FINN_AD_URL_TMPL",
    "FINN_SEARCH_URL",
    "FinnAdapter",
    "GREENHOUSE_API_URL_TMPL",
    "GreenhouseAdapter",
    "LEVER_API_URL_TMPL",
    "LeverAdapter",
    "LinkedInStagingAdapter",
    "PlannedQuery",
    "SearchHit",
    "SearchProvider",
    "SourceAdapter",
    "build_adapters",
    "build_brave_queries",
    "build_finn_queries",
    "canonical_bindeleddet_url",
    "canonical_finn_url",
    "discover_leads",
    "infer_country",
    "parse_finn_search_html",
    "strip_html",
]
