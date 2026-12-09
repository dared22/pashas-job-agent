"""Discovery source registry and failure-isolated orchestration."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import httpx

from job_crawler.config.secrets import SecretsConfig
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import RawLead, SourceAttempt, SourcesConfig
from job_crawler.sources._utils import DEFAULT_HTTP_TIMEOUT, fallback_attempt_country
from job_crawler.sources.base import SearchProvider, SourceAdapter
from job_crawler.sources.bindeleddet import BindeleddetAdapter
from job_crawler.sources.brave_search import BraveSearchAdapter
from job_crawler.sources.finn import FinnAdapter
from job_crawler.sources.greenhouse import GreenhouseAdapter
from job_crawler.sources.lever import LeverAdapter
from job_crawler.sources.linkedin_staging import LinkedInStagingAdapter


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
    """Instantiate enabled discovery adapters from SourcesConfig in deterministic order."""
    specs: list[tuple[bool, SourceAdapter]] = [
        (sources_config.bindeleddet.enabled, BindeleddetAdapter(sources_config.bindeleddet, client=client, timeout=timeout, now=now)),
        (sources_config.finn.enabled, FinnAdapter(sources_config.finn, client=client, timeout=timeout, now=now)),
        (sources_config.greenhouse.enabled, GreenhouseAdapter(sources_config.greenhouse, client=client, timeout=timeout)),
        (sources_config.lever.enabled, LeverAdapter(sources_config.lever, client=client, timeout=timeout)),
        (sources_config.brave_search.enabled, BraveSearchAdapter(sources_config.brave_search, secrets=secrets, api_key=brave_api_key, provider=brave_provider, client=client, timeout=timeout)),
        (sources_config.linkedin_staging.enabled, LinkedInStagingAdapter(sources_config.linkedin_staging, base_dir=base_dir, now=now)),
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
    """Run all enabled source adapters with strict per-adapter failure isolation."""
    if adapters is None:
        if sources_config is None:
            raise ValueError("Either sources_config or adapters must be provided")
        active_adapters: Sequence[SourceAdapter] = build_adapters(
            sources_config, secrets=secrets, brave_api_key=brave_api_key, brave_provider=brave_provider,
            client=client, base_dir=base_dir, now=now, timeout=timeout,
        )
    else:
        active_adapters = adapters

    all_leads: list[RawLead] = []
    all_attempts: list[SourceAttempt] = []
    fb_country = fallback_attempt_country(profile)
    for adapter in active_adapters:
        aid = str(getattr(adapter, "source_id", type(adapter).__name__))
        try:
            leads, attempts = adapter.fetch(profile)
        except Exception as exc:
            all_attempts.append(SourceAttempt(id=aid, country=fb_country, status="error", warning=f"Source adapter {aid} failed unexpectedly: {exc}"))
            continue
        all_leads.extend(leads)
        all_attempts.extend(attempts)
    return all_leads, all_attempts
