"""Discovery source adapters, protocols, and orchestrator."""

from __future__ import annotations

from job_crawler.sources._utils import infer_country, strip_html
from job_crawler.sources.base import SearchHit, SearchProvider, SourceAdapter
from job_crawler.sources.bindeleddet import (
    BINDELEDDET_API_URL, BINDELEDDET_FRONTEND_URL_TMPL, BindeleddetAdapter, canonical_bindeleddet_url,
)
from job_crawler.sources.brave_search import (
    BRAVE_SEARCH_API_URL, BraveSearchAdapter, BraveSearchError, BraveSearchProvider, PlannedQuery, build_brave_queries,
)
from job_crawler.sources.finn import (
    FINN_AD_URL_TMPL, FINN_SEARCH_URL, FinnAdapter, build_finn_queries, canonical_finn_url, parse_finn_search_html,
)
from job_crawler.sources.greenhouse import GREENHOUSE_API_URL_TMPL, GreenhouseAdapter
from job_crawler.sources.lever import LEVER_API_URL_TMPL, LeverAdapter
from job_crawler.sources.linkedin_staging import LinkedInStagingAdapter
from job_crawler.sources.registry import build_adapters, discover_leads

__all__ = [
    "BINDELEDDET_API_URL", "BINDELEDDET_FRONTEND_URL_TMPL", "BRAVE_SEARCH_API_URL",
    "BindeleddetAdapter", "BraveSearchAdapter", "BraveSearchError", "BraveSearchProvider",
    "FINN_AD_URL_TMPL", "FINN_SEARCH_URL", "FinnAdapter", "GREENHOUSE_API_URL_TMPL",
    "GreenhouseAdapter", "LEVER_API_URL_TMPL", "LeverAdapter", "LinkedInStagingAdapter",
    "PlannedQuery", "SearchHit", "SearchProvider", "SourceAdapter", "build_adapters",
    "build_brave_queries", "build_finn_queries", "canonical_bindeleddet_url",
    "canonical_finn_url", "discover_leads", "infer_country", "parse_finn_search_html", "strip_html",
]
