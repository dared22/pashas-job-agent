"""Two-stage pre-filtering, HTTP verification, and LLM posting evidence extraction."""

from __future__ import annotations

from job_crawler.extraction.evidence import (
    DEFAULT_MAX_PROMPT_TEXT_CHARS, EVIDENCE_SYSTEM_PROMPT, ExtractionResult, PreparedLead,
    build_evidence_user_prompt, evidence_to_candidate, extract_lead_evidence, extract_posting_country,
    extract_verified_candidates, has_positive_evidence, matches_target_geography,
    prepare_lead_for_extraction, run_extraction_pipeline,
)
from job_crawler.extraction.fetcher import (
    AUTH_WALL_PHRASES, CLOSED_POSTING_PHRASES, DEFAULT_MAX_PAGE_CHARS, DEFAULT_MAX_RESPONSE_BYTES,
    DNSResolver, FetchedPage, PublicOnlyHTTPTransport, build_safe_fetch_client, detect_auth_wall,
    detect_closed_posting, fetch_posting_page, html_to_text, is_index_or_listing_page,
    is_likely_posting_page, is_public_ip, is_same_posting_redirect, validate_fetch_url, verify_public_host,
)
from job_crawler.extraction.prefilter import (
    SUPPRESSED_LEDGER_STATUSES, LedgerEntryState, PrefilterResult, canonicalize_url,
    compute_lead_content_hash, effective_extraction_limit, is_obvious_senior_title,
    load_ledger_states, load_suppressed_urls, prefilter_leads, prefilter_leads_detailed,
)
from job_crawler.extraction.triage import (
    TriagedLead, TriageResult, effective_triage_threshold, format_jev_triage_summary, run_jev_triage,
)

__all__ = [
    "AUTH_WALL_PHRASES", "CLOSED_POSTING_PHRASES", "DEFAULT_MAX_PAGE_CHARS",
    "DEFAULT_MAX_PROMPT_TEXT_CHARS", "DEFAULT_MAX_RESPONSE_BYTES", "DNSResolver",
    "EVIDENCE_SYSTEM_PROMPT", "ExtractionResult", "FetchedPage", "LedgerEntryState",
    "PrefilterResult", "PreparedLead", "PublicOnlyHTTPTransport", "SUPPRESSED_LEDGER_STATUSES",
    "TriageResult", "TriagedLead", "build_evidence_user_prompt", "build_safe_fetch_client",
    "canonicalize_url", "compute_lead_content_hash", "detect_auth_wall", "detect_closed_posting",
    "effective_extraction_limit", "effective_triage_threshold", "evidence_to_candidate",
    "extract_lead_evidence", "extract_posting_country", "extract_verified_candidates",
    "fetch_posting_page", "format_jev_triage_summary", "has_positive_evidence", "html_to_text",
    "is_index_or_listing_page", "is_likely_posting_page", "is_obvious_senior_title",
    "is_public_ip", "is_same_posting_redirect", "load_ledger_states", "load_suppressed_urls",
    "matches_target_geography", "prefilter_leads", "prefilter_leads_detailed",
    "prepare_lead_for_extraction", "run_extraction_pipeline", "run_jev_triage",
    "validate_fetch_url", "verify_public_host",
]
