"""Deterministic job normalization, gating, scoring, selection, ledger, and rendering."""

from __future__ import annotations

from job_crawler.pipeline.gates import hard_gate, validate_coverage
from job_crawler.pipeline.ledger import (
    LEDGER_VERSION, SUPPRESSED_STATUSES, coalesce_candidates, load_ledger,
    previous_record, promote_pending_delivery, save_ledger, update_ledger,
)
from job_crawler.pipeline.normalize import (
    COUNTRY_FLAGS, TRACKING_PARAMS, build_employer_alias_map, canonicalize_date_value,
    canonicalize_url, clean_text, combined_text, content_hash, country_flag, employer_key,
    infer_lane, infer_seniority, legacy_content_hash, legacy_content_hashes, legacy_infer_lane,
    normalize_job_country, normalized_employer, parse_datetime, priority_employer, record_urls,
    term_matches,
)
from job_crawler.pipeline.render import (
    DEFAULT_MAX_DIGEST_CHARS, compensation_label, deadline_label, render_digest,
    seniority_label, source_footer, validate_digest,
)
from job_crawler.pipeline.runner import PipelineRunResult, fit_digest_to_limit, prepare_candidates, run_pipeline
from job_crawler.pipeline.scoring import score_job, score_job_details
from job_crawler.pipeline.selection import select_diverse

__all__ = [
    "COUNTRY_FLAGS", "DEFAULT_MAX_DIGEST_CHARS", "LEDGER_VERSION", "PipelineRunResult",
    "SUPPRESSED_STATUSES", "TRACKING_PARAMS", "build_employer_alias_map", "canonicalize_date_value",
    "canonicalize_url", "clean_text", "coalesce_candidates", "combined_text", "compensation_label",
    "content_hash", "country_flag", "deadline_label", "employer_key", "fit_digest_to_limit",
    "hard_gate", "infer_lane", "infer_seniority", "legacy_content_hash", "legacy_content_hashes",
    "legacy_infer_lane", "load_ledger", "normalize_job_country", "normalized_employer",
    "parse_datetime", "prepare_candidates", "previous_record", "priority_employer",
    "promote_pending_delivery", "record_urls", "render_digest", "run_pipeline", "save_ledger",
    "score_job", "score_job_details", "select_diverse", "seniority_label", "source_footer",
    "term_matches", "update_ledger", "validate_coverage", "validate_digest",
]
