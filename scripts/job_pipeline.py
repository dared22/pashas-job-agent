#!/usr/bin/env python3
"""Backward-compatible OpenClaw CLI wrapper delegating to job_crawler.pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR := BASE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from job_crawler.config.defaults import legacy_default_profile  # noqa: E402
from job_crawler.pipeline import (  # noqa: E402
    COUNTRY_FLAGS, TRACKING_PARAMS, canonicalize_url, clean_text, coalesce_candidates,
    combined_text, content_hash, deadline_label, normalized_employer, parse_datetime,
    previous_record, record_urls, save_ledger, seniority_label, source_footer, update_ledger,
    compensation_label as _compensation_label, employer_key as _employer_key,
    fit_digest_to_limit as _fit_digest_to_limit, hard_gate as _hard_gate,
    infer_lane as _infer_lane, infer_seniority as _infer_seniority, load_ledger as _load_ledger,
    prepare_candidates as _prepare_candidates, priority_employer as _priority_employer,
    render_digest as _render_digest, score_job as _score_job, select_diverse as _select_diverse,
    validate_coverage as _validate_coverage, validate_digest as _validate_digest,
)

DEFAULT_LEDGER = BASE_DIR / "state" / "jobs.json"
DEFAULT_LEGACY = BASE_DIR / "state" / "seen_jobs.json"
DEFAULT_OUTPUT = BASE_DIR / "state" / "last_digest.txt"
DEFAULT_SOURCE_HEALTH = BASE_DIR / "state" / "source_health.json"

LEGACY_PROFILE = legacy_default_profile(BASE_DIR / "employer_targets.json")
MAX_MESSAGE_CHARS = LEGACY_PROFILE.limits.max_digest_chars
MAX_RESULTS = LEGACY_PROFILE.limits.max_results
VALID_LANES = {t.id for t in LEGACY_PROFILE.tracks}
PRIMARY_COUNTRIES = set(LEGACY_PROFILE.geography.primary_countries)
MAX_EMPLOYER_RESULTS = LEGACY_PROFILE.limits.max_per_employer
EMPLOYER_TARGETS = json.loads((BASE_DIR / "employer_targets.json").read_text(encoding="utf-8"))["employers"]
LANE_META = {t.id: (t.icon, t.name) for t in LEGACY_PROFILE.tracks}


def employer_key(job: dict[str, Any]) -> str: return _employer_key(job, LEGACY_PROFILE)
def priority_employer(job: dict[str, Any]) -> bool: return _priority_employer(job, LEGACY_PROFILE)
def compensation_label(job: dict[str, Any]) -> str: return _compensation_label(job, LEGACY_PROFILE)
def infer_lane(job: dict[str, Any]) -> str: return _infer_lane(job, LEGACY_PROFILE, legacy_mode=True)
def infer_seniority(job: dict[str, Any]) -> str: return _infer_seniority(job, legacy_mode=True)
def hard_gate(job: dict[str, Any], now: datetime) -> str | None: return _hard_gate(job, now, LEGACY_PROFILE, legacy_mode=True)
def score_job(job: dict[str, Any], now: datetime) -> tuple[int, list[str]]: return _score_job(job, now, LEGACY_PROFILE, legacy_mode=True)
def load_ledger(path: Path, legacy_path: Path = DEFAULT_LEGACY) -> dict[str, Any]: return _load_ledger(path, legacy_path)
def prepare_candidates(payload: dict[str, Any], ledger: dict[str, Any], now: datetime) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]: return _prepare_candidates(payload, ledger, now, LEGACY_PROFILE, legacy_mode=True)
def select_diverse(candidates: list[dict[str, Any]], limit: int = MAX_RESULTS) -> list[dict[str, Any]]: return _select_diverse(candidates, LEGACY_PROFILE, limit=limit)
def validate_coverage(payload: dict[str, Any]) -> None: _validate_coverage(payload, LEGACY_PROFILE)
def render_digest(selected: list[dict[str, Any]], payload: dict[str, Any], now: datetime) -> str: return _render_digest(selected, payload, now, LEGACY_PROFILE)
def validate_digest(message: str) -> None: _validate_digest(message, max_chars=MAX_MESSAGE_CHARS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="JSON candidate payload")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--legacy", type=Path, default=DEFAULT_LEGACY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-health", type=Path, default=DEFAULT_SOURCE_HEALTH)
    parser.add_argument("--commit", action="store_true", help="persist ledger updates")
    parser.add_argument("--migrate-legacy", action="store_true", help="create v2 ledger from legacy seen state")
    parser.add_argument("--validate-only", type=Path, help="validate an existing digest")
    args = parser.parse_args()

    if args.validate_only:
        validate_digest(args.validate_only.read_text(encoding="utf-8"))
        print("digest valid")
        return 0
    ledger = load_ledger(args.ledger, args.legacy)
    if args.migrate_legacy:
        save_ledger(args.ledger, ledger)
        print(f"migrated {len(ledger['jobs'])} legacy fingerprints to {args.ledger}")
        return 0
    if not args.input:
        parser.error("input is required unless --migrate-legacy or --validate-only is used")

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("candidates", []), list):
        raise ValueError("input must be an object with a candidates array")
    now = parse_datetime(payload.get("generated_at")) or datetime.now(timezone.utc)
    validate_coverage(payload)
    eligible, processed = prepare_candidates(payload, ledger, now)
    selected, message = _fit_digest_to_limit(select_diverse(eligible, min(MAX_RESULTS, int(payload.get("max_results", MAX_RESULTS)))), payload, now, LEGACY_PROFILE)
    validate_digest(message)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(message + "\n", encoding="utf-8")
    if args.commit:
        update_ledger(ledger, processed, selected, now, selected_status="reported")
        save_ledger(args.ledger, ledger)
        args.source_health.parent.mkdir(parents=True, exist_ok=True)
        args.source_health.write_text(json.dumps({"generated_at": now.isoformat(), "sources": payload.get("sources", [])}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(message)
    return 0


__all__ = [
    "BASE_DIR", "COUNTRY_FLAGS", "DEFAULT_LEDGER", "DEFAULT_LEGACY", "DEFAULT_OUTPUT",
    "DEFAULT_SOURCE_HEALTH", "EMPLOYER_TARGETS", "LANE_META", "LEGACY_PROFILE",
    "MAX_EMPLOYER_RESULTS", "MAX_MESSAGE_CHARS", "MAX_RESULTS", "PRIMARY_COUNTRIES",
    "TRACKING_PARAMS", "VALID_LANES", "canonicalize_url", "clean_text", "coalesce_candidates",
    "combined_text", "compensation_label", "content_hash", "deadline_label", "employer_key",
    "hard_gate", "infer_lane", "infer_seniority", "load_ledger", "main", "normalized_employer",
    "parse_datetime", "prepare_candidates", "previous_record", "priority_employer", "record_urls",
    "render_digest", "save_ledger", "score_job", "select_diverse", "seniority_label",
    "source_footer", "update_ledger", "validate_coverage", "validate_digest",
]

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"job pipeline failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
