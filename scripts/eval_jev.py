#!/usr/bin/env python3
"""Calibration and benchmark script for OpenRouter Jev triage on English & Norwegian postings."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from job_crawler.cli.app import _redact_secrets
from job_crawler.config.defaults import legacy_default_profile
from job_crawler.config.loader import load_profile
from job_crawler.config.paths import resolve_paths
from job_crawler.config.secrets import load_secrets
from job_crawler.llm import NO_TRACK_MATCH, JevError, LLMError, OpenRouterJevClient
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import RawLead

_BOOL_FIELDS: tuple[tuple[str, str], ...] = (
    ("is_open", "is_open_prob"), ("phd_required", "phd_required_prob"),
    ("security_clearance", "security_clearance_prob"), ("exceeds_max_years", "exceeds_max_years_prob"),
    ("pure_frontend", "pure_frontend_prob"), ("nontechnical_pm", "nontechnical_pm_prob"),
)


def _compute_bool_metrics(pairs: list[tuple[bool, bool]], *, labeled: int) -> dict[str, Any]:
    answered = len(pairs)
    tp = sum(1 for p, t in pairs if p and t)
    fp = sum(1 for p, t in pairs if p and not t)
    fn = sum(1 for p, t in pairs if not p and t)
    tn = sum(1 for p, t in pairs if not p and not t)
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "labeled": labeled, "answered": answered, "missing": max(0, labeled - answered),
        "accuracy": round((tp + tn) / answered, 4) if answered else None,
        "precision": round(prec, 4) if answered else None,
        "recall": round(rec, 4) if answered else None,
        "f1": round(f1, 4) if answered else None,
    }


def _compute_track_metrics(pairs: list[tuple[str, str]], *, labeled: int) -> dict[str, Any]:
    answered = len(pairs)
    correct = sum(1 for p, t in pairs if p == t)
    return {
        "labeled": labeled, "answered": answered, "missing": max(0, labeled - answered),
        "correct": correct, "accuracy": round(correct / answered, 4) if answered else None,
    }


def _normalize_track_label(value: Any) -> str | None:
    if value is None:
        return NO_TRACK_MATCH
    if isinstance(value, str) and (cleaned := value.strip().lower()):
        return NO_TRACK_MATCH if cleaned == NO_TRACK_MATCH else cleaned
    return None


def _validate_threshold(name: str, value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or not (0.5 <= value <= 1.0):
        raise ValueError(f"{name} must be a finite number between 0.5 and 1.0, got {value!r}")
    return float(value)


def _resolve_eval_profile(*, profile: CandidateProfile | None = None, profile_path: Path | None = None) -> CandidateProfile:
    if profile is not None:
        return profile
    if profile_path is not None:
        if not profile_path.is_file():
            raise FileNotFoundError(f"Profile not found: {profile_path}")
        return load_profile(profile_path)
    default_profile = resolve_paths().profile_path
    return load_profile(default_profile) if default_profile.is_file() else legacy_default_profile()


def _load_jsonl_records(dataset_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not (stripped := raw_line.strip()):
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {dataset_path}:{lineno}: {exc.msg}") from None
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object in {dataset_path}:{lineno}, got {type(parsed).__name__}")
        records.append(parsed)
    return records


def evaluate_dataset(
    records: list[dict[str, Any]], *, client: OpenRouterJevClient,
    profile: CandidateProfile | None = None, profile_path: Path | None = None,
    threshold: float | None = None, non_english_threshold: float | None = None,
) -> dict[str, Any]:
    """Run Pass 2 Jev triage over labeled JSONL records and summarize calibration metrics."""
    for idx, rec in enumerate(records, start=1):
        if not isinstance(rec, dict):
            raise ValueError(f"Expected JSON object at record #{idx}, got {type(rec).__name__}")
    prof = _resolve_eval_profile(profile=profile, profile_path=profile_path)
    eff_t = _validate_threshold("threshold", prof.jev.reject_threshold if threshold is None else float(threshold))
    eff_ne = _validate_threshold("non_english_threshold", prof.jev.non_english_reject_threshold if non_english_threshold is None else float(non_english_threshold))

    latencies: list[float] = []
    by_field: dict[str, list[tuple[bool, bool]]] = {n: [] for n, _ in _BOOL_FIELDS}
    field_labeled = {n: 0 for n, _ in _BOOL_FIELDS}
    track_pairs: list[tuple[str, str]] = []
    track_labeled = 0
    by_lang: dict[str, list[tuple[bool, bool]]] = {"en": [], "non_en": []}
    lang_labeled = {"en": 0, "non_en": 0}

    for idx, rec in enumerate(records):
        lead = RawLead(
            title=str(rec.get("title") or f"Job {idx}"), company=str(rec.get("company") or ""),
            location=str(rec.get("location") or ""), country=rec.get("country"),
            url=str(rec.get("url") or f"https://example.com/eval/{idx}"), source_id="eval",
            description=str(rec.get("posting_text") or ""),
        )
        t0 = time.perf_counter()
        result = client.triage_full_text(lead, lead.description or "", prof)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if not isinstance(labels := rec.get("labels"), dict):
            continue

        thresh = eff_ne if result.detected_non_english else eff_t
        raw_lang = str(rec.get("language") or "").strip().lower()
        bucket = ("en" if raw_lang == "en" else "non_en") if raw_lang else ("non_en" if result.detected_non_english else "en")

        for lkey, pattr in _BOOL_FIELDS:
            if lkey not in labels or not isinstance(labels[lkey], bool):
                continue
            field_labeled[lkey] += 1
            lang_labeled[bucket] += 1
            if (prob := getattr(result, pattr)) is not None:
                pair = ((prob >= thresh) if lkey != "is_open" else (prob > (1.0 - thresh)), labels[lkey])
                by_field[lkey].append(pair)
                by_lang[bucket].append(pair)

        if "track" in labels and (truth_track := _normalize_track_label(labels["track"])) is not None:
            track_labeled += 1
            if result.track is not None:
                track_pairs.append((result.track, truth_track))

    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0
    fields_summary: dict[str, Any] = {n: _compute_bool_metrics(by_field[n], labeled=field_labeled[n]) for n, _ in _BOOL_FIELDS if field_labeled[n] > 0}
    if track_labeled > 0:
        fields_summary["track"] = _compute_track_metrics(track_pairs, labeled=track_labeled)

    return {
        "model": client.model, "count": len(records), "threshold": eff_t, "non_english_threshold": eff_ne,
        "latency_ms_p50": round(statistics.median(sorted_lat), 1) if sorted_lat else 0.0,
        "latency_ms_p95": round(sorted_lat[p95_idx], 1) if sorted_lat else 0.0,
        "fields": fields_summary,
        "languages": {lang: _compute_bool_metrics(by_lang[lang], labeled=lang_labeled[lang]) for lang in ("en", "non_en") if lang_labeled[lang] > 0},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark OpenRouter Jev triage calibration.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to labeled JSONL dataset.")
    parser.add_argument("--profile", type=Path, default=None, help="Optional profile.yaml path.")
    parser.add_argument("--model", type=str, default=None, help="Override Jev model slug.")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--non-english-threshold", type=float, default=None)
    args = parser.parse_args(argv)

    if not args.dataset.is_file():
        print(f"Dataset not found: {args.dataset}", file=sys.stderr)
        return 2
    secrets = load_secrets(paths=resolve_paths())
    try:
        profile = _resolve_eval_profile(profile_path=args.profile)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        eff_t = _validate_threshold("threshold", profile.jev.reject_threshold if args.threshold is None else args.threshold)
        eff_ne = _validate_threshold("non_english_threshold", profile.jev.non_english_reject_threshold if args.non_english_threshold is None else args.non_english_threshold)
    except ValueError as exc:
        print(f"Invalid argument: {exc}", file=sys.stderr)
        return 2
    try:
        records = _load_jsonl_records(args.dataset)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"Invalid dataset: {exc}", file=sys.stderr)
        return 2

    resolved_model = args.model.strip() if isinstance(args.model, str) and args.model.strip() else secrets.effective_jev_model(profile.jev.model)
    try:
        with OpenRouterJevClient(api_key=secrets.effective_jev_api_key(), api_url=secrets.effective_jev_api_url(), model=resolved_model) as client:
            summary = evaluate_dataset(records, client=client, profile=profile, threshold=eff_t, non_english_threshold=eff_ne)
    except (JevError, LLMError, ValueError) as exc:
        print(f"Jev evaluation failed: {_redact_secrets(str(exc), secrets)}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
