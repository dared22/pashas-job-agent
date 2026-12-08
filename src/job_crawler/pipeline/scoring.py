"""Configurable deterministic candidate scoring driven by CandidateProfile."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from job_crawler.models.profile import CandidateProfile
from job_crawler.pipeline.normalize import (
    _legacy_combined_text,
    combined_text,
    infer_lane,
    infer_seniority,
    normalize_job_country,
    parse_datetime,
    priority_employer,
    term_matches,
)

_INTERN_SYNONYMS: frozenset[str] = frozenset(
    {"internship", "intern", "summer placement", "working student"}
)
_GRAD_SYNONYMS: frozenset[str] = frozenset(
    {"graduate", "new_grad", "new-grad", "trainee", "entry level", "entry-level"}
)
_LEGACY_EARLY_SENIORITY: frozenset[str] = frozenset(
    {"internship", "graduate", "new_grad", "trainee"}
)


def _seniority_points(
    seniority: str,
    targets: tuple[str, ...],
    *,
    legacy_mode: bool = False,
) -> int:
    if legacy_mode:
        return 18 if seniority in _LEGACY_EARLY_SENIORITY else 8
    normalized_targets = {target.strip().lower() for target in targets if target.strip()}
    if not normalized_targets:
        return 18 if seniority in (_INTERN_SYNONYMS | _GRAD_SYNONYMS) else 8

    early_targeted = bool(normalized_targets & (_INTERN_SYNONYMS | _GRAD_SYNONYMS))
    if seniority in _INTERN_SYNONYMS and (normalized_targets & _INTERN_SYNONYMS):
        return 18
    if seniority in _GRAD_SYNONYMS and (normalized_targets & _GRAD_SYNONYMS):
        return 18
    if seniority == "junior":
        if "junior" in normalized_targets and not early_targeted:
            return 18
        return 8
    if seniority in normalized_targets:
        return 18
    return 8


def _matches(term: str, text: str, *, legacy_mode: bool) -> bool:
    if legacy_mode:
        needle = term.lower()
        return bool(needle) and needle in text
    return term_matches(term, text)


def score_job_details(
    job: Mapping[str, Any],
    now: datetime,
    profile: CandidateProfile,
    *,
    legacy_mode: bool = False,
) -> tuple[int, list[str], dict[str, bool]]:
    """Compute score (0-100), top matched signals, and triggered cross-bonus flags."""
    text = _legacy_combined_text(job) if legacy_mode else combined_text(job)
    lane = infer_lane(job, profile, legacy_mode=legacy_mode)
    seniority = infer_seniority(job, legacy_mode=legacy_mode)
    track = profile.track_map().get(lane)

    score = 22
    signals: list[str] = []
    flags: dict[str, bool] = {}

    score += track.base_points if track is not None else 24
    score += _seniority_points(seniority, profile.seniority_targets, legacy_mode=legacy_mode)

    general_signals = [s for s in profile.skill_signals if not s.only_tracks]
    track_signals = [s for s in profile.skill_signals if s.only_tracks]

    for bonus in profile.cross_bonuses:
        has_a = any(_matches(term, text, legacy_mode=legacy_mode) for term in bonus.group_a_terms)
        has_b = any(_matches(term, text, legacy_mode=legacy_mode) for term in bonus.group_b_terms)
        if has_a and has_b:
            score += bonus.points
            if bonus.label not in signals:
                signals.append(bonus.label)
            if bonus.flag_name:
                flags[bonus.flag_name] = True

    for signal in general_signals:
        if any(_matches(term, text, legacy_mode=legacy_mode) for term in signal.terms):
            score += signal.points
            if signal.label not in signals:
                signals.append(signal.label)

    if priority_employer(job, profile):
        score += 6
        if "priority employer" not in signals:
            signals.append("priority employer")

    for signal in track_signals:
        if lane in signal.only_tracks and any(
            _matches(term, text, legacy_mode=legacy_mode) for term in signal.terms
        ):
            score += signal.points
            if signal.label not in signals:
                signals.append(signal.label)

    location = f"{job.get('location', '')} {job.get('country', '')}".lower()
    preferred_cities = tuple(
        city.strip().lower() for city in profile.geography.preferred_cities if city.strip()
    )
    if preferred_cities and any(city in location for city in preferred_cities):
        score += 4

    country = normalize_job_country(job.get("country"))
    if country in set(profile.geography.primary_countries):
        score += 6
        if "priority country" not in signals:
            signals.append("priority country")

    now_utc = (
        now.replace(tzinfo=timezone.utc)
        if now.tzinfo is None
        else now.astimezone(timezone.utc)
    )
    posted_at = parse_datetime(job.get("posted_at"))
    if posted_at:
        age = max(0, (now_utc - posted_at).days)
        score += 5 if age <= 14 else 3 if age <= 28 else 0

    if not legacy_mode:
        raw_fit = job.get("jev_fit_score")
        if (
            raw_fit is not None
            and not isinstance(raw_fit, bool)
            and isinstance(raw_fit, (int, float))
        ):
            try:
                fit_val = float(raw_fit)
            except (OverflowError, ValueError):
                fit_val = math.nan
            if math.isfinite(fit_val) and 1.0 <= fit_val <= 5.0:
                delta = fit_val - 3.0
                if delta > 0:
                    fit_adj = round((delta / 2.0) * profile.jev.scoring_bonus_max)
                elif delta < 0:
                    fit_adj = -round(((-delta) / 2.0) * profile.jev.scoring_penalty_max)
                else:
                    fit_adj = 0
                score += fit_adj
                if fit_adj > 0 and fit_val >= 3.8:
                    fit_label = f"semantic fit {fit_val:.1f}/5"
                    if fit_label not in signals:
                        signals.append(fit_label)

    adjustment = job.get("manual_score_adjustment", 0)
    try:
        if isinstance(adjustment, bool):
            adjustment_int = 0
        else:
            adjustment_int = max(-10, min(10, int(adjustment)))
    except (TypeError, ValueError):
        adjustment_int = 0
    score += adjustment_int

    return max(0, min(100, score)), signals[:5], flags


def score_job(
    job: Mapping[str, Any],
    now: datetime,
    profile: CandidateProfile,
    *,
    legacy_mode: bool = False,
) -> tuple[int, list[str]]:
    """Score a candidate job and record triggered cross-bonus flags safely on mutable dicts."""
    score, signals, flags = score_job_details(job, now, profile, legacy_mode=legacy_mode)
    if flags and isinstance(job, dict):
        existing = job.get("cross_bonus_flags")
        merged = dict(existing) if isinstance(existing, Mapping) else {}
        merged.update(flags)
        job["cross_bonus_flags"] = merged
        if legacy_mode and flags.get("ml_quant"):
            job["ml_quant"] = True
    return score, signals
