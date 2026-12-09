"""Configurable deterministic candidate scoring driven by CandidateProfile."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from job_crawler._common import ensure_utc
from job_crawler.models.profile import CandidateProfile
from job_crawler.pipeline.normalize import (
    combined_text,
    infer_lane,
    infer_seniority,
    normalize_job_country,
    parse_datetime,
    priority_employer,
    term_matches,
)

_INTERN_SYN = frozenset({"internship", "intern", "summer placement", "working student"})
_GRAD_SYN = frozenset({"graduate", "new_grad", "new-grad", "trainee", "entry level", "entry-level"})
_LEGACY_EARLY = frozenset({"internship", "graduate", "new_grad", "trainee"})


def _seniority_points(seniority: str, targets: tuple[str, ...], *, legacy_mode: bool = False) -> int:
    if legacy_mode:
        return 18 if seniority in _LEGACY_EARLY else 8
    norm = {t.strip().lower() for t in targets if t.strip()}
    if not norm:
        return 18 if seniority in (_INTERN_SYN | _GRAD_SYN) else 8
    if (seniority in _INTERN_SYN and norm & _INTERN_SYN) or (seniority in _GRAD_SYN and norm & _GRAD_SYN):
        return 18
    if seniority == "junior":
        return 18 if ("junior" in norm and not (norm & (_INTERN_SYN | _GRAD_SYN))) else 8
    return 18 if seniority in norm else 8


def _matches(term: str, text: str, *, legacy_mode: bool) -> bool:
    return (bool(n := term.lower()) and n in text) if legacy_mode else term_matches(term, text)


def score_job_details(
    job: Mapping[str, Any], now: datetime, profile: CandidateProfile, *, legacy_mode: bool = False,
) -> tuple[int, list[str], dict[str, bool]]:
    """Compute score (0-100), top matched signals, and triggered cross-bonus flags."""
    text = combined_text(job, legacy=legacy_mode)
    lane = infer_lane(job, profile, legacy_mode=legacy_mode)
    seniority = infer_seniority(job, legacy_mode=legacy_mode)
    track = profile.track_map().get(lane)

    score = 22 + (track.base_points if track is not None else 24) + _seniority_points(seniority, profile.seniority_targets, legacy_mode=legacy_mode)
    signals: list[str] = []
    flags: dict[str, bool] = {}

    def add_sig(label: str) -> None:
        if label not in signals:
            signals.append(label)

    for bonus in profile.cross_bonuses:
        if any(_matches(t, text, legacy_mode=legacy_mode) for t in bonus.group_a_terms) and any(_matches(t, text, legacy_mode=legacy_mode) for t in bonus.group_b_terms):
            score += bonus.points
            add_sig(bonus.label)
            if bonus.flag_name:
                flags[bonus.flag_name] = True

    for sig in (s for s in profile.skill_signals if not s.only_tracks):
        if any(_matches(t, text, legacy_mode=legacy_mode) for t in sig.terms):
            score += sig.points
            add_sig(sig.label)

    if priority_employer(job, profile):
        score += 6
        add_sig("priority employer")

    for sig in (s for s in profile.skill_signals if s.only_tracks):
        if lane in sig.only_tracks and any(_matches(t, text, legacy_mode=legacy_mode) for t in sig.terms):
            score += sig.points
            add_sig(sig.label)

    loc_str = f"{job.get('location', '')} {job.get('country', '')}".lower()
    if any(c.strip().lower() in loc_str for c in profile.geography.preferred_cities if c.strip()):
        score += 4
    if normalize_job_country(job.get("country")) in set(profile.geography.primary_countries):
        score += 6
        add_sig("priority country")

    if posted := parse_datetime(job.get("posted_at")):
        age = max(0, (ensure_utc(now) - posted).days)
        score += 5 if age <= 14 else (3 if age <= 28 else 0)

    if not legacy_mode and isinstance(raw_fit := job.get("jev_fit_score"), (int, float)) and not isinstance(raw_fit, bool):
        try:
            fval = float(raw_fit)
        except (OverflowError, ValueError):
            fval = math.nan
        if math.isfinite(fval) and 1.0 <= fval <= 5.0:
            delta = fval - 3.0
            adj = round((delta / 2.0) * profile.jev.scoring_bonus_max) if delta > 0 else (-round(((-delta) / 2.0) * profile.jev.scoring_penalty_max) if delta < 0 else 0)
            score += adj
            if adj > 0 and fval >= 3.8:
                add_sig(f"semantic fit {fval:.1f}/5")

    raw_adj = job.get("manual_score_adjustment", 0)
    try:
        score += 0 if isinstance(raw_adj, bool) else max(-10, min(10, int(raw_adj)))
    except (TypeError, ValueError):
        pass
    return max(0, min(100, score)), signals[:5], flags


def score_job(job: Mapping[str, Any], now: datetime, profile: CandidateProfile, *, legacy_mode: bool = False) -> tuple[int, list[str]]:
    score, signals, flags = score_job_details(job, now, profile, legacy_mode=legacy_mode)
    if flags and isinstance(job, dict):
        merged = dict(existing) if isinstance(existing := job.get("cross_bonus_flags"), Mapping) else {}
        merged.update(flags)
        job["cross_bonus_flags"] = merged
        if legacy_mode and flags.get("ml_quant"):
            job["ml_quant"] = True
    return score, signals
