"""End-to-end deterministic pipeline orchestration."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from job_crawler._common import ensure_utc
from job_crawler.models.job import DigestArtifact, SelectedJob, VerifiedCandidate
from job_crawler.models.profile import CandidateProfile, normalize_country_code
from job_crawler.models.source import SourceAttempt, SourceStatus
from job_crawler.pipeline.gates import hard_gate, validate_coverage
from job_crawler.pipeline.ledger import coalesce_candidates, previous_record, update_ledger
from job_crawler.pipeline.normalize import (
    canonicalize_date_value,
    canonicalize_url,
    clean_text,
    content_hash,
    infer_lane,
    infer_seniority,
    legacy_content_hashes,
    normalize_job_country,
)
from job_crawler.pipeline.postings import (
    _DIRECT_ATS_PLATFORMS,
    _has_routing_info,
    _platform_for_url,
    _validate_http_url,
    reconcile_or_backfill_snapshot,
    save_posting_snapshot,
    snapshot_from_candidate,
)
from job_crawler.pipeline.render import render_digest, validate_digest
from job_crawler.pipeline.scoring import score_job
from job_crawler.pipeline.selection import select_diverse

_LOGGER = logging.getLogger(__name__)
_VALID_SOURCE_STATUSES = frozenset({"ok", "nothing_new", "blocked", "stale", "error", "skipped"})


@dataclass(frozen=True)
class PipelineRunResult:
    artifact: DigestArtifact
    eligible: tuple[dict[str, Any], ...]
    processed: tuple[dict[str, Any], ...]
    selected: tuple[dict[str, Any], ...]
    coverage_warnings: tuple[str, ...]


def prepare_candidates(
    candidates_or_payload: Sequence[VerifiedCandidate | Mapping[str, Any]] | Mapping[str, Any],
    ledger: Mapping[str, Any],
    now: datetime,
    profile: CandidateProfile,
    *,
    minimum_score: int | None = None,
    legacy_mode: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if isinstance(candidates_or_payload, Mapping):
        raw_cands = candidates_or_payload.get("candidates") or ()
        min_score = minimum_score if minimum_score is not None else int(candidates_or_payload.get("minimum_score", profile.limits.minimum_score))
    else:
        raw_cands = candidates_or_payload
        min_score = minimum_score if minimum_score is not None else profile.limits.minimum_score
    if not isinstance(raw_cands, Sequence) or isinstance(raw_cands, (str, bytes)):
        raw_cands = ()

    eligible, processed = [], []
    for job in coalesce_candidates(raw_cands, ledger):
        job["url"] = canonicalize_url(clean_text(job.get("url")))
        job["country"] = normalize_job_country(job.get("country"), default="EU")
        job["lane"] = infer_lane(job, profile, legacy_mode=legacy_mode)
        job["seniority"] = infer_seniority(job, legacy_mode=legacy_mode)
        prev, cur_hash = previous_record(job, ledger), content_hash(job)

        if prev and prev.get("status") == "pending_delivery":
            job["status"], job["content_hash"] = "pending_delivery", prev.get("content_hash") or cur_hash
        elif prev and prev.get("status") in {"reported", "legacy_seen"} and (
            prev.get("content_hash") in {None, cur_hash} or prev.get("content_hash") in legacy_content_hashes(job)
        ):
            job["status"], job["content_hash"] = prev["status"], cur_hash
        elif rej := hard_gate(job, now, profile, legacy_mode=legacy_mode):
            job["status"], job["rejection_reason"], job["content_hash"] = "rejected", rej, cur_hash
        else:
            score, signals = score_job(job, now, profile, legacy_mode=legacy_mode)
            job.update(score=score, signals=signals, content_hash=cur_hash, status="eligible_unreported")
            if score >= min_score:
                eligible.append(job)
        processed.append(job)

    eligible.sort(key=lambda i: (-i["score"], canonicalize_date_value(i.get("deadline")) or "9999", i["url"]))
    return eligible, processed


def fit_digest_to_limit(
    selected: list[dict[str, Any]],
    sources_or_payload: Sequence[SourceAttempt | Mapping[str, Any]] | Mapping[str, Any],
    now: datetime,
    profile: CandidateProfile,
) -> tuple[list[dict[str, Any]], str]:
    def _try(indices: Sequence[int]) -> str | None:
        try:
            return render_digest([selected[i] for i in indices], sources_or_payload, now, profile)
        except ValueError as exc:
            if "chars; limit" in str(exc):
                return None
            raise

    if (initial := _try(range(len(selected)))) is not None:
        return list(selected), initial
    if len(selected) <= 1:
        render_digest(selected, sources_or_payload, now, profile)

    unconstrained = profile.model_copy(update={"limits": profile.limits.model_copy(update={"max_digest_chars": 10_000_000})})
    card_len = [len(render_digest([job], sources_or_payload, now, unconstrained)) for job in selected]
    by_track: dict[str, list[int]] = {}
    for i, job in enumerate(selected):
        by_track.setdefault(str(job["lane"]), []).append(i)
    tracks = list(by_track)
    best_per = sorted(by_track[l][0] for l in tracks)
    short_per = {l: min(by_track[l], key=lambda i: (card_len[i], i)) for l in tracks}

    if _try(best_per) is not None:
        chosen = best_per
    else:
        all_short = sorted(short_per[l] for l in tracks)
        if _try(all_short) is not None:
            chosen = all_short
        else:
            chosen = []
            for lane in sorted(tracks, key=lambda l: (card_len[short_per[l]], by_track[l][0])):
                if _try(trial := sorted([*chosen, short_per[lane]])) is not None:
                    chosen = trial
        if not chosen:
            render_digest([selected[min(range(len(selected)), key=lambda i: (card_len[i], i))]], sources_or_payload, now, profile)
        for lane in tracks:
            if (cur := next((i for i in chosen if selected[i]["lane"] == lane), None)) is None:
                continue
            for better in by_track[lane]:
                if better >= cur:
                    break
                if _try(trial := sorted(better if i == cur else i for i in chosen)) is not None:
                    chosen = trial
                    break

    chosen_set = set(chosen)
    for idx in range(len(selected)):
        if idx not in chosen_set and _try(trial := sorted([*chosen, idx])) is not None:
            chosen = trial
            chosen_set.add(idx)

    final_sel = [selected[i] for i in chosen]
    return final_sel, render_digest(final_sel, sources_or_payload, now, profile)


def _safe_country(value: object) -> str:
    if not (raw := clean_text(value)):
        return "EU"
    try:
        return normalize_country_code(raw, strict=True)
    except ValueError:
        return "EU"


def _to_selected_job(job: Mapping[str, Any]) -> SelectedJob:
    basis = job.get("compensation_basis")
    return SelectedJob(
        title=clean_text(job.get("title")), company=clean_text(job.get("company")),
        location=clean_text(job.get("location")), country=_safe_country(job.get("country")),
        url=str(job["url"]), alternate_urls=tuple(job.get("alternate_urls", ())),
        lane=str(job["lane"]), seniority=str(job.get("seniority") or "junior"),
        score=int(job["score"]), signals=tuple(job.get("signals", ())),
        why=job.get("why") or job.get("fit_reason"),
        posted_at=canonicalize_date_value(job.get("posted_at")) or None,
        deadline=canonicalize_date_value(job.get("deadline")) or None,
        rolling=job.get("rolling"), work_authorization=job.get("work_authorization"),
        language_requirement=job.get("language_requirement"), compensation=job.get("compensation"),
        compensation_basis=basis if basis in {"employer_disclosed", "estimate"} else None,
        compensation_source_url=job.get("compensation_source_url"), source=job.get("source"),
        ml_quant=v if isinstance(v := job.get("ml_quant"), bool) else None,
    )


def _to_source_attempt(source: SourceAttempt | Mapping[str, Any]) -> SourceAttempt | None:
    if isinstance(source, SourceAttempt):
        return source
    if not isinstance(source, Mapping) or not (sid := clean_text(source.get("id"))):
        return None
    raw_st = clean_text(source.get("status")).lower()
    status: SourceStatus = raw_st if raw_st in _VALID_SOURCE_STATUSES else "ok"  # type: ignore[assignment]
    nonneg = lambda k: max(0, int(v)) if isinstance(v := source.get(k, 0), int) and not isinstance(v, bool) else 0
    return SourceAttempt(
        id=sid, country=_safe_country(source.get("country")), status=status,
        fetched_count=nonneg("fetched_count"), new_count=nonneg("new_count"),
        warning=clean_text(source.get("warning")) or None,
    )


def _resolved_ledger_score(candidate: Mapping[str, Any], ledger: Mapping[str, Any]) -> int | None:
    raw_score = candidate.get("score")
    if isinstance(raw_score, int) and not isinstance(raw_score, bool):
        return raw_score
    ledger_jobs = ledger.get("jobs") if isinstance(ledger.get("jobs"), Mapping) else {}
    raw_url = str(candidate.get("url") or "")
    for rec in (ledger_jobs.get(raw_url), previous_record(candidate, ledger)):
        if isinstance(rec, Mapping):
            prev_score = rec.get("score")
            if isinstance(prev_score, int) and not isinstance(prev_score, bool):
                return prev_score
    return None


def _collect_raw_url_hints(
    candidates: Sequence[VerifiedCandidate | Mapping[str, Any]],
) -> tuple[dict[str, str], dict[str, tuple[int, int, str]], dict[str, list[str]]]:
    raw_by_canonical: dict[str, str] = {}
    explicit_apply_by_url: dict[str, tuple[int, int, str]] = {}
    observed_urls_by_url: dict[str, list[str]] = {}
    for item in candidates:
        if isinstance(item, VerifiedCandidate):
            urls: list[object] = [item.url, *item.alternate_urls]
            raw_apply: object = None
            desc_len = len(item.description)
        elif isinstance(item, Mapping):
            # Match coalescer record_urls membership strictly: only list/tuple alternate_urls join groups.
            alts = item.get("alternate_urls")
            urls = [item.get("url"), *(alts if isinstance(alts, (list, tuple)) else ())]
            raw_apply = item.get("apply_url")
            desc_len = len(clean_text(item.get("description")))
        else:
            continue

        item_canonicals: list[str] = []
        item_validated: list[str] = []
        for raw in urls:
            if (validated := _validate_http_url(raw)) and (canonical := canonicalize_url(validated)):
                item_canonicals.append(canonical)
                item_validated.append(validated)
                existing = raw_by_canonical.get(canonical)
                if existing is None or (not _has_routing_info(existing, canonical) and _has_routing_info(validated, canonical)):
                    raw_by_canonical[canonical] = validated

        for canonical in item_canonicals:
            observed_urls_by_url.setdefault(canonical, []).extend(item_validated)

        if validated_apply := _validate_http_url(raw_apply):
            ats_rank = 1 if _platform_for_url(validated_apply) in _DIRECT_ATS_PLATFORMS else 0
            cand_entry = (ats_rank, desc_len, validated_apply)
            for canonical in item_canonicals:
                prev = explicit_apply_by_url.get(canonical)
                if prev is None or (cand_entry[0], cand_entry[1]) > (prev[0], prev[1]):
                    explicit_apply_by_url[canonical] = cand_entry
    return raw_by_canonical, explicit_apply_by_url, observed_urls_by_url


def _restore_raw_candidate(
    candidate: Mapping[str, Any],
    raw_by_canonical: Mapping[str, str],
    explicit_apply_by_url: Mapping[str, tuple[int, int, str]],
    observed_urls_by_url: Mapping[str, Sequence[str]],
) -> tuple[dict[str, Any], list[str]]:
    enriched = dict(candidate)
    raw_alts = candidate.get("alternate_urls")
    group_canonicals: list[str] = []
    if (primary_url := str(candidate.get("url") or "")) and (primary_can := canonicalize_url(primary_url)):
        group_canonicals.append(primary_can)
    if isinstance(raw_alts, (list, tuple)):
        restored_alts: list[object] = []
        for u in raw_alts:
            if isinstance(u, str) and (canonical := canonicalize_url(u)):
                group_canonicals.append(canonical)
                restored_alts.append(raw_by_canonical.get(canonical, u))
            else:
                restored_alts.append(u)
        enriched["alternate_urls"] = restored_alts
    if not _validate_http_url(enriched.get("apply_url")) and explicit_apply_by_url:
        matches = [explicit_apply_by_url[c] for c in group_canonicals if c in explicit_apply_by_url]
        if matches:
            best = max(matches, key=lambda entry: (entry[0], entry[1]))
            enriched["apply_url"] = best[2]
    current_observed: list[str] = []
    for canonical in group_canonicals:
        current_observed.extend(observed_urls_by_url.get(canonical, ()))
    return enriched, current_observed


def _persist_posting_snapshots(
    eligible: Sequence[Mapping[str, Any]],
    processed: Sequence[Mapping[str, Any]],
    ledger: Mapping[str, Any],
    postings_dir: Path,
    now: datetime,
    *,
    raw_candidates: Sequence[VerifiedCandidate | Mapping[str, Any]] = (),
) -> None:
    try:
        raw_by_canonical, explicit_apply_by_url, observed_urls_by_url = _collect_raw_url_hints(raw_candidates)
    except Exception as exc:  # pragma: no cover - defensive best-effort guard
        _LOGGER.warning("failed to collect raw candidate URL hints: %s", exc)
        raw_by_canonical, explicit_apply_by_url, observed_urls_by_url = {}, {}, {}

    attempted_urls: set[str] = set()
    for candidate in eligible:
        raw_url = str(candidate.get("url") or "")
        if raw_url:
            attempted_urls.add(raw_url)
        try:
            enriched, current_observed = _restore_raw_candidate(
                candidate, raw_by_canonical, explicit_apply_by_url, observed_urls_by_url
            )
            snapshot = snapshot_from_candidate(enriched, now=now, current_alternate_urls=current_observed)
            save_posting_snapshot(snapshot, postings_dir)
        except (ValueError, TypeError, OSError, ValidationError) as exc:
            _LOGGER.warning("failed to persist posting snapshot for %r: %s", candidate.get("url"), exc)

    # Backfill missing snapshots and reconcile new aliases/apply targets for ledger-suppressed candidates.
    for candidate in processed:
        if candidate.get("status") not in {"pending_delivery", "reported"}:
            continue
        if candidate.get("evidence_verified") is False or candidate.get("open") is False:
            continue
        raw_url = str(candidate.get("url") or "")
        if not raw_url or raw_url in attempted_urls:
            continue
        try:
            enriched, current_observed = _restore_raw_candidate(
                candidate, raw_by_canonical, explicit_apply_by_url, observed_urls_by_url
            )
            if (ledger_score := _resolved_ledger_score(candidate, ledger)) is not None:
                enriched["score"] = ledger_score
            reconcile_or_backfill_snapshot(
                snapshot_from_candidate(enriched, now=now, current_alternate_urls=current_observed),
                postings_dir,
            )
        except (ValueError, TypeError, OSError, ValidationError) as exc:
            _LOGGER.warning("failed to backfill posting snapshot for %r: %s", candidate.get("url"), exc)


def run_pipeline(
    candidates: Sequence[VerifiedCandidate | Mapping[str, Any]],
    sources: Sequence[SourceAttempt | Mapping[str, Any]],
    profile: CandidateProfile,
    ledger: dict[str, Any],
    *,
    now: datetime | None = None,
    strict_coverage: bool = False,
    max_results: int | None = None,
    minimum_score: int | None = None,
    commit_ledger: bool = False,
    selected_status: Literal["reported", "pending_delivery"] = "pending_delivery",
    legacy_mode: bool = False,
    postings_dir: Path | None = None,
) -> PipelineRunResult:
    run_now = ensure_utc(now)
    cov_warnings = validate_coverage(sources, profile, mode="error" if strict_coverage else profile.coverage.mode)
    eligible, processed = prepare_candidates(candidates, ledger, run_now, profile, minimum_score=minimum_score, legacy_mode=legacy_mode)
    cap = profile.limits.max_results if max_results is None else min(profile.limits.max_results, max_results)
    selected, message = fit_digest_to_limit(select_diverse(eligible, profile, limit=cap), sources, run_now, profile)
    validate_digest(message, max_chars=profile.limits.max_digest_chars)

    artifact = DigestArtifact(
        generated_at=run_now.isoformat(), message=message,
        selected_urls=tuple(j["url"] for j in selected),
        selected_jobs=tuple(_to_selected_job(j) for j in selected),
        sources=tuple(a for raw in sources if (a := _to_source_attempt(raw)) is not None),
        coverage_warnings=tuple(cov_warnings),
        digest_hash=hashlib.sha256(message.encode("utf-8")).hexdigest(),
    )
    if commit_ledger:
        update_ledger(ledger, processed, selected, run_now, selected_status=selected_status)
    if postings_dir is not None:
        _persist_posting_snapshots(
            eligible,
            processed,
            ledger,
            Path(postings_dir),
            run_now,
            raw_candidates=candidates,
        )
    return PipelineRunResult(
        artifact=artifact, eligible=tuple(eligible), processed=tuple(processed),
        selected=tuple(selected), coverage_warnings=tuple(cov_warnings),
    )
