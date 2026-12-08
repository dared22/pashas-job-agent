"""Stage A.5 two-pass concurrent OpenRouter Jev triage and semantic gating."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import httpx
from pydantic import BaseModel, ConfigDict, Field

from job_crawler.extraction.fetcher import (
    DEFAULT_MAX_PAGE_CHARS,
    DEFAULT_MAX_RESPONSE_BYTES,
    DNSResolver,
)
from job_crawler.extraction.prefilter import (
    LedgerEntryState,
    _normalize_employer,
    _priority_employer_keys,
    canonicalize_url,
)
from job_crawler.llm.jev_client import (
    NO_TRACK_MATCH,
    JevAuthenticationError,
    JevError,
)
from job_crawler.llm.openai_client import LLMError
from job_crawler.models.job import VerifiedCandidate
from job_crawler.models.llm import FullTextTriageResult, MetadataTriageResult, TriageClient
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import RawLead
from job_crawler.sources._utils import DEFAULT_HTTP_TIMEOUT

if TYPE_CHECKING:
    from job_crawler.extraction.evidence import PreparedLead


def effective_triage_threshold(
    profile: CandidateProfile,
    *,
    detected_non_english: bool,
) -> float:
    """Return the conservative rejection probability threshold for a lead."""
    if detected_non_english:
        return profile.jev.non_english_reject_threshold
    return profile.jev.reject_threshold


def format_jev_triage_summary(triage: FullTextTriageResult) -> str:
    """Build a compact, PII-free summary string from structured Jev outputs."""
    parts: list[str] = []
    if triage.profile_fit_score is not None:
        parts.append(f"fit={triage.profile_fit_score:.1f}/5")
    if triage.track is not None:
        parts.append(f"track={'none' if triage.track == NO_TRACK_MATCH else triage.track}")
    if triage.seniority is not None:
        parts.append(f"seniority={triage.seniority}")
    if triage.detected_non_english:
        parts.append("lang=non-en")
    return " ".join(parts)


class TriagedLead(BaseModel):
    """Lead prepared with verified posting text and optional Pass 2 Jev triage signals."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    lead: RawLead
    prepared: object  # PreparedLead instance from extraction.evidence
    triage: FullTextTriageResult | None = None
    triage_fallback: bool = False


class TriageResult(BaseModel):
    """Outcome and funnel metrics of Stage A.5 two-pass Jev triage."""

    model_config = ConfigDict(frozen=True)

    survivors: tuple[TriagedLead, ...] = ()
    immediate_candidates: tuple[VerifiedCandidate, ...] = ()
    pass1_calls: int = 0
    pass1_rejected: int = 0
    pass1_truncated: int = 0
    fetched_count: int = 0
    pass2_calls: int = 0
    pass2_rejected: int = 0
    pass2_rejected_by_reason: dict[str, int] = Field(default_factory=dict)
    fallback_count: int = 0
    auth_failed: bool = False
    jev_warning: str | None = None
    filtered_geography_count: int = 0
    suppressed_unchanged_count: int = 0


def _pass1_reject_reason(
    result: MetadataTriageResult,
    profile: CandidateProfile,
) -> str | None:
    thresh = effective_triage_threshold(
        profile,
        detected_non_english=result.detected_non_english,
    )
    if (
        profile.hard_gates.exclude_senior_titles
        and result.is_senior_or_irrelevant_prob is not None
        and result.is_senior_or_irrelevant_prob >= thresh
    ):
        return "senior_or_irrelevant"
    if (
        result.is_plausible_match_prob is not None
        and result.is_plausible_match_prob <= (1.0 - thresh)
    ):
        return "implausible_match"
    return None


def _pass2_decision(
    result: FullTextTriageResult,
    profile: CandidateProfile,
) -> tuple[str | None, bool]:
    """Evaluate Pass 2 Jev probabilities against profile hard gates.

    Returns ``(rejection_reason, is_closed_posting)``.
    """
    thresh = effective_triage_threshold(
        profile,
        detected_non_english=result.detected_non_english,
    )
    gates = profile.hard_gates

    if (
        result.is_valid_single_posting_prob is not None
        and result.is_valid_single_posting_prob <= (1.0 - thresh)
    ):
        return "not_single_posting", False

    if result.is_open_prob is not None and result.is_open_prob <= (1.0 - thresh):
        return "closed", True

    if (
        not gates.allow_phd_required
        and result.phd_required_prob is not None
        and result.phd_required_prob >= thresh
    ):
        return "phd_required", False

    if (
        not gates.allow_security_clearance
        and result.security_clearance_prob is not None
        and result.security_clearance_prob >= thresh
    ):
        return "security_clearance", False

    if (
        result.exceeds_max_years_prob is not None
        and result.exceeds_max_years_prob >= thresh
    ):
        return "exceeds_max_years", False

    if (
        gates.exclude_senior_titles
        and result.seniority == "senior_plus"
        and result.seniority_confidence is not None
        and result.seniority_confidence >= thresh
    ):
        return "senior_role", False

    if (
        gates.exclude_pure_frontend
        and result.pure_frontend_prob is not None
        and result.pure_frontend_prob >= thresh
    ):
        return "pure_frontend", False

    if (
        gates.exclude_nontechnical_pm
        and result.nontechnical_pm_prob is not None
        and result.nontechnical_pm_prob >= thresh
    ):
        return "nontechnical_pm", False

    if (
        result.track == NO_TRACK_MATCH
        and result.track_confidence is not None
        and result.track_confidence >= thresh
        and (
            result.profile_fit_score is None
            or result.profile_fit_score < profile.jev.min_fit_score_for_stage_b
        )
    ):
        return "off_track_low_fit", False

    if (
        not result.detected_non_english
        and result.profile_fit_score is not None
        and result.profile_fit_score < profile.jev.min_fit_score_for_stage_b
        and result.profile_fit_confidence is not None
        and result.profile_fit_confidence >= thresh
    ):
        return "low_fit", False

    return None, False


def _map_bounded(
    items: Sequence,
    worker: Callable,
    *,
    concurrency: int,
) -> list:
    if not items:
        return []
    workers = max(1, min(concurrency, len(items)))
    if workers == 1:
        return [worker(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(worker, items))


def run_jev_triage(
    leads: Sequence[RawLead],
    profile: CandidateProfile,
    triage_client: TriageClient,
    *,
    http_client: httpx.Client | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    max_page_chars: int = DEFAULT_MAX_PAGE_CHARS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_prompt_text_chars: int = 16_000,
    dns_resolver: DNSResolver | None = None,
    ledger_states: Mapping[str, LedgerEntryState] | None = None,
    concurrency: int | None = None,
    max_page_fetches: int | None = None,
) -> TriageResult:
    """Execute Stage A.5 two-pass Jev triage and deterministic page preparation.

    Pass 1 filters snippet-only (``needs_page_fetch=True``) leads before HTTP fetch.
    Surviving fetchable leads are fetched concurrently with SSRF/auth/index/geo/hash
    verification, then Pass 2 evaluates all full-text leads (fetched + inline ATS)
    and ranks survivors for Stage B generative extraction.
    """
    from job_crawler.extraction.evidence import (
        evidence_to_candidate,
        prepare_lead_for_extraction,
    )

    eff_concurrency = max(
        1,
        profile.jev.concurrency if concurrency is None else int(concurrency),
    )
    eff_max_fetches = max(
        0,
        profile.jev.max_page_fetches if max_page_fetches is None else int(max_page_fetches),
    )

    primary_countries = set(profile.geography.primary_countries)
    priority_employers = _priority_employer_keys(profile)

    fetch_leads = [(idx, lead) for idx, lead in enumerate(leads) if lead.needs_page_fetch]
    inline_leads = [(idx, lead) for idx, lead in enumerate(leads) if not lead.needs_page_fetch]

    auth_abort = threading.Event()
    jev_warning_box: list[str] = []
    warning_lock = threading.Lock()

    def _record_auth_failure(exc: JevAuthenticationError) -> None:
        auth_abort.set()
        with warning_lock:
            if not jev_warning_box:
                jev_warning_box.append(str(exc))

    # --- Pass 1: Pre-fetch metadata triage on needs_page_fetch leads ---
    pass1_calls = 0
    pass1_rejected = 0
    pass1_truncated = 0
    fallback_count = 0
    leads_to_fetch: list[tuple[int, RawLead]] = []

    if fetch_leads and eff_max_fetches > 0:
        def _run_pass1(
            indexed_lead: tuple[int, RawLead],
        ) -> tuple[int, RawLead, MetadataTriageResult | None, bool, bool]:
            orig_idx, lead = indexed_lead
            if auth_abort.is_set():
                return orig_idx, lead, None, False, True
            try:
                res = triage_client.triage_metadata(lead, profile)
                return orig_idx, lead, res, True, False
            except JevAuthenticationError as exc:
                _record_auth_failure(exc)
                return orig_idx, lead, None, True, True
            except (JevError, LLMError):
                return orig_idx, lead, None, True, True

        pass1_outcomes = _map_bounded(
            fetch_leads,
            _run_pass1,
            concurrency=eff_concurrency,
        )

        pass1_survivors: list[tuple[tuple[int, int, int, float, int], tuple[int, RawLead]]] = []
        for orig_idx, lead, meta_res, called, fell_back in pass1_outcomes:
            if called:
                pass1_calls += 1
            if fell_back:
                fallback_count += 1
            if meta_res is not None:
                reason = _pass1_reject_reason(meta_res, profile)
                if reason is not None:
                    pass1_rejected += 1
                    continue
                track_matched = int(
                    meta_res.coarse_track is not None
                    and meta_res.coarse_track != NO_TRACK_MATCH
                )
                plausible = (
                    meta_res.is_plausible_match_prob
                    if meta_res.is_plausible_match_prob is not None
                    else 0.5
                )
            else:
                track_matched = 0
                plausible = 0.5

            is_primary = int((lead.country or "") in primary_countries)
            is_priority_emp = int(_normalize_employer(lead.company) in priority_employers)
            rank_key = (is_primary, is_priority_emp, track_matched, plausible, -orig_idx)
            pass1_survivors.append((rank_key, (orig_idx, lead)))

        pass1_survivors.sort(
            key=lambda item: (
                -item[0][0],
                -item[0][1],
                -item[0][2],
                -item[0][3],
                -item[0][4],
            )
        )
        selected_fetch = pass1_survivors[:eff_max_fetches]
        pass1_truncated = max(0, len(pass1_survivors) - len(selected_fetch))
        leads_to_fetch = [pair for _, pair in selected_fetch]
    elif fetch_leads and eff_max_fetches == 0:
        pass1_truncated = len(fetch_leads)

    # --- Bounded concurrent safe page fetch + inline preparation ---
    def _prepare_one(indexed_lead: tuple[int, RawLead]) -> tuple[int, PreparedLead]:
        orig_idx, lead = indexed_lead
        prep = prepare_lead_for_extraction(
            lead,
            profile,
            http_client=http_client,
            timeout=timeout,
            max_page_chars=max_page_chars,
            max_response_bytes=max_response_bytes,
            max_prompt_text_chars=max_prompt_text_chars,
            dns_resolver=dns_resolver,
            ledger_states=ledger_states,
        )
        return orig_idx, prep

    fetched_prepared: list[tuple[int, PreparedLead]] = _map_bounded(
        leads_to_fetch,
        _prepare_one,
        concurrency=eff_concurrency,
    )
    inline_prepared: list[tuple[int, PreparedLead]] = [_prepare_one(pair) for pair in inline_leads]

    fetched_count = sum(1 for _, item in fetched_prepared if item.fetched_page)
    filtered_geography_count = 0
    suppressed_unchanged_count = 0
    immediate_candidates: list[VerifiedCandidate] = []
    ready_for_pass2: list[tuple[int, PreparedLead]] = []

    for orig_idx, prepared in sorted(
        (*fetched_prepared, *inline_prepared), key=lambda pair: pair[0]
    ):
        if prepared.terminal_candidate is not None:
            term = prepared.terminal_candidate
            if term.rejection_reason == "outside_target_geography":
                filtered_geography_count += 1
            elif term.rejection_reason == "already_reported_unchanged":
                suppressed_unchanged_count += 1
            else:
                immediate_candidates.append(term)
            continue
        ready_for_pass2.append((orig_idx, prepared))

    # --- Pass 2: Full-text verification, semantic gating & fit ranking ---
    def _run_pass2(
        indexed_prep: tuple[int, PreparedLead],
    ) -> tuple[int, PreparedLead, FullTextTriageResult | None, bool, bool]:
        orig_idx, prep = indexed_prep
        if auth_abort.is_set():
            return orig_idx, prep, None, False, True
        try:
            res = triage_client.triage_full_text(prep.lead, prep.posting_text, profile)
            return orig_idx, prep, res, True, False
        except JevAuthenticationError as exc:
            _record_auth_failure(exc)
            return orig_idx, prep, None, True, True
        except (JevError, LLMError):
            return orig_idx, prep, None, True, True

    pass2_outcomes = _map_bounded(
        ready_for_pass2,
        _run_pass2,
        concurrency=eff_concurrency,
    )

    pass2_calls = 0
    pass2_rejected = 0
    rejected_reasons: Counter[str] = Counter()
    ranked_survivors: list[tuple[tuple[int, int, float, int, float, int, int, str], TriagedLead]] = []

    for orig_idx, prep, full_res, called, fell_back in pass2_outcomes:
        if called:
            pass2_calls += 1
        if fell_back:
            fallback_count += 1

        if full_res is not None:
            reason, is_closed = _pass2_decision(full_res, profile)
            if reason is not None:
                pass2_rejected += 1
                rejected_reasons[reason] += 1
                if is_closed:
                    immediate_candidates.append(
                        evidence_to_candidate(
                            prep.lead,
                            posting_text=prep.posting_text,
                            evidence=None,
                            profile=profile,
                            evidence_verified=not prep.text_truncated,
                            extra_alternate_urls=prep.extra_alternate_urls,
                            forced_open=False,
                            structured_location=prep.structured_location,
                            structured_country=prep.structured_country,
                            location_text=prep.location_parse_text,
                            triage=full_res,
                        )
                    )
                continue

            fit_score = (
                full_res.profile_fit_score
                if full_res.profile_fit_score is not None
                else 3.0
            )
            track_matched = int(
                full_res.track is not None and full_res.track != NO_TRACK_MATCH
            )
            track_conf = full_res.track_confidence or 0.0
        else:
            fit_score = 3.0
            track_matched = 0
            track_conf = 0.0

        country = prep.resolved_country or prep.lead.country or ""
        is_primary = int(country in primary_countries)
        is_priority_emp = int(_normalize_employer(prep.lead.company) in priority_employers)
        canon_url = canonicalize_url(prep.lead.url) or prep.lead.url

        triaged = TriagedLead(
            lead=prep.lead,
            prepared=prep,
            triage=full_res,
            triage_fallback=fell_back,
        )
        # Preserve Stage A ordering via -orig_idx whenever Jev scores tie or fall back.
        sort_key = (
            is_primary,
            is_priority_emp,
            fit_score,
            track_matched,
            track_conf,
            int(not fell_back),
            -orig_idx,
            canon_url,
        )
        ranked_survivors.append((sort_key, triaged))

    ranked_survivors.sort(
        key=lambda item: (
            -item[0][0],
            -item[0][1],
            -item[0][2],
            -item[0][3],
            -item[0][4],
            -item[0][5],
            -item[0][6],
            item[0][7],
        )
    )

    return TriageResult(
        survivors=tuple(item[1] for item in ranked_survivors),
        immediate_candidates=tuple(immediate_candidates),
        pass1_calls=pass1_calls,
        pass1_rejected=pass1_rejected,
        pass1_truncated=pass1_truncated,
        fetched_count=fetched_count,
        pass2_calls=pass2_calls,
        pass2_rejected=pass2_rejected,
        pass2_rejected_by_reason=dict(sorted(rejected_reasons.items())),
        fallback_count=fallback_count,
        auth_failed=auth_abort.is_set(),
        jev_warning=jev_warning_box[0] if jev_warning_box else None,
        filtered_geography_count=filtered_geography_count,
        suppressed_unchanged_count=suppressed_unchanged_count,
    )


__all__ = [
    "TriageResult",
    "TriagedLead",
    "effective_triage_threshold",
    "format_jev_triage_summary",
    "run_jev_triage",
]
