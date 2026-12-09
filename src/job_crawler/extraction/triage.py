"""Stage A.5 two-pass concurrent OpenRouter Jev triage and semantic gating."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from job_crawler.extraction.fetcher import DEFAULT_MAX_PAGE_CHARS, DEFAULT_MAX_RESPONSE_BYTES, DNSResolver
from job_crawler.extraction.prefilter import LedgerEntryState, _normalize_employer, _priority_employer_keys, canonicalize_url
from job_crawler.llm.jev_client import NO_TRACK_MATCH, JevAuthenticationError, JevError
from job_crawler.llm.openai_client import LLMError
from job_crawler.models.job import VerifiedCandidate
from job_crawler.models.llm import FullTextTriageResult, MetadataTriageResult, TriageClient
from job_crawler.models.profile import CandidateProfile, _FrozenModel
from job_crawler.models.source import RawLead
from job_crawler.sources._utils import DEFAULT_HTTP_TIMEOUT

if TYPE_CHECKING:
    from job_crawler.extraction.evidence import PreparedLead


def effective_triage_threshold(profile: CandidateProfile, *, detected_non_english: bool) -> float:
    return profile.jev.non_english_reject_threshold if detected_non_english else profile.jev.reject_threshold


def format_jev_triage_summary(triage: FullTextTriageResult) -> str:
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
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    lead: RawLead
    prepared: object
    triage: FullTextTriageResult | None = None
    triage_fallback: bool = False


class TriageResult(_FrozenModel):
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


def _pass1_reject_reason(res: MetadataTriageResult, profile: CandidateProfile) -> str | None:
    th = effective_triage_threshold(profile, detected_non_english=res.detected_non_english)
    if profile.hard_gates.exclude_senior_titles and res.is_senior_or_irrelevant_prob is not None and res.is_senior_or_irrelevant_prob >= th:
        return "senior_or_irrelevant"
    if res.is_plausible_match_prob is not None and res.is_plausible_match_prob <= 1.0 - th:
        return "implausible_match"
    return None


def _pass2_decision(res: FullTextTriageResult, profile: CandidateProfile) -> tuple[str | None, bool]:
    th = effective_triage_threshold(profile, detected_non_english=res.detected_non_english)
    g = profile.hard_gates
    checks: tuple[tuple[bool, float | None, bool, str, bool], ...] = (
        (True, res.is_valid_single_posting_prob, False, "not_single_posting", False),
        (True, res.is_open_prob, False, "closed", True),
        (not g.allow_phd_required, res.phd_required_prob, True, "phd_required", False),
        (not g.allow_security_clearance, res.security_clearance_prob, True, "security_clearance", False),
        (True, res.exceeds_max_years_prob, True, "exceeds_max_years", False),
        (g.exclude_senior_titles and res.seniority == "senior_plus", res.seniority_confidence, True, "senior_role", False),
        (g.exclude_pure_frontend, res.pure_frontend_prob, True, "pure_frontend", False),
        (g.exclude_nontechnical_pm, res.nontechnical_pm_prob, True, "nontechnical_pm", False),
    )
    for active, prob, high, reason, is_closed in checks:
        if active and prob is not None and ((prob >= th) if high else (prob <= 1.0 - th)):
            return reason, is_closed

    min_fit = profile.jev.min_fit_score_for_stage_b
    if res.track == NO_TRACK_MATCH and res.track_confidence is not None and res.track_confidence >= th and (res.profile_fit_score is None or res.profile_fit_score < min_fit):
        return "off_track_low_fit", False
    if not res.detected_non_english and res.profile_fit_score is not None and res.profile_fit_score < min_fit and res.profile_fit_confidence is not None and res.profile_fit_confidence >= th:
        return "low_fit", False
    return None, False


def _map_bounded(items: Sequence[Any], worker: Callable[[Any], Any], *, concurrency: int) -> list[Any]:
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
    """Execute Stage A.5 two-pass Jev triage and deterministic page preparation."""
    from job_crawler.extraction.evidence import evidence_to_candidate, prepare_lead_for_extraction

    eff_conc = max(1, profile.jev.concurrency if concurrency is None else int(concurrency))
    eff_max_fetches = max(0, profile.jev.max_page_fetches if max_page_fetches is None else int(max_page_fetches))
    primary_countries, priority_emps = set(profile.geography.primary_countries), _priority_employer_keys(profile)
    fetch_leads = [(i, l) for i, l in enumerate(leads) if l.needs_page_fetch]
    inline_leads = [(i, l) for i, l in enumerate(leads) if not l.needs_page_fetch]

    auth_abort = threading.Event()
    jev_warning_box: list[str] = []
    warn_lock = threading.Lock()

    def _safe_call(orig_idx: int, obj: Any, fn: Callable[[], Any]) -> tuple[int, Any, Any, bool, bool]:
        if auth_abort.is_set():
            return orig_idx, obj, None, False, True
        try:
            return orig_idx, obj, fn(), True, False
        except JevAuthenticationError as exc:
            auth_abort.set()
            with warn_lock:
                if not jev_warning_box:
                    jev_warning_box.append(str(exc))
            return orig_idx, obj, None, True, True
        except (JevError, LLMError):
            return orig_idx, obj, None, True, True

    pass1_calls = pass1_rejected = pass1_truncated = fallback_count = 0
    leads_to_fetch: list[tuple[int, RawLead]] = []
    if fetch_leads and eff_max_fetches > 0:
        outcomes = _map_bounded(fetch_leads, lambda p: _safe_call(p[0], p[1], lambda: triage_client.triage_metadata(p[1], profile)), concurrency=eff_conc)
        p1_survivors: list[tuple[tuple[int, int, int, float, int], tuple[int, RawLead]]] = []
        for idx, lead, meta, called, fb in outcomes:
            pass1_calls += int(called)
            fallback_count += int(fb)
            if meta is not None:
                if _pass1_reject_reason(meta, profile) is not None:
                    pass1_rejected += 1
                    continue
                t_matched = int(meta.coarse_track is not None and meta.coarse_track != NO_TRACK_MATCH)
                plausible = meta.is_plausible_match_prob if meta.is_plausible_match_prob is not None else 0.5
            else:
                t_matched, plausible = 0, 0.5
            key = (-int((lead.country or "") in primary_countries), -int(_normalize_employer(lead.company) in priority_emps), -t_matched, -plausible, idx)
            p1_survivors.append((key, (idx, lead)))
        p1_survivors.sort(key=lambda x: x[0])
        selected = p1_survivors[:eff_max_fetches]
        pass1_truncated = max(0, len(p1_survivors) - len(selected))
        leads_to_fetch = [pair for _, pair in selected]
    elif fetch_leads:
        pass1_truncated = len(fetch_leads)

    prep_kw: dict[str, Any] = dict(
        http_client=http_client, timeout=timeout, max_page_chars=max_page_chars,
        max_response_bytes=max_response_bytes, max_prompt_text_chars=max_prompt_text_chars,
        dns_resolver=dns_resolver, ledger_states=ledger_states,
    )
    def _prep_one(pair: tuple[int, RawLead]) -> tuple[int, PreparedLead]:
        return pair[0], prepare_lead_for_extraction(pair[1], profile, **prep_kw)

    fetched_preps = _map_bounded(leads_to_fetch, _prep_one, concurrency=eff_conc)
    inline_preps = [_prep_one(p) for p in inline_leads]
    fetched_count = sum(1 for _, p in fetched_preps if p.fetched_page)

    filt_geo = supp_unchanged = 0
    immediate: list[VerifiedCandidate] = []
    ready_p2: list[tuple[int, PreparedLead]] = []
    for idx, prep in sorted((*fetched_preps, *inline_preps), key=lambda p: p[0]):
        if term := prep.terminal_candidate:
            if term.rejection_reason == "outside_target_geography":
                filt_geo += 1
            elif term.rejection_reason == "already_reported_unchanged":
                supp_unchanged += 1
            else:
                immediate.append(term)
        else:
            ready_p2.append((idx, prep))

    p2_outcomes = _map_bounded(ready_p2, lambda p: _safe_call(p[0], p[1], lambda: triage_client.triage_full_text(p[1].lead, p[1].posting_text, profile)), concurrency=eff_conc)
    pass2_calls = pass2_rejected = 0
    rejected_reasons: Counter[str] = Counter()
    ranked: list[tuple[tuple[int, int, float, int, float, int, int, str], TriagedLead]] = []
    for idx, prep, full, called, fb in p2_outcomes:
        pass2_calls += int(called)
        fallback_count += int(fb)
        if full is not None:
            reason, is_closed = _pass2_decision(full, profile)
            if reason is not None:
                pass2_rejected += 1
                rejected_reasons[reason] += 1
                if is_closed:
                    immediate.append(evidence_to_candidate(
                        prep.lead, posting_text=prep.posting_text, evidence=None, profile=profile,
                        evidence_verified=not prep.text_truncated, extra_alternate_urls=prep.extra_alternate_urls,
                        forced_open=False, structured_location=prep.structured_location,
                        structured_country=prep.structured_country, location_text=prep.location_parse_text, triage=full,
                    ))
                continue
            fit = full.profile_fit_score if full.profile_fit_score is not None else 3.0
            t_matched = int(full.track is not None and full.track != NO_TRACK_MATCH)
            t_conf = full.track_confidence or 0.0
        else:
            fit, t_matched, t_conf = 3.0, 0, 0.0
        country = prep.resolved_country or prep.lead.country or ""
        sort_key = (
            -int(country in primary_countries), -int(_normalize_employer(prep.lead.company) in priority_emps),
            -fit, -t_matched, -t_conf, -int(not fb), idx, canonicalize_url(prep.lead.url) or prep.lead.url,
        )
        ranked.append((sort_key, TriagedLead(lead=prep.lead, prepared=prep, triage=full, triage_fallback=fb)))

    ranked.sort(key=lambda x: x[0])
    return TriageResult(
        survivors=tuple(item[1] for item in ranked), immediate_candidates=tuple(immediate),
        pass1_calls=pass1_calls, pass1_rejected=pass1_rejected, pass1_truncated=pass1_truncated,
        fetched_count=fetched_count, pass2_calls=pass2_calls, pass2_rejected=pass2_rejected,
        pass2_rejected_by_reason=dict(sorted(rejected_reasons.items())), fallback_count=fallback_count,
        auth_failed=auth_abort.is_set(), jev_warning=jev_warning_box[0] if jev_warning_box else None,
        filtered_geography_count=filt_geo, suppressed_unchanged_count=supp_unchanged,
    )


__all__ = ["TriageResult", "TriagedLead", "effective_triage_threshold", "format_jev_triage_summary", "run_jev_triage"]
