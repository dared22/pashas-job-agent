"""Stage B LLM structured posting evidence extraction and verification."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from job_crawler.extraction.fetcher import (
    DEFAULT_MAX_PAGE_CHARS,
    DEFAULT_MAX_RESPONSE_BYTES,
    DNSResolver,
    detect_auth_wall,
    detect_closed_posting,
    fetch_posting_page,
    is_index_or_listing_page,
    is_likely_posting_page,
    is_same_posting_redirect,
)
from job_crawler.extraction.prefilter import (
    _TRANSIENT_REJECTION_REASONS,
    LedgerEntryState,
    PrefilterResult,
    canonicalize_url,
    compute_lead_content_hash,
    dedupe_alternate_urls,
    effective_extraction_limit,
    load_ledger_states,
    prefilter_leads_detailed,
)
from job_crawler.extraction.triage import (
    TriageResult,
    effective_triage_threshold,
    format_jev_triage_summary,
    run_jev_triage,
)
from job_crawler.models.job import VerifiedCandidate
from job_crawler.models.llm import FullTextTriageResult, LLMClient, PostingEvidence, TriageClient
from job_crawler.models.profile import CandidateProfile, _FrozenModel
from job_crawler.models.source import RawLead
from job_crawler.sources._utils import DEFAULT_HTTP_TIMEOUT, infer_country, try_normalize_country

DEFAULT_MAX_PROMPT_TEXT_CHARS = 16_000
_LOCATION_REGEXES = (
    re.compile(r"(?i)(?<!office\s)\b(?:job\s+location|work\s+location|role\s+location|position\s+location|place\s+of\s+work|location)\s*[:\-–]\s*([^\n.;|]{2,80})"),
    re.compile(r"(?i)\b(?:based\s+in|located\s+in)\s+([^\n.;|]{2,60})"),
    re.compile(r"(?i)\boffice\s+location\s*[:\-–]\s*([^\n.;|]{2,80})"),
)
_FOOTER_OFFICE_CLAUSE_RE = re.compile(
    r"(?i)\b(?:global\s+offices|our\s+offices|offices\s+(?:in|across)|headquartered\s+in|equal\s+opportunity)[^.\n]*\.?"
)

EVIDENCE_SYSTEM_PROMPT = """\
You are a strict, factual job-posting evidence extractor.
Your task is to read the full verified text of a single job posting and extract
structured evidence matching the PostingEvidence JSON schema.

CRITICAL ANTI-HALLUCINATION RULES:
1. Extract ONLY facts explicitly stated in the provided job posting text.
2. If a field is NOT explicitly stated in the posting text, you MUST return null
   for that field. NEVER guess, infer, estimate, assume, or invent missing values.
3. Do NOT fabricate salary/compensation, deadlines, years_required, phd_required,
   security_clearance, language_requirement, or work_authorization.
4. Set compensation and compensation_basis="employer_disclosed" ONLY if the employer
   explicitly discloses pay/salary in the posting text; otherwise return null for both.
5. Set lane ONLY to one of the configured track IDs listed in the user prompt if the
   posting clearly matches it; otherwise return null.
6. Set open=false if the posting states it is closed, filled, expired, or no longer
   accepting applications; open=true if it is an active posting; null if unclear.
7. Set skills to a list of concrete technical skills explicitly named in the posting
   text, or null if none are stated.
8. Set why to one concise factual sentence explaining fit based strictly on the
   posting text and candidate profile, or null if not clearly relevant.
9. Return strictly valid JSON matching the PostingEvidence schema.
"""


class ExtractionResult(_FrozenModel):
    prefilter: PrefilterResult
    triage: TriageResult | None = None
    candidates: tuple[VerifiedCandidate, ...] = ()
    llm_calls: int = 0
    verified_count: int = 0
    unverified_count: int = 0
    filtered_geography_count: int = 0
    suppressed_unchanged_count: int = 0


@dataclass(frozen=True)
class PreparedLead:
    lead: RawLead
    posting_text: str
    location_parse_text: str | None
    resolved_location: str
    resolved_country: str | None
    extra_alternate_urls: tuple[str, ...]
    structured_location: str | None
    structured_country: str | None
    text_truncated: bool
    user_prompt: str = ""
    terminal_candidate: VerifiedCandidate | None = None
    fetched_page: bool = False


def has_positive_evidence(evidence: PostingEvidence) -> bool:
    if evidence.open is False:
        return True
    if evidence.open is not True:
        return False
    vals = (
        evidence.seniority, evidence.lane, evidence.skills, evidence.why, evidence.deadline, evidence.rolling, evidence.phd_required,
        evidence.security_clearance, evidence.years_required, evidence.language_requirement, evidence.work_authorization, evidence.compensation,
    )
    return any(v is not None and (not isinstance(v, str) or v.strip()) and (not isinstance(v, tuple) or v) for v in vals)


def matches_target_geography(country: str | None, profile: CandidateProfile) -> bool:
    targets = set(profile.all_target_countries())
    if not targets:
        return True
    return country is not None and (country in targets or (country == "EU" and profile.geography.remote_ok))


def _build_evidence_prompt_with_completeness(
    lead: RawLead, posting_text: str, profile: CandidateProfile, *,
    max_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
    resolved_location: str | None = None, resolved_country: str | None = None,
) -> tuple[str, bool]:
    tracks = "\n".join(f"- {t.id} ({t.name}): {t.description or t.name}" for t in profile.tracks)
    truncated = max_text_chars > 0 and len(posting_text) > max_text_chars
    bounded = posting_text[:max_text_chars].rstrip() if truncated else posting_text
    prompt = (
        f"Candidate summary: {profile.candidate.summary or 'Not provided'}\n"
        f"Target seniority levels: {', '.join(profile.seniority_targets) or 'unspecified'}\n"
        f"Configured track IDs (choose ONLY from these or null):\n{tracks}\n\n"
        f"Posting metadata:\n- Title: {lead.title}\n- Company: {lead.company or 'Unknown'}\n"
        f"- Location: {resolved_location or lead.location or 'Unknown'}\n"
        f"- Country: {resolved_country or lead.country or 'Unknown'}\n- URL: {lead.url}\n"
        f"- Posted at: {lead.posted_at or 'Unknown'}\n- Deadline: {lead.deadline or 'Unknown'}\n\n"
        f"Full inspected posting text:\n---\n{bounded}\n---\n"
    )
    return prompt, truncated


def build_evidence_user_prompt(lead: RawLead, posting_text: str, profile: CandidateProfile, *, max_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS) -> str:
    return _build_evidence_prompt_with_completeness(lead, posting_text, profile, max_text_chars=max_text_chars)[0]


def _extract_posting_location_and_country(
    posting_text: str, *, structured_location: str | None = None,
    structured_country: str | None = None, preferred_countries: Sequence[str] = (),
) -> tuple[str | None, str | None]:
    if structured_country:
        if direct := (try_normalize_country(structured_country) or infer_country(structured_country, preferred_countries=preferred_countries)):
            return structured_location or structured_country, direct
    if structured_location and (from_schema := infer_country(structured_location, preferred_countries=preferred_countries)):
        return structured_location, from_schema
    if not posting_text:
        return structured_location, None
    for regex in _LOCATION_REGEXES:
        for match in regex.finditer(posting_text):
            if snippet := match.group(1).strip():
                multi = any(sep in snippet for sep in ";/|")
                if from_label := infer_country(snippet, preferred_countries=preferred_countries if multi else ()):
                    return snippet, from_label
    return structured_location, infer_country(_FOOTER_OFFICE_CLAUSE_RE.sub(" ", posting_text))


def extract_posting_country(
    posting_text: str, *, structured_location: str | None = None,
    structured_country: str | None = None, preferred_countries: Sequence[str] = (),
) -> str | None:
    return _extract_posting_location_and_country(
        posting_text, structured_location=structured_location, structured_country=structured_country, preferred_countries=preferred_countries,
    )[1]


def _resolve_verified_location_and_country(
    lead: RawLead, posting_text: str, profile: CandidateProfile, *,
    structured_location: str | None = None, structured_country: str | None = None,
) -> tuple[str, str | None]:
    pref = profile.all_target_countries()
    p_loc, p_ctry = _extract_posting_location_and_country(
        posting_text, structured_location=structured_location, structured_country=structured_country, preferred_countries=pref,
    )
    from_loc = infer_country(lead.location, preferred_countries=pref) if lead.location else None
    if lead.needs_page_fetch or lead.source_id.startswith("brave_search"):
        if p_ctry:
            return p_loc or lead.location, p_ctry
        if from_loc:
            return lead.location, from_loc
        return p_loc or lead.location, lead.country
    if lead.country:
        return lead.location or (p_loc or ""), lead.country
    if from_loc:
        return lead.location, from_loc
    return p_loc or lead.location, p_ctry


def _is_suppressed_after_fetch(
    lead: RawLead, posting_text: str, resolved_location: str, extra_alts: Sequence[str],
    ledger_states: Mapping[str, LedgerEntryState] | None, *, resolved_deadline: str | None = None,
) -> bool:
    if not ledger_states:
        return False
    canons = {c for raw in (lead.url, *lead.alternate_urls, *extra_alts) if (c := canonicalize_url(raw))}
    matched = [ledger_states[c] for c in canons if c in ledger_states]
    if not matched:
        return False
    if any(s.status == "pending_delivery" for s in matched):
        return True
    src_hash = compute_lead_content_hash(lead.model_copy(update={"description": posting_text}))
    v2_hash = compute_lead_content_hash(lead.model_copy(update={
        "description": posting_text, "location": resolved_location,
        "deadline": resolved_deadline if resolved_deadline is not None else lead.deadline,
    }))
    for s in matched:
        if s.status == "rejected":
            if s.rejection_reason and s.rejection_reason not in _TRANSIENT_REJECTION_REASONS and (
                (s.source_content_hash is not None and s.source_content_hash == src_hash)
                or (s.content_hash is not None and s.content_hash == v2_hash)
            ):
                return True
            continue
        if (
            (s.content_hash is None and s.source_content_hash is None)
            or (s.source_content_hash is not None and s.source_content_hash == src_hash)
            or (s.content_hash is not None and s.content_hash == v2_hash)
        ):
            return True
    return False


def _prob_to_bool(prob: float | None, threshold: float) -> bool | None:
    if prob is None:
        return None
    return True if prob >= threshold else (False if prob <= 1.0 - threshold else None)


def evidence_to_candidate(
    lead: RawLead, posting_text: str, evidence: PostingEvidence | None, profile: CandidateProfile, *,
    evidence_verified: bool, extra_alternate_urls: Sequence[str] = (), forced_open: bool | None = None,
    rejection_reason: str | None = None, structured_location: str | None = None, structured_country: str | None = None,
    location_text: str | None = None, triage: FullTextTriageResult | None = None,
) -> VerifiedCandidate:
    cleaned = posting_text.strip()
    th = effective_triage_threshold(profile, detected_non_english=triage.detected_non_english) if triage else profile.jev.reject_threshold
    valid_tracks = set(profile.track_map())

    lane: str | None = None
    if evidence and evidence.lane is not None:
        if (cand := evidence.lane.strip().lower()) in valid_tracks:
            lane = cand
    elif triage and triage.track in valid_tracks and triage.track_confidence is not None and triage.track_confidence >= th:
        lane = triage.track

    seniority = evidence.seniority if evidence else None
    if seniority is None and triage and triage.seniority not in (None, "unclear") and triage.seniority_confidence is not None and triage.seniority_confidence >= th:
        seniority = "senior" if triage.seniority == "senior_plus" else triage.seniority

    res_loc, res_ctry = _resolve_verified_location_and_country(
        lead, location_text if location_text is not None else cleaned, profile,
        structured_location=structured_location, structured_country=structured_country,
    )
    t_bool = lambda attr: _prob_to_bool(getattr(triage, attr), th) if triage else None
    rolling = evidence.rolling if (evidence and evidence.rolling is not None) else (lead.rolling if lead.rolling is not None else t_bool("is_rolling_prob"))
    phd = evidence.phd_required if (evidence and evidence.phd_required is not None) else t_bool("phd_required_prob")
    clearance = evidence.security_clearance if (evidence and evidence.security_clearance is not None) else t_bool("security_clearance_prob")
    comp = evidence.compensation if evidence else None
    comp_basis = evidence.compensation_basis if evidence else None

    return VerifiedCandidate(
        title=lead.title, company=lead.company, location=res_loc, country=res_ctry or "EU",
        url=lead.url, alternate_urls=dedupe_alternate_urls(lead.url, (*lead.alternate_urls, *extra_alternate_urls)),
        source=lead.source_id, description=cleaned, skills=evidence.skills if evidence else None,
        lane=lane, seniority=seniority, posted_at=lead.posted_at,
        deadline=evidence.deadline if (evidence and evidence.deadline is not None) else lead.deadline,
        rolling=rolling, open=forced_open if forced_open is not None else (evidence.open if evidence else None),
        phd_required=phd, security_clearance=clearance,
        years_required=evidence.years_required if evidence else None,
        language_requirement=evidence.language_requirement if evidence else None,
        work_authorization=evidence.work_authorization if evidence else None,
        why=evidence.why if evidence else None, compensation=comp, compensation_basis=comp_basis,
        compensation_source_url=lead.url if (comp and comp_basis == "employer_disclosed" and lead.url.startswith("https://")) else None,
        evidence_verified=bool(evidence_verified and cleaned),
        pure_frontend=t_bool("pure_frontend_prob"), nontechnical_pm=t_bool("nontechnical_pm_prob"),
        jev_fit_score=triage.profile_fit_score if triage else None,
        jev_exceeds_max_years=t_bool("exceeds_max_years_prob"),
        jev_triage_summary=(format_jev_triage_summary(triage) or None) if triage else None,
        rejection_reason=rejection_reason,
        source_content_hash=compute_lead_content_hash(lead.model_copy(update={"description": cleaned or lead.description})),
    )


def prepare_lead_for_extraction(
    lead: RawLead, profile: CandidateProfile, *, http_client: httpx.Client | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT, max_page_chars: int = DEFAULT_MAX_PAGE_CHARS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES, max_prompt_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
    dns_resolver: DNSResolver | None = None, ledger_states: Mapping[str, LedgerEntryState] | None = None,
) -> PreparedLead:
    extra_alts: list[str] = []
    text_truncated, s_loc, s_ctry, loc_text, fetched_page = False, None, None, None, False

    def _reject(*, text: str = "", verified: bool = False, forced_open: bool | None = None,
                reason: str | None = None, loc: str = "", ctry: str | None = None, use_loc_text: bool = False) -> PreparedLead:
        cand = evidence_to_candidate(
            lead, posting_text=text, evidence=None, profile=profile, evidence_verified=verified,
            extra_alternate_urls=extra_alts, forced_open=forced_open, rejection_reason=reason,
            structured_location=s_loc, structured_country=s_ctry, location_text=loc_text if use_loc_text else None,
        )
        return PreparedLead(
            lead=lead, posting_text=text, location_parse_text=loc_text, resolved_location=loc,
            resolved_country=ctry, extra_alternate_urls=tuple(extra_alts), structured_location=s_loc,
            structured_country=s_ctry, text_truncated=text_truncated, terminal_candidate=cand, fetched_page=fetched_page,
        )

    if lead.needs_page_fetch:
        fetched_page = True
        page = fetch_posting_page(lead.url, client=http_client, timeout=timeout, max_chars=max_page_chars, max_bytes=max_response_bytes, dns_resolver=dns_resolver)
        s_loc, s_ctry = page.structured_location, page.structured_country
        if not page.ok or not page.text.strip():
            return _reject(forced_open=False if page.is_closed else None)
        posting_text, loc_text, text_truncated = page.text, page.main_block_text, page.truncated
        if page.is_auth_wall or is_index_or_listing_page(main_text=page.main_text or posting_text, initial_url=lead.url, final_url=page.final_url, job_posting_count=page.job_posting_count):
            return _reject()
        if not is_same_posting_redirect(lead.url, page.final_url, structured_url=page.structured_url):
            return _reject(forced_open=False if page.is_closed else None)
        if page.is_closed:
            if page.final_url and canonicalize_url(page.final_url) != canonicalize_url(lead.url):
                extra_alts.append(page.final_url)
            return _reject(text=posting_text, verified=not text_truncated, forced_open=False, use_loc_text=True)
        if not is_likely_posting_page(
            posting_text, lead_title=lead.title, lead_company=lead.company, initial_url=lead.url, final_url=page.final_url,
            has_job_posting_schema=page.has_job_posting_schema, job_posting_count=page.job_posting_count,
            structured_title=page.structured_title, structured_url=page.structured_url, main_text=page.main_text or posting_text,
        ):
            return _reject()
        if page.final_url and canonicalize_url(page.final_url) != canonicalize_url(lead.url):
            extra_alts.append(page.final_url)
        res_loc, res_ctry = _resolve_verified_location_and_country(lead, loc_text, profile, structured_location=s_loc, structured_country=s_ctry)
        if not text_truncated and _is_suppressed_after_fetch(lead, posting_text, res_loc, extra_alts, ledger_states):
            return _reject(text=posting_text, reason="already_reported_unchanged", loc=res_loc, ctry=res_ctry, use_loc_text=True)
    else:
        posting_text = loc_text = (lead.description or "").strip()
        if not posting_text or detect_auth_wall(posting_text) is not None:
            return _reject()
        if detect_closed_posting(posting_text) is not None:
            return _reject(text=posting_text, verified=True, forced_open=False)
        res_loc, res_ctry = _resolve_verified_location_and_country(lead, loc_text, profile)

    if not matches_target_geography(res_ctry, profile):
        return _reject(text=posting_text, reason="outside_target_geography", loc=res_loc, ctry=res_ctry, use_loc_text=True)
    user_prompt, prompt_trunc = _build_evidence_prompt_with_completeness(
        lead, posting_text, profile, max_text_chars=max_prompt_text_chars, resolved_location=res_loc, resolved_country=res_ctry,
    )
    if text_truncated or prompt_trunc:
        return _reject(text=posting_text, loc=res_loc, ctry=res_ctry, use_loc_text=True)
    return PreparedLead(
        lead=lead, posting_text=posting_text, location_parse_text=loc_text, resolved_location=res_loc,
        resolved_country=res_ctry, extra_alternate_urls=tuple(extra_alts), structured_location=s_loc,
        structured_country=s_ctry, text_truncated=text_truncated, user_prompt=user_prompt, fetched_page=fetched_page,
    )


def extract_lead_evidence(
    lead: RawLead, profile: CandidateProfile, llm_client: LLMClient, *,
    http_client: httpx.Client | None = None, timeout: float = DEFAULT_HTTP_TIMEOUT,
    max_page_chars: int = DEFAULT_MAX_PAGE_CHARS, max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_prompt_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS, dns_resolver: DNSResolver | None = None,
    ledger_states: Mapping[str, LedgerEntryState] | None = None, prepared: PreparedLead | None = None,
    triage: FullTextTriageResult | None = None,
) -> tuple[VerifiedCandidate, bool]:
    prep = prepared if prepared is not None else prepare_lead_for_extraction(
        lead, profile, http_client=http_client, timeout=timeout, max_page_chars=max_page_chars,
        max_response_bytes=max_response_bytes, max_prompt_text_chars=max_prompt_text_chars,
        dns_resolver=dns_resolver, ledger_states=ledger_states,
    )
    if prep.terminal_candidate is not None:
        return prep.terminal_candidate, False

    def _build(ev: PostingEvidence | None, verified: bool) -> VerifiedCandidate:
        return evidence_to_candidate(
            prep.lead, posting_text=prep.posting_text, evidence=ev, profile=profile, evidence_verified=verified,
            extra_alternate_urls=prep.extra_alternate_urls, structured_location=prep.structured_location,
            structured_country=prep.structured_country, location_text=prep.location_parse_text, triage=triage,
        )

    try:
        evidence = llm_client.complete_json(EVIDENCE_SYSTEM_PROMPT, prep.user_prompt, PostingEvidence)
        if not isinstance(evidence, PostingEvidence):
            raise TypeError(f"Expected PostingEvidence, got {type(evidence).__name__}")
    except Exception:
        return _build(None, False), True

    cand = _build(evidence, has_positive_evidence(evidence))
    if not prep.text_truncated and evidence.deadline is not None and _is_suppressed_after_fetch(
        prep.lead, prep.posting_text, cand.location, prep.extra_alternate_urls, ledger_states, resolved_deadline=cand.deadline,
    ):
        return cand.model_copy(update={"evidence_verified": False, "rejection_reason": "already_reported_unchanged"}), True
    return cand, True


def _run_stage_b_loop(
    inputs: Sequence[tuple[RawLead, PreparedLead | None, FullTextTriageResult | None]],
    profile: CandidateProfile, llm_client: LLMClient, budget: int, fetch_kw: dict[str, Any],
) -> tuple[list[VerifiedCandidate], int, int, int]:
    cands: list[VerifiedCandidate] = []
    calls = filt_geo = supp_unch = 0
    for lead, prep, triage_info in inputs:
        if calls >= budget:
            break
        cand, used = extract_lead_evidence(lead, profile, llm_client, prepared=prep, triage=triage_info, **fetch_kw)
        calls += int(used)
        if cand.rejection_reason == "outside_target_geography":
            filt_geo += 1
        elif cand.rejection_reason == "already_reported_unchanged":
            supp_unch += 1
        else:
            cands.append(cand)
    return cands, calls, filt_geo, supp_unch


def extract_verified_candidates(
    leads: Sequence[RawLead], profile: CandidateProfile, llm_client: LLMClient, *,
    http_client: httpx.Client | None = None, timeout: float = DEFAULT_HTTP_TIMEOUT,
    max_extractions: int | None = None, max_page_chars: int = DEFAULT_MAX_PAGE_CHARS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES, max_prompt_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
    dns_resolver: DNSResolver | None = None, ledger_states: Mapping[str, LedgerEntryState] | None = None,
) -> list[VerifiedCandidate]:
    fetch_kw: dict[str, Any] = dict(
        http_client=http_client, timeout=timeout, max_page_chars=max_page_chars,
        max_response_bytes=max_response_bytes, max_prompt_text_chars=max_prompt_text_chars,
        dns_resolver=dns_resolver, ledger_states=ledger_states,
    )
    return _run_stage_b_loop([(l, None, None) for l in leads], profile, llm_client, effective_extraction_limit(profile, max_extractions), fetch_kw)[0]


def run_extraction_pipeline(
    leads: Sequence[RawLead], profile: CandidateProfile, llm_client: LLMClient, *,
    ledger_path: Path | None = None, ledger: Mapping[str, Any] | None = None, legacy_seen_path: Path | None = None,
    suppressed_urls: set[str] | frozenset[str] | None = None, http_client: httpx.Client | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT, max_extractions: int | None = None,
    max_page_chars: int = DEFAULT_MAX_PAGE_CHARS, max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_prompt_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS, dns_resolver: DNSResolver | None = None,
    triage_client: TriageClient | None = None, broad_recall: bool | None = None, max_triage_leads: int | None = None,
    now: datetime | None = None,
) -> ExtractionResult:
    budget = effective_extraction_limit(profile, max_extractions)
    triage_cap = (0 if budget == 0 else max(0, int(profile.jev.max_triage_leads if max_triage_leads is None else max_triage_leads))) if triage_client is not None else None
    prefilter = prefilter_leads_detailed(
        leads, profile, ledger_path=ledger_path, ledger=ledger, legacy_seen_path=legacy_seen_path,
        suppressed_urls=suppressed_urls, max_extractions=budget,
        broad_recall=profile.jev.broad_recall if broad_recall is None else broad_recall, shortlist_limit=triage_cap,
        now=now,
    )
    ledger_states = load_ledger_states(ledger_path=ledger_path, ledger=ledger, legacy_seen_path=legacy_seen_path, include_rejected=True) if any((ledger_path, ledger is not None, legacy_seen_path)) else {}
    fetch_kw: dict[str, Any] = dict(
        http_client=http_client, timeout=timeout, max_page_chars=max_page_chars,
        max_response_bytes=max_response_bytes, max_prompt_text_chars=max_prompt_text_chars,
        dns_resolver=dns_resolver, ledger_states=ledger_states,
    )

    cands: list[VerifiedCandidate] = []
    filt_geo = supp_unch = 0
    triage_res: TriageResult | None = None
    stage_b_inputs: list[tuple[RawLead, PreparedLead | None, FullTextTriageResult | None]] = []
    if triage_client is not None and budget > 0 and prefilter.shortlist:
        triage_res = run_jev_triage(prefilter.shortlist, profile, triage_client, **fetch_kw)
        filt_geo += triage_res.filtered_geography_count
        supp_unch += triage_res.suppressed_unchanged_count
        cands.extend(triage_res.immediate_candidates)
        for tr in triage_res.survivors:
            assert isinstance(tr.prepared, PreparedLead)
            stage_b_inputs.append((tr.lead, tr.prepared, tr.triage))
    elif triage_client is None:
        stage_b_inputs = [(l, None, None) for l in prefilter.shortlist]

    b_cands, llm_calls, b_geo, b_supp = _run_stage_b_loop(stage_b_inputs, profile, llm_client, budget, fetch_kw)
    cands.extend(b_cands)
    verified = sum(1 for c in cands if c.evidence_verified)
    return ExtractionResult(
        prefilter=prefilter, triage=triage_res, candidates=tuple(cands), llm_calls=llm_calls,
        verified_count=verified, unverified_count=len(cands) - verified,
        filtered_geography_count=filt_geo + b_geo, suppressed_unchanged_count=supp_unch + b_supp,
    )
