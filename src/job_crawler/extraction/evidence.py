"""Stage B LLM structured posting evidence extraction and verification."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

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
    LedgerEntryState,
    PrefilterResult,
    canonicalize_url,
    compute_lead_content_hash,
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
from job_crawler.models.llm import (
    FullTextTriageResult,
    LLMClient,
    PostingEvidence,
    TriageClient,
)
from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import RawLead
from job_crawler.sources._utils import (
    DEFAULT_HTTP_TIMEOUT,
    infer_country,
    try_normalize_country,
)

DEFAULT_MAX_PROMPT_TEXT_CHARS = 16_000

_EXPLICIT_ROLE_LOCATION_RE = re.compile(
    r"(?i)(?<!office\s)\b(?:job\s+location|work\s+location|role\s+location|position\s+location|place\s+of\s+work|location)\s*[:\-–]\s*([^\n.;|]{2,80})"
)

_PROSE_LOCATION_RE = re.compile(
    r"(?i)\b(?:based\s+in|located\s+in)\s+([^\n.;|]{2,60})"
)

_OFFICE_LOCATION_RE = re.compile(
    r"(?i)\boffice\s+location\s*[:\-–]\s*([^\n.;|]{2,80})"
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


class ExtractionResult(BaseModel):
    """Combined outcome of Stage A pre-filtering, optional Stage A.5 triage, and Stage B."""

    model_config = ConfigDict(frozen=True)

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
    """Deterministic pre-LLM preparation result shared by Stage A.5 triage and Stage B."""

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
    """Return True only when PostingEvidence carries substantive verified posting facts."""
    if evidence.open is False:
        return True
    if evidence.open is not True:
        return False

    substantive_values = (
        evidence.seniority,
        evidence.lane,
        evidence.skills,
        evidence.why,
        evidence.deadline,
        evidence.rolling,
        evidence.phd_required,
        evidence.security_clearance,
        evidence.years_required,
        evidence.language_requirement,
        evidence.work_authorization,
        evidence.compensation,
    )
    for value in substantive_values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, tuple) and not value:
            continue
        return True
    return False


def matches_target_geography(
    country: str | None,
    profile: CandidateProfile,
) -> bool:
    """Return True if resolved country satisfies the profile's target geography."""
    target_countries = set(profile.all_target_countries())
    if not target_countries:
        return True
    if country is None:
        return False
    if country in target_countries:
        return True
    if country == "EU" and profile.geography.remote_ok:
        return True
    return False


def build_evidence_user_prompt(
    lead: RawLead,
    posting_text: str,
    profile: CandidateProfile,
    *,
    max_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
) -> str:
    """Build the user prompt for structured PostingEvidence extraction."""
    prompt, _ = _build_evidence_prompt_with_completeness(
        lead,
        posting_text,
        profile,
        max_text_chars=max_text_chars,
    )
    return prompt


def _build_evidence_prompt_with_completeness(
    lead: RawLead,
    posting_text: str,
    profile: CandidateProfile,
    *,
    max_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
    resolved_location: str | None = None,
    resolved_country: str | None = None,
) -> tuple[str, bool]:
    """Return (user_prompt, was_truncated)."""
    tracks_lines = "\n".join(
        f"- {track.id} ({track.name}): {track.description or track.name}"
        for track in profile.tracks
    )
    truncated = max_text_chars > 0 and len(posting_text) > max_text_chars
    bounded_text = posting_text[:max_text_chars].rstrip() if truncated else posting_text
    seniority_targets = ", ".join(profile.seniority_targets) or "unspecified"
    candidate_summary = profile.candidate.summary or "Not provided"
    display_location = resolved_location or lead.location or "Unknown"
    display_country = resolved_country or lead.country or "Unknown"

    prompt = (
        f"Candidate summary: {candidate_summary}\n"
        f"Target seniority levels: {seniority_targets}\n"
        f"Configured track IDs (choose ONLY from these or null):\n{tracks_lines}\n\n"
        f"Posting metadata:\n"
        f"- Title: {lead.title}\n"
        f"- Company: {lead.company or 'Unknown'}\n"
        f"- Location: {display_location}\n"
        f"- Country: {display_country}\n"
        f"- URL: {lead.url}\n"
        f"- Posted at: {lead.posted_at or 'Unknown'}\n"
        f"- Deadline: {lead.deadline or 'Unknown'}\n\n"
        f"Full inspected posting text:\n"
        f"---\n{bounded_text}\n---\n"
    )
    return prompt, truncated


def _extract_posting_location_and_country(
    posting_text: str,
    *,
    structured_location: str | None = None,
    structured_country: str | None = None,
    preferred_countries: Sequence[str] = (),
) -> tuple[str | None, str | None]:
    """Return (resolved_location_text, resolved_country) prioritizing structured/role labels."""
    if structured_country:
        direct = try_normalize_country(structured_country) or infer_country(
            structured_country,
            default_country=None,
            preferred_countries=preferred_countries,
        )
        if direct:
            return structured_location or structured_country, direct

    if structured_location:
        from_schema = infer_country(
            structured_location,
            default_country=None,
            preferred_countries=preferred_countries,
        )
        if from_schema:
            return structured_location, from_schema

    if not posting_text:
        return structured_location, None

    # Priority: explicit role location labels ("Job location:", "Location:") >
    # prose ("based in ...") > generic "Office location:" boilerplate.
    for regex in (_EXPLICIT_ROLE_LOCATION_RE, _PROSE_LOCATION_RE, _OFFICE_LOCATION_RE):
        for match in regex.finditer(posting_text):
            snippet = match.group(1).strip()
            if not snippet:
                continue
            multi_office = any(sep in snippet for sep in (";", "/", "|"))
            from_label = infer_country(
                snippet,
                default_country=None,
                preferred_countries=preferred_countries if multi_office else (),
            )
            if from_label:
                return snippet, from_label

    cleaned_body = _FOOTER_OFFICE_CLAUSE_RE.sub(" ", posting_text)
    from_body = infer_country(
        cleaned_body,
        default_country=None,
        preferred_countries=(),
    )
    return structured_location, from_body


def extract_posting_country(
    posting_text: str,
    *,
    structured_location: str | None = None,
    structured_country: str | None = None,
    preferred_countries: Sequence[str] = (),
) -> str | None:
    """Resolve role country prioritizing structured/labeled role location over body/footer."""
    _, country = _extract_posting_location_and_country(
        posting_text,
        structured_location=structured_location,
        structured_country=structured_country,
        preferred_countries=preferred_countries,
    )
    return country


def _is_discovery_hint_lead(lead: RawLead) -> bool:
    """Return True when lead.country came from unverified discovery text rather than ATS fields."""
    if lead.needs_page_fetch:
        return True
    return lead.source_id.startswith("brave_search")


def _resolve_verified_location_and_country(
    lead: RawLead,
    posting_text: str,
    profile: CandidateProfile,
    *,
    structured_location: str | None = None,
    structured_country: str | None = None,
) -> tuple[str, str | None]:
    preferred = profile.all_target_countries()
    posting_loc, posting_country = _extract_posting_location_and_country(
        posting_text,
        structured_location=structured_location,
        structured_country=structured_country,
        preferred_countries=preferred,
    )

    if _is_discovery_hint_lead(lead):
        if posting_country:
            return posting_loc or lead.location, posting_country
        if lead.location:
            from_loc = infer_country(
                lead.location,
                default_country=None,
                preferred_countries=preferred,
            )
            if from_loc:
                return lead.location, from_loc
        return posting_loc or lead.location, lead.country

    if lead.country:
        return lead.location or (posting_loc or ""), lead.country
    if lead.location:
        from_loc = infer_country(
            lead.location,
            default_country=None,
            preferred_countries=preferred,
        )
        if from_loc:
            return lead.location, from_loc
    return posting_loc or lead.location, posting_country


def _is_suppressed_after_fetch(
    lead: RawLead,
    posting_text: str,
    resolved_location: str,
    extra_alternate_urls: Sequence[str],
    ledger_states: Mapping[str, LedgerEntryState] | None,
    *,
    resolved_deadline: str | None = None,
) -> bool:
    if not ledger_states:
        return False

    canons: set[str] = set()
    for raw in (lead.url, *lead.alternate_urls, *extra_alternate_urls):
        canon = canonicalize_url(raw)
        if canon:
            canons.add(canon)

    matched = [ledger_states[c] for c in canons if c in ledger_states]
    if not matched:
        return False

    if any(state.status == "pending_delivery" for state in matched):
        return True

    source_hash = compute_lead_content_hash(
        lead.model_copy(update={"description": posting_text})
    )
    final_deadline = resolved_deadline if resolved_deadline is not None else lead.deadline
    resolved_v2_hash = compute_lead_content_hash(
        lead.model_copy(
            update={
                "description": posting_text,
                "location": resolved_location,
                "deadline": final_deadline,
            }
        )
    )
    for state in matched:
        if state.content_hash is None and state.source_content_hash is None:
            return True
        if state.source_content_hash is not None and state.source_content_hash == source_hash:
            return True
        if state.content_hash is not None and state.content_hash == resolved_v2_hash:
            return True
    return False


def _prob_to_decisive_bool(prob: float | None, threshold: float) -> bool | None:
    if prob is None:
        return None
    if prob >= threshold:
        return True
    if prob <= (1.0 - threshold):
        return False
    return None


def evidence_to_candidate(
    lead: RawLead,
    posting_text: str,
    evidence: PostingEvidence | None,
    profile: CandidateProfile,
    *,
    evidence_verified: bool,
    extra_alternate_urls: Sequence[str] = (),
    forced_open: bool | None = None,
    rejection_reason: str | None = None,
    structured_location: str | None = None,
    structured_country: str | None = None,
    location_text: str | None = None,
    triage: FullTextTriageResult | None = None,
) -> VerifiedCandidate:
    """Convert a RawLead + optional PostingEvidence + optional Jev triage into a VerifiedCandidate."""
    cleaned_text = posting_text.strip()
    verified = bool(evidence_verified and cleaned_text)

    triage_thresh = (
        effective_triage_threshold(
            profile,
            detected_non_english=triage.detected_non_english,
        )
        if triage is not None
        else profile.jev.reject_threshold
    )

    valid_tracks = set(profile.track_map())
    lane: str | None = None
    if evidence is not None and evidence.lane is not None:
        candidate_lane = evidence.lane.strip().lower()
        if candidate_lane in valid_tracks:
            lane = candidate_lane
    elif (
        triage is not None
        and triage.track is not None
        and triage.track in valid_tracks
        and triage.track_confidence is not None
        and triage.track_confidence >= triage_thresh
    ):
        lane = triage.track

    seniority: str | None = evidence.seniority if evidence is not None else None
    if (
        seniority is None
        and triage is not None
        and triage.seniority not in (None, "unclear")
        and triage.seniority_confidence is not None
        and triage.seniority_confidence >= triage_thresh
    ):
        seniority = "senior" if triage.seniority == "senior_plus" else triage.seniority

    resolved_location, resolved_country = _resolve_verified_location_and_country(
        lead,
        location_text if location_text is not None else cleaned_text,
        profile,
        structured_location=structured_location,
        structured_country=structured_country,
    )
    country = resolved_country or "EU"

    primary_canon = canonicalize_url(lead.url)
    seen_canons: set[str] = {primary_canon} if primary_canon else set()
    alt_urls: list[str] = []
    for raw in (*lead.alternate_urls, *extra_alternate_urls):
        canon = canonicalize_url(raw)
        if canon and canon not in seen_canons:
            seen_canons.add(canon)
            alt_urls.append(raw)

    if forced_open is not None:
        open_value: bool | None = forced_open
    elif evidence is not None:
        open_value = evidence.open
    else:
        open_value = None

    deadline = (
        evidence.deadline
        if evidence is not None and evidence.deadline is not None
        else lead.deadline
    )
    if evidence is not None and evidence.rolling is not None:
        rolling: bool | None = evidence.rolling
    elif lead.rolling is not None:
        rolling = lead.rolling
    elif triage is not None:
        rolling = _prob_to_decisive_bool(triage.is_rolling_prob, triage_thresh)
    else:
        rolling = None

    phd_required = evidence.phd_required if evidence is not None else None
    if phd_required is None and triage is not None:
        phd_required = _prob_to_decisive_bool(triage.phd_required_prob, triage_thresh)

    security_clearance = evidence.security_clearance if evidence is not None else None
    if security_clearance is None and triage is not None:
        security_clearance = _prob_to_decisive_bool(
            triage.security_clearance_prob, triage_thresh
        )

    pure_frontend = (
        _prob_to_decisive_bool(triage.pure_frontend_prob, triage_thresh)
        if triage is not None
        else None
    )
    nontechnical_pm = (
        _prob_to_decisive_bool(triage.nontechnical_pm_prob, triage_thresh)
        if triage is not None
        else None
    )
    jev_exceeds_max_years = (
        _prob_to_decisive_bool(triage.exceeds_max_years_prob, triage_thresh)
        if triage is not None
        else None
    )
    jev_fit_score = triage.profile_fit_score if triage is not None else None
    jev_triage_summary = (
        format_jev_triage_summary(triage) or None if triage is not None else None
    )

    compensation = evidence.compensation if evidence is not None else None
    compensation_basis = evidence.compensation_basis if evidence is not None else None
    compensation_source_url = (
        lead.url
        if (
            compensation
            and compensation_basis == "employer_disclosed"
            and lead.url.startswith("https://")
        )
        else None
    )

    source_hash = compute_lead_content_hash(
        lead.model_copy(update={"description": cleaned_text or lead.description})
    )

    return VerifiedCandidate(
        title=lead.title,
        company=lead.company,
        location=resolved_location,
        country=country,
        url=lead.url,
        alternate_urls=tuple(alt_urls),
        source=lead.source_id,
        description=cleaned_text,
        skills=evidence.skills if evidence is not None else None,
        lane=lane,
        seniority=seniority,
        posted_at=lead.posted_at,
        deadline=deadline,
        rolling=rolling,
        open=open_value,
        phd_required=phd_required,
        security_clearance=security_clearance,
        years_required=evidence.years_required if evidence is not None else None,
        language_requirement=evidence.language_requirement if evidence is not None else None,
        work_authorization=evidence.work_authorization if evidence is not None else None,
        why=evidence.why if evidence is not None else None,
        compensation=compensation,
        compensation_basis=compensation_basis,
        compensation_source_url=compensation_source_url,
        evidence_verified=verified,
        pure_frontend=pure_frontend,
        nontechnical_pm=nontechnical_pm,
        jev_fit_score=jev_fit_score,
        jev_exceeds_max_years=jev_exceeds_max_years,
        jev_triage_summary=jev_triage_summary,
        rejection_reason=rejection_reason,
        source_content_hash=source_hash,
    )


def prepare_lead_for_extraction(
    lead: RawLead,
    profile: CandidateProfile,
    *,
    http_client: httpx.Client | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    max_page_chars: int = DEFAULT_MAX_PAGE_CHARS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_prompt_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
    dns_resolver: DNSResolver | None = None,
    ledger_states: Mapping[str, LedgerEntryState] | None = None,
) -> PreparedLead:
    """Fetch (if needed) and run all deterministic pre-LLM verification checks for one lead."""
    extra_alts: list[str] = []
    text_truncated = False
    structured_location: str | None = None
    structured_country: str | None = None
    location_parse_text: str | None = None
    fetched_page = False

    def _terminal(candidate: VerifiedCandidate, *, text: str = "", loc: str = "", ctry: str | None = None) -> PreparedLead:
        return PreparedLead(
            lead=lead,
            posting_text=text,
            location_parse_text=location_parse_text,
            resolved_location=loc,
            resolved_country=ctry,
            extra_alternate_urls=tuple(extra_alts),
            structured_location=structured_location,
            structured_country=structured_country,
            text_truncated=text_truncated,
            terminal_candidate=candidate,
            fetched_page=fetched_page,
        )

    if lead.needs_page_fetch:
        fetched_page = True
        page = fetch_posting_page(
            lead.url,
            client=http_client,
            timeout=timeout,
            max_chars=max_page_chars,
            max_bytes=max_response_bytes,
            dns_resolver=dns_resolver,
        )
        structured_location = page.structured_location
        structured_country = page.structured_country
        if not page.ok or not page.text.strip():
            return _terminal(
                evidence_to_candidate(
                    lead,
                    posting_text="",
                    evidence=None,
                    profile=profile,
                    evidence_verified=False,
                    forced_open=False if page.is_closed else None,
                    structured_location=structured_location,
                    structured_country=structured_country,
                )
            )
        posting_text = page.text
        location_parse_text = page.main_block_text
        text_truncated = page.truncated

        if page.is_auth_wall:
            return _terminal(
                evidence_to_candidate(
                    lead,
                    posting_text="",
                    evidence=None,
                    profile=profile,
                    evidence_verified=False,
                    structured_location=structured_location,
                    structured_country=structured_country,
                )
            )

        is_index = is_index_or_listing_page(
            main_text=page.main_text or posting_text,
            initial_url=lead.url,
            final_url=page.final_url,
            job_posting_count=page.job_posting_count,
        )
        if is_index:
            return _terminal(
                evidence_to_candidate(
                    lead,
                    posting_text="",
                    evidence=None,
                    profile=profile,
                    evidence_verified=False,
                    structured_location=structured_location,
                    structured_country=structured_country,
                )
            )

        same_redirect = is_same_posting_redirect(
            lead.url,
            page.final_url,
            structured_url=page.structured_url,
        )
        if not same_redirect:
            return _terminal(
                evidence_to_candidate(
                    lead,
                    posting_text="",
                    evidence=None,
                    profile=profile,
                    evidence_verified=False,
                    forced_open=False if page.is_closed else None,
                    structured_location=structured_location,
                    structured_country=structured_country,
                )
            )

        if page.is_closed:
            if (
                page.final_url
                and canonicalize_url(page.final_url) != canonicalize_url(lead.url)
            ):
                extra_alts.append(page.final_url)
            return _terminal(
                evidence_to_candidate(
                    lead,
                    posting_text=posting_text,
                    evidence=None,
                    profile=profile,
                    evidence_verified=not text_truncated,
                    extra_alternate_urls=extra_alts,
                    forced_open=False,
                    structured_location=structured_location,
                    structured_country=structured_country,
                    location_text=location_parse_text,
                ),
                text=posting_text,
            )

        if not is_likely_posting_page(
            posting_text,
            lead_title=lead.title,
            lead_company=lead.company,
            initial_url=lead.url,
            final_url=page.final_url,
            has_job_posting_schema=page.has_job_posting_schema,
            job_posting_count=page.job_posting_count,
            structured_title=page.structured_title,
            structured_url=page.structured_url,
            main_text=page.main_text or posting_text,
        ):
            return _terminal(
                evidence_to_candidate(
                    lead,
                    posting_text="",
                    evidence=None,
                    profile=profile,
                    evidence_verified=False,
                    structured_location=structured_location,
                    structured_country=structured_country,
                )
            )

        # Record redirect destination as an alias ONLY after verifying same posting identity.
        if (
            page.final_url
            and canonicalize_url(page.final_url) != canonicalize_url(lead.url)
        ):
            extra_alts.append(page.final_url)

        resolved_location, resolved_country = _resolve_verified_location_and_country(
            lead,
            location_parse_text,
            profile,
            structured_location=structured_location,
            structured_country=structured_country,
        )

        # Stage B hash check for reported leads whose Stage A suppression was deferred.
        if not text_truncated and _is_suppressed_after_fetch(
            lead,
            posting_text,
            resolved_location,
            extra_alts,
            ledger_states,
        ):
            return _terminal(
                evidence_to_candidate(
                    lead,
                    posting_text=posting_text,
                    evidence=None,
                    profile=profile,
                    evidence_verified=False,
                    extra_alternate_urls=extra_alts,
                    rejection_reason="already_reported_unchanged",
                    structured_location=structured_location,
                    structured_country=structured_country,
                    location_text=location_parse_text,
                ),
                text=posting_text,
                loc=resolved_location,
                ctry=resolved_country,
            )
    else:
        posting_text = (lead.description or "").strip()
        location_parse_text = posting_text
        if not posting_text or detect_auth_wall(posting_text) is not None:
            return _terminal(
                evidence_to_candidate(
                    lead,
                    posting_text="",
                    evidence=None,
                    profile=profile,
                    evidence_verified=False,
                )
            )
        if detect_closed_posting(posting_text) is not None:
            return _terminal(
                evidence_to_candidate(
                    lead,
                    posting_text=posting_text,
                    evidence=None,
                    profile=profile,
                    evidence_verified=True,
                    forced_open=False,
                ),
                text=posting_text,
            )
        resolved_location, resolved_country = _resolve_verified_location_and_country(
            lead,
            location_parse_text,
            profile,
            structured_location=structured_location,
            structured_country=structured_country,
        )

    if not matches_target_geography(resolved_country, profile):
        return _terminal(
            evidence_to_candidate(
                lead,
                posting_text=posting_text,
                evidence=None,
                profile=profile,
                evidence_verified=False,
                extra_alternate_urls=extra_alts,
                rejection_reason="outside_target_geography",
                structured_location=structured_location,
                structured_country=structured_country,
                location_text=location_parse_text,
            ),
            text=posting_text,
            loc=resolved_location,
            ctry=resolved_country,
        )

    user_prompt, prompt_truncated = _build_evidence_prompt_with_completeness(
        lead,
        posting_text,
        profile,
        max_text_chars=max_prompt_text_chars,
        resolved_location=resolved_location,
        resolved_country=resolved_country,
    )
    if text_truncated or prompt_truncated:
        return _terminal(
            evidence_to_candidate(
                lead,
                posting_text=posting_text,
                evidence=None,
                profile=profile,
                evidence_verified=False,
                extra_alternate_urls=extra_alts,
                structured_location=structured_location,
                structured_country=structured_country,
                location_text=location_parse_text,
            ),
            text=posting_text,
            loc=resolved_location,
            ctry=resolved_country,
        )

    return PreparedLead(
        lead=lead,
        posting_text=posting_text,
        location_parse_text=location_parse_text,
        resolved_location=resolved_location,
        resolved_country=resolved_country,
        extra_alternate_urls=tuple(extra_alts),
        structured_location=structured_location,
        structured_country=structured_country,
        text_truncated=text_truncated,
        user_prompt=user_prompt,
        terminal_candidate=None,
        fetched_page=fetched_page,
    )


def extract_lead_evidence(
    lead: RawLead,
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    http_client: httpx.Client | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    max_page_chars: int = DEFAULT_MAX_PAGE_CHARS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_prompt_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
    dns_resolver: DNSResolver | None = None,
    ledger_states: Mapping[str, LedgerEntryState] | None = None,
    prepared: PreparedLead | None = None,
    triage: FullTextTriageResult | None = None,
) -> tuple[VerifiedCandidate, bool]:
    """Verify a single RawLead and extract PostingEvidence via LLMClient.

    Returns (VerifiedCandidate, llm_invoked).
    """
    prep = (
        prepared
        if prepared is not None
        else prepare_lead_for_extraction(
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
    )
    if prep.terminal_candidate is not None:
        return prep.terminal_candidate, False

    try:
        evidence = llm_client.complete_json(
            EVIDENCE_SYSTEM_PROMPT,
            prep.user_prompt,
            PostingEvidence,
        )
        if not isinstance(evidence, PostingEvidence):
            raise TypeError(f"Expected PostingEvidence, got {type(evidence).__name__}")
    except Exception:
        return (
            evidence_to_candidate(
                prep.lead,
                posting_text=prep.posting_text,
                evidence=None,
                profile=profile,
                evidence_verified=False,
                extra_alternate_urls=prep.extra_alternate_urls,
                structured_location=prep.structured_location,
                structured_country=prep.structured_country,
                location_text=prep.location_parse_text,
                triage=triage,
            ),
            True,
        )

    is_verified = has_positive_evidence(evidence)
    candidate = evidence_to_candidate(
        prep.lead,
        posting_text=prep.posting_text,
        evidence=evidence,
        profile=profile,
        evidence_verified=is_verified,
        extra_alternate_urls=prep.extra_alternate_urls,
        structured_location=prep.structured_location,
        structured_country=prep.structured_country,
        location_text=prep.location_parse_text,
        triage=triage,
    )
    # Post-LLM v2 hash check: catches unchanged postings whose deadline was learned
    # during extraction rather than present in discovery metadata.
    if (
        not prep.text_truncated
        and evidence.deadline is not None
        and _is_suppressed_after_fetch(
            prep.lead,
            prep.posting_text,
            candidate.location,
            prep.extra_alternate_urls,
            ledger_states,
            resolved_deadline=candidate.deadline,
        )
    ):
        return (
            candidate.model_copy(
                update={
                    "evidence_verified": False,
                    "rejection_reason": "already_reported_unchanged",
                }
            ),
            True,
        )
    return candidate, True


def extract_verified_candidates(
    leads: Sequence[RawLead],
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    http_client: httpx.Client | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    max_extractions: int | None = None,
    max_page_chars: int = DEFAULT_MAX_PAGE_CHARS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_prompt_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
    dns_resolver: DNSResolver | None = None,
    ledger_states: Mapping[str, LedgerEntryState] | None = None,
) -> list[VerifiedCandidate]:
    """Run Stage B verification and bounded LLM evidence extraction over leads."""
    budget = effective_extraction_limit(profile, max_extractions)
    candidates: list[VerifiedCandidate] = []
    llm_calls = 0

    for lead in leads:
        if llm_calls >= budget:
            break
        candidate, used_llm = extract_lead_evidence(
            lead,
            profile,
            llm_client,
            http_client=http_client,
            timeout=timeout,
            max_page_chars=max_page_chars,
            max_response_bytes=max_response_bytes,
            max_prompt_text_chars=max_prompt_text_chars,
            dns_resolver=dns_resolver,
            ledger_states=ledger_states,
        )
        if used_llm:
            llm_calls += 1
        if candidate.rejection_reason in {
            "outside_target_geography",
            "already_reported_unchanged",
        }:
            continue
        candidates.append(candidate)

    return candidates


def run_extraction_pipeline(
    leads: Sequence[RawLead],
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    ledger_path: Path | None = None,
    ledger: Mapping[str, Any] | None = None,
    legacy_seen_path: Path | None = None,
    suppressed_urls: set[str] | frozenset[str] | None = None,
    http_client: httpx.Client | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    max_extractions: int | None = None,
    max_page_chars: int = DEFAULT_MAX_PAGE_CHARS,
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    max_prompt_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
    dns_resolver: DNSResolver | None = None,
    triage_client: TriageClient | None = None,
    broad_recall: bool | None = None,
    max_triage_leads: int | None = None,
) -> ExtractionResult:
    """Run Stage A pre-filtering, optional Stage A.5 Jev triage, and Stage B verification."""
    budget = effective_extraction_limit(profile, max_extractions)
    use_triage = triage_client is not None
    effective_broad = profile.jev.broad_recall if broad_recall is None else broad_recall
    triage_cap: int | None = None
    if use_triage:
        raw_cap = profile.jev.max_triage_leads if max_triage_leads is None else max_triage_leads
        triage_cap = 0 if budget == 0 else max(0, int(raw_cap))

    prefilter = prefilter_leads_detailed(
        leads,
        profile,
        ledger_path=ledger_path,
        ledger=ledger,
        legacy_seen_path=legacy_seen_path,
        suppressed_urls=suppressed_urls,
        max_extractions=budget,
        broad_recall=effective_broad,
        shortlist_limit=triage_cap,
    )

    ledger_states: dict[str, LedgerEntryState] = {}
    if ledger_path is not None or ledger is not None or legacy_seen_path is not None:
        ledger_states = load_ledger_states(
            ledger_path=ledger_path,
            ledger=ledger,
            legacy_seen_path=legacy_seen_path,
        )

    candidates: list[VerifiedCandidate] = []
    llm_calls = 0
    filtered_geography_count = 0
    suppressed_unchanged_count = 0
    triage_result: TriageResult | None = None
    stage_b_inputs: list[
        tuple[RawLead, PreparedLead | None, FullTextTriageResult | None]
    ] = []

    if triage_client is not None and budget > 0 and prefilter.shortlist:
        triage_result = run_jev_triage(
            prefilter.shortlist,
            profile,
            triage_client,
            http_client=http_client,
            timeout=timeout,
            max_page_chars=max_page_chars,
            max_response_bytes=max_response_bytes,
            max_prompt_text_chars=max_prompt_text_chars,
            dns_resolver=dns_resolver,
            ledger_states=ledger_states,
        )
        filtered_geography_count += triage_result.filtered_geography_count
        suppressed_unchanged_count += triage_result.suppressed_unchanged_count
        candidates.extend(triage_result.immediate_candidates)
        for triaged in triage_result.survivors:
            prep = triaged.prepared
            assert isinstance(prep, PreparedLead)
            stage_b_inputs.append((triaged.lead, prep, triaged.triage))
    elif triage_client is None:
        stage_b_inputs = [(lead, None, None) for lead in prefilter.shortlist]

    for lead, prep, triage_info in stage_b_inputs:
        if llm_calls >= budget:
            break
        candidate, used_llm = extract_lead_evidence(
            lead,
            profile,
            llm_client,
            http_client=http_client,
            timeout=timeout,
            max_page_chars=max_page_chars,
            max_response_bytes=max_response_bytes,
            max_prompt_text_chars=max_prompt_text_chars,
            dns_resolver=dns_resolver,
            ledger_states=ledger_states,
            prepared=prep,
            triage=triage_info,
        )
        if used_llm:
            llm_calls += 1
        if candidate.rejection_reason == "outside_target_geography":
            filtered_geography_count += 1
            continue
        if candidate.rejection_reason == "already_reported_unchanged":
            suppressed_unchanged_count += 1
            continue
        candidates.append(candidate)

    verified_count = sum(1 for c in candidates if c.evidence_verified)
    unverified_count = len(candidates) - verified_count
    return ExtractionResult(
        prefilter=prefilter,
        triage=triage_result,
        candidates=tuple(candidates),
        llm_calls=llm_calls,
        verified_count=verified_count,
        unverified_count=unverified_count,
        filtered_geography_count=filtered_geography_count,
        suppressed_unchanged_count=suppressed_unchanged_count,
    )
