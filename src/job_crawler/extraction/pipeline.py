"""Stage A pre-filtering, Stage A.5 OpenRouter Jev triage, and Stage B LLM evidence extraction."""

from __future__ import annotations

import json
import re
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from job_crawler._common import ensure_utc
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
from job_crawler.llm.client import LLMError
from job_crawler.llm.jev import NO_TRACK_MATCH, JevAuthenticationError, JevError
from job_crawler.models import (
    CandidateProfile,
    FullTextTriageResult,
    LLMClient,
    PostingEvidence,
    RawLead,
    TriageClient,
    VerifiedCandidate,
    _FrozenModel,
)
from job_crawler.pipeline.normalize import (
    FINN_TZ,
    canonicalize_url,
    content_hash as pipeline_content_hash,
    is_date_only,
    normalized_employer,
)
from job_crawler.sources._utils import (
    DEFAULT_HTTP_TIMEOUT,
    clean_text,
    infer_country,
    parse_iso_datetime,
    try_normalize_country,
)

SUPPRESSED_LEDGER_STATUSES = frozenset({"reported", "legacy_seen", "pending_delivery"})
DEFAULT_MAX_PROMPT_TEXT_CHARS = 16_000
_TRANSIENT_REJECTION_REASONS = frozenset({"unverified_evidence"})
_STATUS_PRIO = {"pending_delivery": 3, "reported": 2, "legacy_seen": 1, "rejected": 0}
_SENIOR_TITLE_RE = re.compile(
    r"(?<!\w)(?:senior|sr\.?|staff|principal|lead|director|head|vp|vice\s+president|chief)(?!\w)",
    re.IGNORECASE,
)
_LOCATION_REGEXES = (
    re.compile(
        r"(?i)(?<!office\s)\b(?:job\s+location|work\s+location|role\s+location|position\s+location|place\s+of\s+work|location)\s*[:\-–]\s*([^\n.;|]{2,80})"
    ),
    re.compile(r"(?i)\b(?:based\s+in|located\s+in)\s+([^\n.;|]{2,60})"),
    re.compile(r"(?i)\boffice\s+location\s*[:\-–]\s*([^\n.;|]{2,80})"),
)
_FOOTER_OFFICE_CLAUSE_RE = re.compile(
    r"(?i)\b(?:global\s+offices|our\s+offices|offices\s+(?:in|across)|headquartered\s+in|equal\s+opportunity)[^.\n]*\.?"
)

EVIDENCE_SYSTEM_PROMPT = """\
You are a strict, factual job-posting evidence extractor.
Read the full verified text of a single job posting and extract structured evidence matching PostingEvidence.

CRITICAL ANTI-HALLUCINATION RULES:
1. Extract ONLY facts explicitly stated in the posting text; if unstated, you MUST return null. NEVER guess, infer, estimate, or invent values.
2. Do NOT fabricate compensation, deadlines, years_required, phd_required, security_clearance, language_requirement, or work_authorization.
3. Set compensation and compensation_basis="employer_disclosed" ONLY if the employer explicitly discloses pay/salary; else null for both.
4. Set lane ONLY to one of the configured track IDs listed in the user prompt if clearly matched; else null.
5. Set open=false if closed/filled/expired, open=true if active, null if unclear.
6. Set skills to explicitly named technical skills (or null), and why to one concise factual fit sentence (or null).
7. Return strictly valid JSON matching the PostingEvidence schema.
"""


class LedgerEntryState(_FrozenModel):
    status: str
    content_hash: str | None = None
    source_content_hash: str | None = None
    rejection_reason: str | None = None


class PrefilterResult(_FrozenModel):
    shortlist: tuple[RawLead, ...] = ()
    input_count: int = 0
    invalid_url_count: int = 0
    deduplicated_count: int = 0
    suppressed_count: int = 0
    filtered_stale_count: int = 0
    filtered_country_count: int = 0
    filtered_senior_count: int = 0
    filtered_keyword_count: int = 0
    relaxed_keyword_count: int = 0
    truncated_count: int = 0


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


def effective_extraction_limit(
    profile: CandidateProfile, max_extractions: int | None = None
) -> int:
    ceiling = max(0, profile.limits.max_llm_extractions)
    return ceiling if max_extractions is None else min(ceiling, max(0, max_extractions))


def dedupe_alternate_urls(primary_url: str, raw_urls: Sequence[str]) -> tuple[str, ...]:
    seen = {c} if (c := canonicalize_url(primary_url)) else set()
    return tuple(
        raw
        for raw in raw_urls
        if (c := canonicalize_url(raw)) and c not in seen and not seen.add(c)
    )


def compute_lead_content_hash(lead: RawLead) -> str:
    return pipeline_content_hash(
        {
            "title": lead.title,
            "company": lead.company,
            "location": lead.location,
            "description": lead.description,
            "deadline": lead.deadline,
            "requirements": "",
        }
    )


def _read_json_safe(path: Path | None) -> Any:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def load_ledger_states(
    ledger_path: Path | None = None,
    *,
    ledger: Mapping[str, Any] | None = None,
    legacy_seen_path: Path | None = None,
    include_rejected: bool = False,
) -> dict[str, LedgerEntryState]:
    allowed = (
        SUPPRESSED_LEDGER_STATUSES | {"rejected"}
        if include_rejected
        else SUPPRESSED_LEDGER_STATUSES
    )
    states: dict[str, LedgerEntryState] = {}
    data = (
        ledger
        if ledger is not None
        else (loaded if isinstance(loaded := _read_json_safe(ledger_path), Mapping) else None)
    )
    if data is not None and isinstance(jobs := data.get("jobs"), Mapping):
        opt = lambda r, k: v.strip() if isinstance(v := r.get(k), str) and v.strip() else None
        for key, rec in jobs.items():
            if (
                not isinstance(rec, Mapping)
                or not isinstance(status := rec.get("status"), str)
                or status not in allowed
            ):
                continue
            entry = LedgerEntryState(
                status=status,
                content_hash=opt(rec, "content_hash"),
                source_content_hash=opt(rec, "source_content_hash"),
                rejection_reason=opt(rec, "rejection_reason"),
            )
            for raw in (key, rec.get("url"), *(rec.get("alternate_urls") or ())):
                if (
                    isinstance(raw, str)
                    and (c := canonicalize_url(raw))
                    and (
                        c not in states
                        or _STATUS_PRIO.get(entry.status, -1)
                        > _STATUS_PRIO.get(states[c].status, -1)
                    )
                ):
                    states[c] = entry
        return states
    if isinstance(legacy := _read_json_safe(legacy_seen_path), list):
        return {
            c: LedgerEntryState(status="legacy_seen")
            for raw in legacy
            if isinstance(raw, str) and (c := canonicalize_url(raw))
        }
    return states


def load_suppressed_urls(
    ledger_path: Path | None = None,
    *,
    ledger: Mapping[str, Any] | None = None,
    legacy_seen_path: Path | None = None,
) -> set[str]:
    return set(
        load_ledger_states(
            ledger_path=ledger_path, ledger=ledger, legacy_seen_path=legacy_seen_path
        )
    )


def _is_suppressed_by_ledger(
    canons: set[str],
    ledger_states: Mapping[str, LedgerEntryState] | None,
    *,
    src_hash: str | None = None,
    v2_hash: str | None = None,
) -> bool:
    if not ledger_states or not (
        matched := [ledger_states[c] for c in canons if c in ledger_states]
    ):
        return False
    if any(s.status == "pending_delivery" for s in matched):
        return True
    for s in matched:
        hmatch = (src_hash is not None and s.source_content_hash == src_hash) or (
            v2_hash is not None and s.content_hash == v2_hash
        )
        if s.status == "rejected":
            if (
                s.rejection_reason
                and s.rejection_reason not in _TRANSIENT_REJECTION_REASONS
                and hmatch
            ):
                return True
        elif (s.content_hash is None and s.source_content_hash is None) or hmatch:
            return True
    return False


def is_obvious_senior_title(title: str) -> bool:
    return bool(_SENIOR_TITLE_RE.search(title or ""))


def _priority_employer_keys(profile: CandidateProfile) -> set[str]:
    return {
        n
        for emp in profile.priority_employers
        for c in (emp.name, *emp.aliases)
        if (n := normalized_employer(c))
    }


def _term_matches(term: str, haystack: str) -> bool:
    if not (c := term.strip().lower()) or not haystack:
        return False
    return (
        re.search(
            f"{r'(?<!\w)' if c[0].isalnum() or c[0] == '_' else ''}{re.escape(c)}{r'(?!\w)' if c[-1].isalnum() or c[-1] == '_' else ''}",
            haystack,
        )
        is not None
    )


def _merge_duplicate_leads(existing: RawLead, incoming: RawLead) -> RawLead:
    score = lambda l: (
        int(not l.needs_page_fetch),
        len(l.description or ""),
        int(bool(l.company)),
        int(bool(l.country)),
    )
    primary, secondary = (
        (incoming, existing) if score(incoming) > score(existing) else (existing, incoming)
    )
    return primary.model_copy(
        update={
            "company": primary.company or secondary.company,
            "location": primary.location or secondary.location,
            "country": primary.country or secondary.country,
            "description": primary.description or secondary.description,
            "posted_at": primary.posted_at or secondary.posted_at,
            "deadline": primary.deadline or secondary.deadline,
            "rolling": primary.rolling if primary.rolling is not None else secondary.rolling,
            "alternate_urls": dedupe_alternate_urls(
                primary.url, (*primary.alternate_urls, secondary.url, *secondary.alternate_urls)
            ),
        }
    )


def prefilter_leads_detailed(
    leads: Sequence[RawLead],
    profile: CandidateProfile,
    *,
    ledger_path: Path | None = None,
    ledger: Mapping[str, Any] | None = None,
    legacy_seen_path: Path | None = None,
    suppressed_urls: set[str] | frozenset[str] | None = None,
    max_extractions: int | None = None,
    broad_recall: bool = False,
    shortlist_limit: int | None = None,
    now: datetime | None = None,
) -> PrefilterResult:
    now_utc = ensure_utc(now)
    ledger_states = {
        c: LedgerEntryState(status="legacy_seen")
        for raw in (suppressed_urls or ())
        if (c := canonicalize_url(raw))
    }
    if ledger_path is not None or ledger is not None or legacy_seen_path is not None:
        for c, st in load_ledger_states(
            ledger_path=ledger_path,
            ledger=ledger,
            legacy_seen_path=legacy_seen_path,
            include_rejected=True,
        ).items():
            if c not in ledger_states or _STATUS_PRIO.get(st.status, -1) >= _STATUS_PRIO.get(
                ledger_states[c].status, -1
            ):
                ledger_states[c] = st

    deduped: dict[str, RawLead] = {}
    alias_to_key: dict[str, str] = {}
    invalid_url = deduped_cnt = 0
    for lead in leads:
        if not (canon_url := canonicalize_url(lead.url)):
            invalid_url += 1
            continue
        all_canons = list(
            dict.fromkeys(
                [canon_url, *(c for alt in lead.alternate_urls if (c := canonicalize_url(alt)))]
            )
        )
        if matching := list(
            dict.fromkeys(alias_to_key[c] for c in all_canons if c in alias_to_key)
        ):
            pk, merged = matching[0], deduped[matching[0]]
            for extra in matching[1:]:
                merged = _merge_duplicate_leads(merged, deduped.pop(extra))
                for alias, owner in list(alias_to_key.items()):
                    if owner == extra:
                        alias_to_key[alias] = pk
            deduped[pk] = _merge_duplicate_leads(merged, lead)
            alias_to_key.update(dict.fromkeys(all_canons, pk))
            deduped_cnt += len(matching)
        else:
            deduped[canon_url] = lead
            alias_to_key.update(dict.fromkeys(all_canons, canon_url))

    primary_countries, target_countries, priority_emps = (
        set(profile.geography.primary_countries),
        set(profile.all_target_countries()),
        _priority_employer_keys(profile),
    )
    track_terms = []
    for t in profile.tracks:
        tk, bk = (
            tuple(x.strip().lower() for x in t.title_keywords if x.strip()),
            tuple(x.strip().lower() for x in t.body_keywords if x.strip()),
        )
        track_terms.append(
            (tk, bk)
            if (tk or bk)
            else (
                fb := tuple(x.strip().lower() for x in (t.name, *t.search_queries) if x.strip()),
                fb,
            )
        )
    skill_terms = tuple(
        dict.fromkeys(
            x.strip().lower() for s in profile.skill_signals for x in s.terms if x.strip()
        )
    )

    suppressed = filt_stale = filt_country = filt_senior = filt_kw = relaxed_kw = 0
    tiers: dict[
        tuple[int, int], dict[str, list[tuple[tuple[int, int, int, int, int], str, RawLead]]]
    ] = {}
    for canon_url, lead in deduped.items():
        lead_canons = {
            c for raw in (canon_url, lead.url, *lead.alternate_urls) if (c := canonicalize_url(raw))
        }
        lhash = (
            compute_lead_content_hash(lead)
            if ((not lead.needs_page_fetch) and bool((lead.description or "").strip()))
            else None
        )
        if _is_suppressed_by_ledger(lead_canons, ledger_states, src_hash=lhash, v2_hash=lhash):
            suppressed += 1
            continue
        if lead.deadline and (dl := parse_iso_datetime(lead.deadline)):
            stale = dl.date() < (
                now_utc.astimezone(FINN_TZ).date()
                if (lead.source_id == "finn" and is_date_only(lead.deadline))
                else now_utc.date()
            )
        else:
            stale = (lead.rolling is not True) and bool(
                lead.posted_at
                and (p := parse_iso_datetime(lead.posted_at))
                and (now_utc - p).days > profile.hard_gates.max_stale_days
            )
        if stale:
            filt_stale += 1
            continue
        eff_country = try_normalize_country(lead.country) or infer_country(
            lead.location, preferred_countries=profile.all_target_countries()
        )
        if (
            target_countries
            and not lead.needs_page_fetch
            and (
                (
                    eff_country is not None
                    and eff_country not in target_countries
                    and not (eff_country == "EU" and profile.geography.remote_ok)
                )
                or (eff_country is None and not profile.geography.remote_ok)
            )
        ):
            filt_country += 1
            continue
        if profile.hard_gates.exclude_senior_titles and is_obvious_senior_title(lead.title):
            filt_senior += 1
            continue
        title_txt = clean_text(lead.title).lower()
        full_txt = f"{title_txt} {clean_text(lead.description or '').lower()}".strip()
        t_hits = tot_hits = 0
        for t_kws, b_kws in track_terms:
            th_set = {kw for kw in t_kws if _term_matches(kw, title_txt)}
            t_hits += len(th_set)
            tot_hits += len(
                th_set
                | {
                    kw
                    for kw in (*t_kws, *b_kws)
                    if kw not in th_set and _term_matches(kw, full_txt)
                }
            )
        if tot_hits == 0:
            if broad_recall:
                relaxed_kw += 1
            else:
                filt_kw += 1
                continue
        s_hits = sum(_term_matches(term, full_txt) for term in skill_terms)
        norm_lead = (
            lead.model_copy(update={"country": eff_country})
            if eff_country and eff_country != lead.country
            else lead
        )
        score = (
            int(normalized_employer(lead.company) in priority_emps),
            t_hits,
            tot_hits,
            s_hits,
            int(not lead.needs_page_fetch),
        )
        tiers.setdefault((int(eff_country in primary_countries), int(tot_hits > 0)), {}).setdefault(
            lead.source_id, []
        ).append((score, canon_url, norm_lead))

    ordered_leads: list[RawLead] = []
    for tier_key in sorted(tiers, reverse=True):
        buckets = tiers[tier_key]
        for items in buckets.values():
            items.sort(key=lambda item: (tuple(-x for x in item[0]), item[1]))
        b_order = sorted(
            buckets, key=lambda sid: (tuple(-x for x in buckets[sid][0][0]), buckets[sid][0][1])
        )
        ordered_leads.extend(
            buckets[sid][idx][2]
            for idx in range(max(len(buckets[sid]) for sid in b_order))
            for sid in b_order
            if idx < len(buckets[sid])
        )

    limit = (
        max(0, int(shortlist_limit))
        if shortlist_limit is not None
        else effective_extraction_limit(profile, max_extractions)
    )
    shortlist = tuple(ordered_leads[:limit])
    return PrefilterResult(
        shortlist=shortlist,
        input_count=len(leads),
        invalid_url_count=invalid_url,
        deduplicated_count=deduped_cnt,
        suppressed_count=suppressed,
        filtered_stale_count=filt_stale,
        filtered_country_count=filt_country,
        filtered_senior_count=filt_senior,
        filtered_keyword_count=filt_kw,
        relaxed_keyword_count=relaxed_kw,
        truncated_count=max(0, len(ordered_leads) - len(shortlist)),
    )


def prefilter_leads(
    leads: Sequence[RawLead], profile: CandidateProfile, **kwargs: Any
) -> list[RawLead]:
    return list(prefilter_leads_detailed(leads, profile, **kwargs).shortlist)


def effective_triage_threshold(profile: CandidateProfile, *, detected_non_english: bool) -> float:
    return (
        profile.jev.non_english_reject_threshold
        if detected_non_english
        else profile.jev.reject_threshold
    )


def format_jev_triage_summary(triage: FullTextTriageResult) -> str:
    return " ".join(
        [
            *(
                [f"fit={triage.profile_fit_score:.1f}/5"]
                if triage.profile_fit_score is not None
                else []
            ),
            *(
                [f"track={'none' if triage.track == NO_TRACK_MATCH else triage.track}"]
                if triage.track is not None
                else []
            ),
            *([f"seniority={triage.seniority}"] if triage.seniority is not None else []),
            *(["lang=non-en"] if triage.detected_non_english else []),
        ]
    )


def _pass2_decision(
    res: FullTextTriageResult, profile: CandidateProfile
) -> tuple[str | None, bool]:
    th, g = (
        effective_triage_threshold(profile, detected_non_english=res.detected_non_english),
        profile.hard_gates,
    )
    for active, prob, high, reason, is_closed in (
        (True, res.is_valid_single_posting_prob, False, "not_single_posting", False),
        (True, res.is_open_prob, False, "closed", True),
        (not g.allow_phd_required, res.phd_required_prob, True, "phd_required", False),
        (
            not g.allow_security_clearance,
            res.security_clearance_prob,
            True,
            "security_clearance",
            False,
        ),
        (True, res.exceeds_max_years_prob, True, "exceeds_max_years", False),
        (
            g.exclude_senior_titles and res.seniority == "senior_plus",
            res.seniority_confidence,
            True,
            "senior_role",
            False,
        ),
        (g.exclude_pure_frontend, res.pure_frontend_prob, True, "pure_frontend", False),
        (g.exclude_nontechnical_pm, res.nontechnical_pm_prob, True, "nontechnical_pm", False),
    ):
        if active and prob is not None and ((prob >= th) if high else (prob <= 1.0 - th)):
            return reason, is_closed
    min_fit = profile.jev.min_fit_score_for_stage_b
    if (
        res.track == NO_TRACK_MATCH
        and res.track_confidence is not None
        and res.track_confidence >= th
        and (res.profile_fit_score is None or res.profile_fit_score < min_fit)
    ):
        return "off_track_low_fit", False
    if (
        not res.detected_non_english
        and res.profile_fit_score is not None
        and res.profile_fit_score < min_fit
        and res.profile_fit_confidence is not None
        and res.profile_fit_confidence >= th
    ):
        return "low_fit", False
    return None, False


def _map_bounded(
    items: Sequence[Any], worker: Callable[[Any], Any], *, concurrency: int
) -> list[Any]:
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
    concurrency: int | None = None,
    max_page_fetches: int | None = None,
    **fetch_kw: Any,
) -> TriageResult:
    eff_conc = max(1, profile.jev.concurrency if concurrency is None else int(concurrency))
    eff_max_fetches = max(
        0, profile.jev.max_page_fetches if max_page_fetches is None else int(max_page_fetches)
    )
    primary_countries, priority_emps = (
        set(profile.geography.primary_countries),
        _priority_employer_keys(profile),
    )
    fetch_leads = [(i, l) for i, l in enumerate(leads) if l.needs_page_fetch]
    inline_leads = [(i, l) for i, l in enumerate(leads) if not l.needs_page_fetch]
    auth_abort, warn_lock, warn_box = threading.Event(), threading.Lock(), []

    def _safe_call(
        orig_idx: int, obj: Any, fn: Callable[[], Any]
    ) -> tuple[int, Any, Any, bool, bool]:
        if auth_abort.is_set():
            return orig_idx, obj, None, False, True
        try:
            return orig_idx, obj, fn(), True, False
        except JevAuthenticationError as exc:
            auth_abort.set()
            with warn_lock:
                if not warn_box:
                    warn_box.append(str(exc))
            return orig_idx, obj, None, True, True
        except (JevError, LLMError):
            return orig_idx, obj, None, True, True

    pass1_calls = pass1_rejected = pass1_truncated = fallback_count = 0
    leads_to_fetch: list[tuple[int, RawLead]] = []
    if fetch_leads and eff_max_fetches > 0:
        p1_survivors = []
        for idx, lead, meta, called, fb in _map_bounded(
            fetch_leads,
            lambda p: _safe_call(p[0], p[1], lambda: triage_client.triage_metadata(p[1], profile)),
            concurrency=eff_conc,
        ):
            pass1_calls += int(called)
            fallback_count += int(fb)
            if meta is not None:
                th = effective_triage_threshold(
                    profile, detected_non_english=meta.detected_non_english
                )
                if (
                    profile.hard_gates.exclude_senior_titles
                    and meta.is_senior_or_irrelevant_prob is not None
                    and meta.is_senior_or_irrelevant_prob >= th
                ) or (
                    meta.is_plausible_match_prob is not None
                    and meta.is_plausible_match_prob <= 1.0 - th
                ):
                    pass1_rejected += 1
                    continue
                t_matched, plausible = (
                    int(meta.coarse_track is not None and meta.coarse_track != NO_TRACK_MATCH),
                    (
                        meta.is_plausible_match_prob
                        if meta.is_plausible_match_prob is not None
                        else 0.5
                    ),
                )
            else:
                t_matched, plausible = 0, 0.5
            p1_survivors.append(
                (
                    (
                        -int((lead.country or "") in primary_countries),
                        -int(normalized_employer(lead.company) in priority_emps),
                        -t_matched,
                        -plausible,
                        idx,
                    ),
                    (idx, lead),
                )
            )
        p1_survivors.sort(key=lambda x: x[0])
        leads_to_fetch = [pair for _, pair in p1_survivors[:eff_max_fetches]]
        pass1_truncated = max(0, len(p1_survivors) - len(leads_to_fetch))
    elif fetch_leads:
        pass1_truncated = len(fetch_leads)

    prep_one = lambda p: (p[0], prepare_lead_for_extraction(p[1], profile, **fetch_kw))
    fetched_preps = _map_bounded(leads_to_fetch, prep_one, concurrency=eff_conc)
    inline_preps = [prep_one(p) for p in inline_leads]
    fetched_count = sum(p.fetched_page for _, p in fetched_preps)

    filt_geo = supp_unchanged = 0
    immediate, ready_p2 = [], []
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

    pass2_calls = pass2_rejected = 0
    rejected_reasons: Counter[str] = Counter()
    ranked = []
    for idx, prep, full, called, fb in _map_bounded(
        ready_p2,
        lambda p: _safe_call(
            p[0],
            p[1],
            lambda: triage_client.triage_full_text(p[1].lead, p[1].posting_text, profile),
        ),
        concurrency=eff_conc,
    ):
        pass2_calls += int(called)
        fallback_count += int(fb)
        if full is not None:
            reason, is_closed = _pass2_decision(full, profile)
            if reason is not None:
                pass2_rejected += 1
                rejected_reasons[reason] += 1
                if is_closed:
                    immediate.append(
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
                            triage=full,
                        )
                    )
                continue
            fit, t_matched, t_conf = (
                (full.profile_fit_score if full.profile_fit_score is not None else 3.0),
                int(full.track is not None and full.track != NO_TRACK_MATCH),
                (full.track_confidence or 0.0),
            )
        else:
            fit, t_matched, t_conf = 3.0, 0, 0.0
        country = prep.resolved_country or prep.lead.country or ""
        ranked.append(
            (
                (
                    -int(country in primary_countries),
                    -int(normalized_employer(prep.lead.company) in priority_emps),
                    -fit,
                    -t_matched,
                    -t_conf,
                    -int(not fb),
                    idx,
                    canonicalize_url(prep.lead.url) or prep.lead.url,
                ),
                TriagedLead(lead=prep.lead, prepared=prep, triage=full, triage_fallback=fb),
            )
        )

    ranked.sort(key=lambda x: x[0])
    return TriageResult(
        survivors=tuple(item[1] for item in ranked),
        immediate_candidates=tuple(immediate),
        pass1_calls=pass1_calls,
        pass1_rejected=pass1_rejected,
        pass1_truncated=pass1_truncated,
        fetched_count=fetched_count,
        pass2_calls=pass2_calls,
        pass2_rejected=pass2_rejected,
        pass2_rejected_by_reason=dict(sorted(rejected_reasons.items())),
        fallback_count=fallback_count,
        auth_failed=auth_abort.is_set(),
        jev_warning=warn_box[0] if warn_box else None,
        filtered_geography_count=filt_geo,
        suppressed_unchanged_count=supp_unchanged,
    )


def has_positive_evidence(evidence: PostingEvidence) -> bool:
    if evidence.open is False:
        return True
    if evidence.open is not True:
        return False
    vals = (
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
    return any(
        v is not None and (not isinstance(v, str) or v.strip()) and (not isinstance(v, tuple) or v)
        for v in vals
    )


def matches_target_geography(country: str | None, profile: CandidateProfile) -> bool:
    targets = set(profile.all_target_countries())
    return not targets or (
        country is not None
        and (country in targets or (country == "EU" and profile.geography.remote_ok))
    )


def _build_evidence_prompt(
    lead: RawLead,
    posting_text: str,
    profile: CandidateProfile,
    *,
    max_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
    resolved_location: str | None = None,
    resolved_country: str | None = None,
) -> tuple[str, bool]:
    tracks = "\n".join(f"- {t.id} ({t.name}): {t.description or t.name}" for t in profile.tracks)
    truncated = max_text_chars > 0 and len(posting_text) > max_text_chars
    bounded = posting_text[:max_text_chars].rstrip() if truncated else posting_text
    return (
        f"Candidate summary: {profile.candidate.summary or 'Not provided'}\n"
        f"Target seniority levels: {', '.join(profile.seniority_targets) or 'unspecified'}\n"
        f"Configured track IDs (choose ONLY from these or null):\n{tracks}\n\n"
        f"Posting metadata:\n- Title: {lead.title}\n- Company: {lead.company or 'Unknown'}\n"
        f"- Location: {resolved_location or lead.location or 'Unknown'}\n"
        f"- Country: {resolved_country or lead.country or 'Unknown'}\n- URL: {lead.url}\n"
        f"- Posted at: {lead.posted_at or 'Unknown'}\n- Deadline: {lead.deadline or 'Unknown'}\n\n"
        f"Full inspected posting text:\n---\n{bounded}\n---\n"
    ), truncated


def build_evidence_user_prompt(
    lead: RawLead,
    posting_text: str,
    profile: CandidateProfile,
    *,
    max_text_chars: int = DEFAULT_MAX_PROMPT_TEXT_CHARS,
) -> str:
    return _build_evidence_prompt(lead, posting_text, profile, max_text_chars=max_text_chars)[0]


def _extract_location_and_country(
    posting_text: str,
    *,
    structured_location: str | None = None,
    structured_country: str | None = None,
    preferred_countries: Sequence[str] = (),
) -> tuple[str | None, str | None]:
    if structured_country and (
        direct := (
            try_normalize_country(structured_country)
            or infer_country(structured_country, preferred_countries=preferred_countries)
        )
    ):
        return structured_location or structured_country, direct
    if structured_location and (
        from_schema := infer_country(structured_location, preferred_countries=preferred_countries)
    ):
        return structured_location, from_schema
    if not posting_text:
        return structured_location, None
    for regex in _LOCATION_REGEXES:
        for match in regex.finditer(posting_text):
            if (snippet := match.group(1).strip()) and (
                from_label := infer_country(
                    snippet,
                    preferred_countries=preferred_countries
                    if any(sep in snippet for sep in ";/|")
                    else (),
                )
            ):
                return snippet, from_label
    return structured_location, infer_country(_FOOTER_OFFICE_CLAUSE_RE.sub(" ", posting_text))


def extract_posting_country(
    posting_text: str,
    *,
    structured_location: str | None = None,
    structured_country: str | None = None,
    preferred_countries: Sequence[str] = (),
) -> str | None:
    return _extract_location_and_country(
        posting_text,
        structured_location=structured_location,
        structured_country=structured_country,
        preferred_countries=preferred_countries,
    )[1]


def _resolve_location_and_country(
    lead: RawLead,
    posting_text: str,
    profile: CandidateProfile,
    *,
    structured_location: str | None = None,
    structured_country: str | None = None,
) -> tuple[str, str | None]:
    pref = profile.all_target_countries()
    p_loc, p_ctry = _extract_location_and_country(
        posting_text,
        structured_location=structured_location,
        structured_country=structured_country,
        preferred_countries=pref,
    )
    from_loc = infer_country(lead.location, preferred_countries=pref) if lead.location else None
    if lead.needs_page_fetch or lead.source_id.startswith("brave_search"):
        return (
            (p_loc or lead.location, p_ctry)
            if p_ctry
            else ((lead.location, from_loc) if from_loc else (p_loc or lead.location, lead.country))
        )
    return (
        (lead.location or (p_loc or ""), lead.country)
        if lead.country
        else ((lead.location, from_loc) if from_loc else (p_loc or lead.location, p_ctry))
    )


def _is_suppressed_after_fetch(
    lead: RawLead,
    posting_text: str,
    resolved_location: str,
    extra_alts: Sequence[str],
    ledger_states: Mapping[str, LedgerEntryState] | None,
    *,
    resolved_deadline: str | None = None,
) -> bool:
    canons = {
        c for raw in (lead.url, *lead.alternate_urls, *extra_alts) if (c := canonicalize_url(raw))
    }
    src_hash = compute_lead_content_hash(lead.model_copy(update={"description": posting_text}))
    v2_hash = compute_lead_content_hash(
        lead.model_copy(
            update={
                "description": posting_text,
                "location": resolved_location,
                "deadline": resolved_deadline if resolved_deadline is not None else lead.deadline,
            }
        )
    )
    return _is_suppressed_by_ledger(canons, ledger_states, src_hash=src_hash, v2_hash=v2_hash)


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
    cleaned = posting_text.strip()
    th = (
        effective_triage_threshold(profile, detected_non_english=triage.detected_non_english)
        if triage
        else profile.jev.reject_threshold
    )
    valid_tracks = set(profile.track_map())
    ev = lambda a: getattr(evidence, a) if evidence else None
    t_bool = lambda a: (
        (True if p >= th else (False if p <= 1.0 - th else None))
        if (triage and (p := getattr(triage, a)) is not None)
        else None
    )

    lane = (
        (c if (c := ev("lane").strip().lower()) in valid_tracks else None)
        if ev("lane") is not None
        else (
            triage.track
            if (
                triage
                and triage.track in valid_tracks
                and triage.track_confidence is not None
                and triage.track_confidence >= th
            )
            else None
        )
    )
    seniority = ev("seniority")
    if (
        seniority is None
        and triage
        and triage.seniority not in (None, "unclear")
        and triage.seniority_confidence is not None
        and triage.seniority_confidence >= th
    ):
        seniority = "senior" if triage.seniority == "senior_plus" else triage.seniority

    res_loc, res_ctry = _resolve_location_and_country(
        lead,
        location_text if location_text is not None else cleaned,
        profile,
        structured_location=structured_location,
        structured_country=structured_country,
    )
    comp, comp_basis = ev("compensation"), ev("compensation_basis")
    return VerifiedCandidate(
        title=lead.title,
        company=lead.company,
        location=res_loc,
        country=res_ctry or "EU",
        url=lead.url,
        alternate_urls=dedupe_alternate_urls(
            lead.url, (*lead.alternate_urls, *extra_alternate_urls)
        ),
        source=lead.source_id,
        description=cleaned,
        skills=ev("skills"),
        lane=lane,
        seniority=seniority,
        posted_at=lead.posted_at,
        deadline=ev("deadline") if ev("deadline") is not None else lead.deadline,
        rolling=ev("rolling")
        if ev("rolling") is not None
        else (lead.rolling if lead.rolling is not None else t_bool("is_rolling_prob")),
        open=forced_open if forced_open is not None else ev("open"),
        phd_required=ev("phd_required")
        if ev("phd_required") is not None
        else t_bool("phd_required_prob"),
        security_clearance=ev("security_clearance")
        if ev("security_clearance") is not None
        else t_bool("security_clearance_prob"),
        years_required=ev("years_required"),
        language_requirement=ev("language_requirement"),
        work_authorization=ev("work_authorization"),
        why=ev("why"),
        compensation=comp,
        compensation_basis=comp_basis,
        compensation_source_url=lead.url
        if (comp and comp_basis == "employer_disclosed" and lead.url.startswith("https://"))
        else None,
        evidence_verified=bool(evidence_verified and cleaned),
        pure_frontend=t_bool("pure_frontend_prob"),
        nontechnical_pm=t_bool("nontechnical_pm_prob"),
        jev_fit_score=triage.profile_fit_score if triage else None,
        jev_exceeds_max_years=t_bool("exceeds_max_years_prob"),
        jev_triage_summary=(format_jev_triage_summary(triage) or None) if triage else None,
        rejection_reason=rejection_reason,
        source_content_hash=compute_lead_content_hash(
            lead.model_copy(update={"description": cleaned or lead.description})
        ),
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
    extra_alts: list[str] = []
    text_truncated, s_loc, s_ctry, loc_text, fetched_page = False, None, None, None, False

    def _reject(
        *,
        text: str = "",
        verified: bool = False,
        forced_open: bool | None = None,
        reason: str | None = None,
        loc: str = "",
        ctry: str | None = None,
        use_loc_text: bool = False,
    ) -> PreparedLead:
        cand = evidence_to_candidate(
            lead,
            posting_text=text,
            evidence=None,
            profile=profile,
            evidence_verified=verified,
            extra_alternate_urls=extra_alts,
            forced_open=forced_open,
            rejection_reason=reason,
            structured_location=s_loc,
            structured_country=s_ctry,
            location_text=loc_text if use_loc_text else None,
        )
        return PreparedLead(
            lead=lead,
            posting_text=text,
            location_parse_text=loc_text,
            resolved_location=loc,
            resolved_country=ctry,
            extra_alternate_urls=tuple(extra_alts),
            structured_location=s_loc,
            structured_country=s_ctry,
            text_truncated=text_truncated,
            terminal_candidate=cand,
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
        s_loc, s_ctry = page.structured_location, page.structured_country
        if not page.ok or not page.text.strip():
            return _reject(forced_open=False if page.is_closed else None)
        posting_text, loc_text, text_truncated = page.text, page.main_block_text, page.truncated
        if page.is_auth_wall or is_index_or_listing_page(
            main_text=page.main_text or posting_text,
            initial_url=lead.url,
            final_url=page.final_url,
            job_posting_count=page.job_posting_count,
        ):
            return _reject()
        if not is_same_posting_redirect(
            lead.url, page.final_url, structured_url=page.structured_url
        ):
            return _reject(forced_open=False if page.is_closed else None)
        if page.final_url and canonicalize_url(page.final_url) != canonicalize_url(lead.url):
            extra_alts.append(page.final_url)
        if page.is_closed:
            return _reject(
                text=posting_text, verified=not text_truncated, forced_open=False, use_loc_text=True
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
            extra_alts.clear()
            return _reject()
        res_loc, res_ctry = _resolve_location_and_country(
            lead, loc_text, profile, structured_location=s_loc, structured_country=s_ctry
        )
        if not text_truncated and _is_suppressed_after_fetch(
            lead, posting_text, res_loc, extra_alts, ledger_states
        ):
            return _reject(
                text=posting_text,
                reason="already_reported_unchanged",
                loc=res_loc,
                ctry=res_ctry,
                use_loc_text=True,
            )
    else:
        posting_text = loc_text = (lead.description or "").strip()
        if not posting_text or detect_auth_wall(posting_text) is not None:
            return _reject()
        if detect_closed_posting(posting_text) is not None:
            return _reject(text=posting_text, verified=True, forced_open=False)
        res_loc, res_ctry = _resolve_location_and_country(lead, loc_text, profile)

    if not matches_target_geography(res_ctry, profile):
        return _reject(
            text=posting_text,
            reason="outside_target_geography",
            loc=res_loc,
            ctry=res_ctry,
            use_loc_text=True,
        )
    user_prompt, prompt_trunc = _build_evidence_prompt(
        lead,
        posting_text,
        profile,
        max_text_chars=max_prompt_text_chars,
        resolved_location=res_loc,
        resolved_country=res_ctry,
    )
    if text_truncated or prompt_trunc:
        return _reject(text=posting_text, loc=res_loc, ctry=res_ctry, use_loc_text=True)
    return PreparedLead(
        lead=lead,
        posting_text=posting_text,
        location_parse_text=loc_text,
        resolved_location=res_loc,
        resolved_country=res_ctry,
        extra_alternate_urls=tuple(extra_alts),
        structured_location=s_loc,
        structured_country=s_ctry,
        text_truncated=text_truncated,
        user_prompt=user_prompt,
        fetched_page=fetched_page,
    )


def extract_lead_evidence(
    lead: RawLead,
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    prepared: PreparedLead | None = None,
    triage: FullTextTriageResult | None = None,
    ledger_states: Mapping[str, LedgerEntryState] | None = None,
    **fetch_kw: Any,
) -> tuple[VerifiedCandidate, bool]:
    prep = (
        prepared
        if prepared is not None
        else prepare_lead_for_extraction(lead, profile, ledger_states=ledger_states, **fetch_kw)
    )
    if prep.terminal_candidate is not None:
        return prep.terminal_candidate, False
    build = lambda ev, ver: evidence_to_candidate(
        prep.lead,
        posting_text=prep.posting_text,
        evidence=ev,
        profile=profile,
        evidence_verified=ver,
        extra_alternate_urls=prep.extra_alternate_urls,
        structured_location=prep.structured_location,
        structured_country=prep.structured_country,
        location_text=prep.location_parse_text,
        triage=triage,
    )
    try:
        evidence = llm_client.complete_json(
            EVIDENCE_SYSTEM_PROMPT, prep.user_prompt, PostingEvidence
        )
        if not isinstance(evidence, PostingEvidence):
            raise TypeError(f"Expected PostingEvidence, got {type(evidence).__name__}")
    except Exception:
        return build(None, False), True
    cand = build(evidence, has_positive_evidence(evidence))
    if (
        not prep.text_truncated
        and evidence.deadline is not None
        and _is_suppressed_after_fetch(
            prep.lead,
            prep.posting_text,
            cand.location,
            prep.extra_alternate_urls,
            ledger_states,
            resolved_deadline=cand.deadline,
        )
    ):
        return cand.model_copy(
            update={"evidence_verified": False, "rejection_reason": "already_reported_unchanged"}
        ), True
    return cand, True


def _run_stage_b(
    inputs: Sequence[tuple[RawLead, PreparedLead | None, FullTextTriageResult | None]],
    profile: CandidateProfile,
    llm_client: LLMClient,
    budget: int,
    fetch_kw: dict[str, Any],
) -> tuple[list[VerifiedCandidate], int, int, int]:
    cands, calls, filt_geo, supp_unch = [], 0, 0, 0
    for lead, prep, triage_info in inputs:
        if calls >= budget:
            break
        cand, used = extract_lead_evidence(
            lead, profile, llm_client, prepared=prep, triage=triage_info, **fetch_kw
        )
        calls += int(used)
        if cand.rejection_reason == "outside_target_geography":
            filt_geo += 1
        elif cand.rejection_reason == "already_reported_unchanged":
            supp_unch += 1
        else:
            cands.append(cand)
    return cands, calls, filt_geo, supp_unch


def extract_verified_candidates(
    leads: Sequence[RawLead],
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    max_extractions: int | None = None,
    **fetch_kw: Any,
) -> list[VerifiedCandidate]:
    return _run_stage_b(
        [(l, None, None) for l in leads],
        profile,
        llm_client,
        effective_extraction_limit(profile, max_extractions),
        fetch_kw,
    )[0]


def run_extraction_pipeline(
    leads: Sequence[RawLead],
    profile: CandidateProfile,
    llm_client: LLMClient,
    *,
    ledger_path: Path | None = None,
    ledger: Mapping[str, Any] | None = None,
    legacy_seen_path: Path | None = None,
    suppressed_urls: set[str] | frozenset[str] | None = None,
    max_extractions: int | None = None,
    triage_client: TriageClient | None = None,
    broad_recall: bool | None = None,
    max_triage_leads: int | None = None,
    now: datetime | None = None,
    **fetch_kw: Any,
) -> ExtractionResult:
    budget = effective_extraction_limit(profile, max_extractions)
    triage_cap = (
        (
            0
            if budget == 0
            else max(
                0,
                int(profile.jev.max_triage_leads if max_triage_leads is None else max_triage_leads),
            )
        )
        if triage_client is not None
        else None
    )
    prefilter = prefilter_leads_detailed(
        leads,
        profile,
        ledger_path=ledger_path,
        ledger=ledger,
        legacy_seen_path=legacy_seen_path,
        suppressed_urls=suppressed_urls,
        max_extractions=budget,
        broad_recall=profile.jev.broad_recall if broad_recall is None else broad_recall,
        shortlist_limit=triage_cap,
        now=now,
    )
    ledger_states = (
        load_ledger_states(
            ledger_path=ledger_path,
            ledger=ledger,
            legacy_seen_path=legacy_seen_path,
            include_rejected=True,
        )
        if any((ledger_path, ledger is not None, legacy_seen_path))
        else {}
    )
    stage_kw = {**fetch_kw, "ledger_states": ledger_states}
    cands, filt_geo, supp_unch, triage_res = [], 0, 0, None
    stage_b_inputs: list[tuple[RawLead, PreparedLead | None, FullTextTriageResult | None]] = []
    if triage_client is not None and budget > 0 and prefilter.shortlist:
        triage_res = run_jev_triage(prefilter.shortlist, profile, triage_client, **stage_kw)
        filt_geo += triage_res.filtered_geography_count
        supp_unch += triage_res.suppressed_unchanged_count
        cands.extend(triage_res.immediate_candidates)
        for tr in triage_res.survivors:
            assert isinstance(tr.prepared, PreparedLead)
            stage_b_inputs.append((tr.lead, tr.prepared, tr.triage))
    elif triage_client is None:
        stage_b_inputs = [(l, None, None) for l in prefilter.shortlist]
    b_cands, llm_calls, b_geo, b_supp = _run_stage_b(
        stage_b_inputs, profile, llm_client, budget, stage_kw
    )
    cands.extend(b_cands)
    verified = sum(c.evidence_verified for c in cands)
    return ExtractionResult(
        prefilter=prefilter,
        triage=triage_res,
        candidates=tuple(cands),
        llm_calls=llm_calls,
        verified_count=verified,
        unverified_count=len(cands) - verified,
        filtered_geography_count=filt_geo + b_geo,
        suppressed_unchanged_count=supp_unch + b_supp,
    )
