"""Stage A deterministic pre-filtering, URL canonicalization, and ledger suppression."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict

from job_crawler.models.profile import CandidateProfile
from job_crawler.models.source import RawLead
from job_crawler.sources._utils import (
    TRACKING_QUERY_PARAMS,
    clean_text,
    infer_country,
    try_normalize_country,
)

SUPPRESSED_LEDGER_STATUSES: frozenset[str] = frozenset(
    {"reported", "legacy_seen", "pending_delivery"}
)

_SENIOR_TITLE_RE = re.compile(
    r"(?<!\w)(?:senior|sr\.?|staff|principal|lead|director|head|vp|vice\s+president|chief)(?!\w)",
    re.IGNORECASE,
)

_EMPLOYER_SUFFIX_RE = re.compile(
    r"\s+(?:inc|ltd|limited|llc|plc|ag|asa|as|bv|b v|sa|s a)$"
)


class LedgerEntryState(BaseModel):
    """Minimal ledger state needed for hash-aware Stage A/B suppression."""

    model_config = ConfigDict(frozen=True)

    status: str
    content_hash: str | None = None
    source_content_hash: str | None = None


class PrefilterResult(BaseModel):
    """Structured output of Stage A deterministic pre-filtering."""

    model_config = ConfigDict(frozen=True)

    shortlist: tuple[RawLead, ...] = ()
    input_count: int = 0
    invalid_url_count: int = 0
    deduplicated_count: int = 0
    suppressed_count: int = 0
    filtered_country_count: int = 0
    filtered_senior_count: int = 0
    filtered_keyword_count: int = 0
    relaxed_keyword_count: int = 0
    truncated_count: int = 0


def effective_extraction_limit(
    profile: CandidateProfile,
    max_extractions: int | None = None,
) -> int:
    """Return the bounded extraction cap, clamping any override to the profile ceiling."""
    ceiling = max(0, profile.limits.max_llm_extractions)
    if max_extractions is None:
        return ceiling
    return min(ceiling, max(0, max_extractions))


def canonicalize_url(raw_url: str) -> str:
    """Canonicalize an http/https job URL for deduplication and ledger lookup.

    Returns an empty string for empty, malformed, or non-http/https URLs.
    """
    if not isinstance(raw_url, str):
        return ""
    stripped = raw_url.strip()
    if not stripped or any(ch.isspace() or ord(ch) < 32 for ch in stripped):
        return ""
    try:
        parts = urlsplit(stripped)
    except ValueError:
        return ""
    if parts.scheme.lower() not in {"http", "https"}:
        return ""
    host = (parts.hostname or "").lower()
    if not host:
        return ""
    if host.startswith("www."):
        host = host[4:]

    netloc = host
    try:
        port = parts.port
    except ValueError:
        return ""
    if port is not None and not (
        (parts.scheme.lower() == "http" and port == 80)
        or (parts.scheme.lower() == "https" and port == 443)
    ):
        netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    elif ":" in host:
        netloc = f"[{host}]"

    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/") or "/"

    if host == "finn.no":
        match = re.search(r"/(?:job/ad|fulltime/ad\.html)/(\d+)", path)
        query = dict(parse_qsl(parts.query))
        job_id = match.group(1) if match else query.get("finnkode")
        if job_id:
            return f"https://finn.no/job/ad/{job_id}"

    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        match = re.fullmatch(r"/jobs/view/(?:[^/]+-)?(\d+)", path)
        if match:
            return f"https://linkedin.com/jobs/view/{match.group(1)}"

    query_pairs = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=False)
        if key.lower() not in TRACKING_QUERY_PARAMS and not key.lower().startswith("utm_")
    ]
    query_pairs.sort()
    return urlunsplit(("https", netloc, path, urlencode(query_pairs), ""))


def compute_lead_content_hash(lead: RawLead) -> str:
    """Compute the deterministic content hash matching the v2 pipeline ledger schema."""
    from job_crawler.pipeline.normalize import content_hash as pipeline_content_hash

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


def _status_priority(status: str) -> int:
    # pending_delivery takes highest suppression precedence over reported/legacy_seen.
    if status == "pending_delivery":
        return 3
    if status == "reported":
        return 2
    if status == "legacy_seen":
        return 1
    return 0


def load_ledger_states(
    ledger_path: Path | None = None,
    *,
    ledger: Mapping[str, Any] | None = None,
    legacy_seen_path: Path | None = None,
) -> dict[str, LedgerEntryState]:
    """Load canonical URL -> LedgerEntryState for suppressed statuses with content hashes."""
    states: dict[str, LedgerEntryState] = {}
    data: Mapping[str, Any] | None = ledger

    if data is None and ledger_path is not None and ledger_path.exists():
        try:
            loaded = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                data = loaded
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            data = None

    if data is not None and isinstance(data.get("jobs"), Mapping):
        jobs = data["jobs"]
        for key, record in jobs.items():
            if not isinstance(record, Mapping):
                continue
            status = record.get("status")
            if not isinstance(status, str) or status not in SUPPRESSED_LEDGER_STATUSES:
                continue
            raw_content_hash = record.get("content_hash")
            content_hash = (
                raw_content_hash.strip()
                if isinstance(raw_content_hash, str) and raw_content_hash.strip()
                else None
            )
            raw_source_hash = record.get("source_content_hash")
            source_hash = (
                raw_source_hash.strip()
                if isinstance(raw_source_hash, str) and raw_source_hash.strip()
                else None
            )
            entry = LedgerEntryState(
                status=status,
                content_hash=content_hash,
                source_content_hash=source_hash,
            )

            for candidate_url in (
                key,
                record.get("url"),
                *(record.get("alternate_urls") or ()),
            ):
                if isinstance(candidate_url, str):
                    canonical = canonicalize_url(candidate_url)
                    if not canonical:
                        continue
                    existing = states.get(canonical)
                    if existing is None or _status_priority(entry.status) > _status_priority(
                        existing.status
                    ):
                        states[canonical] = entry
        return states

    if legacy_seen_path is not None and legacy_seen_path.exists():
        try:
            legacy = json.loads(legacy_seen_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            legacy = None
        if isinstance(legacy, list):
            for raw_url in legacy:
                if isinstance(raw_url, str):
                    canonical = canonicalize_url(raw_url)
                    if canonical:
                        states[canonical] = LedgerEntryState(
                            status="legacy_seen",
                            content_hash=None,
                        )

    return states


def load_suppressed_urls(
    ledger_path: Path | None = None,
    *,
    ledger: Mapping[str, Any] | None = None,
    legacy_seen_path: Path | None = None,
) -> set[str]:
    """Return canonical URLs present in the ledger under suppressed statuses."""
    return set(
        load_ledger_states(
            ledger_path=ledger_path,
            ledger=ledger,
            legacy_seen_path=legacy_seen_path,
        )
    )


def _should_suppress_lead(
    lead: RawLead,
    lead_canons: set[str],
    ledger_states: Mapping[str, LedgerEntryState],
) -> bool:
    """Decide hash-aware suppression for a lead against known ledger entries.

    - pending_delivery: always suppress (in-flight delivery).
    - reported / legacy_seen with stored content_hash:
      - If current full posting content is unavailable (needs_page_fetch or empty
        description), do NOT prematurely suppress so Stage B / downstream hash check
        can compare the live posting content.
      - If current full content is available and matches the stored hash, suppress.
      - If current full content differs from the stored hash, allow reconsideration.
    - reported / legacy_seen without a stored content_hash: suppress.
    """
    matched_entries = [
        ledger_states[c] for c in lead_canons if c in ledger_states
    ]
    if not matched_entries:
        return False

    if any(entry.status == "pending_delivery" for entry in matched_entries):
        return True

    has_full_content = (not lead.needs_page_fetch) and bool((lead.description or "").strip())
    lead_hash = compute_lead_content_hash(lead) if has_full_content else None

    for entry in matched_entries:
        if entry.content_hash is None and entry.source_content_hash is None:
            return True
        if has_full_content:
            if entry.source_content_hash is not None and lead_hash == entry.source_content_hash:
                return True
            if entry.content_hash is not None and lead_hash == entry.content_hash:
                return True

    return False


def is_obvious_senior_title(title: str) -> bool:
    """Return True if a job title clearly indicates a senior/executive role."""
    return bool(_SENIOR_TITLE_RE.search(title or ""))


def _term_matches(term: str, haystack: str) -> bool:
    cleaned = term.strip().lower()
    if not cleaned or not haystack:
        return False
    prefix = r"(?<!\w)" if cleaned[0].isalnum() or cleaned[0] == "_" else ""
    suffix = r"(?!\w)" if cleaned[-1].isalnum() or cleaned[-1] == "_" else ""
    return re.search(f"{prefix}{re.escape(cleaned)}{suffix}", haystack) is not None


def _normalize_employer(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", clean_text(name).lower()).strip()
    return _EMPLOYER_SUFFIX_RE.sub("", cleaned).strip()


def _priority_employer_keys(profile: CandidateProfile) -> set[str]:
    keys: set[str] = set()
    for emp in profile.priority_employers:
        for candidate in (emp.name, *emp.aliases):
            norm = _normalize_employer(candidate)
            if norm:
                keys.add(norm)
    return keys


def _lead_rank_score(lead: RawLead) -> tuple[int, int, int, int]:
    """Compare two duplicate leads to retain the richer one."""
    return (
        int(not lead.needs_page_fetch),
        len(lead.description or ""),
        int(bool(lead.company)),
        int(bool(lead.country)),
    )


def _merge_duplicate_leads(existing: RawLead, incoming: RawLead) -> RawLead:
    primary, secondary = (
        (incoming, existing)
        if _lead_rank_score(incoming) > _lead_rank_score(existing)
        else (existing, incoming)
    )
    primary_canonical = canonicalize_url(primary.url)
    alt_urls: list[str] = []
    seen_canonical: set[str] = {primary_canonical}
    for raw in (*primary.alternate_urls, secondary.url, *secondary.alternate_urls):
        canon = canonicalize_url(raw)
        if canon and canon not in seen_canonical:
            seen_canonical.add(canon)
            alt_urls.append(raw)

    return primary.model_copy(
        update={
            "company": primary.company or secondary.company,
            "location": primary.location or secondary.location,
            "country": primary.country or secondary.country,
            "description": primary.description or secondary.description,
            "posted_at": primary.posted_at or secondary.posted_at,
            "deadline": primary.deadline or secondary.deadline,
            "rolling": primary.rolling if primary.rolling is not None else secondary.rolling,
            "alternate_urls": tuple(alt_urls),
        }
    )


def _track_keyword_sets(profile: CandidateProfile) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Return (title_terms, body_terms) per configured track with safe fallbacks."""
    sets: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for track in profile.tracks:
        title_terms = tuple(t.strip().lower() for t in track.title_keywords if t.strip())
        body_terms = tuple(t.strip().lower() for t in track.body_keywords if t.strip())
        if not title_terms and not body_terms:
            fallback = tuple(
                t.strip().lower()
                for t in (track.name, *track.search_queries)
                if t.strip()
            )
            title_terms = fallback
            body_terms = fallback
        sets.append((title_terms, body_terms))
    return sets


def _compute_keyword_overlap(
    lead: RawLead,
    track_terms: list[tuple[tuple[str, ...], tuple[str, ...]]],
    skill_terms: tuple[str, ...],
) -> tuple[int, int, int]:
    """Return (title_track_hits, total_track_hits, skill_hits) for a lead."""
    title_text = clean_text(lead.title).lower()
    full_text = f"{title_text} {clean_text(lead.description or '').lower()}".strip()

    title_hits = 0
    total_track_hits = 0
    for title_kws, body_kws in track_terms:
        matched_in_track: set[str] = set()
        for kw in title_kws:
            if _term_matches(kw, title_text):
                title_hits += 1
                matched_in_track.add(kw)
            elif _term_matches(kw, full_text):
                matched_in_track.add(kw)
        for kw in body_kws:
            if kw not in matched_in_track and _term_matches(kw, full_text):
                matched_in_track.add(kw)
        total_track_hits += len(matched_in_track)

    skill_hits = sum(1 for term in skill_terms if _term_matches(term, full_text))
    return title_hits, total_track_hits, skill_hits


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
) -> PrefilterResult:
    """Run Stage A deterministic pre-filtering with detailed rejection statistics."""
    ledger_states: dict[str, LedgerEntryState] = {}
    if suppressed_urls is not None:
        for raw in suppressed_urls:
            canon = canonicalize_url(raw)
            if canon:
                ledger_states[canon] = LedgerEntryState(
                    status="legacy_seen",
                    content_hash=None,
                )
    if ledger_path is not None or ledger is not None or legacy_seen_path is not None:
        loaded = load_ledger_states(
            ledger_path=ledger_path,
            ledger=ledger,
            legacy_seen_path=legacy_seen_path,
        )
        for canon, state in loaded.items():
            existing = ledger_states.get(canon)
            if existing is None or _status_priority(state.status) >= _status_priority(
                existing.status
            ):
                ledger_states[canon] = state

    deduped: dict[str, RawLead] = {}
    alias_to_key: dict[str, str] = {}
    invalid_url_count = 0
    deduplicated_count = 0

    for lead in leads:
        canon_url = canonicalize_url(lead.url)
        if not canon_url:
            invalid_url_count += 1
            continue

        all_canons = [canon_url]
        for alt in lead.alternate_urls:
            alt_canon = canonicalize_url(alt)
            if alt_canon and alt_canon not in all_canons:
                all_canons.append(alt_canon)

        matching_keys = list(
            dict.fromkeys(alias_to_key[c] for c in all_canons if c in alias_to_key)
        )
        if matching_keys:
            primary_key = matching_keys[0]
            merged = deduped[primary_key]
            for extra_key in matching_keys[1:]:
                merged = _merge_duplicate_leads(merged, deduped.pop(extra_key))
                for alias, owner in list(alias_to_key.items()):
                    if owner == extra_key:
                        alias_to_key[alias] = primary_key
            deduped[primary_key] = _merge_duplicate_leads(merged, lead)
            for c in all_canons:
                alias_to_key[c] = primary_key
            deduplicated_count += len(matching_keys)
        else:
            deduped[canon_url] = lead
            for c in all_canons:
                alias_to_key[c] = canon_url

    primary_countries = set(profile.geography.primary_countries)
    target_countries = set(profile.all_target_countries())
    priority_employers = _priority_employer_keys(profile)
    track_terms = _track_keyword_sets(profile)
    skill_terms = tuple(
        dict.fromkeys(
            term.strip().lower()
            for sig in profile.skill_signals
            for term in sig.terms
            if term.strip()
        )
    )

    suppressed_count = 0
    filtered_country_count = 0
    filtered_senior_count = 0
    filtered_keyword_count = 0
    relaxed_keyword_count = 0

    ranked_survivors: list[tuple[tuple[int, int, int, int, int, int], str, RawLead]] = []

    for canon_url, lead in deduped.items():
        lead_canons = {canon_url}
        lead_primary_canon = canonicalize_url(lead.url)
        if lead_primary_canon:
            lead_canons.add(lead_primary_canon)
        for alt in lead.alternate_urls:
            alt_canon = canonicalize_url(alt)
            if alt_canon:
                lead_canons.add(alt_canon)

        if _should_suppress_lead(lead, lead_canons, ledger_states):
            suppressed_count += 1
            continue

        effective_country = try_normalize_country(lead.country) or infer_country(
            lead.location,
            default_country=None,
            preferred_countries=profile.all_target_countries(),
        )
        # Defer hard geography rejection for leads that still require a live page fetch
        # (so an out-of-market discovery snippet cannot discard a valid target posting);
        # still use effective_country for ranking priority within the shortlist cap.
        if target_countries and not lead.needs_page_fetch:
            if effective_country is not None:
                if effective_country not in target_countries and not (
                    effective_country == "EU" and profile.geography.remote_ok
                ):
                    filtered_country_count += 1
                    continue
            elif not profile.geography.remote_ok:
                filtered_country_count += 1
                continue

        if profile.hard_gates.exclude_senior_titles and is_obvious_senior_title(lead.title):
            filtered_senior_count += 1
            continue

        title_hits, total_track_hits, skill_hits = _compute_keyword_overlap(
            lead, track_terms, skill_terms
        )
        if total_track_hits == 0:
            if broad_recall:
                relaxed_keyword_count += 1
            else:
                filtered_keyword_count += 1
                continue

        normalized_lead = (
            lead.model_copy(update={"country": effective_country})
            if effective_country != lead.country and effective_country is not None
            else lead
        )
        is_primary = int(effective_country in primary_countries)
        is_priority_emp = int(_normalize_employer(lead.company) in priority_employers)
        sort_score = (
            is_primary,
            is_priority_emp,
            title_hits,
            total_track_hits,
            skill_hits,
            int(not lead.needs_page_fetch),
        )
        ranked_survivors.append((sort_score, canon_url, normalized_lead))

    ranked_survivors.sort(key=lambda item: (tuple(-x for x in item[0]), item[1]))

    if shortlist_limit is not None:
        limit = max(0, int(shortlist_limit))
    else:
        limit = effective_extraction_limit(profile, max_extractions)
    shortlist = tuple(item[2] for item in ranked_survivors[:limit])
    truncated_count = max(0, len(ranked_survivors) - len(shortlist))

    return PrefilterResult(
        shortlist=shortlist,
        input_count=len(leads),
        invalid_url_count=invalid_url_count,
        deduplicated_count=deduplicated_count,
        suppressed_count=suppressed_count,
        filtered_country_count=filtered_country_count,
        filtered_senior_count=filtered_senior_count,
        filtered_keyword_count=filtered_keyword_count,
        relaxed_keyword_count=relaxed_keyword_count,
        truncated_count=truncated_count,
    )


def prefilter_leads(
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
) -> list[RawLead]:
    """Run Stage A deterministic pre-filtering and return the capped shortlist."""
    result = prefilter_leads_detailed(
        leads,
        profile,
        ledger_path=ledger_path,
        ledger=ledger,
        legacy_seen_path=legacy_seen_path,
        suppressed_urls=suppressed_urls,
        max_extractions=max_extractions,
        broad_recall=broad_recall,
        shortlist_limit=shortlist_limit,
    )
    return list(result.shortlist)
